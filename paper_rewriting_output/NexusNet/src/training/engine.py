r"""训练 / 评估引擎与复杂度测量。

职责

* :class:`TrainConfig` —— 一折训练的全部超参（dataclass，可直接从 YAML 的
  ``train:`` 段构造）。
* :func:`train_one_fold` —— 单折训练循环：早停、类别权重、梯度裁剪、余弦 / step
  学习率、CPU/MPS/CUDA 自动选择，并把模型返回的 ``aux_loss`` 直接加到总损失上。
* :func:`evaluate` —— 推理并调用 :func:`src.evaluation.metrics.compute_metrics`。
* :func:`count_params` / :func:`estimate_flops` / :func:`measure_latency` ——
  论文效率表所需的三项指标，**全部自实现**，不依赖 thop / fvcore。
* :func:`add_common_args` / :func:`resolve_cli_config` —— 所有脚本共用的 CLI
  （``--config --set --exp-name --seed --device --dry-run``）。放在这里是因为
  Agent D 名下没有单独的 CLI 模块文件；见最终报告的"实现选择"。

设备约定
--------

优先级 ``cuda -> mps -> cpu``（:func:`resolve_device`）。但**默认值是 ``"cpu"``**：
本机是 arm64 Mac，MPS 对部分算子（复杂 einsum、float64）支持不全，测试与
``--dry-run`` 一律走 CPU。所有喂进模型的张量统一 ``float32``（MPS 不支持 float64，
且 SPEC §1 规定纤维张量为 float32）。

数据字典约定
------------

``train_one_fold`` / ``evaluate`` 的 ``data`` 是 ``Dict[str, np.ndarray]``，
必含

* ``"x"`` —— 模型 ``input_kind`` 对应的输入张量（``(B,N,T)`` / ``(B,Nb,N,T)`` / ``(B,N,S,N)``）
* ``"y"`` —— ``(B,)`` int 标签

可含 ``"n_classes"``（int，类别数；缺省时由标签推断，**跨被试协议下建议显式给出**，
否则某折缺席的类别会让指标口径不一致）。
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluation.metrics import METRIC_KEYS, compute_metrics

__all__ = [
    "TrainConfig",
    "resolve_device",
    "train_one_fold",
    "evaluate",
    "count_params",
    "estimate_flops",
    "estimate_peak_memory",
    "measure_latency",
    "add_common_args",
    "resolve_cli_config",
    "class_weights_from_labels",
]


# ====================================================================== 配置
@dataclasses.dataclass
class TrainConfig:
    """一折训练的超参。

    Parameters
    ----------
    epochs : int
        最大轮数。
    lr : float
        初始学习率（AdamW）。
    weight_decay : float
        权重衰减。
    batch_size : int
        批大小。
    patience : int
        早停耐心（连续多少轮监控指标未改善就停）；``<=0`` 关闭早停。
    min_epochs : int
        早停前至少跑的轮数。
    device : str
        ``"cpu"`` / ``"mps"`` / ``"cuda"`` / ``"auto"``。默认 ``"cpu"``（见模块 docstring）。
    amp : bool
        混合精度。仅在 CUDA 上生效，其他设备自动忽略并打印一次提示。
    grad_clip : float
        梯度范数裁剪阈值；``<=0`` 关闭。
    scheduler : str
        ``"cosine"`` / ``"step"`` / ``"none"``。
    step_size, gamma : int, float
        ``scheduler="step"`` 时的参数。
    label_smoothing : float
        交叉熵标签平滑。
    monitor : str
        早停监控项：``"val_accuracy"`` / ``"val_loss"`` / ``"train_loss"``。
        没有验证集时自动退化为 ``"train_loss"``。
    seed : int
        本折的批次打乱种子（全局种子由 :func:`src.utils.seed.set_seed` 设置）。
    verbose : int
        0 静默，1 打印每若干轮，2 每轮都打印。
    log_every : int
        ``verbose=1`` 时的打印间隔。
    """

    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    patience: int = 20
    min_epochs: int = 5
    device: str = "cpu"
    amp: bool = False
    grad_clip: float = 1.0
    scheduler: str = "cosine"
    step_size: int = 30
    gamma: float = 0.5
    label_smoothing: float = 0.0
    monitor: str = "val_accuracy"
    seed: int = 0
    verbose: int = 0
    log_every: int = 10

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "TrainConfig":
        """从 YAML 的 ``train:`` 段构造，忽略不认识的键（并记录在 ``.unknown``）。"""
        d = dict(d or {})
        fields = {f.name for f in dataclasses.fields(cls)}
        known = {k: v for k, v in d.items() if k in fields}
        obj = cls(**known)
        obj.unknown = sorted(set(d) - fields)  # type: ignore[attr-defined]
        return obj


def resolve_device(pref: str = "cpu") -> torch.device:
    """按 ``cuda -> mps -> cpu`` 优先级解析设备。

    * ``"auto"`` —— 按上述优先级挑第一个可用的；
    * 显式给 ``"mps"``/``"cuda"`` 但不可用时**回落到 cpu 并打印警告**（不抛异常，
      免得批量实验因环境差异整批失败）。
    """
    pref = str(pref or "cpu").lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] 请求 device=%s 但 CUDA 不可用，回落到 cpu" % pref)
        return torch.device("cpu")
    if pref == "mps":
        ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if not ok:
            print("[warn] 请求 device=mps 但 MPS 不可用，回落到 cpu")
            return torch.device("cpu")
    return torch.device(pref)


def class_weights_from_labels(y: np.ndarray, n_classes: Optional[int] = None) -> np.ndarray:
    r"""逆频率类别权重 :math:`w_c = \frac{B}{K\,n_c}`（缺席类别权重记为 0）。"""
    y = np.asarray(y, dtype=int)
    K = int(n_classes) if n_classes is not None else int(y.max()) + 1
    counts = np.bincount(y, minlength=K).astype(float)
    w = np.zeros(K, dtype=np.float64)
    nz = counts > 0
    w[nz] = len(y) / (nz.sum() * counts[nz])
    return w


# ====================================================================== 训练
def _to_tensor(x: np.ndarray, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)


def _check_data(data: Dict[str, Any], what: str) -> Tuple[np.ndarray, np.ndarray]:
    if "x" not in data or "y" not in data:
        raise KeyError("%s 需要键 'x' 与 'y'，收到 %s" % (what, sorted(data)))
    x = np.asarray(data["x"])
    y = np.asarray(data["y"], dtype=int)
    if len(x) != len(y):
        raise ValueError("%s: x/y 长度不一致 %d vs %d" % (what, len(x), len(y)))
    if not np.all(np.isfinite(x)):
        raise ValueError("%s: 输入含 NaN/Inf" % what)
    return x, y


def train_one_fold(model: nn.Module, data: Dict[str, Any], cfg: TrainConfig,
                   val_data: Optional[Dict[str, Any]] = None,
                   class_weights: Optional[np.ndarray] = None) -> Dict[str, Any]:
    r"""在一折训练数据上训练模型。

    总损失

    .. math::
        \mathcal{L} = \mathrm{CE}(\mathrm{logits}, y;\, w_c,\ \text{label smoothing})
                    + \mathcal{L}_{\mathrm{aux}}

    其中 :math:`\mathcal{L}_{\mathrm{aux}}` 就是模型 ``forward`` 返回字典里的
    ``"aux_loss"``（RibNex-MI 的 :math:`\lambda_1\mathcal{L}_{\mathrm{proto}}
    +\lambda_2\mathcal{L}_{\mathrm{base}}`、BrainGNN 的 unit/TopK 损失等），
    权重已在模型内部乘好，引擎只做加法——这样"损失里有哪些项"由模型自己声明。

    Returns
    -------
    dict
        ``{"best_state": OrderedDict(cpu tensors), "history": {...},
        "best_epoch": int, "best_score": float, "n_epochs": int,
        "train_time_s": float, "monitor": str, "device": str}``

        训练结束时**最优权重已被载回 ``model``**，可以直接拿去 :func:`evaluate`。
        ``history`` 含 ``train_loss/train_ce/train_aux/train_acc``，有验证集时
        另含 ``val_loss/val_acc``，以及 ``lr``。
    """
    x, y = _check_data(data, "train data")
    n_classes = int(data.get("n_classes") or (int(y.max()) + 1))
    device = resolve_device(cfg.device)
    model = model.to(device)

    use_amp = bool(cfg.amp) and device.type == "cuda"
    if cfg.amp and not use_amp:
        print("[info] amp=True 但设备为 %s，本次不启用混合精度" % device.type)

    xt = _to_tensor(x, device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    n = len(yt)

    w = None
    if class_weights is not None:
        w = _to_tensor(np.asarray(class_weights, dtype=np.float64), device)
        if w.numel() != n_classes:
            raise ValueError("class_weights 长度 %d != n_classes %d" % (w.numel(), n_classes))

    has_val = val_data is not None and len(np.asarray(val_data["y"])) > 0
    if has_val:
        vx, vy = _check_data(val_data, "val data")
        vxt = _to_tensor(vx, device)
        vyt = torch.as_tensor(vy, dtype=torch.long, device=device)
    monitor = cfg.monitor if has_val else "train_loss"
    bigger_better = monitor.endswith("accuracy") or monitor.endswith("acc")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.scheduler == "cosine":
        sched: Optional[Any] = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, cfg.epochs))
    elif cfg.scheduler == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.step_size, gamma=cfg.gamma)
    elif cfg.scheduler in ("none", None, ""):
        sched = None
    else:
        raise ValueError("未知 scheduler=%r（可选 cosine/step/none）" % cfg.scheduler)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None

    gen = torch.Generator().manual_seed(int(cfg.seed))
    history: Dict[str, List[float]] = {k: [] for k in
                                       ("train_loss", "train_ce", "train_aux", "train_acc", "lr")}
    if has_val:
        history["val_loss"] = []
        history["val_acc"] = []

    best_score = -math.inf if bigger_better else math.inf
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_epoch, bad = 0, 0
    bs = max(1, min(int(cfg.batch_size), n))
    t0 = time.perf_counter()

    for ep in range(1, int(cfg.epochs) + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        tot, tot_ce, tot_aux, correct, seen = 0.0, 0.0, 0.0, 0, 0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            if idx.numel() < 2:
                continue  # BatchNorm 在 batch=1 时训练态会报错，跳过尾批
            xb, yb = xt[idx], yt[idx]
            opt.zero_grad(set_to_none=True)
            ctx = torch.cuda.amp.autocast(enabled=use_amp) if use_amp else _NullCtx()
            with ctx:
                out = model(xb, y=yb)
                logits = out["logits"]
                ce = F.cross_entropy(logits, yb, weight=w,
                                     label_smoothing=float(cfg.label_smoothing))
                aux = out.get("aux_loss", None)
                loss = ce if aux is None else ce + aux
            if scaler is not None:
                scaler.scale(loss).backward()
                if cfg.grad_clip > 0:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
            if hasattr(model, "apply_max_norm"):
                model.apply_max_norm()          # EEGNet / ShallowConvNet 的 max-norm 约束
            nb = int(idx.numel())
            seen += nb
            tot += float(loss.detach()) * nb
            tot_ce += float(ce.detach()) * nb
            tot_aux += float(aux.detach()) * nb if aux is not None else 0.0
            correct += int((logits.detach().argmax(1) == yb).sum())
        if seen == 0:
            raise ValueError("训练折样本数 %d 太少（BatchNorm 需要 batch>=2），"
                             "请增大数据或改用更小的 batch_size" % n)
        history["train_loss"].append(tot / seen)
        history["train_ce"].append(tot_ce / seen)
        history["train_aux"].append(tot_aux / seen)
        history["train_acc"].append(correct / seen)
        history["lr"].append(float(opt.param_groups[0]["lr"]))

        if has_val:
            model.eval()
            with torch.no_grad():
                vout = model(vxt)
                vloss = float(F.cross_entropy(vout["logits"], vyt, weight=w))
                vacc = float((vout["logits"].argmax(1) == vyt).float().mean())
            history["val_loss"].append(vloss)
            history["val_acc"].append(vacc)
            score = vacc if monitor in ("val_accuracy", "val_acc") else vloss
        else:
            score = history["train_loss"][-1]

        improved = (score > best_score) if bigger_better else (score < best_score)
        if improved:
            best_score, best_epoch, bad = score, ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu()
                                        for k, v in model.state_dict().items()})
        else:
            bad += 1

        if cfg.verbose >= 2 or (cfg.verbose == 1 and ep % max(1, cfg.log_every) == 0):
            msg = "[ep %3d] loss=%.4f acc=%.3f" % (ep, history["train_loss"][-1],
                                                   history["train_acc"][-1])
            if has_val:
                msg += " | val_loss=%.4f val_acc=%.3f" % (history["val_loss"][-1],
                                                          history["val_acc"][-1])
            print(msg)

        if sched is not None:
            sched.step()
        if cfg.patience > 0 and ep >= max(1, cfg.min_epochs) and bad >= cfg.patience:
            if cfg.verbose:
                print("[info] 早停于 epoch %d（best epoch %d, %s=%.4f）"
                      % (ep, best_epoch, monitor, best_score))
            break

    model.load_state_dict(best_state)
    return {
        "best_state": best_state,
        "history": history,
        "best_epoch": best_epoch,
        "best_score": float(best_score),
        "n_epochs": len(history["train_loss"]),
        "train_time_s": time.perf_counter() - t0,
        "monitor": monitor,
        "device": str(device),
    }


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


# ====================================================================== 评估
def evaluate(model: nn.Module, data: Dict[str, Any], device: str = "cpu",
             batch_size: int = 256) -> Dict[str, Any]:
    """在给定数据上推理并算指标。

    Returns
    -------
    dict
        ``{"y_true","y_pred","y_prob","metrics","logits"}``；``metrics`` 来自
        :func:`src.evaluation.metrics.compute_metrics`（accuracy / balanced_accuracy /
        macro_f1 / kappa / nll）。
    """
    x, y = _check_data(data, "eval data")
    dev = resolve_device(device)
    model = model.to(dev).eval()
    logits_all: List[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, len(x), max(1, batch_size)):
            xb = _to_tensor(x[s:s + batch_size], dev)
            logits_all.append(model(xb)["logits"].detach().cpu())
    logits = torch.cat(logits_all, dim=0)
    n_classes = int(data.get("n_classes") or logits.shape[1])
    prob = torch.softmax(logits.float(), dim=1).numpy()
    pred = prob.argmax(axis=1)
    return {
        "y_true": y,
        "y_pred": pred,
        "y_prob": prob,
        "logits": logits.numpy(),
        "metrics": compute_metrics(y, pred, prob, n_classes=n_classes),
    }


# ====================================================================== 复杂度
def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    """参数量（默认只数需要梯度的）。"""
    ps = model.parameters()
    return int(sum(p.numel() for p in ps if (p.requires_grad or not trainable_only)))


def _macs_conv(module: nn.Module, out: torch.Tensor) -> int:
    """Conv1d/Conv2d 的 MACs = 输出元素数 × (in_ch/groups) × 核元素数。"""
    k = 1
    for s in module.kernel_size:  # type: ignore[attr-defined]
        k *= int(s)
    cin = int(module.in_channels) // int(module.groups)  # type: ignore[attr-defined]
    return int(out.numel()) * cin * k


def estimate_flops(model: nn.Module, input_shape: Sequence[int],
                   count_bias: bool = False, device: str = "cpu",
                   return_breakdown: bool = False):
    r"""按层解析式估算**单试次前向**的乘加次数（MACs）。

    自实现，不依赖 thop / fvcore。计入

    * ``nn.Conv1d`` / ``nn.Conv2d``：:math:`\text{out\_numel}\times\frac{C_{in}}{g}\times\prod k`
    * ``nn.Linear``：:math:`\text{out\_numel}\times \text{in\_features}`
    * ``nn.MultiheadAttention`` 内部的投影层（它们是 ``Linear`` 子类，自动计入）
      —— 但**不含** :math:`QK^\top` 与 :math:`\mathrm{softmax}\cdot V` 的两次批量矩阵乘，
      这部分由本函数按 :math:`2\,L^2 d` 估算并单独累加。
    * 自定义图算子（:class:`~src.models.ribnex_mi.NexusBaseSpaceBlock` /
      :class:`GCNBlock` / :class:`~src.models.nexusnet_original.NexusFusion`）在
      ``forward`` 里把自己的 einsum MACs 写进 ``module._macs_extra``，这里直接读取。

    **不**计入 BatchNorm / 激活 / 池化（逐元素操作，量级远低于上述项，且各家统计
    口径不一 —— 论文效率表须注明这一口径）。

    Parameters
    ----------
    input_shape : sequence of int
        单试次输入形状（**不含 batch 轴**），例如 ``(22, 1000)``。
    count_bias : bool
        是否把偏置的加法计入（默认 ``False``，与常见 MACs 口径一致）。
    return_breakdown : bool
        ``True`` 时返回 ``(total, {层名: MACs})``。

    Returns
    -------
    int 或 (int, dict)
        MACs 总数。若要"FLOPs ≈ 2×MACs"的口径，请在报告里显式换算并说明。
    """
    dev = resolve_device(device)
    model = model.to(dev).eval()
    per_layer: Dict[str, int] = {}
    handles = []

    def _hook(name):
        def fn(mod, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if not isinstance(o, torch.Tensor):
                return
            if isinstance(mod, nn.MultiheadAttention):
                # QK^T 与 attn@V 两次矩阵乘：2 * L^2 * d（投影层由 Linear hook 计入）
                L = int(o.shape[1] if getattr(mod, "batch_first", False) else o.shape[0])
                per_layer[name + ".attn_matmul"] = per_layer.get(name + ".attn_matmul", 0) \
                    + 2 * L * L * int(mod.embed_dim)
                return
            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                m = _macs_conv(mod, o)
                if count_bias and getattr(mod, "bias", None) is not None:
                    m += int(o.numel())
            elif isinstance(mod, nn.Linear):
                m = int(o.numel()) * int(mod.in_features)
                if count_bias and mod.bias is not None:
                    m += int(o.numel())
            else:
                return
            per_layer[name] = per_layer.get(name, 0) + int(m)
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear,
                            nn.MultiheadAttention)):
            handles.append(mod.register_forward_hook(_hook(name or type(mod).__name__)))

    x = torch.zeros((1,) + tuple(int(s) for s in input_shape), dtype=torch.float32, device=dev)
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()

    # 自定义图算子的 einsum MACs
    for name, mod in model.named_modules():
        extra = getattr(mod, "_macs_extra", 0)
        if extra:
            per_layer[(name or type(mod).__name__) + ".graph_op"] = int(extra)

    total = int(sum(per_layer.values()))
    return (total, per_layer) if return_breakdown else total


def estimate_peak_memory(model: nn.Module, input_shape: Sequence[int],
                         batch_size: int = 1, device: str = "cpu",
                         dtype_bytes: int = 4) -> float:
    r"""**解析式**估算单试次前向的峰值内存占用（MB）。

    .. math::
        \mathrm{mem} \approx \underbrace{4\,|\theta|}_{\text{参数}}
          + \underbrace{4\max_{l}\big(|x_l| + |y_l|\big)}_{\text{单层输入+输出峰值}}
          + \underbrace{4\,|x_{\mathrm{in}}|}_{\text{输入}}

    **口径说明（论文效率表必须注明）**：这是一个**可复现的解析估算**，不是操作系统
    层面的 RSS 测量。理由：

    * ``torch`` CPU 张量在 Python 分配器之外分配，``tracemalloc`` 看不到；
    * ``resource.ru_maxrss`` 是进程生命周期的单调峰值，做差常常为 0，无法归因到某个模型；
    * CUDA 上 ``torch.cuda.max_memory_allocated`` 才是真测量，但本机无 CUDA。

    因此本函数统计**推理时**（``torch.no_grad()``，无梯度、无优化器状态）的
    参数字节 + 逐层输入输出张量字节的最大值，作为"同一口径下可比"的数字。
    它系统性地**低估**真实占用（不含分配器碎片与临时缓冲），所以只能用于模型
    之间的相对比较，不能当作部署内存预算。

    Returns
    -------
    float
        MB（:math:`2^{20}` 字节）。
    """
    dev = resolve_device(device)
    model = model.to(dev).eval()
    peak = {"v": 0}
    handles = []

    def _hook(mod, inp, out):
        n = 0
        for t in (list(inp) + (list(out) if isinstance(out, (tuple, list)) else [out])):
            if isinstance(t, torch.Tensor):
                n += t.numel()
        peak["v"] = max(peak["v"], n)

    for mod in model.modules():
        if not list(mod.children()):          # 只挂叶子模块，避免重复计数
            handles.append(mod.register_forward_hook(_hook))

    x = torch.zeros((int(batch_size),) + tuple(int(s) for s in input_shape),
                    dtype=torch.float32, device=dev)
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()

    n_params = sum(p.numel() for p in model.parameters())
    n_buffers = sum(b.numel() for b in model.buffers())
    total_elems = n_params + n_buffers + peak["v"] + x.numel()
    return float(total_elems * int(dtype_bytes)) / (1024.0 ** 2)


def measure_latency(model: nn.Module, input_shape: Sequence[int], n_rep: int = 100,
                    warmup: int = 10, device: str = "cpu",
                    batch_size: int = 1) -> Dict[str, float]:
    """用 :func:`time.perf_counter` 测**单试次**前向延迟（毫秒）。

    先跑 ``warmup`` 次热身（不计时），再跑 ``n_rep`` 次计时，返回
    ``{"mean_ms","median_ms","p95_ms","std_ms","min_ms","max_ms","n_rep","batch_size"}``。
    论文效率表用 **median** 与 **p95**（均值受偶发调度抖动影响大）。

    模型置于 ``eval()``、``torch.no_grad()``，batch 固定为 1（``batch_size`` 可改，
    但此时返回的是"每批"耗时，需要自己除以 batch）。
    """
    dev = resolve_device(device)
    model = model.to(dev).eval()
    x = torch.zeros((int(batch_size),) + tuple(int(s) for s in input_shape),
                    dtype=torch.float32, device=dev)
    with torch.no_grad():
        for _ in range(max(0, int(warmup))):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()
        ts: List[float] = []
        for _ in range(max(1, int(n_rep))):
            t0 = time.perf_counter()
            model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elif dev.type == "mps":
                torch.mps.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ts, dtype=float)
    return {
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "std_ms": float(a.std()),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
        "n_rep": int(len(a)),
        "batch_size": int(batch_size),
    }


# ====================================================================== CLI 公共件
def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """给脚本加上 SPEC §4.5 要求的公共参数。

    ``--config`` ``--set k.k2=v`` ``--exp-name`` ``--seed`` ``--device`` ``--dry-run``
    """
    parser.add_argument("--config", default=None, help="YAML 配置路径")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="覆盖单个配置字段，可重复")
    parser.add_argument("--exp-name", default=None, help="输出目录名 outputs/<exp-name>")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--device", default=None, help="cpu | mps | cuda | auto")
    parser.add_argument("--dry-run", action="store_true",
                        help="用合成数据 + 极小 epoch 数跑通全流程")
    return parser


def resolve_cli_config(args: argparse.Namespace,
                       defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """把 ``--config`` / ``--set`` / 显式命令行开关合成一份配置 dict。

    优先级（低 → 高）：``defaults`` < YAML 文件 < ``--set`` < 显式命令行开关
    （``--seed`` / ``--device`` / ``--exp-name`` / ``--dry-run``）。

    ``--dry-run`` 会顺带把 ``train.epochs`` 压到 ``dry_run.epochs``（默认 2）、
    ``dataset.allow_synthetic=True``，并把 ``exp_name`` 前缀改成 ``dryrun_``，
    以免误把冒烟结果混进正式结果目录。
    """
    from src.utils.config import apply_overrides, load_config, merge_config

    cfg: Dict[str, Any] = copy.deepcopy(defaults or {})
    if getattr(args, "config", None):
        cfg = merge_config(cfg, load_config(args.config))
    cfg = apply_overrides(cfg, getattr(args, "overrides", None))
    if getattr(args, "seed", None) is not None:
        cfg["seed"] = int(args.seed)
    if getattr(args, "device", None):
        cfg.setdefault("train", {})["device"] = args.device
    if getattr(args, "exp_name", None):
        cfg["exp_name"] = args.exp_name
    cfg["dry_run"] = bool(getattr(args, "dry_run", False))
    if cfg["dry_run"]:
        dr = cfg.get("dry_run_cfg", {}) or {}
        cfg.setdefault("train", {})["epochs"] = int(dr.get("epochs", 2))
        cfg.setdefault("train", {}).setdefault("patience", 0)
        cfg.setdefault("train", {}).setdefault("device", "cpu")
        cfg.setdefault("dataset", {})["allow_synthetic"] = True
        name = cfg.get("exp_name") or "run"
        if not str(name).startswith("dryrun_"):
            cfg["exp_name"] = "dryrun_" + str(name)
    cfg.setdefault("seed", 42)
    cfg.setdefault("exp_name", "run")
    return cfg
