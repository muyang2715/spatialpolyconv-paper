r"""被试内跨会话协议运行器 + **全部协议共用**的特征拟合与折循环实现。

本文件是三个协议运行器（:mod:`src.training.cross_session`、:mod:`src.training.loso`、
:mod:`src.training.few_shot`）的公共实现所在；另两个模块从这里 import
:func:`run_protocol` / :func:`fit_features` / :func:`precompute_common`。
（SPEC §3 只给了 Agent D 这四个 training 文件，没有单独的公共模块位置，
因此公共逻辑放在最先需要它的 ``cross_session.py`` 里。）

===============================================================================
防泄漏契约（本仓库最重要的一条纪律，PAPER_BRIEF §7 第 5 条）
===============================================================================

把整条特征流水线切成两半：

**(A) 折无关、逐试次独立** —— :func:`precompute_common`

* 带通滤波器组（每个试次独立滤波）
* 时间子窗切分（纯索引操作）
* 试次协方差 :math:`C_i^{b,m}`（只用该试次自己的样本点）

这些运算**不跨试次共享任何统计量**，因此在全体数据上一次算完、所有折复用
既省时间也**不构成泄漏**。这一点在 docstring 里写清，以便审稿时可核查。

**(B) 折相关、必须只用 ``fold.train`` 拟合** —— :func:`fit_features`

* 会话重心化的黎曼均值 :math:`M_{(s,\mathrm{ses})}`
  （:class:`src.geometry.session_alignment.RiemannianSessionRecentering`）
* 切空间参考均值 :math:`G^b`（:class:`src.geometry.tangent_space.TangentSpaceMapper`）
* 共享底空间 :math:`A_0` 与四种 Nexus 关系
  （:func:`src.graph.functional_graph.build_base_graph` + ``nexus_relations``）
* 特征标准化（逐特征均值 / 标准差）

:func:`fit_features` 的实现里，凡是 ``fit`` 调用一律显式传 ``fold.train``；
测试折只经过 ``transform``。唯一的例外是会话重心化对**无标注测试会话**用该会话自身
的无监督 SPD 均值——这属于 transductive 假设，由 Agent C 在
``RiemannianSessionRecentering`` 的 docstring 中声明，本文件通过
``features.session_alignment_level`` 配置项控制，并把该设置写进结果元数据。

===============================================================================
配置结构
===============================================================================

.. code-block:: yaml

    dataset:
      name: bci2a                 # bci2a | shin_hbci | hefmi_ich
      root: data/raw/bci2a
      subjects: null
      tmin: 0.5
      tmax: 3.5
      allow_synthetic: true
    features:
      bands: [[8,12],[12,16],[16,24],[24,30]]
      windows: [[0.5,1.5],[1.5,2.5],[2.5,3.5]]
      cov_estimator: oas
      session_alignment_level: session    # session | subject | none
      tangent_per_band: true
      graph_alpha: 0.5
      graph_method: coh
      standardize: true
    protocol:
      name: within_subject_cross_session
      train_session: 1
      test_session: 2
      val_ratio: 0.2
    model:
      name: ribnex_mi
      kwargs: {d_model: 32}
    train: {...}                   # -> TrainConfig
    seed: 42
    exp_name: xsession_ribnex
"""
from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.utils.config import get as cfg_get
from src.utils.io import RESULT_COLUMNS, records_to_long

__all__ = [
    "load_bundle",
    "precompute_common",
    "fit_features",
    "run_protocol",
    "run_cross_session",
    "run_named_model",
    "FeatureBundle",
    "PSEUDO_MODELS",
]


#: **伪模型名** —— SPEC §3b 的 ``model`` 词表里有些行不是新网络，而是"同一个后端
#: 分类器 + 不同输入表示"。它们不进 ``MODEL_REGISTRY``（注册表只收 torch 模型类），
#: 而是在这里映射成 ``(真实注册名, cfg 补丁, model.kwargs 覆盖)``。
#:
#: ``dyn_conn_stats``（论文行名"动态连接统计 + 同一分类器"）是 PAPER_BRIEF §6 要求的
#: **关键对照**：把 RibNex-MI 的输入从节点纤维 ``(B,N,S,N)`` 换成
#: :func:`src.geometry.fiber.dynamic_connectivity_stats` 的 ``(B,N,D)``，
#: **后端分类器（纤维编码器接口 / Nexus Fusion / 命令截面头 / 训练超参）完全不变**，
#: 从而单独隔离"表示"这一个变量。它同时是消融行 ``A12``。
PSEUDO_MODELS: Dict[str, Any] = {
    "dyn_conn_stats": {
        "registry_name": "ribnex_mi",
        "cfg_patch": {"features": {"feature_kind": "dynamic_conn_stats"}},
        "model_kwargs": {},
        "desc": "关键对照：普通动态连接统计 + 同一分类器（= 消融 A12）",
    },
}


def run_named_model(cfg: Dict[str, Any], model_name: str, protocol: str,
                    **kw) -> pd.DataFrame:
    """按 SPEC §3b 的 ``model`` 字符串跑一次协议（自动处理 :data:`PSEUDO_MODELS`）。

    结果里的 ``model`` 列**就是** ``model_name``（除非调用方显式给 ``model_tag``），
    这样论文表格能按字符串直接查到。
    """
    from src.utils.config import merge_config

    run_cfg = dict(cfg)
    run_cfg["model"] = dict(cfg.get("model", {}) or {})
    overrides = dict(kw.pop("model_overrides", None) or {})
    if model_name in PSEUDO_MODELS:
        spec = PSEUDO_MODELS[model_name]
        run_cfg = merge_config(run_cfg, spec["cfg_patch"])
        run_cfg["model"] = dict(run_cfg.get("model", {}) or {})
        run_cfg["model"]["name"] = spec["registry_name"]
        overrides.update(spec["model_kwargs"])
    else:
        run_cfg["model"]["name"] = model_name
    kw.setdefault("model_tag", model_name)
    return run_protocol(run_cfg, protocol=protocol, model_overrides=overrides, **kw)


# ====================================================================== 数据加载
def load_bundle(cfg: Dict[str, Any]):
    """按 ``dataset.name`` 载入 :class:`src.datasets.base.EpochsBundle`（延迟导入）。

    Agent C 的数据集读取器可能尚未写好；``dry_run`` 或读取失败且
    ``dataset.allow_synthetic`` 为真时，回落到
    :func:`src.datasets.base.make_synthetic_mi` 并把 ``bundle.name`` 前缀设为
    ``"synthetic"``——下游所有日志与结果都会带 ``[SYNTHETIC]`` 标记。
    """
    from src.datasets.base import make_synthetic_mi

    name = str(cfg_get(cfg, "dataset.name", "bci2a")).lower()
    root = cfg_get(cfg, "dataset.root", "data/raw/%s" % name)
    allow_syn = bool(cfg_get(cfg, "dataset.allow_synthetic", True))
    dry = bool(cfg.get("dry_run", False))

    if dry:
        syn = dict(cfg_get(cfg, "dry_run_cfg.synthetic", {}) or {})
        syn.setdefault("n_subjects", 4)
        syn.setdefault("n_sessions", 2)
        syn.setdefault("n_trials_per_class", 6)
        syn.setdefault("duration", 4.0)
        syn.setdefault("seed", int(cfg.get("seed", 42)))
        print("[SYNTHETIC] --dry-run：使用合成数据 make_synthetic_mi(%s)" % syn)
        return make_synthetic_mi(**syn)

    loaders = {"bci2a": ("src.datasets.bci2a", "load_bci2a"),
               "shin_hbci": ("src.datasets.shin_hbci", "load_shin_hbci"),
               "hefmi_ich": ("src.datasets.hefmi_ich", "load_hefmi_ich")}
    if name not in loaders:
        raise KeyError("未知数据集 %r，可选 %s" % (name, sorted(loaders)))
    mod_name, fn_name = loaders[name]
    try:
        mod = __import__(mod_name, fromlist=[fn_name])
        loader = getattr(mod, fn_name)
    except Exception as exc:
        if not allow_syn:
            raise
        print("[SYNTHETIC] 数据集读取器 %s.%s 不可用（%s）；"
              "dataset.allow_synthetic=true，回落到合成数据。" % (mod_name, fn_name, exc))
        return make_synthetic_mi(seed=int(cfg.get("seed", 42)))
    return loader(
        root=root,
        subjects=cfg_get(cfg, "dataset.subjects", None),
        sessions=cfg_get(cfg, "dataset.sessions", None),
        tmin=float(cfg_get(cfg, "dataset.tmin", 0.5)),
        tmax=float(cfg_get(cfg, "dataset.tmax", 3.5)),
        allow_synthetic=allow_syn,
    )


# ====================================================================== 折无关预计算
class FeatureBundle(object):
    """一折内所有模型输入张量的容器。

    Attributes
    ----------
    raw : ndarray ``(B,N,T)``
        原始（标准化后的）试次，喂 ``input_kind="raw"`` 的模型。
    bands : ndarray ``(B,Nb,N,T)``
        多频带，喂 ``input_kind="bands"``。
    fiber : ndarray ``(B,N,S,N)`` float32
        节点纤维，喂 ``input_kind="fiber"``。
    base_graph : ndarray ``(N,N)``
    relations : dict
    info : dict
        记录本折用了哪些 fit 来源（写进 ``run_meta.json`` 供审稿核查）。
    """

    __slots__ = ("raw", "bands", "fiber", "base_graph", "relations", "info")

    def __init__(self, raw=None, bands=None, fiber=None, base_graph=None,
                 relations=None, info=None) -> None:
        self.raw = raw
        self.bands = bands
        self.fiber = fiber
        self.base_graph = base_graph
        self.relations = relations
        self.info = info or {}

    def get(self, input_kind: str) -> np.ndarray:
        """按 ``input_kind`` 取张量，缺失时给出清晰报错。"""
        x = {"raw": self.raw, "bands": self.bands, "fiber": self.fiber}.get(input_kind)
        if x is None:
            raise RuntimeError("本折没有构建 input_kind=%r 所需的张量（检查 features 配置）"
                               % input_kind)
        return np.ascontiguousarray(x, dtype=np.float32)


def precompute_common(bundle, cfg: Dict[str, Any]) -> Dict[str, Any]:
    r"""**折无关**的逐试次预处理：滤波 → 子窗切分 → 试次协方差。

    这些运算每个试次独立完成，不跨试次共享任何统计量，因此在全体数据上一次算完
    对所有折复用是**安全的**（不构成数据泄漏）。返回

    ``{"Xb": (B,Nb,N,T), "Xbm": (B,Nb,Nw,N,Tw), "C": (B,Nb,Nw,N,N),
    "n_bands": Nb, "n_windows": Nw}``

    Agent C 的 ``preprocessing`` / ``geometry.covariance`` 模块尚不存在时抛
    :class:`ImportError`，由调用方决定是跳过还是失败（见
    :func:`run_protocol` 的 ``skip_on_missing``）。
    """
    from src.geometry.covariance import trial_covariance          # 延迟导入
    from src.preprocessing.epoching import split_time_windows
    from src.preprocessing.filtering import bandpass_filter_bank

    bands = [tuple(b) for b in cfg_get(cfg, "features.bands",
                                       [(8., 12.), (12., 16.), (16., 24.), (24., 30.)])]
    windows = [tuple(w) for w in cfg_get(cfg, "features.windows",
                                         [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5)])]
    tmin = float(cfg_get(cfg, "dataset.tmin", 0.5))
    t0 = time.perf_counter()
    Xb = np.asarray(bandpass_filter_bank(bundle.X, bundle.sfreq, bands=bands))
    Xbm = np.asarray(split_time_windows(Xb, bundle.sfreq, tmin, windows=windows))
    C = np.asarray(trial_covariance(
        Xbm, estimator=str(cfg_get(cfg, "features.cov_estimator", "oas"))))
    return {
        "Xb": Xb, "Xbm": Xbm, "C": C,
        "n_bands": int(Xb.shape[1]), "n_windows": int(Xbm.shape[2]),
        "bands": bands, "windows": windows,
        "precompute_time_s": time.perf_counter() - t0,
    }


# ====================================================================== 折内拟合
def fit_features(fold, bundle, common: Dict[str, Any], cfg: Dict[str, Any],
                 need: Sequence[str] = ("fiber",)) -> FeatureBundle:
    r"""**只用 ``fold.train`` 拟合**所有跨试次统计量，再 transform 全体试次。

    ===========================================================================
    防泄漏契约
    ===========================================================================

    本函数是整个仓库里唯一允许"拟合跨试次统计量"的地方，并且**只允许看
    ``fold.train``**。逐项说明：

    1. **会话重心化**
       :class:`src.geometry.session_alignment.RiemannianSessionRecentering`
       用 ``.fit(C, meta, train_idx=fold.train)``，即每个 (subject, session) 的
       黎曼均值只由该组的**训练部分**试次算出。测试会话若在训练集里完全没有出现
       （LOSO / 跨会话），Agent C 的实现会退化为用该会话**无标注** SPD 的均值——
       这是 transductive 假设，由 ``features.session_alignment_level`` 控制，
       并记录在 ``FeatureBundle.info["session_alignment"]`` 里。
    2. **切空间参考均值** :math:`G^b`
       :class:`src.geometry.tangent_space.TangentSpaceMapper` 用
       ``.fit(C_aligned[fold.train])``，测试折只 ``.transform``。
    3. **共享底空间** :math:`A_0`
       :func:`src.graph.functional_graph.build_base_graph` 只吃
       ``Xb[fold.train]`` 与 ``y[fold.train]``（函数内部也禁止接触测试数据）。
    4. **标准化**
       逐特征均值/标准差在 ``fold.train`` 上算，应用到全体。

    ``need`` 声明本折需要哪些张量（``"raw"`` / ``"bands"`` / ``"fiber"``），
    只构建需要的那些，省时间。

    Parameters
    ----------
    fold : :class:`src.training.splits.Fold`
    bundle : :class:`src.datasets.base.EpochsBundle`
    common : dict
        :func:`precompute_common` 的返回值。
    cfg : dict
    need : sequence of str

    Returns
    -------
    FeatureBundle
    """
    from src.geometry.fiber import build_node_fibers
    from src.geometry.session_alignment import RiemannianSessionRecentering
    from src.geometry.tangent_space import TangentSpaceMapper

    train = np.asarray(fold.train, dtype=int)
    need = set(need)
    info: Dict[str, Any] = {"fold": fold.name, "n_train": int(train.size),
                            "n_test": int(np.asarray(fold.test).size),
                            "fit_source": "fold.train only"}
    fb = FeatureBundle(info=info)
    standardize = bool(cfg_get(cfg, "features.standardize", True))

    # ---- raw / bands（标准化参数只从训练折算）
    if "raw" in need:
        fb.raw = _standardize(bundle.X, train, axis_keep=(1,), on=standardize)
    if "bands" in need:
        fb.bands = _standardize(common["Xb"], train, axis_keep=(1, 2), on=standardize)

    if "fiber" not in need:
        return fb

    feature_kind = str(cfg_get(cfg, "features.feature_kind", "fiber"))
    use_riemann = bool(cfg_get(cfg, "features.riemann", True))

    # ---- 关键对照 A12：普通动态连接统计（PAPER_BRIEF §6，SPEC §3b 的 dyn_conn_stats）
    if feature_kind == "dynamic_conn_stats":
        from src.geometry.fiber import dynamic_connectivity_stats
        stats = np.asarray(dynamic_connectivity_stats(
            common["Xb"], bundle.sfreq), dtype=np.float64)      # (B,N,D)
        if stats.ndim != 3 or stats.shape[1] != bundle.n_channels:
            raise ValueError("dynamic_connectivity_stats 应返回 (B,N,D)，收到 %s"
                             % (stats.shape,))
        # 包成"S=1 的伪纤维"，使同一个 RibNex-MI 分类器可以直接吃它
        F = stats[:, :, None, :]
        fb.fiber = _standardize(F, train, axis_keep=(1, 2, 3), on=standardize)
        info.update({"feature_kind": "dynamic_conn_stats", "n_bands": 1,
                     "n_windows": 1, "fiber_dim": int(stats.shape[-1]),
                     "note": "关键对照：普通动态连接统计 + 同一分类器"})
        _attach_graph(fb, bundle, common, cfg, train, info)
        return fb

    # ---- "去掉黎曼表示"消融：只用频带×子窗的对数功率（协方差对角），丢掉切空间几何
    if not use_riemann:
        diag = np.einsum("ibmnn->ibmn", common["C"])             # (B,Nb,Nw,N)
        logp = np.log(np.maximum(diag, 1e-12))
        # 转成 (B,N,S,1)，s = b*Nw + m（与 SPEC §1 的 S 轴顺序一致）
        F = np.transpose(logp, (0, 3, 1, 2)).reshape(
            logp.shape[0], logp.shape[3], -1)[..., None]
        fb.fiber = _standardize(F, train, axis_keep=(1, 2, 3), on=standardize)
        info.update({"feature_kind": "band_log_power", "riemann": False,
                     "fiber_dim": 1,
                     "note": "去掉黎曼表示：节点特征退化为频带对数功率（协方差对角）"})
        _attach_graph(fb, bundle, common, cfg, train, info)
        return fb

    # ---- (1) 会话重心化：fit 只看 fold.train
    level = str(cfg_get(cfg, "features.session_alignment_level", "session"))
    recenter = RiemannianSessionRecentering(level=level)
    recenter.fit(common["C"], bundle.meta, train)
    C_aligned = np.asarray(recenter.transform(common["C"], bundle.meta))
    info["session_alignment"] = level

    # ---- (2) 切空间映射：fit 只看 fold.train
    mapper = TangentSpaceMapper(
        metric=str(cfg_get(cfg, "features.tangent_metric", "riemann")),
        per_band=bool(cfg_get(cfg, "features.tangent_per_band", True)))
    mapper.fit(C_aligned[train])
    Tan = np.asarray(mapper.transform(C_aligned))
    info["tangent_metric"] = str(cfg_get(cfg, "features.tangent_metric", "riemann"))

    # ---- 消融 A3：全局切空间向量（向量化后**复制给所有节点**）
    #      这正是 SPEC §1 与 PAPER_BRIEF §7 第 2 条明令禁止的做法——
    #      它在这里作为 H1 的**反面对照**出现，用来量化"节点结构被抹平"的代价。
    if feature_kind == "global_tangent":
        from src.geometry.tangent_space import vectorize_tangent
        vec = np.asarray(vectorize_tangent(Tan), dtype=np.float64)      # (B, D)
        if vec.ndim != 2:
            raise ValueError("vectorize_tangent 应返回 (B,D)，收到 %s" % (vec.shape,))
        D = int(vec.shape[1])
        F = np.repeat(vec[:, None, None, :], bundle.n_channels, axis=1)  # (B,N,1,D)
        fb.fiber = _standardize(F, train, axis_keep=(1, 2, 3), on=standardize)
        info.update({"feature_kind": "global_tangent", "n_bands": 1, "n_windows": 1,
                     "fiber_dim": D,
                     "note": "消融 A3：全局切空间向量复制给所有节点（H1 的反面对照，"
                             "正式模型明确禁止这样做）"})
        _attach_graph(fb, bundle, common, cfg, train, info)
        return fb

    # ---- (3) 节点纤维（纯 reshape/取行，无拟合）
    F = np.asarray(build_node_fibers(Tan), dtype=np.float32)
    fb.fiber = _standardize(F, train, axis_keep=(1, 2, 3), on=standardize)

    # ---- (4) 共享底空间 A0 与 Nexus 关系：只用 fold.train
    _attach_graph(fb, bundle, common, cfg, train, info)
    return fb


def _attach_graph(fb: FeatureBundle, bundle, common: Dict[str, Any],
                  cfg: Dict[str, Any], train: np.ndarray, info: Dict[str, Any]) -> None:
    r"""构建共享底空间 :math:`A_0` 与四种 Nexus 关系，**只用 ``train`` 行**。

    :math:`A_0 = \alpha A_{\mathrm{physical}} + (1-\alpha)A_{\mathrm{functional}}`。
    ``features.graph_mode`` 是 :math:`\alpha` 的语义化开关：

    * ``"mixed"``（默认）—— 用 ``features.graph_alpha``
    * ``"physical"`` —— :math:`\alpha=1`（"固定物理图"消融）
    * ``"functional"`` —— :math:`\alpha=0`（"仅功能图"消融）
    """
    from src.graph.functional_graph import build_base_graph
    from src.graph.nexus_relations import nexus_relations

    graph_mode = str(cfg_get(cfg, "features.graph_mode", "mixed"))
    alpha = float(cfg_get(cfg, "features.graph_alpha", 0.5))
    if graph_mode == "physical":
        alpha = 1.0
    elif graph_mode == "functional":
        alpha = 0.0
    A0 = np.asarray(build_base_graph(
        common["Xb"][train], np.asarray(bundle.y)[train], bundle.ch_names,
        alpha=alpha, method=str(cfg_get(cfg, "features.graph_method", "coh")),
        sfreq=bundle.sfreq,
        sparsify=cfg_get(cfg, "features.graph_sparsify", None),
        class_balanced=True))
    fb.base_graph = A0
    fb.relations = nexus_relations(A0, ch_names=bundle.ch_names)
    info["graph_mode"] = graph_mode
    info["graph_alpha"] = alpha


def _standardize(X: np.ndarray, train: np.ndarray, axis_keep: Tuple[int, ...],
                 on: bool = True) -> np.ndarray:
    r"""逐特征标准化，**统计量只从 ``train`` 行算**。

    ``axis_keep`` 给出保留（不被平均掉）的轴——对这些轴各自保留独立的均值/标准差，
    其余轴（含试次轴 0）被平均掉。例如 ``(B,N,T)`` 配 ``axis_keep=(1,)`` 表示
    逐通道标准化；``(B,N,S,N)`` 配 ``(1,2,3)`` 表示逐 (节点, 序列位, 纤维维) 标准化。
    """
    X = np.asarray(X, dtype=np.float64)
    if not on:
        return X.astype(np.float32)
    red = tuple(a for a in range(X.ndim) if a not in set(axis_keep))
    mu = X[train].mean(axis=red, keepdims=True)
    sd = X[train].std(axis=red, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


# ====================================================================== 折循环
def run_protocol(cfg: Dict[str, Any], protocol: Optional[str] = None,
                 fold_kwargs: Optional[Dict[str, Any]] = None,
                 model_overrides: Optional[Dict[str, Any]] = None,
                 model_tag: Optional[str] = None,
                 extra_records: Optional[Dict[str, Any]] = None,
                 bundle_hook: Optional[Any] = None,
                 feature_hook: Optional[Any] = None,
                 session_override: Optional[Any] = None,
                 protocol_label: Optional[str] = None) -> pd.DataFrame:
    """跑一个完整协议，返回 ``RESULT_COLUMNS`` 长表 DataFrame（**不落盘**）。

    Parameters
    ----------
    cfg : dict
        见模块 docstring。
    protocol : str, optional
        覆盖 ``cfg["protocol"]["name"]``。
    fold_kwargs : dict, optional
        传给 :func:`src.training.splits.build_folds` 的额外参数。
    model_overrides : dict, optional
        合并进 ``model.kwargs``（消融脚本用）。
    model_tag : str, optional
        写进结果 ``model`` 列的名字（默认取 ``model.name``）。消融运行请传
        形如 ``"ribnex_mi[abl=no_nexus]"`` 的标签——
        ``scripts/60_summarize_results.py`` 按这个约定识别消融行。
    extra_records : dict, optional
        追加到每折 metric dict 的额外标量（例如 ``{"params": 12345}``）。
    bundle_hook : callable, optional
        ``bundle_hook(bundle, cfg) -> EpochsBundle``，在**折无关预计算之前**调用，
        用于鲁棒性实验里对原始信号做扰动（加噪、删通道、时间窗偏移、空间混合、
        降电极数）。默认 ``None``（不扰动）。
    feature_hook : callable, optional
        ``feature_hook(fb, fold, bundle, cfg) -> FeatureBundle``，在
        :func:`fit_features` **之后**、建模型之前调用，用于对底图 / Nexus 关系
        做扰动。默认 ``None``。
    session_override : any, optional
        覆盖结果表的 ``session`` 列。多种子重复实验用它记录种子
        （``session=<seed>``），这样 ``fold`` 列可以保持 ``Fold.name``、
        供 ``TABLE_INDEX`` 的 ``_shot(\\d+)$`` 正则提取 shot 数。
    protocol_label : str, optional
        写进结果 ``protocol`` 列的字符串（默认 = ``protocol``）。用于
        SPEC §3b 规定的派生协议名，例如 ``robust_chdrop30``、
        ``cross_dataset_bci2a_to_shin``。

    Notes
    -----
    * 每折都**重新构建模型**（不跨折复用权重）并**重新拟合特征**。
    * ``fold`` 列写 ``Fold.name``（如 ``S3``、``heldout_S3``、``S3_shot10``），
      与 ``paper/TABLE_INDEX.md`` §10/§11 的查询方式一致。
    * 每折结果的 ``metric`` 列包含（SPEC §3b 词表）：
      ``accuracy/balanced_accuracy/macro_f1/kappa/nll``、效率项
      ``params/flops/latency_ms/preproc_ms/peak_mem_mb``（后三项只在第一折记一次，
      ``preproc_ms`` 只对需要滤波/协方差/纤维输入的模型有值，纯 raw 模型不记录
      —— 论文表里对应显示 ``--``，**不要**写成 0），以及排障用的
      ``n_train/n_test/best_epoch/train_time_s/fold_time_s``。
    * 折内验证集由 :func:`src.training.splits.inner_validation_split` 从
      ``fold.train`` 里再切出来，用于早停——**绝不**用测试折做早停。
    """
    from src.models import build_model, get_input_kind
    from src.training.engine import (TrainConfig, class_weights_from_labels,
                                     count_params, estimate_flops,
                                     estimate_peak_memory, evaluate,
                                     measure_latency, train_one_fold)
    from src.training.splits import build_folds, inner_validation_split
    from src.utils.seed import set_seed

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    bundle = load_bundle(cfg)
    if bundle_hook is not None:
        bundle = bundle_hook(bundle, cfg)
    y = np.asarray(bundle.y, dtype=int)
    n_classes = int(bundle.n_classes)
    is_syn = str(bundle.name).startswith("synthetic")
    tag = "[SYNTHETIC] " if is_syn else ""

    model_name = str(cfg_get(cfg, "model.name", "ribnex_mi"))
    input_kind = get_input_kind(model_name)
    need = {input_kind}

    proto = protocol or str(cfg_get(cfg, "protocol.name", "within_subject_cross_session"))
    fk = dict(fold_kwargs or {})
    if proto == "within_subject_cross_session":
        fk.setdefault("train_session", cfg_get(cfg, "protocol.train_session", 1))
        fk.setdefault("test_session", cfg_get(cfg, "protocol.test_session", 2))
    folds = build_folds(proto, bundle.meta, y, **fk)
    if not folds:
        raise RuntimeError("协议 %s 没有产生任何折（检查 meta 的 subject/session 列）" % proto)

    common: Dict[str, Any] = {}
    if input_kind in ("bands", "fiber"):
        common = precompute_common(bundle, cfg)
    n_bands = int(common.get("n_bands", len(cfg_get(cfg, "features.bands", [1, 2, 3, 4]))))
    n_windows = int(common.get("n_windows", len(cfg_get(cfg, "features.windows", [1, 2, 3]))))

    tcfg = TrainConfig.from_dict(cfg.get("train"))
    tcfg.seed = seed
    val_ratio = float(cfg_get(cfg, "protocol.val_ratio", 0.2))
    out_model = model_tag or model_name

    records: List[Dict[str, Any]] = []
    for fi, fold in enumerate(folds):
        t0 = time.perf_counter()
        fb = fit_features(fold, bundle, common, cfg, need=need)
        if feature_hook is not None:
            fb = feature_hook(fb, fold, bundle, cfg)
        X = fb.get(input_kind)

        mkw: Dict[str, Any] = {
            "n_channels": bundle.n_channels, "n_classes": n_classes,
            "n_times": bundle.n_times,
            # 特征侧消融（dynamic_conn_stats / no_riemann）会改变 Nb/Nw/Nf，
            # fit_features 通过 fb.info 把实际维度传回来，模型据此构建
            "n_bands": int(fb.info.get("n_bands", n_bands)),
            "n_windows": int(fb.info.get("n_windows", n_windows)),
            "base_graph": fb.base_graph, "relations": fb.relations,
        }
        if "fiber_dim" in fb.info:
            mkw["fiber_dim"] = int(fb.info["fiber_dim"])
        mkw.update(dict(cfg_get(cfg, "model.kwargs", {}) or {}))
        mkw.update(dict(model_overrides or {}))
        model = build_model(model_name, **mkw)

        inner = inner_validation_split(fold.train, bundle.meta, y, val_ratio=val_ratio,
                                       seed=seed, group_by="subject")
        tr_idx, va_idx = inner["train"], inner["val"]
        if va_idx.size < 2:                      # 验证集太小，放弃早停用全量训练
            tr_idx, va_idx = fold.train, np.array([], dtype=int)
        train_data = {"x": X[tr_idx], "y": y[tr_idx], "n_classes": n_classes}
        val_data = ({"x": X[va_idx], "y": y[va_idx], "n_classes": n_classes}
                    if va_idx.size >= 2 else None)
        test_data = {"x": X[fold.test], "y": y[fold.test], "n_classes": n_classes}

        cw = class_weights_from_labels(y[tr_idx], n_classes) \
            if bool(cfg_get(cfg, "train.class_weight", True)) else None
        hist = train_one_fold(model, train_data, tcfg, val_data=val_data, class_weights=cw)
        ev = evaluate(model, test_data, device=tcfg.device)

        metrics = dict(ev["metrics"])
        metrics.update({
            "n_train": float(len(tr_idx)), "n_test": float(len(fold.test)),
            "best_epoch": float(hist["best_epoch"]),
            "train_time_s": float(hist["train_time_s"]),
            "fold_time_s": float(time.perf_counter() - t0),
            "params": float(count_params(model)),
        })
        if fi == 0:
            # 效率指标只在第一折测一次（模型结构各折相同），metric 名遵守 SPEC §3b
            try:
                shape = model.expected_input_shape(
                    n_channels=bundle.n_channels, n_times=bundle.n_times,
                    n_bands=int(fb.info.get("n_bands", n_bands)),
                    n_windows=int(fb.info.get("n_windows", n_windows)),
                    fiber_dim=int(fb.info.get("fiber_dim", bundle.n_channels)))
                metrics["flops"] = float(estimate_flops(model, shape, device="cpu"))
                metrics["latency_ms"] = float(
                    measure_latency(model, shape, n_rep=50, device=tcfg.device)["median_ms"])
                metrics["peak_mem_mb"] = float(estimate_peak_memory(model, shape))
            except Exception as exc:              # 形状推断/测量失败不应中断实验
                warnings.warn("效率指标测量失败（%r），本折不记录 flops/latency/mem" % exc)
            # preproc_ms：几何前端的离线代价（每试次毫秒）。纯 raw 输入模型不记录，
            # 论文效率表对应格显示 "--"（不是 0）。
            if input_kind in ("bands", "fiber") and common:
                per_trial = 1000.0 * float(common.get("precompute_time_s", 0.0)) \
                    / max(1, bundle.n_trials)
                metrics["preproc_ms"] = per_trial
        metrics.update({k: float(v) for k, v in (extra_records or {}).items()})

        records.extend(records_to_long(
            dataset=bundle.name, protocol=protocol_label or proto, model=out_model,
            metrics=metrics, subject=fold.subject,
            session=fold.session if session_override is None else session_override,
            fold=fold.name))
        print("%s[%s] fold %s (%d/%d): acc=%.4f kappa=%.4f  (%.1fs)"
              % (tag, out_model, fold.name, fi + 1, len(folds),
                 ev["metrics"]["accuracy"], ev["metrics"]["kappa"],
                 metrics["fold_time_s"]))

    df = pd.DataFrame(records)
    return df[RESULT_COLUMNS]


def run_cross_session(cfg: Dict[str, Any]) -> pd.DataFrame:
    """被试内跨会话协议（**论文主结果**）：session1 训练 → session2 测试。

    每个被试一折。**不是**随机 7:3 划分（PAPER_BRIEF §7 第 4 条）。
    返回 ``src.utils.io.RESULT_COLUMNS`` 长表，不落盘。
    """
    return run_protocol(cfg, protocol="within_subject_cross_session")
