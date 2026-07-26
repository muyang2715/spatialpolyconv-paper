#!/usr/bin/env python
"""鲁棒性实验：在**测试侧**注入各类退化，衡量跨会话解码的稳健程度。

设计原则
========

除"降低电极数量"外，所有扰动**只作用于测试试次**（被试内跨会话协议下即
session 2 的全部试次），训练侧保持干净。这模拟"模型部署后遇到更差的采集条件"，
比同时扰动训练+测试更接近真实使用。扰动在**折无关预计算之前**注入
（``run_protocol(bundle_hook=...)``），因此协方差、切空间、纤维都是在扰动后的信号上
重新算的——不会出现"扰动只影响一部分流水线"的不一致。

扰动清单（``--list`` 可打印）
============================

===============================  =========================================================
名字                              定义
===============================  =========================================================
``clean``                        无扰动（参照行）
``drop_ch_10/30/50``             随机把 10%/30%/50% 的通道置零（模拟电极脱落）
``noise_snr20/10/5``             加白噪声到指定 SNR(dB)：
                                 :math:`\sigma_{\mathrm{noise}}=\sigma_{\mathrm{signal}}
                                 \cdot 10^{-\mathrm{SNR}/20}`
``shift_+100ms/-100ms/+250ms``   时间窗整体偏移（循环移位，模拟触发对齐误差）
``graph_perturb_0.1/0.3``        功能底图扰动：:math:`A_0 \leftarrow \mathrm{sym}
                                 \big[(1-\eta)A_0+\eta U\big]`，:math:`U` 为均匀随机对称矩阵
``reduce_ch_16/12/8``            降低电极数量（**训练+测试都只用**该子集，模拟廉价头戴）
``remount_0.1/0.3``              重复佩戴空间偏差：随机空间混合
                                 :math:`X\leftarrow (I+\eta R/\sqrt{N})X`
===============================  =========================================================

⚠️ "降低电极数量"是**唯一**同时改变训练侧的扰动（因为它改变了设备本身），
脚本日志会显式标出这一点。

用法::

    ./.venv/bin/python scripts/31_run_robustness.py --list
    ./.venv/bin/python scripts/31_run_robustness.py --dry-run
    ./.venv/bin/python scripts/31_run_robustness.py --only clean drop_ch_30 noise_snr10
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.engine import add_common_args, resolve_cli_config  # noqa: E402
from src.utils.io import (RESULT_COLUMNS, write_config_snapshot,  # noqa: E402
                          write_results, write_run_meta)

DEFAULTS: Dict[str, Any] = {
    "dataset": {"name": "bci2a", "root": "data/raw/bci2a", "tmin": 0.5, "tmax": 3.5,
                "allow_synthetic": True},
    "features": {"cov_estimator": "oas", "session_alignment_level": "session",
                 "graph_alpha": 0.5, "graph_method": "coh", "standardize": True},
    "protocol": {"name": "within_subject_cross_session", "train_session": 1,
                 "test_session": 2, "val_ratio": 0.2},
    "model": {"name": "ribnex_mi", "kwargs": {}},
    "train": {"epochs": 100, "lr": 1e-3, "batch_size": 32, "patience": 20,
              "device": "cpu", "class_weight": True},
    "robustness": {"seed": 1234},
    "exp_name": "robustness",
}

#: 降低电极数量时的电极优先级（运动皮层优先，其余按 10-10 常见配置补齐）。
#: 实际可用的电极名以数据集为准，脚本会取交集。
MOTOR_PRIORITY = ["C3", "Cz", "C4", "FC3", "FC4", "CP3", "CP4", "C1", "C2",
                  "FC1", "FC2", "CP1", "CP2", "C5", "C6", "FCz", "CPz",
                  "Fz", "Pz", "P1", "P2", "POz"]


# ====================================================================== 扰动实现
def _test_mask(bundle, cfg: Dict[str, Any]) -> np.ndarray:
    """测试侧试次的布尔掩码（被试内跨会话协议下 = ``protocol.test_session``）。"""
    from src.utils.config import get as cfg_get
    ses = cfg_get(cfg, "protocol.test_session", 2)
    m = (bundle.meta["session"] == ses).to_numpy()
    if not m.any():
        raise ValueError("找不到测试会话 %r 的试次（robustness 脚本目前只支持"
                         "被试内跨会话协议）" % ses)
    return m


def _clone_with_X(bundle, X: np.ndarray):
    from src.datasets.base import EpochsBundle
    return EpochsBundle(X=X, y=bundle.y.copy(), meta=bundle.meta.copy(),
                        ch_names=list(bundle.ch_names), sfreq=bundle.sfreq,
                        class_names=list(bundle.class_names), name=bundle.name)


def perturb_drop_channels(ratio: float):
    r"""随机把测试试次的 :math:`\lceil \rho N\rceil` 个通道置零（模拟电极脱落）。

    通道子集**每个试次独立**随机抽（更贴近"某几个电极间歇性接触不良"）。
    """
    def hook(bundle, cfg):
        rng = np.random.default_rng(int(cfg.get("robustness", {}).get("seed", 1234)))
        X = np.array(bundle.X, dtype=np.float64, copy=True)
        mask = _test_mask(bundle, cfg)
        k = max(1, int(round(ratio * bundle.n_channels)))
        for i in np.flatnonzero(mask):
            ch = rng.choice(bundle.n_channels, size=k, replace=False)
            X[i, ch, :] = 0.0
        print("  扰动: 测试试次每个随机置零 %d/%d 个通道" % (k, bundle.n_channels))
        return _clone_with_X(bundle, X)
    return hook


def perturb_noise(snr_db: float):
    r"""按目标 SNR 给测试试次加白噪声。

    .. math:: \sigma_{\mathrm{noise}} = \sigma_{\mathrm{signal}}\cdot 10^{-\mathrm{SNR}/20}

    :math:`\sigma_{\mathrm{signal}}` 逐通道从该试次自身估计。
    """
    def hook(bundle, cfg):
        rng = np.random.default_rng(int(cfg.get("robustness", {}).get("seed", 1234)))
        X = np.array(bundle.X, dtype=np.float64, copy=True)
        mask = _test_mask(bundle, cfg)
        sig = X[mask].std(axis=2, keepdims=True)
        sigma = sig * (10.0 ** (-float(snr_db) / 20.0))
        X[mask] = X[mask] + sigma * rng.standard_normal(X[mask].shape)
        print("  扰动: 测试试次加白噪声至 SNR=%.1f dB" % snr_db)
        return _clone_with_X(bundle, X)
    return hook


def perturb_time_shift(shift_ms: float):
    """时间窗整体偏移（循环移位），模拟触发/对齐误差。"""
    def hook(bundle, cfg):
        X = np.array(bundle.X, dtype=np.float64, copy=True)
        mask = _test_mask(bundle, cfg)
        n = int(round(float(shift_ms) / 1000.0 * bundle.sfreq))
        X[mask] = np.roll(X[mask], n, axis=2)
        print("  扰动: 测试试次时间窗偏移 %+.0f ms (%+d 采样点，循环移位)" % (shift_ms, n))
        return _clone_with_X(bundle, X)
    return hook


def perturb_remount(eta: float):
    r"""重复佩戴造成的空间偏差：随机空间混合矩阵。

    .. math:: X \leftarrow \Big(I + \frac{\eta}{\sqrt{N}} R\Big) X,
              \quad R_{ij}\sim\mathcal{N}(0,1)

    每个 (被试, 会话) 用**一个**混合矩阵（同一次佩戴内空间偏差是固定的），
    这与 :func:`src.datasets.base.make_synthetic_mi` 里模拟会话漂移的方式一致。
    """
    def hook(bundle, cfg):
        rng = np.random.default_rng(int(cfg.get("robustness", {}).get("seed", 1234)))
        X = np.array(bundle.X, dtype=np.float64, copy=True)
        mask = _test_mask(bundle, cfg)
        N = bundle.n_channels
        meta = bundle.meta
        for (s, ses), grp in meta[mask].groupby(["subject", "session"]):
            A = np.eye(N) + float(eta) * rng.standard_normal((N, N)) / np.sqrt(N)
            idx = grp.index.to_numpy()
            X[idx] = np.einsum("ij,bjt->bit", A, X[idx])
        print("  扰动: 测试会话逐 (被试,会话) 随机空间混合 eta=%.2f" % eta)
        return _clone_with_X(bundle, X)
    return hook


def perturb_reduce_channels(n_keep: int):
    """降低电极数量：**训练+测试都**只保留运动皮层优先的 ``n_keep`` 个电极。

    这是唯一同时改变训练侧的扰动（设备本身变了）。
    """
    def hook(bundle, cfg):
        avail = list(bundle.ch_names)
        keep = [c for c in MOTOR_PRIORITY if c in avail][:int(n_keep)]
        if len(keep) < int(n_keep):
            keep = keep + [c for c in avail if c not in keep][:int(n_keep) - len(keep)]
        if len(keep) < 2:
            raise ValueError("可用电极不足以降到 %d 个" % n_keep)
        print("  扰动: 降低电极数量到 %d 个（训练+测试都变）：%s"
              % (len(keep), ", ".join(keep)))
        return bundle.select_channels(keep)
    return hook


def perturb_graph(eta: float):
    r"""功能底图扰动（特征侧 hook）。

    .. math:: A_0 \leftarrow \mathrm{sym}\big[(1-\eta)A_0 + \eta U\big],
              \quad U_{ij}\sim\mathcal{U}(0,1)

    随后**用扰动后的** :math:`A_0` 重新导出四种 Nexus 关系。这检验"共享底空间
    估计有误差时模型是否崩掉"（H2 的稳健性证据）。
    """
    def hook(fb, fold, bundle, cfg):
        from src.graph.nexus_relations import nexus_relations
        if fb.base_graph is None:
            return fb
        rng = np.random.default_rng(
            int(cfg.get("robustness", {}).get("seed", 1234)) + int(fold.fold_id))
        A = np.asarray(fb.base_graph, dtype=np.float64)
        U = rng.random(A.shape)
        U = 0.5 * (U + U.T)
        np.fill_diagonal(U, 0.0)
        A2 = (1.0 - float(eta)) * A + float(eta) * U
        A2 = 0.5 * (A2 + A2.T)
        np.fill_diagonal(A2, 0.0)
        mx = A2.max()
        if mx > 0:
            A2 = A2 / mx
        fb.base_graph = A2
        fb.relations = nexus_relations(A2, ch_names=bundle.ch_names)
        fb.info["graph_perturb_eta"] = float(eta)
        return fb
    return hook


#: ``名字 -> (说明, bundle_hook 或 None, feature_hook 或 None)``
PERTURBATIONS: "Dict[str, Tuple[str, Optional[Callable], Optional[Callable]]]" = {
    "clean": ("无扰动（参照行）", None, None),
    "drop_ch_10": ("测试侧随机置零 10% 通道", perturb_drop_channels(0.10), None),
    "drop_ch_30": ("测试侧随机置零 30% 通道", perturb_drop_channels(0.30), None),
    "drop_ch_50": ("测试侧随机置零 50% 通道", perturb_drop_channels(0.50), None),
    "noise_snr20": ("测试侧加噪至 SNR 20 dB", perturb_noise(20.0), None),
    "noise_snr10": ("测试侧加噪至 SNR 10 dB", perturb_noise(10.0), None),
    "noise_snr5": ("测试侧加噪至 SNR 5 dB", perturb_noise(5.0), None),
    "shift_+100ms": ("测试侧时间窗 +100 ms", perturb_time_shift(100.0), None),
    "shift_-100ms": ("测试侧时间窗 -100 ms", perturb_time_shift(-100.0), None),
    "shift_+250ms": ("测试侧时间窗 +250 ms", perturb_time_shift(250.0), None),
    "graph_perturb_0.1": ("功能底图扰动 eta=0.1", None, perturb_graph(0.1)),
    "graph_perturb_0.3": ("功能底图扰动 eta=0.3", None, perturb_graph(0.3)),
    "reduce_ch_16": ("降低电极数量到 16（训练+测试）", perturb_reduce_channels(16), None),
    "reduce_ch_12": ("降低电极数量到 12（训练+测试）", perturb_reduce_channels(12), None),
    "reduce_ch_8": ("降低电极数量到 8（训练+测试）", perturb_reduce_channels(8), None),
    "remount_0.1": ("重复佩戴空间偏差 eta=0.1", perturb_remount(0.1), None),
    "remount_0.3": ("重复佩戴空间偏差 eta=0.3", perturb_remount(0.3), None),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--list", action="store_true", help="打印扰动清单后退出")
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--skip", nargs="+", default=[])
    p.add_argument("--models", nargs="+", default=None,
                   help="要评估的模型（默认取 model.name）")
    return p


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        print("扰动清单（%d 项）：" % len(PERTURBATIONS))
        for name, (desc, bh, fh) in PERTURBATIONS.items():
            where = "bundle(信号级)" if bh else ("feature(底图级)" if fh else "—")
            print("  %-20s %-40s [%s]" % (name, desc, where))
        return 0

    cfg = resolve_cli_config(args, DEFAULTS)
    models = args.models or [cfg["model"]["name"]]
    names = args.only or list(PERTURBATIONS)
    names = [n for n in names if n not in set(args.skip)]
    unknown = [n for n in names if n not in PERTURBATIONS]
    if unknown:
        raise SystemExit("未知扰动 %s（用 --list 查看）" % unknown)
    if args.dry_run:
        keep = [n for n in ("clean", "drop_ch_30", "noise_snr10", "graph_perturb_0.3")
                if n in names]
        names = keep or names[:2]
        print("[SYNTHETIC] --dry-run：只跑 %s" % names)

    from src.training.cross_session import run_protocol

    frames: List[pd.DataFrame] = []
    pending: List[str] = []
    failed: List[str] = []
    for mname in models:
        for name in names:
            desc, bhook, fhook = PERTURBATIONS[name]
            print("=" * 72)
            print("鲁棒性 [%s] %s | 模型 %s" % (name, desc, mname))
            run_cfg = copy.deepcopy(cfg)
            run_cfg.setdefault("model", {})["name"] = mname
            try:
                df = run_protocol(run_cfg, protocol="within_subject_cross_session",
                                  model_tag="%s[rob=%s]" % (mname, name),
                                  bundle_hook=bhook, feature_hook=fhook)
                frames.append(df)
            except ImportError as exc:
                print("[待集成] %s/%s 依赖尚不可用：%s" % (mname, name, exc))
                pending.append("%s/%s: %s" % (mname, name, exc))
            except Exception as exc:
                print("[失败] %s/%s: %r" % (mname, name, exc))
                failed.append("%s/%s: %r" % (mname, name, exc))

    if not frames:
        print("没有任何扰动设定成功，**不写** results.csv。")
        for x in pending + failed:
            print("  -", x)
        return 1

    df = pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
    exp = cfg["exp_name"]
    path = write_results(exp, df.to_dict("records"))
    write_config_snapshot(exp, cfg)
    write_run_meta(exp, {"perturbations": names, "models": models,
                         "pending": pending, "failed": failed,
                         "n_rows": int(len(df)),
                         "note": "除 reduce_ch_* 外扰动只作用于测试试次"})
    print("已写出 %s（%d 行，%d 个设定）" % (path, len(df), df["model"].nunique()))
    for x in pending:
        print("  [待集成]", x)
    for x in failed:
        print("  [失败]", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
