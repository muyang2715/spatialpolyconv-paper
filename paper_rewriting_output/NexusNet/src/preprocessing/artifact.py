"""伪迹检测与试次剔除（数据审计 + 鲁棒性实验用）。

采用**保守、可复现、无学习**的规则式检测（避免引入需要 fit 的组件，从而
不产生泄漏风险）。三类判据：

1. **峰峰幅度** $\\mathrm{ptp}(x_{i,n}) = \\max_t x_{i,n,t}-\\min_t x_{i,n,t}
   > \\theta_{\\mathrm{ptp}}$（默认 150 μV，MI-EEG 常用阈值区间 100–200 μV）。
2. **鲁棒 z 分数**：以**中位数绝对偏差**估计尺度，
   $z_{i,n,t} = \\frac{|x_{i,n,t}-\\mathrm{med}|}{1.4826\\,\\mathrm{MAD}}$，
   若通道内超阈值样本比例过高则标记该通道。
3. **平坦通道**：$\\mathrm{std}(x_{i,n}) < \\theta_{\\mathrm{flat}}$（电极脱落）。

一个试次被标记为伪迹，当其被标记通道数超过 ``max_bad_channels``。
``artifact_ratio`` 只**报告**比例，默认流水线**不剔除试次**（剔除会改变
各折的类别分布，且不同方法剔除不同试次会破坏可比性）；是否剔除由脚本
显式控制并记录。
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = [
    "channel_ptp",
    "robust_zscore",
    "detect_bad_channels",
    "detect_bad_trials",
    "artifact_ratio",
    "artifact_report",
    "drop_bad_trials",
]


def channel_ptp(X: np.ndarray) -> np.ndarray:
    """``(B,N,T)`` -> ``(B,N)`` 每通道峰峰值。"""
    X = np.asarray(X, dtype=np.float64)
    return X.max(axis=-1) - X.min(axis=-1)


def robust_zscore(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """沿时间轴的鲁棒 z 分数（中位数 / 1.4826·MAD），形状不变。"""
    X = np.asarray(X, dtype=np.float64)
    med = np.median(X, axis=-1, keepdims=True)
    mad = np.median(np.abs(X - med), axis=-1, keepdims=True)
    scale = 1.4826 * mad + eps
    return (X - med) / scale


def detect_bad_channels(
    X: np.ndarray,
    ptp_thresh: float = 150.0,
    z_thresh: float = 6.0,
    z_frac: float = 0.02,
    flat_thresh: float = 1e-6,
) -> np.ndarray:
    """``(B,N,T)`` -> ``(B,N)`` bool，逐试次逐通道的坏通道标记。"""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError("detect_bad_channels 期望 (B,N,T)，收到 %s" % (X.shape,))
    bad_ptp = channel_ptp(X) > float(ptp_thresh)
    z = robust_zscore(X)
    bad_z = (np.abs(z) > float(z_thresh)).mean(axis=-1) > float(z_frac)
    bad_flat = X.std(axis=-1) < float(flat_thresh)
    return bad_ptp | bad_z | bad_flat


def detect_bad_trials(
    X: np.ndarray,
    ptp_thresh: float = 150.0,
    z_thresh: float = 6.0,
    z_frac: float = 0.02,
    flat_thresh: float = 1e-6,
    max_bad_channels: int = 1,
) -> np.ndarray:
    """``(B,N,T)`` -> ``(B,)`` bool，坏通道数 > ``max_bad_channels`` 即标记试次。"""
    bad_ch = detect_bad_channels(X, ptp_thresh, z_thresh, z_frac, flat_thresh)
    return bad_ch.sum(axis=1) > int(max_bad_channels)


def artifact_ratio(X: np.ndarray, **kw) -> float:
    """被标记为伪迹的试次比例（0–1）。"""
    bad = detect_bad_trials(X, **kw)
    return float(bad.mean()) if bad.size else 0.0


def artifact_report(X: np.ndarray, ch_names: Optional[list] = None,
                    **kw) -> Dict[str, Any]:
    """审计脚本用的完整报告 dict。"""
    X = np.asarray(X, dtype=np.float64)
    bad_ch = detect_bad_channels(X, **{k: v for k, v in kw.items()
                                       if k != "max_bad_channels"})
    bad_tr = detect_bad_trials(X, **kw)
    per_ch = bad_ch.mean(axis=0) if bad_ch.size else np.zeros(X.shape[1])
    worst = int(np.argmax(per_ch)) if per_ch.size else -1
    return {
        "n_trials": int(X.shape[0]),
        "artifact_trial_ratio": float(bad_tr.mean()) if bad_tr.size else 0.0,
        "mean_bad_channels_per_trial": float(bad_ch.sum(axis=1).mean()) if bad_ch.size else 0.0,
        "worst_channel": (ch_names[worst] if (ch_names is not None and worst >= 0)
                          else worst),
        "worst_channel_ratio": float(per_ch[worst]) if worst >= 0 else 0.0,
        "max_abs_amplitude": float(np.max(np.abs(X))) if X.size else 0.0,
        "median_ptp": float(np.median(channel_ptp(X))) if X.size else 0.0,
    }


def drop_bad_trials(X: np.ndarray, y: np.ndarray, meta, **kw
                    ) -> Tuple[np.ndarray, np.ndarray, Any, np.ndarray]:
    """剔除坏试次，返回 ``(X, y, meta, kept_idx)``。

    默认流水线**不调用**本函数（见模块 docstring）；只在显式开启
    ``preprocess.drop_artifacts=true`` 时使用，并把剔除数量写进 run_meta。
    """
    bad = detect_bad_trials(X, **kw)
    keep = np.flatnonzero(~bad)
    return X[keep], np.asarray(y)[keep], meta.iloc[keep].reset_index(drop=True), keep
