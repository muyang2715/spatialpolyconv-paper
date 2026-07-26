"""试次内时间子窗切分。

一个 MI 试次的 ERD/ERS 在时间上并不平稳，因此把每个 epoch 再切成 $N_w$ 个
（可重叠的）子窗，得到

.. math::
   X_i^{b,m} = X_i^{b}\\big[:,\\ \\tau_m : \\tau_m + T_w\\big],\\quad m=1,\\dots,N_w ,

每个子窗独立估计协方差，从而在纤维的 $N_w$ 轴上形成一条**状态轨迹**。
默认 3 个 1 秒子窗 (0.5–1.5, 1.5–2.5, 2.5–3.5 s，相对刺激/cue 时刻)。

窗口坐标全部是**相对刺激的绝对秒数**；``tmin`` 是该 epoch 第一个样本相对
刺激的秒数，因此样本下标为 $\\mathrm{round}\\big((w_0-t_{\\min})f_s\\big)$。
所有子窗被强制等长 $T_w$（取第一个窗的长度），否则协方差张量无法堆叠。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DEFAULT_WINDOWS",
    "SINGLE_WINDOW",
    "split_time_windows",
    "window_sample_bounds",
    "crop_epochs",
]

#: 默认 3 个 1 s 子窗（秒，相对 cue）。与 SPEC §2 一致。
DEFAULT_WINDOWS: List[Tuple[float, float]] = [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5)]

#: 「去掉时间子窗口」消融用：整段 0.5–3.5 s 单窗。
SINGLE_WINDOW: List[Tuple[float, float]] = [(0.5, 3.5)]


def window_sample_bounds(
    windows: Sequence[Tuple[float, float]],
    sfreq: float,
    tmin: float,
    n_times: int,
) -> List[Tuple[int, int]]:
    """把秒级窗口转成等长的样本区间 ``[(start, stop), ...]``。

    以第一个窗的长度为准统一 $T_w$；若某个窗越界则整体平移回可用范围并给出
    ``ValueError``（宁可报错也不静默截断成不等长）。
    """
    if len(windows) == 0:
        raise ValueError("windows 不能为空")
    sf = float(sfreq)
    w0, w1 = windows[0]
    tw = int(round((float(w1) - float(w0)) * sf))
    if tw < 2:
        raise ValueError("子窗长度 %.3f s 在 %.1f Hz 下不足 2 个样本" % (w1 - w0, sf))
    if tw > n_times:
        raise ValueError("子窗长度 %d 样本 > epoch 长度 %d 样本" % (tw, n_times))
    bounds: List[Tuple[int, int]] = []
    for (a, bnd) in windows:
        dur = int(round((float(bnd) - float(a)) * sf))
        if dur != tw:
            raise ValueError(
                "所有子窗必须等长：窗 (%.3f,%.3f) 为 %d 样本，首窗为 %d 样本。"
                % (a, bnd, dur, tw))
        start = int(round((float(a) - float(tmin)) * sf))
        if start < 0 or start + tw > n_times:
            raise ValueError(
                "子窗 (%.3f,%.3f)s 超出 epoch 范围：tmin=%.3f, n_times=%d, sfreq=%.1f "
                "(需要样本 %d..%d)" % (a, bnd, tmin, n_times, sf, start, start + tw))
        bounds.append((start, start + tw))
    return bounds


def split_time_windows(
    Xb: np.ndarray,
    sfreq: float,
    tmin: float,
    windows: Optional[Sequence[Tuple[float, float]]] = None,
) -> np.ndarray:
    """``(B,Nb,N,T)`` -> ``(B,Nb,Nw,N,Tw)``。

    Parameters
    ----------
    Xb : ``(B,Nb,N,T)`` 多频带滤波后的 epoch。
    sfreq : 采样率 (Hz)。
    tmin : 该 epoch **第一个样本**相对刺激/cue 的秒数（如 0.5）。
    windows : ``[(w0,w1), ...]`` 秒级子窗（相对 cue），默认 :data:`DEFAULT_WINDOWS`。
    """
    Xb = np.asarray(Xb, dtype=np.float64)
    if Xb.ndim != 4:
        raise ValueError("split_time_windows 期望 (B,Nb,N,T)，收到 %s" % (Xb.shape,))
    if windows is None:
        windows = DEFAULT_WINDOWS
    b, nb, n, t = Xb.shape
    bounds = window_sample_bounds(windows, sfreq, tmin, t)
    tw = bounds[0][1] - bounds[0][0]
    out = np.empty((b, nb, len(bounds), n, tw), dtype=np.float64)
    for m, (s0, s1) in enumerate(bounds):
        out[:, :, m] = Xb[:, :, :, s0:s1]
    return out


def crop_epochs(X: np.ndarray, sfreq: float, tmin: float,
                new_tmin: float, new_tmax: float) -> Tuple[np.ndarray, float]:
    """按秒裁剪 ``(...,T)``，返回 ``(裁剪后数组, 新 tmin)``（鲁棒性实验的时间窗偏移用）。"""
    X = np.asarray(X)
    t = X.shape[-1]
    s0 = int(round((float(new_tmin) - float(tmin)) * float(sfreq)))
    s1 = int(round((float(new_tmax) - float(tmin)) * float(sfreq)))
    if s0 < 0 or s1 > t or s1 <= s0:
        raise ValueError("裁剪区间 [%.3f,%.3f]s 超出范围（tmin=%.3f, T=%d, fs=%.1f）"
                         % (new_tmin, new_tmax, tmin, t, sfreq))
    return X[..., s0:s1], float(new_tmin)
