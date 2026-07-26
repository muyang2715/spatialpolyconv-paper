"""多频带滤波器组与工频抑制（零相位）。

运动想象的判别信息主要分布在 mu（8–13 Hz）与 beta（13–30 Hz）频段，且不同
被试的最优子带差异很大，因此采用**滤波器组**分解：

.. math::
   X_i^{b} = \\mathcal{F}_b\\{X_i\\},\\qquad b=1,\\dots,N_b ,

$\\mathcal{F}_b$ 为 4 阶 Butterworth 带通，用 **SOS 级联 + 双向零相位**
(``scipy.signal.sosfiltfilt``) 实现。零相位滤波不引入群延迟，避免时间子窗
切分被相位失真污染（这是 FBCSP 类方法的标准做法）。

默认频带 :data:`DEFAULT_BANDS` 为 4 个子带
(8–12, 12–16, 16–24, 24–30 Hz)，覆盖 mu 与低/高 beta。

.. note::
   零相位滤波是**非因果**的：它使用了整个 epoch（含未来样本）。这在离线
   trial-wise 分析中是标准做法，但意味着本文报告的延迟指标不含在线因果
   滤波的约束 —— 论文实现细节处应写明。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.signal

__all__ = [
    "DEFAULT_BANDS",
    "SINGLE_BAND",
    "bandpass_filter_bank",
    "notch_filter",
    "bandpass",
    "resample_to",
]

#: 默认滤波器组（Hz）。与 SPEC §2 逐字一致，不要改动顺序。
DEFAULT_BANDS: List[Tuple[float, float]] = [(8., 12.), (12., 16.), (16., 24.), (24., 30.)]

#: 「单频带」消融用（PAPER_BRIEF §6）：整个 mu+beta 宽带。
SINGLE_BAND: List[Tuple[float, float]] = [(8., 30.)]


def _safe_padlen(n_sections: int, n_times: int) -> int:
    """``sosfiltfilt`` 的 padlen 不能 >= 信号长度，短 epoch 需要收缩。"""
    default = 3 * (2 * n_sections + 1 - min(0, 0))
    return int(min(default, max(0, n_times - 1)))


def _sos_bandpass(low: float, high: float, sfreq: float, order: int) -> np.ndarray:
    nyq = 0.5 * float(sfreq)
    if not (0 < low < high):
        raise ValueError("频带必须满足 0 < low < high，收到 (%r, %r)" % (low, high))
    if high >= nyq:
        raise ValueError(
            "频带上限 %.2f Hz >= Nyquist %.2f Hz（sfreq=%.1f）。请降低频带或提高采样率。"
            % (high, nyq, sfreq))
    return scipy.signal.butter(order, [low / nyq, high / nyq], btype="bandpass",
                               output="sos")


def bandpass(X: np.ndarray, sfreq: float, low: float, high: float,
             order: int = 4) -> np.ndarray:
    """单频带零相位带通，沿最后一维滤波，形状不变。"""
    X = np.asarray(X, dtype=np.float64)
    sos = _sos_bandpass(low, high, sfreq, order)
    padlen = _safe_padlen(sos.shape[0], X.shape[-1])
    return scipy.signal.sosfiltfilt(sos, X, axis=-1, padlen=padlen)


def bandpass_filter_bank(
    X: np.ndarray,
    sfreq: float,
    bands: Optional[Sequence[Tuple[float, float]]] = None,
    order: int = 4,
) -> np.ndarray:
    """``(B,N,T)`` -> ``(B,Nb,N,T)`` 多频带零相位带通。

    Parameters
    ----------
    X : ``(B, N, T)`` 或 ``(N, T)``（后者会被当作单试次并保留 ``B=1``）。
    sfreq : 采样率 (Hz)。
    bands : 频带列表，默认 :data:`DEFAULT_BANDS`。
    order : Butterworth 阶数（默认 4）。

    Returns
    -------
    ``(B, Nb, N, T)`` float64。

    本函数是**逐试次的确定性变换**，不估计任何跨试次统计量，因此不涉及泄漏。
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[None, ...]
    if X.ndim != 3:
        raise ValueError("bandpass_filter_bank 期望 (B,N,T)，收到 %s" % (X.shape,))
    if bands is None:
        bands = DEFAULT_BANDS
    bands = [(float(lo), float(hi)) for lo, hi in bands]
    if len(bands) == 0:
        raise ValueError("bands 不能为空")
    b, n, t = X.shape
    out = np.empty((b, len(bands), n, t), dtype=np.float64)
    for k, (lo, hi) in enumerate(bands):
        sos = _sos_bandpass(lo, hi, sfreq, order)
        padlen = _safe_padlen(sos.shape[0], t)
        out[:, k] = scipy.signal.sosfiltfilt(sos, X, axis=-1, padlen=padlen)
    return out


def notch_filter(X: np.ndarray, sfreq: float, freq: float = 50.0,
                 q: float = 30.0, harmonics: int = 1) -> np.ndarray:
    """工频（及其谐波）IIR 陷波，零相位，形状不变。

    使用 ``scipy.signal.iirnotch`` 得到二阶 notch，$Q=f_0/\\Delta f$ 控制带宽，
    再用 ``filtfilt`` 双向滤波。``harmonics=k`` 时依次处理 $f_0, 2f_0,\\dots,kf_0$
    （超过 Nyquist 的谐波自动跳过）。
    """
    X = np.asarray(X, dtype=np.float64)
    nyq = 0.5 * float(sfreq)
    out = X
    for h in range(1, int(harmonics) + 1):
        f0 = float(freq) * h
        if f0 >= nyq * 0.99:
            break
        bcoef, acoef = scipy.signal.iirnotch(f0 / nyq, float(q))
        padlen = int(min(3 * max(len(acoef), len(bcoef)), max(0, X.shape[-1] - 1)))
        out = scipy.signal.filtfilt(bcoef, acoef, out, axis=-1, padlen=padlen)
    return out


def resample_to(X: np.ndarray, sfreq_in: float, sfreq_out: float) -> np.ndarray:
    """多相重采样到 ``sfreq_out``（跨数据集统一采样率时使用）。"""
    X = np.asarray(X, dtype=np.float64)
    if abs(float(sfreq_in) - float(sfreq_out)) < 1e-9:
        return X
    from fractions import Fraction

    fr = Fraction(float(sfreq_out) / float(sfreq_in)).limit_denominator(1000)
    return scipy.signal.resample_poly(X, fr.numerator, fr.denominator, axis=-1)
