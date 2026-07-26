"""试次协方差估计（SPD 表示的入口）。

给定频带×子窗切分后的信号 $X_i^{b,m}\\in\\mathbb{R}^{N\\times T_w}$，样本协方差为

.. math::
   \\hat C_i^{b,m} = \\frac{1}{T_w-1}\\tilde X_i^{b,m}\\big(\\tilde X_i^{b,m}\\big)^{\\top},
   \\qquad \\tilde X = X - \\bar X \\mathbf{1}^\\top ,

在 $T_w \\lesssim N$ 或通道高度相关时 $\\hat C$ 病态，因此支持收缩估计

.. math::
   C = (1-\\rho)\\hat C + \\rho\\,\\frac{\\mathrm{tr}(\\hat C)}{N} I_N ,

并在最后统一加上 $\\epsilon I$ 的对角正则以保证严格正定
（对应 PAPER_BRIEF §2 的 $C_i^{b,m}=\\frac{1}{T-1}XX^\\top+\\epsilon I$）。

收缩系数 $\\rho$ 的三种取法
-------------------------
* ``"scm"``        —— $\\rho=0$，纯样本协方差。
* ``"shrinkage"``  —— $\\rho$ 由用户给定（``shrinkage`` 参数）。
* ``"lwf"``        —— Ledoit–Wolf（2004）解析最优收缩，对目标
  $F=\\frac{\\mathrm{tr}(\\hat C)}{N}I$ 最小化 $\\mathbb{E}\\|C-\\Sigma\\|_F^2$：

  .. math::
     \\rho_{\\mathrm{LW}} = \\min\\!\\Big(1,\\ \\frac{\\frac{1}{T^2}\\sum_{t=1}^{T}
     \\big\\|x_tx_t^\\top-\\hat C\\big\\|_F^2}
     {\\big\\|\\hat C-F\\big\\|_F^2}\\Big).

* ``"oas"``        —— Oracle Approximating Shrinkage（Chen et al., IEEE TSP 2010）：

  .. math::
     \\rho_{\\mathrm{OAS}} = \\min\\!\\Big(1,\\
     \\frac{\\big(1-\\tfrac{2}{N}\\big)\\mathrm{tr}(\\hat C^2)
            + \\mathrm{tr}^2(\\hat C)}
           {\\big(T+1-\\tfrac{2}{N}\\big)
            \\big(\\mathrm{tr}(\\hat C^2)-\\tfrac{\\mathrm{tr}^2(\\hat C)}{N}\\big)}\\Big).

  OAS 在小样本（$T$ 与 $N$ 同阶）下比 LWF 更接近 oracle，是 MI-EEG 短时窗
  协方差的常用选择，故设为默认。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.linalg

__all__ = [
    "COV_ESTIMATORS",
    "trial_covariance",
    "covariance_matrix",
    "is_spd",
    "shrinkage_coefficient",
    "regularize_spd",
]

#: 支持的协方差估计器
COV_ESTIMATORS = ("scm", "oas", "lwf", "shrinkage")


# --------------------------------------------------------------- 收缩系数计算
def shrinkage_coefficient(S: np.ndarray, n_samples: int, estimator: str,
                          shrinkage: float = 0.0) -> float:
    """返回收缩系数 $\\rho\\in[0,1]$，公式见模块 docstring。"""
    n = S.shape[-1]
    if estimator == "scm":
        return 0.0
    if estimator == "shrinkage":
        if not (0.0 <= shrinkage <= 1.0):
            raise ValueError("shrinkage 必须落在 [0,1]，收到 %r" % (shrinkage,))
        return float(shrinkage)
    tr = float(np.trace(S))
    tr2 = float(np.sum(S * S))          # tr(S @ S) = sum_ij S_ij^2（S 对称）
    if estimator == "oas":
        num = (1.0 - 2.0 / n) * tr2 + tr * tr
        den = (n_samples + 1.0 - 2.0 / n) * (tr2 - tr * tr / n)
        if den <= 0:
            return 1.0
        return float(min(1.0, max(0.0, num / den)))
    if estimator == "lwf":
        # 需要原始样本才能算 LW 分子，这里由 covariance_matrix 传入的 S 无法得到；
        # 因此 LWF 走 covariance_matrix 内部专用分支。
        raise RuntimeError("lwf 的收缩系数需要原始样本，请使用 covariance_matrix()")
    raise ValueError("未知 estimator %r，可选 %s" % (estimator, list(COV_ESTIMATORS)))


def _lwf_coefficient(Xc: np.ndarray, S: np.ndarray) -> float:
    """Ledoit–Wolf 收缩系数。``Xc`` 已按通道中心化，形状 ``(N, T)``。"""
    n, t = Xc.shape
    f_scalar = float(np.trace(S)) / n
    F = f_scalar * np.eye(n)
    # 分子: (1/T^2) * sum_t ||x_t x_t^T - S||_F^2
    #     = (1/T^2) * [ sum_t ||x_t||^4 - T*||S||_F^2 ]   （交叉项展开后化简）
    sq_norms = np.sum(Xc * Xc, axis=0)          # (T,) = ||x_t||^2
    num = float(np.sum(sq_norms ** 2) / (t ** 2) - np.sum(S * S) / t)
    den = float(np.sum((S - F) ** 2))
    if den <= 0:
        return 1.0
    return float(min(1.0, max(0.0, num / den)))


# ------------------------------------------------------------------ 单个协方差
def covariance_matrix(X: np.ndarray, estimator: str = "oas", shrinkage: float = 0.0,
                      eps: float = 1e-6, center: bool = True) -> np.ndarray:
    """单段信号 ``(N, T)`` -> SPD 协方差 ``(N, N)``。"""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("covariance_matrix 期望 (N,T)，收到 %s" % (X.shape,))
    n, t = X.shape
    if t < 2:
        raise ValueError("时间点数 %d < 2，无法估计协方差" % t)
    Xc = X - X.mean(axis=1, keepdims=True) if center else X
    S = (Xc @ Xc.T) / float(t - 1)
    S = 0.5 * (S + S.T)
    if estimator == "lwf":
        rho = _lwf_coefficient(Xc, S)
    else:
        rho = shrinkage_coefficient(S, t, estimator, shrinkage)
    if rho > 0:
        target = (float(np.trace(S)) / n) * np.eye(n)
        S = (1.0 - rho) * S + rho * target
    return regularize_spd(S, eps=eps)


def regularize_spd(S: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """加对角正则并强制严格正定，批量支持 ``(...,N,N)``。

    先做 $S \\leftarrow \\tfrac12(S+S^\\top) + \\epsilon\\,\\bar\\lambda\\, I$
    （$\\bar\\lambda=\\mathrm{tr}(S)/N$，使 ``eps`` 成为**相对**尺度，避免不同
    单位量级下 ``eps`` 失效）；若仍存在 $\\lambda_{\\min}\\le 0$，再通过特征值
    clip 抬升到 $\\epsilon\\bar\\lambda$。
    """
    S = np.asarray(S, dtype=np.float64)
    n = S.shape[-1]
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    scale = np.atleast_1d(np.trace(S, axis1=-2, axis2=-1) / n)   # (...,)
    scale = np.where(scale > 0, scale, 1.0)
    floor = eps * scale                                         # (...,)
    S = S + floor.reshape(S.shape[:-2] + (1, 1)) * np.eye(n)
    # 批量检查最小特征值；仅对确实非正定的矩阵做 clip（省去大部分重构）
    flat = np.ascontiguousarray(S.reshape((-1, n, n)))
    fl = np.asarray(floor).reshape(-1)
    if fl.size == 1 and flat.shape[0] > 1:
        fl = np.repeat(fl, flat.shape[0])
    wmin = np.linalg.eigvalsh(flat)[:, 0] if flat.shape[0] > 1 else \
        scipy.linalg.eigvalsh(flat[0], check_finite=False)[:1]
    bad = np.flatnonzero(wmin <= 0)
    if bad.size:
        w2, V = np.linalg.eigh(flat[bad])
        w2 = np.maximum(w2, fl[bad][:, None])
        rec = (V * w2[:, None, :]) @ np.swapaxes(V, -1, -2)
        flat[bad] = 0.5 * (rec + np.swapaxes(rec, -1, -2))
    return flat.reshape(S.shape)


# ------------------------------------------------------------------ 批量接口
def trial_covariance(Xbm: np.ndarray, estimator: str = "oas", shrinkage: float = 0.0,
                     eps: float = 1e-6) -> np.ndarray:
    """``(B,Nb,Nw,N,Tw)`` -> ``(B,Nb,Nw,N,N)``，保证输出 SPD。

    对每个 ``(trial, band, window)`` 独立估计协方差（不跨频带/跨窗共享统计量，
    因此本函数**不涉及任何折间信息泄漏**：它是逐试次的确定性变换）。
    """
    Xbm = np.asarray(Xbm, dtype=np.float64)
    if Xbm.ndim != 5:
        raise ValueError("trial_covariance 期望 (B,Nb,Nw,N,Tw)，收到 %s" % (Xbm.shape,))
    if estimator not in COV_ESTIMATORS:
        raise ValueError("未知 estimator %r，可选 %s" % (estimator, list(COV_ESTIMATORS)))
    b, nb, nw, n, tw = Xbm.shape
    if tw < 2:
        raise ValueError("子窗长度 %d < 2，无法估计协方差" % tw)

    # ---- 向量化实现（与逐矩阵 covariance_matrix 数值一致，见 tests） ----
    Xc = Xbm - Xbm.mean(axis=-1, keepdims=True)               # (B,Nb,Nw,N,Tw)
    S = Xc @ np.swapaxes(Xc, -1, -2) / float(tw - 1)          # (B,Nb,Nw,N,N)
    S = 0.5 * (S + np.swapaxes(S, -1, -2))
    tr = np.trace(S, axis1=-2, axis2=-1)                      # (B,Nb,Nw)
    tr2 = np.sum(S * S, axis=(-2, -1))                        # tr(S@S)（S 对称）

    if estimator == "scm":
        rho = np.zeros_like(tr)
    elif estimator == "shrinkage":
        if not (0.0 <= shrinkage <= 1.0):
            raise ValueError("shrinkage 必须落在 [0,1]，收到 %r" % (shrinkage,))
        rho = np.full_like(tr, float(shrinkage))
    elif estimator == "oas":
        num = (1.0 - 2.0 / n) * tr2 + tr * tr
        den = (tw + 1.0 - 2.0 / n) * (tr2 - tr * tr / n)
        rho = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0)
        rho = np.clip(rho, 0.0, 1.0)
    else:  # lwf
        sq = np.sum(Xc * Xc, axis=-2)                         # (B,Nb,Nw,Tw)=||x_t||^2
        num = np.sum(sq ** 2, axis=-1) / (tw ** 2) - tr2 / tw
        f_scalar = tr / n
        den = tr2 - 2.0 * f_scalar * tr + n * f_scalar ** 2    # ||S - (tr/n)I||_F^2
        rho = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0)
        rho = np.clip(rho, 0.0, 1.0)

    target = (tr / n)[..., None, None] * np.eye(n)
    r = rho[..., None, None]
    S = (1.0 - r) * S + r * target
    return regularize_spd(S, eps=eps)


def is_spd(C: np.ndarray, tol: float = 1e-10) -> bool:
    """真检查：``(...,N,N)`` 是否全部对称正定。

    判定条件：(1) 与转置的最大逐元素偏差 $\\le$ ``tol`` 乘以矩阵尺度；
    (2) **所有**矩阵的最小特征值 $>$ ``tol`` 乘以矩阵尺度。
    尺度取 $\\max(1,\\ \\max_{ij}|C_{ij}|)$，使判据对单位量级不敏感。
    """
    C = np.asarray(C, dtype=np.float64)
    if C.ndim < 2 or C.shape[-1] != C.shape[-2]:
        return False
    if not np.all(np.isfinite(C)):
        return False
    n = C.shape[-1]
    flat = np.ascontiguousarray(C.reshape((-1, n, n)))
    scale = np.maximum(1.0, np.max(np.abs(flat), axis=(-2, -1)))      # (M,)
    asym = np.max(np.abs(flat - np.swapaxes(flat, -1, -2)), axis=(-2, -1))
    if np.any(asym > tol * scale):
        return False
    if flat.shape[0] == 1:
        wmin = scipy.linalg.eigvalsh(flat[0], check_finite=False)[:1]
    else:
        wmin = np.linalg.eigvalsh(flat)[:, 0]
    return bool(np.all(wmin > tol * scale))
