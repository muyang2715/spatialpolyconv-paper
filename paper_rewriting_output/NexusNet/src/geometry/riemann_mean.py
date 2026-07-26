"""SPD 流形上的矩阵函数与 Karcher（Fréchet）均值。

本模块只依赖 numpy / scipy，**不依赖 pyriemann**，所有算子自行实现以保证
数值可控与可审计。

数学约定
--------
记 $\\mathcal{S}_{++}^N$ 为 $N\\times N$ 对称正定矩阵集合，赋以
**仿射不变黎曼度量**（Affine-Invariant Riemannian Metric, AIRM）：

.. math::
   \\langle U, V\\rangle_C = \\mathrm{tr}(C^{-1} U C^{-1} V),\\qquad
   \\delta_R(A,B) = \\Big\\|\\log\\big(A^{-1/2} B A^{-1/2}\\big)\\Big\\|_F
   = \\Big(\\sum_{k=1}^{N}\\log^2\\lambda_k(A^{-1}B)\\Big)^{1/2}.

指数/对数映射：

.. math::
   \\mathrm{Exp}_C(S) = C^{1/2}\\exp\\!\\big(C^{-1/2} S C^{-1/2}\\big) C^{1/2},\\qquad
   \\mathrm{Log}_C(P) = C^{1/2}\\log\\!\\big(C^{-1/2} P C^{-1/2}\\big) C^{1/2}.

**Karcher 均值**（几何均值 / Fréchet 均值）定义为

.. math::
   \\mathfrak{G}(\\{C_k\\}) = \\arg\\min_{M\\in\\mathcal{S}_{++}^N}
   \\sum_{k=1}^{K}\\delta_R^2(M, C_k),

用标准定点（梯度下降）迭代求解：

.. math::
   M \\leftarrow M^{1/2}\\exp\\!\\Big(\\frac{\\eta}{K}\\sum_{k=1}^{K}
   \\log\\big(M^{-1/2} C_k M^{-1/2}\\big)\\Big) M^{1/2},

其中 $\\eta$ 为步长（默认 1.0，发散时自动折半）。收敛判据为切空间残差
Frobenius 范数 $\\|\\frac{1}{K}\\sum_k\\log(M^{-1/2}C_kM^{-1/2})\\|_F < \\mathrm{tol}$。

所有矩阵函数支持批量输入 ``(..., N, N)``，最后两维视为矩阵。
"""
from __future__ import annotations

import warnings
from typing import Callable, Optional, Tuple

import numpy as np
import scipy.linalg

__all__ = [
    "logm_spd",
    "expm_spd",
    "sqrtm_spd",
    "invsqrtm_spd",
    "powm_spd",
    "distance_riemann",
    "distance_logeuclid",
    "riemannian_mean",
    "log_map",
    "exp_map",
    "EPS_EIG",
]

#: 特征值下界（clip 阈值）。SPD 矩阵在有限精度下可能出现极小/负特征值，
#: 统一 clip 到该值以保证 log/sqrt 可计算。
EPS_EIG = 1e-12


# --------------------------------------------------------------------- 内部工具
def _as_batch(A: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...], int]:
    """把 ``(..., N, N)`` 展平成 ``(M, N, N)``，返回 (flat, batch_shape, N)。"""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim < 2:
        raise ValueError("输入至少为 2 维 (N,N)，收到 shape=%s" % (A.shape,))
    if A.shape[-1] != A.shape[-2]:
        raise ValueError("最后两维必须是方阵，收到 shape=%s" % (A.shape,))
    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    return A.reshape((-1, n, n)), batch_shape, n


def _symmetrize(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def _apply_eig_func(A: np.ndarray, func: Callable[[np.ndarray], np.ndarray],
                    eps: float = EPS_EIG) -> np.ndarray:
    """对称特征分解后逐特征值施加 ``func``，批量支持。

    实现：先做 $A\\leftarrow\\tfrac12(A+A^\\top)$ 强制对称，再对称特征分解
    $A = U\\Lambda U^\\top$，特征值 ``clip`` 到 $\\max(\\lambda,\\epsilon)$，
    返回 $U\\,\\mathrm{diag}(f(\\lambda))\\,U^\\top$。

    [实现选择] 单个矩阵走 ``scipy.linalg.eigh``；批量输入走
    ``numpy.linalg.eigh`` —— 两者都调用 LAPACK 的对称特征例程（``dsyevd``），
    数值结果在机器精度内一致，但 numpy 版**原生支持批量**，在
    ``(B,Nb,Nw,N,N)`` 这种上万个小矩阵的场景下比 Python 层循环快 1–2 个数量级
    （实测 4608 个 22×22 矩阵：循环 ~1.4 s vs 批量 ~0.03 s）。
    """
    flat, batch_shape, n = _as_batch(A)
    flat = _symmetrize(flat)
    if flat.shape[0] == 1:
        w, V = scipy.linalg.eigh(flat[0], check_finite=False)
        w = np.maximum(w, eps)
        out = ((V * func(w)[None, :]) @ V.T)[None, ...]
    else:
        w, V = np.linalg.eigh(flat)                  # (M,N), (M,N,N)
        w = np.maximum(w, eps)
        out = (V * func(w)[:, None, :]) @ np.swapaxes(V, -1, -2)
    out = _symmetrize(out)
    return out.reshape(batch_shape + (n, n))


# ------------------------------------------------------------------ 矩阵函数
def logm_spd(A: np.ndarray, eps: float = EPS_EIG) -> np.ndarray:
    """SPD 矩阵对数 $\\log A = U\\,\\mathrm{diag}(\\log\\lambda)\\,U^\\top$，批量 ``(...,N,N)``。"""
    return _apply_eig_func(A, np.log, eps)


def expm_spd(A: np.ndarray, eps: float = -np.inf) -> np.ndarray:
    """对称矩阵指数 $\\exp A = U\\,\\mathrm{diag}(e^{\\lambda})\\,U^\\top$，批量 ``(...,N,N)``。

    注意：输入是**对称**矩阵（切空间元素），特征值可以为负，因此默认不做 clip。
    """
    return _apply_eig_func(A, np.exp, eps)


def sqrtm_spd(A: np.ndarray, eps: float = EPS_EIG) -> np.ndarray:
    """SPD 矩阵平方根 $A^{1/2}$，批量 ``(...,N,N)``。"""
    return _apply_eig_func(A, np.sqrt, eps)


def invsqrtm_spd(A: np.ndarray, eps: float = EPS_EIG) -> np.ndarray:
    """SPD 矩阵逆平方根 $A^{-1/2}$，批量 ``(...,N,N)``。"""
    return _apply_eig_func(A, lambda w: 1.0 / np.sqrt(w), eps)


def powm_spd(A: np.ndarray, p: float, eps: float = EPS_EIG) -> np.ndarray:
    """SPD 矩阵幂 $A^{p}$，批量 ``(...,N,N)``。"""
    return _apply_eig_func(A, lambda w: np.power(w, p), eps)


# --------------------------------------------------------------------- 距离
def distance_riemann(A: np.ndarray, B: np.ndarray) -> float:
    """AIRM 测地距离 $\\delta_R(A,B)=\\|\\log(A^{-1/2}BA^{-1/2})\\|_F$。

    用广义对称特征问题 ``scipy.linalg.eigh(B, A)`` 求 $\\lambda_k(A^{-1}B)$，
    比显式求逆平方根更稳定。
    """
    A = _symmetrize(np.asarray(A, dtype=np.float64))
    B = _symmetrize(np.asarray(B, dtype=np.float64))
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError("distance_riemann 只接受同形状的 2 维方阵")
    try:
        w = scipy.linalg.eigh(B, A, eigvals_only=True, check_finite=False)
    except Exception:  # pragma: no cover - 退化到显式白化
        iA = invsqrtm_spd(A)
        w = scipy.linalg.eigh(iA @ B @ iA, eigvals_only=True, check_finite=False)
    w = np.maximum(w, EPS_EIG)
    return float(np.sqrt(np.sum(np.log(w) ** 2)))


def distance_logeuclid(A: np.ndarray, B: np.ndarray) -> float:
    """Log-Euclidean 距离 $\\|\\log A-\\log B\\|_F$（对数域欧氏距离）。"""
    return float(np.linalg.norm(logm_spd(A) - logm_spd(B), ord="fro"))


# ------------------------------------------------------------ 对数/指数映射
def log_map(C: np.ndarray, P: np.ndarray) -> np.ndarray:
    """$\\mathrm{Log}_C(P)=C^{1/2}\\log(C^{-1/2}PC^{-1/2})C^{1/2}$（切空间元素）。"""
    Cs, Ci = sqrtm_spd(C), invsqrtm_spd(C)
    return Cs @ logm_spd(Ci @ P @ Ci) @ Cs


def exp_map(C: np.ndarray, S: np.ndarray) -> np.ndarray:
    """$\\mathrm{Exp}_C(S)=C^{1/2}\\exp(C^{-1/2}SC^{-1/2})C^{1/2}$。"""
    Cs, Ci = sqrtm_spd(C), invsqrtm_spd(C)
    return Cs @ expm_spd(Ci @ S @ Ci) @ Cs


# ----------------------------------------------------------------- Karcher 均值
def riemannian_mean(
    C: np.ndarray,
    metric: str = "riemann",
    tol: float = 1e-8,
    max_iter: int = 100,
    weights: Optional[np.ndarray] = None,
    init: Optional[np.ndarray] = None,
    step: float = 1.0,
    verbose: bool = False,
) -> np.ndarray:
    """SPD 集合 ``C`` ``(M,N,N)`` 的均值 ``(N,N)``。

    ``metric``：

    * ``"riemann"``  —— AIRM 下的 Karcher 均值，定点迭代（默认）。
    * ``"logeuclid"``—— $\\exp\\big(\\frac{1}{M}\\sum\\log C_k\\big)$（闭式）。
    * ``"euclid"``   —— 算术均值（仅作对照/消融）。
    * ``"harmonic"`` —— $\\big(\\frac{1}{M}\\sum C_k^{-1}\\big)^{-1}$。

    迭代不收敛时**打印警告并返回最后一次迭代结果**（不抛异常），因为在
    跨会话流水线中单折失败会破坏整条评估链。
    """
    C = np.asarray(C, dtype=np.float64)
    if C.ndim == 2:
        C = C[None, ...]
    if C.ndim != 3:
        raise ValueError("riemannian_mean 期望 (M,N,N)，收到 %s" % (C.shape,))
    m, n, _ = C.shape
    if m == 0:
        raise ValueError("riemannian_mean 收到空集合")
    if weights is None:
        w = np.full(m, 1.0 / m)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != m:
            raise ValueError("weights 长度 %d 与样本数 %d 不符" % (w.shape[0], m))
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights 必须非负且和为正")
        w = w / w.sum()

    C = _symmetrize(C)
    uniform = weights is None

    def _wavg(X: np.ndarray) -> np.ndarray:
        """沿第 0 轴的加权平均（比 ``np.tensordot`` 的 Python 开销小很多）。"""
        return X.mean(axis=0) if uniform else np.sum(w[:, None, None] * X, axis=0)

    if metric == "euclid":
        return _symmetrize(_wavg(C))
    if metric == "logeuclid":
        return expm_spd(_wavg(logm_spd(C)))
    if metric == "harmonic":
        return powm_spd(_wavg(powm_spd(C, -1.0)), -1.0)
    if metric != "riemann":
        raise ValueError("未知 metric %r，可选 riemann|logeuclid|euclid|harmonic" % metric)

    # ---- AIRM 定点迭代 ----
    M = _symmetrize(_wavg(C)) if init is None \
        else _symmetrize(np.asarray(init, dtype=np.float64))
    eta = float(step)
    crit = np.inf
    prev_crit = np.inf
    for it in range(int(max_iter)):
        # 一次特征分解同时得到 M^{1/2} 与 M^{-1/2}（省一半 eigh 调用）
        wm, Vm = scipy.linalg.eigh(M, check_finite=False)
        wm = np.maximum(wm, EPS_EIG)
        sq = np.sqrt(wm)
        Ms = (Vm * sq[None, :]) @ Vm.T
        Mi = (Vm * (1.0 / sq)[None, :]) @ Vm.T
        Ms = _symmetrize(Ms)
        Mi = _symmetrize(Mi)
        # J = 1/K sum_k log(M^{-1/2} C_k M^{-1/2})  —— 切空间(白化坐标)平均残差
        J = _wavg(logm_spd(Mi @ C @ Mi))
        crit = float(np.linalg.norm(J, ord="fro"))
        if verbose:  # pragma: no cover - 调试用
            print("[riemannian_mean] iter=%d crit=%.3e eta=%.3f" % (it, crit, eta))
        if not np.isfinite(crit):
            warnings.warn("riemannian_mean: 出现非有限残差，返回上一步估计。", RuntimeWarning)
            return _symmetrize(M)
        if crit < tol:
            return _symmetrize(M)
        if crit > prev_crit:      # 残差反弹 -> 折半步长（保守的线搜索）
            eta = max(eta * 0.5, 1e-3)
        prev_crit = crit
        M = _symmetrize(Ms @ expm_spd(eta * J) @ Ms)
    warnings.warn(
        "riemannian_mean 在 %d 次迭代后未收敛（最终残差 %.3e > tol %.1e），"
        "返回最后一次迭代结果。" % (max_iter, crit, tol),
        RuntimeWarning,
    )
    return _symmetrize(M)
