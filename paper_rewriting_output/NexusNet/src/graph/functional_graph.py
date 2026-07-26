"""功能连接与共享底空间 $A_0$ 的构建。

功能连接度量（均在**已带通**的信号上计算，故为"频带内"连接）
------------------------------------------------------------
记第 $b$ 频带信号 $x^b_n(t)$，其解析信号 $z^b_n(t)=x^b_n(t)+\\mathrm{i}\\,
\\mathcal{H}\\{x^b_n\\}(t) = a^b_n(t)e^{\\mathrm{i}\\phi^b_n(t)}$（Hilbert 变换）。

* ``"corr"`` Pearson 相关的绝对值
  $|r_{nm}| = |\\mathrm{cov}(x_n,x_m)|/(\\sigma_n\\sigma_m)$。
* ``"cov"``  协方差绝对值（未归一化，保留幅度信息）。
* ``"coh"``  **频带内相干幅度**（coherency magnitude）

  .. math::
     \\mathrm{Coh}^b_{nm} = \\frac{\\big|\\langle z^b_n \\overline{z^b_m}\\rangle_t\\big|}
     {\\sqrt{\\langle|z^b_n|^2\\rangle_t\\,\\langle|z^b_m|^2\\rangle_t}} \\in[0,1].

  因为信号已被限制在窄带内，该式等价于把该频带内的互谱/自谱在带内平均后
  取模，是 Welch 相干在窄带极限下的形式（省去逐对 ``csd`` 计算）。
* ``"plv"`` 相位锁定值（Lachaux et al. 1999）

  .. math::
     \\mathrm{PLV}^b_{nm} = \\Big|\\frac{1}{T}\\sum_t
     e^{\\mathrm{i}(\\phi^b_n(t)-\\phi^b_m(t))}\\Big| \\in[0,1].

跨频带聚合取算术平均 $A_{\\mathrm{func}} = \\frac{1}{N_b}\\sum_b A^b$。

共享底空间
----------
.. math::
   A_0 = \\alpha A_{\\mathrm{physical}} + (1-\\alpha) A_{\\mathrm{functional}},

$A_{\\mathrm{physical}}$ 来自 10-10 电极几何（kNN 高斯核），
$A_{\\mathrm{functional}}$ 为**类别平衡**的训练集平均功能连接：先在每个类别内
求均值、再对类别取等权平均，避免类别不平衡时 $A_0$ 被多数类主导
（这也让 $A_0$ 不携带可用于区分类别的判别信息，使其成为真正"共享"的底空间）。
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import scipy.signal

from .physical_graph import distance_graph, electrode_positions, knn_graph

__all__ = [
    "FC_METHODS",
    "functional_connectivity",
    "build_base_graph",
    "sparsify_graph",
    "normalize_adjacency",
]

FC_METHODS = ("coh", "plv", "corr", "cov")


def _analytic(Xb: np.ndarray) -> np.ndarray:
    """``(B,Nb,N,T)`` -> 复解析信号，同形状。"""
    return scipy.signal.hilbert(Xb, axis=-1)


def functional_connectivity(Xb: np.ndarray, method: str = "coh",
                            sfreq: Optional[float] = None,
                            aggregate: str = "mean") -> np.ndarray:
    """``(B,Nb,N,T)`` -> ``(B,N,N)`` 逐试次功能连接（已在频带上聚合）。

    Parameters
    ----------
    Xb : ``(B,Nb,N,T)`` 多频带信号。
    method : ``{"coh","plv","corr","cov"}``，定义见模块 docstring。
    sfreq : 采样率。本实现的四种度量都在**已带通**信号上直接计算，不需要
        ``sfreq``；保留该参数是为了满足 SPEC 签名并便于将来加入需要频率轴的
        度量（如多taper 相干）。
    aggregate : ``"mean"``（默认）或 ``"max"``，跨频带聚合方式。

    Returns
    -------
    ``(B,N,N)`` float64，对称、对角为 0（去掉自连接，由图归一化时再加自环）。
    """
    Xb = np.asarray(Xb, dtype=np.float64)
    if Xb.ndim != 4:
        raise ValueError("functional_connectivity 期望 (B,Nb,N,T)，收到 %s" % (Xb.shape,))
    if method not in FC_METHODS:
        raise ValueError("未知 method %r，可选 %s" % (method, list(FC_METHODS)))
    b, nb, n, t = Xb.shape
    per_band = np.empty((b, nb, n, n), dtype=np.float64)

    if method in ("corr", "cov"):
        Xc = Xb - Xb.mean(axis=-1, keepdims=True)
        cov = Xc @ np.swapaxes(Xc, -1, -2) / float(max(1, t - 1))
        if method == "cov":
            per_band = np.abs(cov)
        else:
            d = np.sqrt(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), 1e-30))
            per_band = np.abs(cov / (d[..., :, None] * d[..., None, :]))
            per_band = np.clip(per_band, 0.0, 1.0)
    else:
        Z = _analytic(Xb)
        if method == "plv":
            P = Z / (np.abs(Z) + 1e-30)
            cross = P @ np.conj(np.swapaxes(P, -1, -2)) / float(t)
            per_band = np.clip(np.abs(cross), 0.0, 1.0)
        else:  # coh
            cross = Z @ np.conj(np.swapaxes(Z, -1, -2)) / float(t)
            p = np.sqrt(np.maximum(np.real(np.diagonal(cross, axis1=-2, axis2=-1)), 1e-30))
            per_band = np.clip(np.abs(cross) / (p[..., :, None] * p[..., None, :]), 0.0, 1.0)

    if aggregate == "mean":
        A = per_band.mean(axis=1)
    elif aggregate == "max":
        A = per_band.max(axis=1)
    else:
        raise ValueError("aggregate 必须是 'mean' 或 'max'，收到 %r" % (aggregate,))
    A = 0.5 * (A + np.swapaxes(A, -1, -2))
    idx = np.arange(n)
    A[:, idx, idx] = 0.0
    return A


# ------------------------------------------------------------------ 稀疏化/归一化
def sparsify_graph(A: np.ndarray, density: float) -> np.ndarray:
    """保留权重最大的 ``density`` 比例的**无向边**，其余置 0（对称）。"""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    if not (0.0 < float(density) <= 1.0):
        raise ValueError("density 必须落在 (0,1]，收到 %r" % (density,))
    iu = np.triu_indices(n, k=1)
    w = A[iu]
    n_keep = max(1, int(round(float(density) * w.size)))
    if n_keep >= w.size:
        return A.copy()
    thresh = np.partition(w, w.size - n_keep)[w.size - n_keep]
    out = np.zeros_like(A)
    keep = w >= thresh
    out[iu[0][keep], iu[1][keep]] = w[keep]
    out = out + out.T
    return out


def normalize_adjacency(A: np.ndarray, add_self_loops: bool = True) -> np.ndarray:
    """对称归一化 $\\hat A = D^{-1/2}(A+I)D^{-1/2}$（GCN 约定）。"""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    Ah = A + np.eye(n) if add_self_loops else A.copy()
    deg = Ah.sum(axis=1)
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-30)), 0.0)
    return dinv[:, None] * Ah * dinv[None, :]


def _minmax01(A: np.ndarray) -> np.ndarray:
    """把非对角元线性缩放到 [0,1]（对角保持 0）。"""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    off = ~np.eye(n, dtype=bool)
    vals = A[off]
    lo, hi = float(vals.min()), float(vals.max())
    out = np.zeros_like(A)
    if hi - lo < 1e-30:
        out[off] = 0.0 if hi <= 0 else 1.0
    else:
        out[off] = (vals - lo) / (hi - lo)
    return 0.5 * (out + out.T)


# ----------------------------------------------------------------- 底空间 A0
def build_base_graph(
    Xb_train: np.ndarray,
    y_train: np.ndarray,
    ch_names: Sequence[str],
    alpha: float = 0.5,
    method: str = "coh",
    sfreq: Optional[float] = None,
    sparsify: Optional[float] = None,
    class_balanced: bool = True,
    k_physical: int = 6,
    physical: str = "knn",
    return_parts: bool = False,
):
    """**本函数禁止接触测试数据。** 只接受训练折的 ``Xb_train`` / ``y_train``。

    构建共享底空间邻接

    .. math::
       A_0 = \\alpha A_{\\mathrm{physical}} + (1-\\alpha)A_{\\mathrm{functional}} ,

    其中 $A_{\\mathrm{functional}}$ 为**类别平衡**的训练集平均功能连接：

    .. math::
       A_{\\mathrm{functional}} = \\frac{1}{K}\\sum_{c=1}^{K}
       \\frac{1}{|\\mathcal{I}_c|}\\sum_{i\\in\\mathcal{I}_c} A(X_i) ,

    即**先按类求均值、再对类平均**（``class_balanced=True``，默认）。
    ``class_balanced=False`` 时退化为全训练集直接平均（消融对照）。

    Parameters
    ----------
    Xb_train : ``(B_train, Nb, N, T)`` **仅训练折**的多频带信号。
    y_train : ``(B_train,)`` 训练折标签。
    ch_names : 长度 ``N`` 的电极名（用于物理图）。
    alpha : 物理图权重 $\\alpha\\in[0,1]$。``alpha=1`` → 「固定物理图」消融；
        ``alpha=0`` → 「仅功能图」消融。
    method : 功能连接度量，见 :func:`functional_connectivity`。
    sparsify : 若给出，则对 $A_0$ 做密度稀疏化（保留最强的该比例无向边）。
    physical : ``"knn"``（默认）或 ``"dist"``（全连接高斯核）。
    return_parts : 额外返回 ``(A0, A_phys, A_func)``。

    Returns
    -------
    ``(N,N)`` 对称、对角 0、非对角元归一化到 $[0,1]$ 的 $A_0$。
    """
    Xb_train = np.asarray(Xb_train, dtype=np.float64)
    if Xb_train.ndim != 4:
        raise ValueError("build_base_graph 期望 Xb_train 为 (B,Nb,N,T)，收到 %s"
                         % (Xb_train.shape,))
    y_train = np.asarray(y_train).reshape(-1)
    if y_train.shape[0] != Xb_train.shape[0]:
        raise ValueError("y_train 长度 %d 与训练试次数 %d 不符"
                         % (y_train.shape[0], Xb_train.shape[0]))
    n = Xb_train.shape[2]
    if len(ch_names) != n:
        raise ValueError("ch_names 长度 %d 与通道数 %d 不符" % (len(ch_names), n))
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError("alpha 必须落在 [0,1]，收到 %r" % (alpha,))

    # ---- 物理图（与数据无关，不涉及泄漏）----
    pos = electrode_positions(ch_names)
    A_phys = knn_graph(pos, k=k_physical) if physical == "knn" else distance_graph(pos)
    A_phys = _minmax01(A_phys)

    # ---- 功能图（只用训练折）----
    if a >= 1.0 - 1e-12:
        A_func = np.zeros((n, n), dtype=np.float64)   # alpha=1 时无需算功能连接
    else:
        A_trials = functional_connectivity(Xb_train, method=method, sfreq=sfreq)
        if class_balanced:
            classes = np.unique(y_train)
            per_class = [A_trials[y_train == c].mean(axis=0) for c in classes]
            A_func = np.mean(np.stack(per_class, axis=0), axis=0)
        else:
            A_func = A_trials.mean(axis=0)
        A_func = _minmax01(A_func)

    A0 = a * A_phys + (1.0 - a) * A_func
    A0 = 0.5 * (A0 + A0.T)
    np.fill_diagonal(A0, 0.0)
    if sparsify is not None:
        A0 = sparsify_graph(A0, float(sparsify))
    A0 = _minmax01(A0)
    if return_parts:
        return A0, A_phys, A_func
    return A0
