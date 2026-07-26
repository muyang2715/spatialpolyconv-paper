"""节点纤维（node fiber）构造与手工纤维读取。

纤维定义（SPEC §1 / PAPER_BRIEF §2，硬约定）
--------------------------------------------
切空间对称矩阵 $T_i^{b,m}\\in\\mathcal{S}^N$ 的**第 $n$ 行**就是节点 $v_n$ 在
频带 $b$、子窗 $m$ 下的局部状态：

.. math::
   t_{i,n}^{b,m} = T_i^{b,m}[n,:]\\ \\in\\ \\mathbb{R}^N ,\\qquad
   F[i,n,s,:] = t_{i,n}^{b(s),m(s)},\\qquad s = b\\cdot N_w + m .

$s=b N_w+m$ 是**行主序**（频带在外、子窗在内）硬约定：在 $S$ 轴上做时序
建模前必须先 ``reshape(B, N, Nb, Nw, N)``，再在 $N_w$ 轴上施加时间算子。

**绝对禁止**把整个 $T$ 向量化成一个全局向量后复制给所有节点 —— 那会让所有
电极的初始特征完全相同，纤维结构随之退化（PAPER_BRIEF §7 第 2 条）。

$t_{i,n}^{b,m}$ 的物理含义：其第 $n$ 个分量（对角元）是节点自身相对参考状态的
对数功率偏移（ERD/ERS 的黎曼版本），其余分量是该节点与其他电极的白化耦合偏移。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "build_node_fibers",
    "fiber_statistics",
    "fiber_stat_names",
    "FIBER_STAT_NAMES",
    "FIBER_PERFEATURE_STATS",
    "FIBER_PERBAND_STATS",
    "fiber_stat_dim",
    "dynamic_connectivity_stats",
    "DFC_STAT_NAMES",
    "dfc_stat_names",
    "unfold_fiber",
]

# ---------------------------------------------------------------- 统计量命名
#: 逐 (频带, 特征维) 计算的统计量族（沿子窗轴 $N_w$）
FIBER_PERFEATURE_STATS: List[str] = ["mean", "std", "abs_diff", "slope", "q25", "q50", "q75"]
#: 逐频带计算的标量统计量族（对整条 $\\mathbb{R}^N$ 向量做几何量）
FIBER_PERBAND_STATS: List[str] = ["adj_deform", "adj_corr"]
#: 全部统计量族名。**注意**：这是"族"名而非展开后的逐维名；
#: 与 ``D_stat`` 一一对应的完整名字列表由 :func:`fiber_stat_names` 生成
#: （长度恰为 ``D_stat``），见 :func:`fiber_stat_dim`。
FIBER_STAT_NAMES: List[str] = FIBER_PERFEATURE_STATS + FIBER_PERBAND_STATS


def fiber_stat_dim(n_bands: int, n_channels: int) -> int:
    """``fiber_statistics`` 的输出维度

    .. math:: D_{\\mathrm{stat}} = 7\\,N_b N + 2\\,N_b .
    """
    return int(len(FIBER_PERFEATURE_STATS) * n_bands * n_channels
               + len(FIBER_PERBAND_STATS) * n_bands)


def fiber_stat_names(n_bands: int, n_channels: int) -> List[str]:
    """与 ``D_stat`` **一一对应**的名字列表，布局与 :func:`fiber_statistics` 一致。

    布局：先 7 个逐特征统计量（stat-major，然后 band，然后 feature），
    再 2 个逐频带标量统计量。索引公式：

    * 逐特征块：``idx = (k*Nb + b)*N + j``，``k`` 为 ``FIBER_PERFEATURE_STATS`` 下标
    * 逐频带块：``idx = 7*Nb*N + k2*Nb + b``
    """
    names: List[str] = []
    for s in FIBER_PERFEATURE_STATS:
        for b in range(n_bands):
            for j in range(n_channels):
                names.append("%s[b%d,f%d]" % (s, b, j))
    for s in FIBER_PERBAND_STATS:
        for b in range(n_bands):
            names.append("%s[b%d]" % (s, b))
    assert len(names) == fiber_stat_dim(n_bands, n_channels)
    return names


# ------------------------------------------------------------------ 纤维构造
def build_node_fibers(Tan: np.ndarray) -> np.ndarray:
    """``(B,Nb,Nw,N,N)`` -> ``(B,N,S,N)`` float32，``S=Nb*Nw``。

    实现就是一次 ``transpose`` + ``reshape``：把节点轴（``Tan`` 的**行**轴，
    即 axis=3）提到第 2 位，把 ``(Nb,Nw)`` 合并成 ``S``（``b`` 外 ``m`` 内）。
    因此 ``F[i,n,b*Nw+m,:] == Tan[i,b,m,n,:]`` 精确成立（无数值误差）。
    """
    Tan = np.asarray(Tan)
    if Tan.ndim != 5:
        raise ValueError("build_node_fibers 期望 (B,Nb,Nw,N,N)，收到 %s" % (Tan.shape,))
    b, nb, nw, n, n2 = Tan.shape
    if n != n2:
        raise ValueError("最后两维必须为方阵，收到 %s" % (Tan.shape,))
    # (B,Nb,Nw,N,N) -> (B,N,Nb,Nw,N) -> (B,N,S,N)
    F = np.transpose(Tan, (0, 3, 1, 2, 4)).reshape((b, n, nb * nw, n))
    return np.ascontiguousarray(F, dtype=np.float32)


def unfold_fiber(F: np.ndarray, n_bands: int, n_windows: int) -> np.ndarray:
    """``(B,N,S,N)`` -> ``(B,N,Nb,Nw,N)``。$S$ 轴解折的**唯一**正确方式。"""
    F = np.asarray(F)
    if F.ndim != 4:
        raise ValueError("unfold_fiber 期望 (B,N,S,N)，收到 %s" % (F.shape,))
    b, n, s, n2 = F.shape
    if s != n_bands * n_windows:
        raise ValueError("S=%d 与 Nb*Nw=%d*%d 不符" % (s, n_bands, n_windows))
    return F.reshape((b, n, n_bands, n_windows, n2))


# --------------------------------------------------------- 手工纤维读取（统计）
def fiber_statistics(F: np.ndarray, n_bands: Optional[int] = None,
                     n_windows: Optional[int] = None) -> np.ndarray:
    """``(B,N,S,N)`` -> ``(B,N,D_stat)``，PathoGeoNet 式手工纤维读取。

    把每个节点的纤维解折成 $g^{b}_{m,j}$（``(Nb,Nw,N)``），**所有相邻窗操作
    都在 $N_w$ 轴上做**（不跨频带做差分）。统计量定义：

    逐 (频带 $b$, 特征维 $j$)：

    ==============  ==========================================================
    ``mean``        $\\frac{1}{N_w}\\sum_m g^b_{m,j}$
    ``std``         $\\mathrm{std}_m\\, g^b_{m,j}$（总体标准差）
    ``abs_diff``    $\\frac{1}{N_w-1}\\sum_{m}|g^b_{m+1,j}-g^b_{m,j}|$
    ``slope``       对 $m=0..N_w-1$ 的最小二乘线性趋势斜率
    ``q25/q50/q75`` 沿 $m$ 的 0.25 / 0.5 / 0.75 分位数
    ==============  ==========================================================

    逐频带标量：

    ==============  ==========================================================
    ``adj_deform``  相邻窗**欧氏形变** $\\frac{1}{N_w-1}\\sum_m\\|g^b_{m+1}-g^b_{m}\\|_2$
    ``adj_corr``    相邻窗**相关性** $\\frac{1}{N_w-1}\\sum_m\\mathrm{corr}\\big(g^b_{m},g^b_{m+1}\\big)$
                    （在特征维 $j$ 上取 Pearson 相关）
    ==============  ==========================================================

    $N_w=1$ 时 ``abs_diff``/``adj_deform`` 置 0，``adj_corr`` 置 1，``std`` 为 0。

    维度：``D_stat = 7*Nb*N + 2*Nb``，名字见 :func:`fiber_stat_names`。
    """
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 4:
        raise ValueError("fiber_statistics 期望 (B,N,S,N)，收到 %s" % (F.shape,))
    b, n, s, nf = F.shape
    if n_bands is None and n_windows is None:
        n_bands, n_windows = s, 1          # 无法区分时退化为"每个 s 独立频带"
    elif n_bands is None:
        n_bands = s // int(n_windows)
    elif n_windows is None:
        n_windows = s // int(n_bands)
    n_bands, n_windows = int(n_bands), int(n_windows)
    if n_bands * n_windows != s:
        raise ValueError("Nb*Nw=%d*%d 与 S=%d 不符" % (n_bands, n_windows, s))

    g = F.reshape((b, n, n_bands, n_windows, nf))     # (B,N,Nb,Nw,N)
    nw = n_windows

    mean = g.mean(axis=3)                              # (B,N,Nb,N)
    std = g.std(axis=3)
    if nw > 1:
        d = np.diff(g, axis=3)                         # (B,N,Nb,Nw-1,N)
        abs_diff = np.abs(d).mean(axis=3)
        adj_deform = np.sqrt(np.sum(d ** 2, axis=4)).mean(axis=3)   # (B,N,Nb)
        a, bb = g[:, :, :, :-1, :], g[:, :, :, 1:, :]
        a0 = a - a.mean(axis=4, keepdims=True)
        b0 = bb - bb.mean(axis=4, keepdims=True)
        num = np.sum(a0 * b0, axis=4)
        den = np.sqrt(np.sum(a0 ** 2, axis=4) * np.sum(b0 ** 2, axis=4))
        corr = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-300)
        adj_corr = corr.mean(axis=3)                                # (B,N,Nb)
        # 最小二乘斜率：slope = sum((m-mbar)*g) / sum((m-mbar)^2)
        m_ax = np.arange(nw, dtype=np.float64)
        mc = m_ax - m_ax.mean()
        slope = np.tensordot(g, mc, axes=([3], [0])) / float(np.sum(mc ** 2))
    else:
        abs_diff = np.zeros_like(mean)
        slope = np.zeros_like(mean)
        adj_deform = np.zeros((b, n, n_bands), dtype=np.float64)
        adj_corr = np.ones((b, n, n_bands), dtype=np.float64)
    q25, q50, q75 = (np.quantile(g, q, axis=3) for q in (0.25, 0.5, 0.75))

    per_feature = [mean, std, abs_diff, slope, q25, q50, q75]
    per_band = [adj_deform, adj_corr]
    assert len(per_feature) == len(FIBER_PERFEATURE_STATS)
    assert len(per_band) == len(FIBER_PERBAND_STATS)
    parts = [x.reshape((b, n, -1)) for x in per_feature] + \
            [x.reshape((b, n, -1)) for x in per_band]
    out = np.concatenate(parts, axis=2)
    assert out.shape[2] == fiber_stat_dim(n_bands, nf), (out.shape, n_bands, nf)
    return np.ascontiguousarray(out, dtype=np.float32)


# -------------------------------------------------- 关键对照：普通动态连接统计
#: :func:`dynamic_connectivity_stats` 的统计量族（逐 (频带, 特征维)）
DFC_STAT_NAMES: List[str] = ["mean", "std", "abs_diff", "slope"]


def dfc_stat_names(n_bands: int, n_channels: int) -> List[str]:
    """与 :func:`dynamic_connectivity_stats` 输出 ``D`` 一一对应的名字。"""
    return ["%s[b%d,f%d]" % (s, b, j)
            for s in DFC_STAT_NAMES for b in range(n_bands) for j in range(n_channels)]


def dynamic_connectivity_stats(
    Xb: np.ndarray,
    sfreq: Optional[float] = None,
    n_windows: int = 3,
    overlap: float = 0.0,
    measure: str = "corr",
    fisher_z: bool = True,
    **kw,
) -> np.ndarray:
    """``(B,Nb,N,T)`` -> ``(B,N,D)``：**普通**滑动窗动态功能连接统计（关键对照）。

    这是 PAPER_BRIEF §11 / §6 要求的关键对照特征，用于证明"黎曼纤维丛结构"
    不是对普通动态功能连接特征的重命名。与 :func:`fiber_statistics` 的**唯一
    但本质的**区别：

    * 本函数**不做任何黎曼运算** —— 没有 SPD 白化、没有矩阵对数、没有
      Karcher 均值参考点，因此不涉及跨试次统计量（也就没有 fit/transform）。
    * 连接度量是逐窗 Pearson 相关（可选 Fisher-z），即欧氏空间中的普通 dFC。
    * 统计量与纤维读取保持一致（mean/std/abs_diff/slope 沿窗轴），使两者的
      分类器输入维度与信息类型尽可能可比，差异只落在"几何"上。

    Parameters
    ----------
    Xb : ``(B,Nb,N,T)`` 多频带信号。
    sfreq : 采样率（本实现只按样本点切窗，故仅记录用，可为 ``None``）。
    n_windows : 滑动窗个数。
    overlap : 相邻窗重叠比例 $\\in[0,1)$。
    measure : ``"corr"``（Pearson）或 ``"cov"``（协方差，未归一化）。
    fisher_z : 对相关系数做 $\\mathrm{artanh}$ 变换（方差稳定）。

    Returns
    -------
    ``(B, N, 4*Nb*N)``，名字见 :func:`dfc_stat_names`。
    """
    Xb = np.asarray(Xb, dtype=np.float64)
    if Xb.ndim != 4:
        raise ValueError("dynamic_connectivity_stats 期望 (B,Nb,N,T)，收到 %s" % (Xb.shape,))
    b, nb, n, t = Xb.shape
    nwin = int(n_windows)
    if nwin < 1:
        raise ValueError("n_windows 必须 >= 1")
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap 必须落在 [0,1)")
    # 等长窗切分： T = nwin*step + (win - step),  step = win*(1-overlap)
    win = int(np.floor(t / (1.0 + (nwin - 1) * (1.0 - overlap))))
    win = max(win, 4)
    step = max(1, int(round(win * (1.0 - overlap))))
    starts = [min(i * step, max(0, t - win)) for i in range(nwin)]

    seq = np.empty((b, nb, nwin, n, n), dtype=np.float64)
    for wi, st in enumerate(starts):
        seg = Xb[:, :, :, st:st + win]
        seg = seg - seg.mean(axis=-1, keepdims=True)
        cov = seg @ np.swapaxes(seg, -1, -2) / float(max(1, win - 1))
        if measure == "corr":
            d = np.sqrt(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), 1e-30))
            r = cov / (d[..., :, None] * d[..., None, :])
            r = np.clip(r, -1.0 + 1e-7, 1.0 - 1e-7)
            if fisher_z:
                r = np.arctanh(r)
            seq[:, :, wi] = r
        elif measure == "cov":
            seq[:, :, wi] = cov
        else:
            raise ValueError("measure 必须是 'corr' 或 'cov'，收到 %r" % (measure,))

    # 取每个节点的行 -> (B,N,Nb,Nwin,N)
    g = np.transpose(seq, (0, 3, 1, 2, 4))
    mean = g.mean(axis=3)
    std = g.std(axis=3)
    if nwin > 1:
        abs_diff = np.abs(np.diff(g, axis=3)).mean(axis=3)
        m_ax = np.arange(nwin, dtype=np.float64)
        mc = m_ax - m_ax.mean()
        slope = np.tensordot(g, mc, axes=([3], [0])) / float(np.sum(mc ** 2))
    else:
        abs_diff = np.zeros_like(mean)
        slope = np.zeros_like(mean)
    out = np.concatenate([x.reshape((b, n, -1)) for x in (mean, std, abs_diff, slope)], axis=2)
    return np.ascontiguousarray(out, dtype=np.float32)
