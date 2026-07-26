"""四种 Nexus 关系矩阵（由共享底空间 $A_0$ 导出）。

NexusNet 的核心是不用单一邻接，而是同时使用若干**语义不同**的节点关系。
本文沿用四种关系（原论文的 spatial / route / neighbor / centrality），并给出
明确的数学定义 —— 这样才能避免"用四个普通 Linear 层冒充四种 Nexus"
（PAPER_BRIEF §7 第 3 条）。

1. **spatial**（空间/权重关系）
   $A_0$ 的直接权重关系，经行随机归一化（row-stochastic）：

   .. math::
      R^{\\mathrm{sp}}_{ij} = \\frac{A_{0,ij}}{\\sum_k A_{0,ik}} ,

   语义：一步内的直接耦合强度分布。它是**局部一阶**关系。

2. **route**（路由/最短路关系）
   把权重转成"代价" $c_{ij}=1/(A_{0,ij}+\\varepsilon)$（强连接 = 低代价），
   用 **Floyd–Warshall** 求全对最短路径代价 $\\pi_{ij}$，再做核变换

   .. math::
      R^{\\mathrm{rt}}_{ij} = \\exp\\!\\Big(-\\frac{\\pi_{ij}}
      {\\gamma\\,\\bar\\pi}\\Big),\\quad
      \\bar\\pi = \\mathrm{median}_{i\\ne j}\\ \\pi_{ij},

   语义：**高阶/全局可达性** —— 两个脑区即使不直接相连，也可能通过强连接
   链路高效通信。这是 spatial 无法表达的部分（Floyd–Warshall 见
   Cormen et al., *Introduction to Algorithms*, §25.2）。

3. **neighbor**（对称归一化局部邻域）

   .. math::
      R^{\\mathrm{nb}} = \\tilde D^{-1/2}\\,(A_0+I)\\,\\tilde D^{-1/2},\\qquad
      \\tilde D_{ii} = \\sum_j (A_0+I)_{ij} ,

   即 GCN 的重归一化技巧（Kipf & Welling, ICLR 2017）。与 spatial 的区别：
   含自环、对称（保持谱半径 $\\le 1$，适合堆叠传播），而 spatial 是行随机的
   有向扩散算子。

4. **centrality**（节点中心性向量，``(N,)``）
   默认使用**特征向量中心性**（Bonacich 1972）：$A_0 v = \\lambda_{\\max} v$ 的
   主特征向量（Perron–Frobenius 保证非负），归一化到均值 1：

   .. math::
      R^{\\mathrm{ct}}_i = N\\,\\frac{v_i}{\\sum_j v_j}.

   可选 ``centrality="degree"`` 用加权度 $\\sum_j A_{0,ij}$。
   语义：节点在底空间中的"枢纽程度"，用于对节点特征做重要性重加权。

返回 dict 的 key **严格**为 ``"spatial" / "route" / "neighbor" / "centrality"``。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "NEXUS_RELATION_KEYS",
    "nexus_relations",
    "floyd_warshall",
    "eigenvector_centrality",
    "degree_centrality",
]

#: 关系 key（顺序即论文表格顺序）。``"centrality"`` 是 ``(N,)`` 向量，其余是 ``(N,N)``。
NEXUS_RELATION_KEYS: List[str] = ["spatial", "route", "neighbor", "centrality"]


# --------------------------------------------------------------- 最短路（route）
def floyd_warshall(cost: np.ndarray) -> np.ndarray:
    """全对最短路径代价，``(N,N)`` -> ``(N,N)``。

    标准 Floyd–Warshall 三重循环（用 numpy 把最内两层向量化，复杂度
    $O(N^3)$ 但常数很小；$N\\le 128$ 时 < 10 ms）。对角强制为 0，
    不可达为 ``inf``。
    """
    D = np.array(cost, dtype=np.float64, copy=True)
    n = D.shape[0]
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("floyd_warshall 期望方阵，收到 %s" % (D.shape,))
    np.fill_diagonal(D, 0.0)
    for k in range(n):
        # D = min(D, D[:,k:k+1] + D[k:k+1,:])
        np.minimum(D, D[:, k][:, None] + D[k, :][None, :], out=D)
    np.fill_diagonal(D, 0.0)
    return D


# ------------------------------------------------------------------ 中心性
def eigenvector_centrality(A: np.ndarray, max_iter: int = 1000,
                           tol: float = 1e-12) -> np.ndarray:
    """主特征向量中心性（幂迭代），返回非负向量 ``(N,)``（未归一化尺度）。"""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    v = np.full(n, 1.0 / np.sqrt(n))
    for _ in range(int(max_iter)):
        w = A @ v
        nrm = np.linalg.norm(w)
        if nrm < 1e-300:
            return np.full(n, 1.0 / n)
        w = w / nrm
        if np.linalg.norm(w - v) < tol:
            v = w
            break
        v = w
    v = np.abs(v)                     # Perron 向量非负；符号由幂迭代任意确定
    s = v.sum()
    return v / s if s > 0 else np.full(n, 1.0 / n)


def degree_centrality(A: np.ndarray) -> np.ndarray:
    """加权度中心性 $\\sum_j A_{ij}$，归一化为和 1。"""
    A = np.asarray(A, dtype=np.float64)
    d = A.sum(axis=1)
    s = d.sum()
    return d / s if s > 0 else np.full(A.shape[0], 1.0 / A.shape[0])


# ------------------------------------------------------------------- 主接口
def nexus_relations(
    A0: np.ndarray,
    ch_names: Optional[Sequence[str]] = None,
    eps: float = 1e-3,
    route_gamma: float = 1.0,
    centrality: str = "eigenvector",
    **kw,
) -> Dict[str, np.ndarray]:
    """由 $A_0$ 导出四种 Nexus 关系。

    Parameters
    ----------
    A0 : ``(N,N)`` 对称非负邻接（由 :func:`~src.graph.functional_graph.build_base_graph`
        给出，非对角元已归一化到 $[0,1]$）。
    ch_names : 仅用于错误信息与可解释性输出，不参与计算。
    eps : route 代价 $c_{ij}=1/(A_{0,ij}+\\varepsilon)$ 的正则项。越小则弱边
        代价越高（更强调"必须走强连接"）。
    route_gamma : route 核带宽因子 $\\gamma$（相对最短路代价中位数）。
    centrality : ``"eigenvector"``（默认）或 ``"degree"``。

    Returns
    -------
    dict，key 严格为 ``"spatial"``, ``"route"``, ``"neighbor"``（均 ``(N,N)``）
    与 ``"centrality"``（``(N,)``，均值归一化到 1）。
    """
    A0 = np.asarray(A0, dtype=np.float64)
    if A0.ndim != 2 or A0.shape[0] != A0.shape[1]:
        raise ValueError("nexus_relations 期望 A0 为 (N,N)，收到 %s" % (A0.shape,))
    n = A0.shape[0]
    if ch_names is not None and len(ch_names) != n:
        raise ValueError("ch_names 长度 %d 与 A0 尺寸 %d 不符" % (len(ch_names), n))
    if np.any(A0 < -1e-12):
        raise ValueError("A0 含负权，nexus_relations 要求非负邻接")
    A = 0.5 * (A0 + A0.T)
    A = np.maximum(A, 0.0)
    np.fill_diagonal(A, 0.0)

    # 1) spatial: 行随机归一化
    rs = A.sum(axis=1, keepdims=True)
    spatial = np.divide(A, rs, out=np.zeros_like(A), where=rs > 1e-30)

    # 2) route: 1/(A+eps) 代价 -> Floyd-Warshall -> 指数核
    cost = 1.0 / (A + float(eps))
    np.fill_diagonal(cost, 0.0)
    pi = floyd_warshall(cost)
    off = ~np.eye(n, dtype=bool)
    finite = np.isfinite(pi[off])
    med = float(np.median(pi[off][finite])) if finite.any() else 1.0
    scale = max(float(route_gamma) * med, 1e-30)
    with np.errstate(over="ignore"):
        route = np.exp(-pi / scale)
    route[~np.isfinite(route)] = 0.0
    np.fill_diagonal(route, 1.0)
    route = 0.5 * (route + route.T)

    # 3) neighbor: D^{-1/2}(A+I)D^{-1/2}
    Ah = A + np.eye(n)
    deg = Ah.sum(axis=1)
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-30)), 0.0)
    neighbor = dinv[:, None] * Ah * dinv[None, :]
    neighbor = 0.5 * (neighbor + neighbor.T)

    # 4) centrality: 归一化到均值 1
    if centrality == "eigenvector":
        c = eigenvector_centrality(A)
    elif centrality == "degree":
        c = degree_centrality(A)
    else:
        raise ValueError("centrality 必须是 'eigenvector' 或 'degree'，收到 %r"
                         % (centrality,))
    c = c * float(n)                 # 和为 1 -> 均值为 1

    out = {
        "spatial": np.ascontiguousarray(spatial),
        "route": np.ascontiguousarray(route),
        "neighbor": np.ascontiguousarray(neighbor),
        "centrality": np.ascontiguousarray(c),
    }
    assert set(out) == set(NEXUS_RELATION_KEYS)
    return out
