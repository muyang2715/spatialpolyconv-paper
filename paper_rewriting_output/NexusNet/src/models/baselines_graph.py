r"""图模型基线与几何变体。

两组模型：

**图基线（``input_kind="raw"``）** —— 先用一个共享的小型时间卷积前端把每个电极的
波形压成节点特征，再做图聚合。这样 GCN / DGCNN / BrainGNN 与深度基线吃同一份输入，
对比公平。

* :class:`GCNBaseline`   —— Kipf & Welling, ICLR 2017（谱域一阶近似）
* :class:`DGCNN`         —— Song et al., *IEEE Trans. Affect. Comput.* 2020（可学习邻接 + Chebyshev）
* :class:`BrainGNN`      —— Li et al., *Medical Image Analysis* 2021（ROI 感知卷积 + top-K 池化）

**几何变体（``input_kind="fiber"``）** —— 吃 SPEC §1 的节点纤维 ``(B,N,S,N)``，
用于论文 §5.3 第四组"几何与本文变体"：

* :class:`RiemannMLP`      —— 黎曼节点特征 + MLP
* :class:`RiemannGCN`      —— 黎曼节点特征 + GCN
* :class:`RiemannNexusNet` —— 黎曼节点特征 + NexusNet 聚合（无命令截面头、无正则项）

⚠️ 本文件不含任何"参考准确率"数字。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import BaseMIModel, node_mix, register_model, sym_normalize_adj
from src.models.ribnex_mi import GCNBlock, NexusBaseSpaceBlock, RibNexMI

__all__ = [
    "TemporalNodeEncoder",
    "GCNBaseline",
    "DGCNN",
    "BrainGNN",
    "RiemannMLP",
    "RiemannGCN",
    "RiemannNexusNet",
]


# ====================================================================== 共享前端
class TemporalNodeEncoder(nn.Module):
    r"""把 ``(B,N,T)`` 的每个电极波形编码成节点特征 ``(B,N,d)``。

    所有电极**共享**同一组时间滤波器（等价于对 ``(B*N,1,T)`` 做 1D 卷积），
    因此节点特征之间的差异完全来自各电极自身的信号，图层负责节点间信息交换。

    .. math::
        H[:,n,:] = W\,\mathrm{vec}\Big(\mathrm{AdaptivePool}_P\big(
                   \mathrm{ELU}(\mathrm{BN}(\mathrm{Conv1d}_{k,s}(x_n)))\big)\Big) + b
    """

    def __init__(self, d_model: int = 32, n_filters: int = 8, kernel: int = 25,
                 stride: int = 5, pool_len: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, n_filters, kernel, stride=stride, bias=False)
        self.bn = nn.BatchNorm1d(n_filters)
        self.pool = nn.AdaptiveAvgPool1d(pool_len)
        self.proj = nn.Linear(n_filters * pool_len, d_model)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.out_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError("期望 (B,N,T)，收到 %s" % (tuple(x.shape),))
        B, N, T = x.shape
        h = self.act(self.bn(self.conv(x.reshape(B * N, 1, T))))
        h = self.pool(h).flatten(1)
        h = self.drop(self.act(self.proj(h)))
        return h.reshape(B, N, -1)


class _MeanReadout(nn.Module):
    """节点平均池化 + 线性投影（无注意力）。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.act = nn.ELU()

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        return self.act(self.proj(H.mean(dim=1)))


# ====================================================================== GCN
@register_model("gcn")
class GCNBaseline(BaseMIModel):
    r"""GCN 基线（Kipf & Welling, ICLR 2017）。

    ``input_kind = "raw"``。逐层传播

    .. math::
        H^{(l+1)} = \sigma\big(\tilde{A} H^{(l)} W^{(l)}\big),\qquad
        \tilde{A} = D^{-1/2}(A_0+I)D^{-1/2}

    邻接 :math:`A_0` 由外部传入（本仓库用
    :func:`src.graph.functional_graph.build_base_graph` 在**训练折**上构建）。
    ``base_graph=None`` 时退化为全连通等权图。

    实现取舍
    --------

    * 原文是节点分类任务；这里是图级分类，故在最后加节点平均池化读出 + 线性分类器。
    * 节点特征由 :class:`TemporalNodeEncoder` 从原始波形学出（原文的节点特征是给定的）。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 base_graph: Optional[np.ndarray] = None, d_model: int = 32,
                 n_layers: int = 2, dropout: float = 0.25, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes, self.n_times = int(n_channels), int(n_classes), int(n_times)
        self.front = TemporalNodeEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList([
            GCNBlock(d_model, d_model, base_graph, self.n_channels, dropout)
            for _ in range(int(n_layers))
        ])
        self.readout = _MeanReadout(d_model)
        self.classifier = nn.Linear(d_model, self.n_classes)

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        H = self.front(x)
        for b in self.blocks:
            H = b(H)
        z = self.readout(H)
        return {"logits": self.classifier(z), "z": z, "H": H}


# ====================================================================== DGCNN
class _ChebConv(nn.Module):
    r"""Chebyshev 图卷积（DGCNN 用的谱域近似），阶数 :math:`K`。

    .. math::
        H' = \sum_{k=0}^{K-1} T_k(\hat{L}) H W_k,\qquad
        T_0=I,\; T_1=\hat{L},\; T_k = 2\hat{L}T_{k-1}-T_{k-2}

    其中 :math:`\hat{L} = 2L/\lambda_{\max} - I`，:math:`L = I - D^{-1/2}AD^{-1/2}`。
    DGCNN 原文用 :math:`\lambda_{\max}\approx 2` 的近似，即 :math:`\hat{L}=-D^{-1/2}AD^{-1/2}`。
    """

    def __init__(self, in_dim: int, out_dim: int, K: int = 2) -> None:
        super().__init__()
        self.K = int(K)
        self.lins = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=(k == 0))
                                   for k in range(self.K)])

    def forward(self, H: torch.Tensor, L_hat: torch.Tensor) -> torch.Tensor:
        Tk_2, Tk_1 = H, node_mix(L_hat, H)
        out = self.lins[0](Tk_2)
        if self.K > 1:
            out = out + self.lins[1](Tk_1)
        for k in range(2, self.K):
            Tk = 2.0 * node_mix(L_hat, Tk_1) - Tk_2
            out = out + self.lins[k](Tk)
            Tk_2, Tk_1 = Tk_1, Tk
        return out


@register_model("dgcnn")
class DGCNN(BaseMIModel):
    r"""DGCNN（Dynamical Graph CNN, Song et al., *IEEE Trans. Affect. Comput.* 2020）。

    ``input_kind = "raw"``。核心是**可学习邻接矩阵**：

    .. math::
        A = \mathrm{ReLU}\Big(\frac{W_A + W_A^\top}{2}\Big)\odot(\mathbf{1}\mathbf{1}^\top - I),
        \qquad \hat{L} = -D^{-1/2}AD^{-1/2}

    随后叠 Chebyshev 图卷积（:class:`_ChebConv`）、BN、ReLU，节点平均池化读出。

    实现取舍
    --------

    * 原文任务是情绪识别、节点特征为各频带微分熵。本实现节点特征由
      :class:`TemporalNodeEncoder` 从波形学出，以与其他基线共用输入。
    * 原文在 Chebyshev 卷积后有一个"域适应"分支（可选）；本实现不含该分支，
      只保留 DGCNN 的图学习主干（明确缩减）。
    * :math:`\lambda_{\max}=2` 近似同原文。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 d_model: int = 32, n_layers: int = 2, cheb_k: int = 2,
                 dropout: float = 0.25, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes, self.n_times = int(n_channels), int(n_classes), int(n_times)
        self.front = TemporalNodeEncoder(d_model, dropout=dropout)
        self.adj_raw = nn.Parameter(torch.randn(self.n_channels, self.n_channels) * 0.1)
        self.register_buffer("_no_self", 1.0 - torch.eye(self.n_channels))
        self.convs = nn.ModuleList([_ChebConv(d_model, d_model, cheb_k)
                                    for _ in range(int(n_layers))])
        self.norms = nn.ModuleList([nn.BatchNorm1d(d_model) for _ in range(int(n_layers))])
        self.drop = nn.Dropout(dropout)
        self.readout = _MeanReadout(d_model)
        self.classifier = nn.Linear(d_model, self.n_classes)

    def learned_adjacency(self) -> torch.Tensor:
        """当前可学习邻接（供可解释性可视化）。"""
        W = self.adj_raw
        return F.relu(0.5 * (W + W.t())) * self._no_self

    def _laplacian(self) -> torch.Tensor:
        A = self.learned_adjacency()
        d = A.sum(dim=1).clamp_min(1e-8).pow(-0.5)
        return -(A * d[:, None] * d[None, :])

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        H = self.front(x)
        L_hat = self._laplacian()
        for conv, bn in zip(self.convs, self.norms):
            H = conv(H, L_hat)
            H = self.drop(F.relu(bn(H.transpose(1, 2)).transpose(1, 2)))
        z = self.readout(H)
        return {"logits": self.classifier(z), "z": z, "H": H}


# ====================================================================== BrainGNN
@register_model("braingnn")
class BrainGNN(BaseMIModel):
    r"""BrainGNN（Li et al., *Medical Image Analysis* 2021）的简化实现。

    ``input_kind = "raw"``。两个标志性组件：

    **(1) ROI-aware graph conv (Ra-GNNConv).** 每个节点（ROI / 电极）有自己的变换
    矩阵，但用**基分解**共享参数：

    .. math::
        W_n = \sum_{k=1}^{K_b} s_{n,k} B_k,\qquad
        s_n = \mathrm{softmax}(\Theta e_n),\quad
        H'[:,n,:] = \tilde{A}\big(H W_n\big)[:,n,:]

    其中 :math:`e_n` 是可学习的节点嵌入（对应原文的 ROI one-hot 位置编码），
    :math:`B_k` 是 :math:`K_b` 个共享基矩阵。

    **(2) R-pool（top-K 节点池化）.** 打分向量 :math:`w`，节点分数
    :math:`\hat s_n = \mathrm{sigmoid}(H[:,n,:]\cdot w)`，保留分数最高的
    :math:`\lceil \rho N\rceil` 个节点并按分数加权：

    .. math::
        H^{\mathrm{pool}} = \big(\hat s_{\mathcal{S}} \odot H_{\mathcal{S}}\big),
        \quad \mathcal{S} = \mathrm{topk}(\hat s, \lceil\rho N\rceil)

    **(3) 正则项.** 原文的 *unit loss*（约束打分向量单位范数）与 *TopK loss*
    （鼓励分数二值化）作为 ``aux_loss`` 返回：

    .. math::
        \mathcal{L}_{\mathrm{aux}} = \big(\lVert w\rVert_2 - 1\big)^2
          + \lambda_{\mathrm{tpk}}\,\mathbb{E}\big[-\log \hat s\,\text{的二值化偏差}\big]

    实现取舍
    --------

    * 原文用 fMRI ROI 时间序列与结构连接组；本实现节点特征来自
      :class:`TemporalNodeEncoder`，邻接来自 ``base_graph``（训练折构建）或全连通回退。
    * 原文的 *group-level consistency loss* 需要按被试分组，跨会话协议下语义不清，
      **未实现**（明确列出）。
    * TopK loss 用原文的排序型近似的简化版：把排序后的分数向 0/1 推。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 base_graph: Optional[np.ndarray] = None, d_model: int = 32,
                 n_basis: int = 4, node_embed_dim: int = 8, pool_ratio: float = 0.5,
                 lambda_unit: float = 0.01, lambda_topk: float = 0.01,
                 dropout: float = 0.25, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes, self.n_times = int(n_channels), int(n_classes), int(n_times)
        self.d_model = int(d_model)
        self.n_basis = int(n_basis)
        self.pool_ratio = float(pool_ratio)
        self.lambda_unit = float(lambda_unit)
        self.lambda_topk = float(lambda_topk)
        self.front = TemporalNodeEncoder(d_model, dropout=dropout)
        if base_graph is None:
            base_graph = np.ones((self.n_channels, self.n_channels)) - np.eye(self.n_channels)
        A = sym_normalize_adj(np.asarray(base_graph, dtype=np.float64), add_self_loop=True)
        self.register_buffer("adj", torch.as_tensor(A, dtype=torch.float32))
        self.node_embed = nn.Parameter(torch.randn(self.n_channels, node_embed_dim) * 0.1)
        self.basis_sel = nn.Linear(node_embed_dim, self.n_basis)
        self.basis = nn.Parameter(torch.randn(self.n_basis, d_model, d_model)
                                  / float(d_model) ** 0.5)
        self.bn = nn.BatchNorm1d(d_model)
        self.score = nn.Parameter(torch.randn(d_model) / float(d_model) ** 0.5)
        self.drop = nn.Dropout(dropout)
        self.k_keep = max(1, int(round(self.pool_ratio * self.n_channels)))
        self.classifier = nn.Linear(d_model, self.n_classes)

    def _ra_conv(self, H: torch.Tensor) -> torch.Tensor:
        s = torch.softmax(self.basis_sel(self.node_embed), dim=-1)     # (N, Kb)
        Wn = torch.einsum("nk,kij->nij", s, self.basis)                # (N, d, d)
        HW = torch.einsum("bnd,nde->bne", H, Wn)                       # (B,N,d)
        return node_mix(self.adj, HW)

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None,
                **kw) -> Dict[str, torch.Tensor]:
        H = self.front(x)
        H = self.drop(F.relu(self.bn(self._ra_conv(H).transpose(1, 2)).transpose(1, 2)))
        s_hat = torch.sigmoid(H @ self.score)                          # (B,N)
        idx = s_hat.topk(self.k_keep, dim=1).indices                   # (B,k)
        Hs = torch.gather(H, 1, idx.unsqueeze(-1).expand(-1, -1, H.shape[-1]))
        ss = torch.gather(s_hat, 1, idx).unsqueeze(-1)
        z = (Hs * ss).mean(dim=1)
        aux = (self.score.norm() - 1.0) ** 2 * self.lambda_unit
        # TopK loss：把保留节点分数推向 1、其余推向 0
        keep = torch.zeros_like(s_hat).scatter_(1, idx, 1.0)
        aux = aux + self.lambda_topk * F.binary_cross_entropy(
            s_hat.clamp(1e-6, 1 - 1e-6), keep)
        return {"logits": self.classifier(z), "z": z, "H": H, "aux_loss": aux}


# ====================================================================== 几何变体
class _FiberNodeFeature(nn.Module):
    r"""纤维 → 节点特征的最小读出：在 :math:`S` 轴取平均。

    .. math:: g[:,n,:] = \frac{1}{S}\sum_s F[:,n,s,:] \in \mathbb{R}^{N}

    即节点 :math:`n` 的**平均切空间行向量**——这就是"黎曼节点特征"（保留节点级
    黎曼信息，但不建模子窗动力学）。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("期望纤维 (B,N,S,N)，收到 %s" % (tuple(x.shape),))
        return x.mean(dim=2)


@register_model("riemann_mlp")
class RiemannMLP(BaseMIModel):
    r"""黎曼节点特征 + MLP（论文 §5.3 第四组，H2/H3 的"无图无截面"对照）。

    ``input_kind = "fiber"``。

    .. math::
        g = \frac{1}{S}\sum_s F[:,:,s,:]\in\mathbb{R}^{B\times N\times N}
        \;\to\;\mathrm{vec}(g)\;\to\;\mathrm{MLP}\;\to\;\mathrm{logits}

    完全不使用底空间图结构，也不使用命令截面头。节点信息被直接展平，因此
    "节点级黎曼表示"的**结构**信息（哪些节点相邻）被丢弃，只保留数值。
    """

    input_kind = "fiber"

    def __init__(self, n_channels: int, n_classes: int, n_bands: int = 4,
                 n_windows: int = 3, hidden: int = 64, d_model: int = 32,
                 dropout: float = 0.3, fiber_dim: Optional[int] = None, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes = int(n_channels), int(n_classes)
        self.n_bands, self.n_windows = int(n_bands), int(n_windows)
        self.fiber_dim = int(fiber_dim) if fiber_dim else self.n_channels
        self.node_feat = _FiberNodeFeature()
        in_dim = self.n_channels * self.fiber_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(hidden, d_model), nn.ELU(),
        )
        self.classifier = nn.Linear(d_model, self.n_classes)

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        g = self.node_feat(x)
        z = self.net(g.flatten(1))
        return {"logits": self.classifier(z), "z": z}


@register_model("riemann_gcn")
class RiemannGCN(BaseMIModel):
    r"""黎曼节点特征 + GCN（论文 §5.3 第四组）。

    ``input_kind = "fiber"``。节点特征取 :math:`S` 轴平均后线性投影到 :math:`d`，
    再过 :class:`~src.models.ribnex_mi.GCNBlock`（对称归一化 :math:`A_0`），
    节点平均池化 + 线性分类器。相对完整 RibNex-MI 少了：纤维时序编码、
    四种 Nexus 关系、命令截面头与两个正则项。
    """

    input_kind = "fiber"

    def __init__(self, n_channels: int, n_classes: int, n_bands: int = 4,
                 n_windows: int = 3, base_graph: Optional[np.ndarray] = None,
                 d_model: int = 32, n_layers: int = 2, dropout: float = 0.1,
                 fiber_dim: Optional[int] = None, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes = int(n_channels), int(n_classes)
        self.n_bands, self.n_windows = int(n_bands), int(n_windows)
        self.fiber_dim = int(fiber_dim) if fiber_dim else self.n_channels
        self.node_feat = _FiberNodeFeature()
        self.norm = nn.LayerNorm(self.fiber_dim)
        self.proj = nn.Linear(self.fiber_dim, d_model)
        self.act = nn.ELU()
        self.blocks = nn.ModuleList([
            GCNBlock(d_model, d_model, base_graph, self.n_channels, dropout)
            for _ in range(int(n_layers))
        ])
        self.readout = _MeanReadout(d_model)
        self.classifier = nn.Linear(d_model, self.n_classes)

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        H = self.act(self.proj(self.norm(self.node_feat(x))))
        for b in self.blocks:
            H = b(H)
        z = self.readout(H)
        return {"logits": self.classifier(z), "z": z, "H": H}


@register_model("riemann_nexusnet")
class RiemannNexusNet(RibNexMI):
    r"""黎曼节点特征 + NexusNet 聚合（论文 §5.3 第四组）。

    ``input_kind = "fiber"``。实现为 :class:`~src.models.ribnex_mi.RibNexMI` 的
    受限配置：

    * ``fiber_encoder="none"``   —— 不做纤维时序编码，只取 :math:`S` 轴平均（黎曼节点特征）
    * ``use_nexus=True``         —— 保留四种 Nexus 关系的底空间聚合
    * ``use_section_head=False`` —— 用普通 ``nn.Linear`` 头，不建模命令截面
    * ``lambda_proto = lambda_base = 0`` —— 不加两个结构正则项

    因此它与完整 RibNex-MI 的差异正好是"纤维编码 + 命令截面 + 正则项"这三块，
    也就是 H1 与 H3 所对应的部分。**注意**：这个配置与
    ``30_run_ablation.py`` 中"去掉纤维编码 + 去掉截面原型"的组合等价——
    作为基线单独注册是为了论文 §5.3 的表格结构，不是两套不同实现。
    """

    def __init__(self, n_channels: int, n_classes: int, n_bands: int = 4,
                 n_windows: int = 3, base_graph: Optional[np.ndarray] = None,
                 relations: Optional[Dict[str, np.ndarray]] = None,
                 d_model: int = 32, n_layers: int = 2, dropout: float = 0.1,
                 relation_subset: Optional[Sequence[str]] = None, **kw) -> None:
        kw.pop("fiber_encoder", None)
        kw.pop("use_section_head", None)
        kw.pop("lambda_proto", None)
        kw.pop("lambda_base", None)
        super().__init__(
            n_channels=n_channels, n_classes=n_classes, n_bands=n_bands,
            n_windows=n_windows, base_graph=base_graph, relations=relations,
            fiber_encoder="none", d_model=d_model, use_section_head=False,
            use_nexus=True, lambda_proto=0.0, lambda_base=0.0,
            n_layers=n_layers, dropout=dropout, relation_subset=relation_subset, **kw)
