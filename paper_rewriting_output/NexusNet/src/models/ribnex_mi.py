r"""RibNex-MI 主体：黎曼纤维 Nexus 网络。

总体架构（对应 PAPER_BRIEF §2 与论文 4.1）

.. code-block:: text

    节点纤维 F (B,N,S,N)                     [SPEC §1, s = b*Nw + m]
        │  纤维编码器（TCN / 手工统计 / 无）
        ▼
    节点嵌入 H0 (B,N,d)
        │  Nexus 底空间建模（四种关系作为节点轴矩阵算子，L 层）
        ▼
    节点嵌入 H (B,N,d)
        │  中心性加权读出
        ▼
    试次表示 z (B,d)
        │  命令截面原型头（或普通线性头）
        ▼
    logits (B,K)

损失

.. math::
    \mathcal{L} = \mathcal{L}_{\mathrm{CE}}
                + \lambda_1\mathcal{L}_{\mathrm{proto}}
                + \lambda_2\mathcal{L}_{\mathrm{base}}

其中后两项由本模型在 ``forward`` 里算好、放进返回字典的 ``"aux_loss"``，
训练引擎直接加到总损失上。**需要标签**，因此 ``forward(x, y=None)`` 在
``y is None``（推理时）返回 ``aux_loss = 0``。

范围约束（PAPER_BRIEF §7 第 9 条）：本篇 = EEG-only，主体**无** Transformer /
注意力 / SNN / 专家路由。本文件只用卷积、线性层与固定/可学习的图算子。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import (
    RELATION_KEYS,
    BaseMIModel,
    node_mix,
    register_model,
    relations_to_operators,
    sym_normalize_adj,
)
from src.models.fiber_encoder import build_fiber_encoder
from src.models.nexusnet_original import LearnedNexusOperators
from src.models.section_head import (
    CommandSectionHead,
    base_stability_loss,
    prototype_loss,
)

__all__ = ["NexusBaseSpaceBlock", "GCNBlock", "RibNexMI"]


# ====================================================================== 图算子块
class NexusBaseSpaceBlock(nn.Module):
    r"""Nexus 底空间建模层：在共享底空间上用四种关系聚合节点嵌入。

    .. math::
        H' = \sigma\Big(\mathrm{BN}\big(
              H W_{\mathrm{self}}
            + \sum_{r} \alpha_r (M_r \ast H) W_r \big)\Big) + H W_{\mathrm{res}}

    其中 :math:`(M_r\ast H)[b,i,:]=\sum_j (M_r)_{ij} H[b,j,:]`，
    :math:`\alpha=\mathrm{softmax}(a)`，:math:`M_r` 是**固定的** buffer——它们由
    训练折的 :math:`A_0` 经 :func:`src.graph.nexus_relations.nexus_relations` 导出，
    不参与优化（这样底空间在训练中保持"共享且固定"，与 H2 的设定一致）。

    ⚠️ 这里的 :math:`W_r` 是**在关系聚合之后**作用于特征轴的线性变换，
    与"用 :math:`W_r` 冒充关系本身"完全不同：关系信息全部来自 :math:`M_r`，
    去掉 :math:`M_r` 层就退化成逐节点 MLP。

    Parameters
    ----------
    in_dim, out_dim : int
    relations : dict
        ``{name: (N,N) 或 (N,)}``，键取自 ``RELATION_KEYS``。
    n_nodes : int
    relation_subset : sequence of str, optional
        关系子集消融。
    learn_adjacency : bool
        ``True`` 时**不使用**外部 :math:`A_0`，而是由
        :class:`~src.models.nexusnet_original.LearnedNexusOperators` 从可学习邻接
        现场导出四种关系——这就是消融 **A5c「完全动态图（邻接可学习，无共享底空间）」**。
        默认 ``False``（论文正式配置：底空间共享且固定）。
    """

    def __init__(self, in_dim: int, out_dim: int,
                 relations: Optional[Dict[str, np.ndarray]], n_nodes: int,
                 relation_subset: Optional[Sequence[str]] = None,
                 dropout: float = 0.1, residual: bool = True,
                 learn_adjacency: bool = False) -> None:
        super().__init__()
        self.learn_adjacency = bool(learn_adjacency)
        if self.learn_adjacency:
            names = [k for k in RELATION_KEYS
                     if relation_subset is None or k in set(relation_subset)]
            if not names:
                raise ValueError("relation_subset 为空；可选 %s" % RELATION_KEYS)
            self.relation_names: List[str] = names
            self.learned: Optional[nn.Module] = LearnedNexusOperators(n_nodes, names)
        else:
            ops = relations_to_operators(relations, n_nodes, relation_subset)
            self.relation_names = list(ops)
            for name, M in ops.items():
                self.register_buffer("op_%s" % name, torch.as_tensor(M, dtype=torch.float32))
            self.learned = None
        self.in_dim, self.out_dim, self.n_nodes = int(in_dim), int(out_dim), int(n_nodes)
        self.rel_proj = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=False) for _ in self.relation_names]
        )
        self.self_proj = nn.Linear(in_dim, out_dim, bias=True)
        self.alpha_logit = nn.Parameter(torch.zeros(len(self.relation_names)))
        self.norm = nn.BatchNorm1d(out_dim)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.res = None
        if residual:
            self.res = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim,
                                                                        bias=False)
        self._macs_extra = 0

    def operators(self) -> Dict[str, torch.Tensor]:
        """当前四种关系算子（固定 buffer，或 A5c 下按可学习邻接现算）。"""
        if self.learned is not None:
            return self.learned()
        return {n: getattr(self, "op_%s" % n) for n in self.relation_names}

    def relation_weights(self) -> torch.Tensor:
        """当前关系权重 :math:`\\alpha`（供可解释性分析）。"""
        return torch.softmax(self.alpha_logit.detach(), dim=0)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """``H``: ``(B,N,in_dim)`` -> ``(B,N,out_dim)``。"""
        alpha = torch.softmax(self.alpha_logit, dim=0)
        ops = self.operators()
        out = self.self_proj(H)
        for i, name in enumerate(self.relation_names):
            out = out + alpha[i] * self.rel_proj[i](node_mix(ops[name], H))
        B = H.shape[0]
        # 关系聚合的 einsum MACs：R * B * N^2 * in_dim
        self._macs_extra = len(self.relation_names) * B * self.n_nodes ** 2 * self.in_dim
        out = self.drop(self.act(self.norm(out.transpose(1, 2)).transpose(1, 2)))
        if self.res is not None:
            out = out + self.res(H)
        return out


class GCNBlock(nn.Module):
    r"""普通 GCN 层，用于"GCN 替换 Nexus"消融与图基线。

    .. math::
        H' = \sigma\big(\mathrm{BN}(\tilde{A} H W + b)\big),\qquad
        \tilde{A} = D^{-1/2}(A_0+I)D^{-1/2}

    :math:`A_0` 为 ``None`` 时退化为全连通等权图（等价于"所有电极同等混合"）。
    """

    def __init__(self, in_dim: int, out_dim: int, adj: Optional[np.ndarray],
                 n_nodes: int, dropout: float = 0.1, residual: bool = True) -> None:
        super().__init__()
        if adj is None:
            adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
        A = sym_normalize_adj(np.asarray(adj, dtype=np.float64), add_self_loop=True)
        self.register_buffer("adj", torch.as_tensor(A, dtype=torch.float32))
        self.in_dim, self.out_dim, self.n_nodes = int(in_dim), int(out_dim), int(n_nodes)
        self.lin = nn.Linear(in_dim, out_dim)
        self.norm = nn.BatchNorm1d(out_dim)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.res = None
        if residual:
            self.res = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim,
                                                                        bias=False)
        self._macs_extra = 0

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        out = self.lin(node_mix(self.adj, H))
        self._macs_extra = H.shape[0] * self.n_nodes ** 2 * self.in_dim
        out = self.drop(self.act(self.norm(out.transpose(1, 2)).transpose(1, 2)))
        if self.res is not None:
            out = out + self.res(H)
        return out


class _NodeMLPBlock(nn.Module):
    """逐节点 MLP（完全不做节点间聚合），``use_nexus=False, nexus_substitute="mlp"``。"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.norm = nn.BatchNorm1d(out_dim)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        out = self.lin(H)
        return self.drop(self.act(self.norm(out.transpose(1, 2)).transpose(1, 2)))


# ====================================================================== 读出
class CentralityReadout(nn.Module):
    r"""中心性加权节点读出：:math:`z = W\big(\sum_n w_n H[:,n,:]\big) + b`。

    权重 :math:`w = \mathrm{softmax}(\log(c+\epsilon) + g)`，其中 :math:`c` 是底空间
    中心性向量（无则取全 1），:math:`g\in\mathbb{R}^N` 是可学习的逐节点偏置。
    这是一个**与输入无关**的固定权重池化（不是注意力：权重不依赖 :math:`H`），
    因此不违反"主体无注意力"的范围约束。
    """

    def __init__(self, dim: int, n_nodes: int,
                 centrality: Optional[np.ndarray] = None,
                 learnable: bool = True) -> None:
        super().__init__()
        if centrality is None:
            c = np.ones(n_nodes, dtype=np.float64)
        else:
            c = np.asarray(centrality, dtype=np.float64).reshape(-1)
            if c.ndim != 1 or c.shape[0] != n_nodes:
                raise ValueError("centrality 长度应为 N=%d" % n_nodes)
            c = np.maximum(c, 1e-6)
        self.register_buffer("log_c", torch.as_tensor(np.log(c), dtype=torch.float32))
        if learnable:
            self.gate = nn.Parameter(torch.zeros(n_nodes))
        else:
            self.register_buffer("gate", torch.zeros(n_nodes))
        self.proj = nn.Linear(dim, dim)
        self.act = nn.ELU()

    def node_weights(self) -> torch.Tensor:
        return torch.softmax(self.log_c + self.gate, dim=0)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.log_c + self.gate, dim=0).view(1, -1, 1)
        return self.act(self.proj((H * w).sum(dim=1)))


# ====================================================================== 主模型
@register_model("ribnex_mi")
class RibNexMI(BaseMIModel):
    r"""RibNex-MI：黎曼纤维 Nexus 网络（``input_kind = "fiber"``）。

    输入 ``(B, N, S, N)`` 节点纤维（由 Agent C 的
    :func:`src.geometry.fiber.build_node_fibers` 产生，``S = Nb*Nw``，``s = b*Nw+m``）。

    返回字典：``logits`` ``(B,K)``、``z`` ``(B,d)``、``H`` ``(B,N,d)``、
    ``proto_dist`` ``(B,K)``、``aux_loss`` 标量。

    消融开关（全部可从构造参数关闭，对应 PAPER_BRIEF §6）
    -----------------------------------------------------

    ==============================  ==================================================
    开关                             作用
    ==============================  ==================================================
    ``fiber_encoder="none"``        去掉纤维编码（在 S 轴直接平均 + 线性投影）
    ``fiber_encoder="stat"``        换成手工统计读取（无时序卷积）
    ``use_nexus=False``             去掉 Nexus 底空间建模；由 ``nexus_substitute``
                                    决定换成 ``"gcn"``（GCN 替换 Nexus）/ ``"mlp"``
                                    （逐节点 MLP，无节点间聚合）/ ``"none"``（恒等）
    ``relation_subset=["spatial"]`` 只保留部分 Nexus 关系
    ``learn_adjacency=True``        A5c：完全动态图（邻接可学习，不用共享底空间 :math:`A_0`）
    ``use_section_head=False``      去掉命令截面原型头，换成普通 ``nn.Linear``
    ``lambda_proto=0.0``            去掉原型损失（敏感性行 ``ribnex_mi_lam1_0``）
    ``lambda_base=0.0``             去掉底空间稳定性损失（``ribnex_mi_lam2_0``）
    ==============================  ==================================================

    注意：另外几项消融（去掉黎曼表示 / 全局切空间向量 / 固定物理图 / 仅功能图 /
    去掉会话对齐 / 单频带 / 去掉时间子窗口 / 普通动态连接统计）发生在**特征侧**，
    由 ``scripts/30_run_ablation.py`` 通过改特征构建配置实现，不是本类的开关。

    Parameters
    ----------
    n_channels : int
        节点数 :math:`N`。
    n_classes : int
        命令数 :math:`K`。
    n_bands, n_windows : int
        频带数与子窗数，须满足 ``S = n_bands * n_windows``。
    base_graph : ndarray ``(N,N)``, optional
        共享底空间邻接 :math:`A_0`（只能由训练折构建）。用于 GCN 替代分支；
        为 ``None`` 时回退全连通图（仅冒烟测试）。
    relations : dict, optional
        四种 Nexus 关系。为 ``None`` 时回退 :func:`src.models.default_relations`
        （仅冒烟测试，会被 ``self.used_fallback_relations`` 标记）。
    fiber_encoder : str
        ``"tcn"`` / ``"stat"`` / ``"none"``。
    d_model : int
        节点嵌入与试次表示维度 :math:`d`。
    n_layers : int
        Nexus / GCN 层数。
    lambda_proto, lambda_base : float
        两个正则项权重 :math:`\lambda_1,\lambda_2`。
    fiber_dim : int, optional
        纤维向量维度 :math:`N_f`（输入张量最后一维）。默认 ``None`` 即 :math:`N_f=N`，
        这是论文正式配置（切空间矩阵的一整行）。特征侧消融
        （``no_riemann`` 用频带对数功率 :math:`N_f=1`、``dynamic_conn_stats`` 用
        动态连接统计维度）会由 ``fit_features`` 通过这个参数把维度传进来。
    """

    input_kind = "fiber"

    def __init__(self, n_channels: int, n_classes: int, n_bands: int = 4,
                 n_windows: int = 3,
                 base_graph: Optional[np.ndarray] = None,
                 relations: Optional[Dict[str, np.ndarray]] = None,
                 fiber_encoder: str = "tcn", d_model: int = 32,
                 use_section_head: bool = True, use_nexus: bool = True,
                 lambda_proto: float = 0.1, lambda_base: float = 0.05,
                 n_layers: int = 2, dropout: float = 0.1,
                 relation_subset: Optional[Sequence[str]] = None,
                 nexus_substitute: str = "gcn",
                 base_loss_mode: str = "mean",
                 proto_metric: str = "euclidean", tau: float = 1.0,
                 learnable_tau: bool = True, proto_margin: float = 0.0,
                 readout: str = "centrality",
                 learn_adjacency: bool = False,
                 fiber_dim: Optional[int] = None,
                 encoder_kwargs: Optional[Dict[str, Any]] = None,
                 **kw) -> None:
        super().__init__()
        if nexus_substitute not in ("gcn", "mlp", "none"):
            raise ValueError("nexus_substitute 只能是 'gcn'/'mlp'/'none'")
        if readout not in ("centrality", "mean"):
            raise ValueError("readout 只能是 'centrality'/'mean'")
        self.n_channels = int(n_channels)
        self.n_classes = int(n_classes)
        self.n_bands = int(n_bands)
        self.n_windows = int(n_windows)
        self.d_model = int(d_model)
        self.use_nexus = bool(use_nexus)
        self.use_section_head = bool(use_section_head)
        self.lambda_proto = float(lambda_proto)
        self.lambda_base = float(lambda_base)
        self.base_loss_mode = base_loss_mode
        self.proto_margin = float(proto_margin)
        self.fiber_encoder_kind = str(fiber_encoder).lower()
        self.nexus_substitute = nexus_substitute
        self.used_fallback_relations = relations is None

        # ---- 纤维编码器
        self.fiber_dim = int(fiber_dim) if fiber_dim else self.n_channels
        ekw = dict(encoder_kwargs or {})
        ekw.setdefault("fiber_dim", self.fiber_dim)
        self.encoder = build_fiber_encoder(
            fiber_encoder, self.n_channels, self.n_bands, self.n_windows,
            self.d_model, **ekw
        )

        # ---- 底空间建模
        blocks: List[nn.Module] = []
        for _ in range(int(n_layers)):
            if self.use_nexus:
                blocks.append(NexusBaseSpaceBlock(
                    self.d_model, self.d_model, relations, self.n_channels,
                    relation_subset=relation_subset, dropout=dropout,
                    learn_adjacency=bool(learn_adjacency)))
            elif nexus_substitute == "gcn":
                blocks.append(GCNBlock(self.d_model, self.d_model, base_graph,
                                       self.n_channels, dropout=dropout))
            elif nexus_substitute == "mlp":
                blocks.append(_NodeMLPBlock(self.d_model, self.d_model, dropout))
            else:
                blocks.append(nn.Identity())
        self.base_blocks = nn.ModuleList(blocks)
        self.relation_names: List[str] = []
        for b in blocks:
            if isinstance(b, NexusBaseSpaceBlock):
                self.relation_names = list(b.relation_names)
                break

        # ---- 读出
        cent = None
        if readout == "centrality" and relations is not None and "centrality" in relations:
            c = np.asarray(relations["centrality"], dtype=np.float64)
            # 关系可能以 (N,) 向量或 diag(c) 矩阵形式给出，两种都接受
            cent = np.diag(c) if c.ndim == 2 else c.reshape(-1)
        self.readout = CentralityReadout(self.d_model, self.n_channels, cent) \
            if readout == "centrality" else None
        if self.readout is None:
            self.mean_proj = nn.Linear(self.d_model, self.d_model)
            self.mean_act = nn.ELU()

        # ---- 分类头
        if self.use_section_head:
            self.head: nn.Module = CommandSectionHead(
                self.d_model, self.n_classes, tau=tau, metric=proto_metric,
                learnable_tau=learnable_tau)
        else:
            self.head = nn.Linear(self.d_model, self.n_classes)

    # ------------------------------------------------------------------ 内省
    def describe(self) -> Dict[str, Any]:
        """返回当前消融配置（供实验记录与日志，避免配置写错悄悄跑过）。"""
        return {
            "fiber_encoder": self.fiber_encoder_kind,
            "use_nexus": self.use_nexus,
            "nexus_substitute": None if self.use_nexus else self.nexus_substitute,
            "relations": list(self.relation_names),
            "use_section_head": self.use_section_head,
            "lambda_proto": self.lambda_proto,
            "lambda_base": self.lambda_base,
            "d_model": self.d_model,
            "n_bands": self.n_bands,
            "n_windows": self.n_windows,
            "fiber_dim": self.fiber_dim,
            "fallback_relations": self.used_fallback_relations,
        }

    def relation_weights(self) -> Dict[str, float]:
        """各 Nexus 层的关系权重（``{层号_关系名: 权重}``），供可解释性图使用。"""
        out: Dict[str, float] = {}
        for li, b in enumerate(self.base_blocks):
            if isinstance(b, NexusBaseSpaceBlock):
                w = b.relation_weights().tolist()
                for name, v in zip(b.relation_names, w):
                    out["L%d_%s" % (li, name)] = float(v)
        return out

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None,
                **kw) -> Dict[str, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError("RibNexMI 期望纤维张量 (B,N,S,N)，收到 %s" % (tuple(x.shape),))
        H = self.encoder(x)                                   # (B,N,d)
        for blk in self.base_blocks:
            H = blk(H)
        if self.readout is not None:
            z = self.readout(H)                               # (B,d)
        else:
            z = self.mean_act(self.mean_proj(H.mean(dim=1)))
        out: Dict[str, torch.Tensor] = {"H": H, "z": z}
        if self.use_section_head:
            out.update(self.head(z))
        else:
            logits = self.head(z)
            out["logits"] = logits
            # 无原型头时仍给出一个"到类中心的距离"占位（负 logits），保持键齐全
            out["proto_dist"] = -logits.detach()

        aux = self.zero_aux(z)
        if y is not None and (self.lambda_proto > 0 or self.lambda_base > 0):
            yl = y.long().view(-1)
            if self.lambda_proto > 0:
                protos = self.head.prototypes if self.use_section_head else \
                    self.head.weight  # 线性头的行向量当作类中心（近似）
                aux = aux + self.lambda_proto * prototype_loss(
                    z, yl, protos, margin=self.proto_margin)
            if self.lambda_base > 0:
                aux = aux + self.lambda_base * base_stability_loss(
                    H, yl, mode=self.base_loss_mode)
        out["aux_loss"] = aux
        return out
