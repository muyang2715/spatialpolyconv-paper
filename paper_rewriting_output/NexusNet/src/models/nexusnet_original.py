r"""原版 NexusNet 复现（轻量 MI 解码网络，含 Nexus Fusion 四种电极间关系）。

出处：NexusNet（ResearchGate 条目 392346150）。原文报告在 BCIC-IV-2a 上约
**78.78% 准确率、约 3.44K 参数、约 0.88M FLOPs**（22 通道 / 1000 采样点输入）。
⚠️ 这三个数字是**原文报告值**，不是本仓库复现得到的结果；本文件也不会为了凑上
这些数字而改结构，实测差异在类 docstring 与最终报告里如实说明。

本模块只依赖 torch，不依赖 Agent C 的图模块；若外部提供了由训练折 :math:`A_0`
导出的四种关系（:func:`src.graph.nexus_relations.nexus_relations`），可以直接
以 buffer 形式注入（``relations=`` 参数），此时 Nexus Fusion 使用固定关系矩阵。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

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
)

__all__ = ["LearnedNexusOperators", "NexusFusion", "NexusNetOriginal"]


class LearnedNexusOperators(nn.Module):
    r"""由**可学习邻接**导出四种 Nexus 关系算子（无共享底空间的"完全动态图"）。

    可学习邻接

    .. math::
        A = \mathrm{softplus}\Big(\frac{W+W^\top}{2}\Big)\odot(\mathbf{1}\mathbf{1}^\top - I),
        \qquad W\in\mathbb{R}^{N\times N}\ \text{可学习}

    记 :math:`\hat{A}=D^{-1/2}AD^{-1/2}`、:math:`\tilde{A}=D^{-1/2}(A+I)D^{-1/2}`，
    四种关系与 :func:`src.graph.nexus_relations.nexus_relations` 的语义一一对应：

    1. ``spatial``    :math:`\hat{A}`
    2. ``route``      :math:`Z^{-1}\sum_{k=1}^{K}\gamma^{k-1}\tilde{A}^{k}`
       —— ``[实现选择]`` 多跳扩散核作为最短路可达性的**可微**代理
       （Floyd–Warshall 对可学习邻接不可微）
    3. ``neighbor``   :math:`\tilde{A}` 的逐行 top-:math:`k` 掩码后重新逐行归一化
    4. ``centrality`` :math:`\mathrm{diag}(c)`，:math:`c_i = N d_i/\sum_j d_j`（度中心性，均值 1）

    这个模块被两处复用：:class:`NexusFusion`（``relations=None`` 时）与
    :class:`src.models.ribnex_mi.NexusBaseSpaceBlock`（``learn_adjacency=True``，
    即消融 A5c"完全动态图，无共享底空间"）。

    参数量：:math:`N^2`（以完整矩阵存储；有效自由度 :math:`N(N-1)/2`）。
    """

    def __init__(self, n_nodes: int, relation_names: Sequence[str],
                 n_hops: int = 3, hop_decay: float = 0.5, top_k: int = 6) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.relation_names = list(relation_names)
        bad = [r for r in self.relation_names if r not in RELATION_KEYS]
        if bad:
            raise ValueError("未知关系 %s，可选 %s" % (bad, RELATION_KEYS))
        self.n_hops = int(n_hops)
        self.hop_decay = float(hop_decay)
        self.top_k = int(min(top_k, max(1, self.n_nodes - 1)))
        self.adj_raw = nn.Parameter(torch.zeros(self.n_nodes, self.n_nodes))
        nn.init.normal_(self.adj_raw, std=0.1)
        self.register_buffer("_no_self", 1.0 - torch.eye(self.n_nodes))

    def adjacency(self) -> torch.Tensor:
        W = self.adj_raw
        return F.softplus(0.5 * (W + W.t())) * self._no_self

    @staticmethod
    def _sym_norm(A: torch.Tensor, self_loop: bool, eps: float = 1e-8) -> torch.Tensor:
        if self_loop:
            A = A + torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
        d = A.sum(dim=1).clamp_min(eps).pow(-0.5)
        return A * d[:, None] * d[None, :]

    def forward(self) -> "Dict[str, torch.Tensor]":
        """返回 ``{关系名: (N,N)}``（每次前向按当前邻接重算，梯度可回传到 ``adj_raw``）。"""
        A = self.adjacency()
        A_hat = self._sym_norm(A, self_loop=False)
        A_til = self._sym_norm(A, self_loop=True)
        out: Dict[str, torch.Tensor] = {}
        if "spatial" in self.relation_names:
            out["spatial"] = A_hat
        if "route" in self.relation_names:
            acc = torch.zeros_like(A_til)
            P = torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
            for k in range(1, self.n_hops + 1):
                P = P @ A_til
                acc = acc + (self.hop_decay ** (k - 1)) * P
            out["route"] = acc / acc.sum(dim=1, keepdim=True).clamp_min(1e-8)
        if "neighbor" in self.relation_names:
            k = min(self.top_k, A_til.shape[1])
            thr = A_til.topk(k, dim=1).values[:, -1:]
            M = A_til * (A_til >= thr).to(A_til.dtype)
            out["neighbor"] = M / M.sum(dim=1, keepdim=True).clamp_min(1e-8)
        if "centrality" in self.relation_names:
            deg = A.sum(dim=1)
            out["centrality"] = torch.diag(deg * (A.shape[0] / deg.sum().clamp_min(1e-8)))
        return {n: out[n] for n in self.relation_names}


class NexusFusion(nn.Module):
    r"""Nexus Fusion：四种电极间关系作为**节点轴上的矩阵算子**作用于电极-时间特征。

    输入 :math:`X\in\mathbb{R}^{B\times C\times N\times T}`（节点轴 = 倒数第二轴），
    输出同形状。对每种关系 :math:`r` 有一个算子 :math:`M_r\in\mathbb{R}^{N\times N}`，

    .. math::
        X^{(r)}[b,c,i,t] = \sum_{j=1}^{N} (M_r)_{ij}\,X[b,c,j,t],

    融合为

    .. math::
        \mathrm{NF}(X) = X + \beta \sum_{r} \alpha_r X^{(r)},\qquad
        \alpha = \mathrm{softmax}(a) \in \Delta^{R-1},\ \beta\in\mathbb{R}.

    四种关系的定义
    --------------

    设内部（或外部给定的）非负对称邻接 :math:`A\in\mathbb{R}^{N\times N}_{\ge 0}`，
    :math:`\mathrm{diag}(A)=0`，:math:`\tilde{A}=D^{-1/2}(A+I)D^{-1/2}`，
    :math:`\hat{A}=D^{-1/2}AD^{-1/2}`：

    1. **spatial**  :math:`M_{\mathrm{sp}} = \hat{A}`
       —— 全局空间/权重关系（对称归一化邻接，无自环）。
    2. **route**    :math:`M_{\mathrm{rt}} = Z^{-1}\sum_{k=1}^{K}\gamma^{k-1}\tilde{A}^{k}`
       —— 多跳可达性（路由）关系，:math:`Z` 为逐行归一化常数。
    3. **neighbor** :math:`M_{\mathrm{nb}} = \tilde{A}\odot \Omega_k`
       —— 局部邻域关系，:math:`\Omega_k` 是逐行 top-:math:`k` 掩码（只保留最近的
       :math:`k` 个邻居再重新逐行归一化）。
    4. **centrality** :math:`M_{\mathrm{ct}} = \mathrm{diag}(c)`，
       :math:`c_i = \frac{N\,d_i}{\sum_j d_j}`，:math:`d_i=\sum_j A_{ij}`
       —— 节点中心性（度中心性，归一化到均值 1），作用为按节点重要性缩放。

    与原论文的对应关系 / 实现选择
    -----------------------------

    * 原文把 Nexus Fusion 描述为"融合 spatial / route / neighbor / centrality
      四类电极间关系"。本实现把这四类关系**严格实现为作用在电极轴上的
      :math:`N\times N`（或对角）矩阵算子**，与"用四个 ``nn.Linear`` 作用在特征轴上"
      本质不同——后者根本不含电极间的结构信息，本文件明确禁止那种做法。
    * ``[实现选择]`` 原文未给出 route 关系的精确算子形式。本实现用**多跳扩散核**
      :math:`\sum_k \gamma^{k-1}\tilde A^k`（:math:`K=3`，:math:`\gamma=0.5`）作为
      最短路可达性的可微代理。这样内部邻接 :math:`A` 可学习时整条路径仍可回传梯度；
      若外部通过 ``relations=`` 注入 Agent C 用 Floyd–Warshall 算出的 route 矩阵，
      则直接使用该固定矩阵（此时与 SPEC §2 的定义一致）。
    * ``[实现选择]`` 原文未说明四种关系如何合并。本实现用**可学习 softmax 权重
      :math:`\alpha` + 残差与全局缩放 :math:`\beta`**（:math:`\beta` 初始化为 1）。
      残差保证 :math:`\beta\to 0` 时退化为恒等映射，训练早期不破坏原始信号。
    * ``[实现选择]`` 原文未说明邻接矩阵是先验给定还是学习得到。默认
      ``learn_adjacency=True``：用无约束参数 :math:`W` 的对称化 softplus
      :math:`A=\mathrm{softplus}\big(\frac{W+W^\top}{2}\big)\odot(\mathbf{1}\mathbf{1}^\top-I)`
      作为邻接，参数量 :math:`N(N-1)/2`（对 22 通道即 231）。
      给了 ``relations=`` 时自动切换为固定 buffer，参数量只剩 :math:`R+1`。

    Parameters
    ----------
    n_channels : int
        电极数 :math:`N`。
    relations : dict, optional
        外部关系字典（键取自 ``{"spatial","route","neighbor","centrality"}``）。
        给定时使用固定 buffer；为 ``None`` 时内部学习邻接并导出四种关系。
    relation_subset : sequence of str, optional
        只启用其中一部分关系（消融用）。
    n_hops : int
        route 关系的最大跳数 :math:`K`。
    hop_decay : float
        route 关系的衰减 :math:`\gamma`。
    top_k : int
        neighbor 关系保留的邻居数。
    """

    def __init__(self, n_channels: int,
                 relations: Optional[Dict[str, np.ndarray]] = None,
                 relation_subset: Optional[Sequence[str]] = None,
                 n_hops: int = 3, hop_decay: float = 0.5, top_k: int = 6) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_hops = int(n_hops)
        self.hop_decay = float(hop_decay)
        self.top_k = int(min(top_k, max(1, n_channels - 1)))
        self.fixed = relations is not None

        if self.fixed:
            ops = relations_to_operators(relations, self.n_channels, relation_subset)
            self.relation_names: List[str] = list(ops)
            for name, M in ops.items():
                self.register_buffer("op_%s" % name, torch.as_tensor(M, dtype=torch.float32))
            self.learned = None
        else:
            names = [k for k in RELATION_KEYS
                     if relation_subset is None or k in set(relation_subset)]
            if not names:
                raise ValueError("relation_subset 为空；可选 %s" % RELATION_KEYS)
            self.relation_names = names
            self.learned = LearnedNexusOperators(self.n_channels, names, n_hops=n_hops,
                                                 hop_decay=hop_decay, top_k=top_k)

        self.alpha_logit = nn.Parameter(torch.zeros(len(self.relation_names)))
        self.beta = nn.Parameter(torch.ones(1))
        self._macs_extra = 0

    def operators(self) -> "Dict[str, torch.Tensor]":
        """当前的四种关系算子 ``{name: (N,N)}``（固定 buffer，或按可学习邻接现算）。"""
        if self.fixed:
            return {n: getattr(self, "op_%s" % n) for n in self.relation_names}
        return self.learned()

    # ---------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, C, N, T)``（节点轴为倒数第二轴）-> 同形状。"""
        ops = self.operators()
        alpha = torch.softmax(self.alpha_logit, dim=0)
        acc = torch.zeros_like(x)
        for i, name in enumerate(self.relation_names):
            acc = acc + alpha[i] * node_mix(ops[name], x)
        # 每个关系一次 (N,N)x(N,T) 乘法：N*N*T MACs（乘以 batch 外的通道数）
        n_elem = int(np.prod(x.shape[:-2])) if x.dim() > 2 else 1
        self._macs_extra = len(self.relation_names) * n_elem * self.n_channels ** 2 * x.shape[-1]
        return x + self.beta * acc

    def relation_weights(self) -> torch.Tensor:
        """当前 :math:`\\alpha`（供可解释性可视化）。"""
        return torch.softmax(self.alpha_logit.detach(), dim=0)


@register_model("nexusnet_original")
class NexusNetOriginal(BaseMIModel):
    r"""原版 NexusNet 复现：Nexus Fusion → 空间卷积 → 深度卷积 → 逐点卷积。

    ``input_kind = "raw"``，输入 ``(B, N, T)``。

    模块与公式（逐条对应原论文描述）
    --------------------------------

    记输入 :math:`X\in\mathbb{R}^{B\times N\times T}`，先扩一个特征轴
    :math:`X\to\mathbb{R}^{B\times 1\times N\times T}`。

    **(1) 输入归一化.** :math:`X_0=\mathrm{BN}_{2d}(X)`。
    ``[实现选择]`` 原文未明确是否对输入做归一化；这里加一层单通道 BatchNorm，
    对跨会话幅度漂移更稳，且只增加 2 个参数。

    **(2) Nexus Fusion.** 见 :class:`NexusFusion`：

    .. math::
        X_1 = X_0 + \beta\sum_{r\in\{\mathrm{sp},\mathrm{rt},\mathrm{nb},\mathrm{ct}\}}
              \alpha_r\, (M_r \ast X_0),

    其中 :math:`(M\ast X)[b,c,i,t]=\sum_j M_{ij}X[b,c,j,t]`——**关系是电极轴上的
    矩阵算子**，不是特征轴上的全连接层。

    **(3) 空间卷积.** 逐电极全覆盖卷积核 :math:`(N,1)`，把 :math:`N` 个电极压成
    :math:`F_1` 个空间滤波器输出（等价于 :math:`F_1` 组 CSP 式空间滤波）：

    .. math::
        X_2 = \mathrm{ELU}\big(\mathrm{BN}(\mathrm{Conv2d}_{(N,1)}^{1\to F_1}(X_1))\big)
        \in\mathbb{R}^{B\times F_1\times 1\times T},
        \qquad X_2' = \mathrm{AvgPool}_{p_1}(X_2).

    ``[实现选择]`` 原文的模块顺序写作"空间卷积 → 深度卷积 → 逐点卷积"，因此这里
    **不**在空间卷积之前加 EEGNet 式的时间卷积；空间滤波直接作用在（已由 Nexus
    Fusion 重组的）原始波形上。若原文实际先做时间卷积，本复现在这一点上偏离，
    影响是参数量少了一层时间卷积（约 :math:`F_1\times k_t` 个参数）。

    **(4) 深度卷积（时间）.** 深度可分离卷积的 depthwise 部分，每个空间滤波器独立
    学习 :math:`D` 个时间核，等长填充：

    .. math::
        X_3 = \mathrm{ELU}\big(\mathrm{BN}(\mathrm{DWConv1d}_{k_t}^{F_1\to F_1 D}(X_2'))\big),
        \qquad X_3' = \mathrm{AvgPool}_{p_2}(X_3).

    **(5) 逐点卷积.** :math:`1\times 1` 卷积做跨滤波器特征混合：

    .. math::
        X_4 = \mathrm{ELU}\big(\mathrm{BN}(\mathrm{Conv1d}_{1}^{F_1D\to F_2}(X_3'))\big).

    **(6) 读出.** 自适应平均池化到长度 :math:`P`，Dropout，线性分类器：

    .. math::
        \mathrm{logits} = W\,\mathrm{vec}\big(\mathrm{AdaptiveAvgPool}_P(X_4)\big) + b,
        \quad W\in\mathbb{R}^{K\times F_2 P}.

    参数量核算（默认 :math:`N=22, K=4, F_1=8, D=2, F_2=16, k_t=64, P=8`）
    ----------------------------------------------------------------------

    =========================  ==========================================
    模块                        参数量
    =========================  ==========================================
    输入 BN                     2
    Nexus 邻接                  484（``nexus.learned.adj_raw``，
                               :math:`N\times N` 存储；有效自由度
                               :math:`N(N-1)/2=231`，因对称化 + 去自环）
    Nexus :math:`\alpha,\beta`  5
    空间卷积 :math:`(N,1)`      :math:`F_1 N = 176`
    BN                          16
    深度卷积                     :math:`F_1 D k_t = 1024`
    BN                          32
    逐点卷积                     :math:`F_1 D F_2 = 256`
    BN                          32
    线性分类器                   :math:`K(F_2 P + 1) = 516`
    =========================  ==========================================

    **实测参数量**（本仓库 ``./.venv/bin/python``，:math:`N=22,K=4,T=1000`，默认超参）：

    * ``learn_adjacency=True``（``relations=None``，内部学习邻接）：**2543**
    * 外部注入固定关系（``relations=`` 由训练折 :math:`A_0` 导出）：**2059**

    原文报告约 **3.44K**。差异来源（如实说明，**未做任何凑数调整**）：

    * 本复现没有在空间卷积之前放时间卷积（见 (3) 的 ``[实现选择]``）；
    * 原文可能使用更大的 :math:`F_2` 或更长的读出长度 :math:`P`；
    * 原文可能把关系矩阵参数化得更重（例如每种关系一套独立可学习邻接，
      那将是 :math:`4\times 484`，会把总量推到 4K 量级以上）。

    FLOPs（MACs）实测与差异
    -----------------------

    :func:`src.training.engine.estimate_flops` 在 ``(22, 1000)`` 输入下实测
    **约 2.38M MACs**，分项：

    * Nexus Fusion 的关系算子 :math:`R\cdot N^2\cdot T = 4\times 484\times 1000
      \approx 1.94\mathrm{M}` —— **占 81%**，是主导项；
    * 深度卷积 :math:`\approx 0.26\mathrm{M}`；空间卷积 :math:`\approx 0.18\mathrm{M}`；
      其余 < 0.01M。

    原文报告约 **0.88M FLOPs**。诚实的差异分析：

    * 本复现把四种关系作用在**全时间分辨率**的电极-时间特征上
      （:math:`T=1000`），这是"关系必须真正作用于电极-时间特征"这一要求的直接代价。
      若原文在时间下采样之后才做 Nexus Fusion（例如先池化到 :math:`T/4`），
      这一项会降到 0.48M，总量就落到 0.9M 量级——这很可能是差异的主要来源，
      但原文描述不足以确认，故**不做改动**，只在此处记录该假设。
    * MACs 与 FLOPs 的口径本身有 2 倍差异（1 MAC = 1 乘 + 1 加）。本仓库统一报告
      **MACs**，论文效率表必须注明口径。

    实测参数量与 MACs 由 ``tests/test_models.py::test_nexusnet_budget`` 打印，
    并只断言参数量落在 1K~15K 这一"轻量级"区间，**不断言**等于 3.44K / 0.88M。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 F1: int = 8, D: int = 2, F2: int = 16,
                 kernel_time: int = 64, pool1: int = 4, pool2: int = 8,
                 readout_len: int = 8, dropout: float = 0.25,
                 relations: Optional[Dict[str, np.ndarray]] = None,
                 relation_subset: Optional[Sequence[str]] = None,
                 learn_adjacency: bool = True,
                 n_hops: int = 3, hop_decay: float = 0.5, top_k: int = 6,
                 **kw) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_classes = int(n_classes)
        self.n_times = int(n_times)
        self.F1, self.D, self.F2 = int(F1), int(D), int(F2)
        self.readout_len = int(readout_len)

        self.in_bn = nn.BatchNorm2d(1)
        # relations 显式给出时用固定 buffer；否则按 learn_adjacency 决定
        # 是学邻接（默认）还是退回 default_relations 的固定回退关系
        if relations is None and not learn_adjacency:
            from src.models import default_relations
            relations = default_relations(self.n_channels)
        self.nexus = NexusFusion(
            self.n_channels,
            relations=relations if learn_adjacency is False or relations is not None else None,
            relation_subset=relation_subset,
            n_hops=n_hops, hop_decay=hop_decay, top_k=top_k,
        )
        # (3) 空间卷积
        self.spatial = nn.Conv2d(1, self.F1, (self.n_channels, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(self.F1)
        self.pool1 = nn.AvgPool1d(int(pool1))
        # (4) 深度卷积
        pad = (int(kernel_time) - 1) // 2
        self.depthwise = nn.Conv1d(self.F1, self.F1 * self.D, int(kernel_time),
                                   padding=pad, groups=self.F1, bias=False)
        self.bn2 = nn.BatchNorm1d(self.F1 * self.D)
        self.pool2 = nn.AvgPool1d(int(pool2))
        # (5) 逐点卷积
        self.pointwise = nn.Conv1d(self.F1 * self.D, self.F2, 1, bias=False)
        self.bn3 = nn.BatchNorm1d(self.F2)
        # (6) 读出
        self.readout = nn.AdaptiveAvgPool1d(self.readout_len)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.F2 * self.readout_len, self.n_classes)
        self.act = nn.ELU()

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        if x.dim() == 4 and x.shape[1] == 1:
            x = x[:, 0]
        if x.dim() != 3:
            raise ValueError("NexusNetOriginal 期望 (B,N,T)，收到 %s" % (tuple(x.shape),))
        h = self.in_bn(x.unsqueeze(1))                     # (B,1,N,T)
        h = self.nexus(h)                                  # (B,1,N,T)
        h = self.act(self.bn1(self.spatial(h)))            # (B,F1,1,T)
        h = self.pool1(h.squeeze(2))                       # (B,F1,T/p1)
        h = self.act(self.bn2(self.depthwise(h)))
        h = self.pool2(h)
        h = self.act(self.bn3(self.pointwise(h)))          # (B,F2,T')
        z = self.readout(h).flatten(1)                     # (B,F2*P)
        logits = self.classifier(self.drop(z))
        return {"logits": logits, "z": z}
