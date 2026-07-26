r"""命令截面头（Command Section Head）与两个结构正则损失。

几何语义
--------

按 ``PAPER_BRIEF.md`` §2，不同运动想象命令 :math:`c` 在共享底空间
:math:`\mathcal{B}=(V,E,A_0)` 上形成不同的**全局截面** :math:`s_c:\mathcal{B}\to\mathcal{E}`。
在离散实现里，一个截面被参数化为一个**命令原型** :math:`p_c\in\mathbb{R}^{d}`
（试次表示空间中的一个点），分类即"判断本试次的全局状态更接近哪一个截面"：

.. math::
    \mathrm{logit}_c(z) \;=\; -\frac{d(z, p_c)}{\tau},
    \qquad \tau = \exp(\log\tau) > 0 .

温度 :math:`\tau` 用 :math:`\log\tau` 参数化以保证正性（``learnable_tau=True`` 时可学习）。

⚠️ 诚实边界（PAPER_BRIEF §2 末段）：这是**离散、有限维**的类比结构。原型头并不构造
严格意义上的主丛联络或光滑截面；它只是"每个命令一个全局状态代表元"的最小实现。

两个正则项
----------

* :math:`\mathcal{L}_{\mathrm{proto}}`（:func:`prototype_loss`）：让同类试次表示靠近
  对应命令原型（可选带类间间隔项）。
* :math:`\mathcal{L}_{\mathrm{base}}`（:func:`base_stability_loss`）：约束**共享底空间**
  在不同命令间保持稳定——即不同命令下的节点嵌入 :math:`H` 不应把底空间结构本身
  改写掉，命令间的差异应体现在截面（全局状态）而不是底空间几何上。

总损失（对应 PAPER_BRIEF §2）：

.. math::
    \mathcal{L} = \mathcal{L}_{\mathrm{CE}}
                + \lambda_1 \mathcal{L}_{\mathrm{proto}}
                + \lambda_2 \mathcal{L}_{\mathrm{base}} .
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "CommandSectionHead",
    "prototype_loss",
    "base_stability_loss",
    "pairwise_distance",
]

_METRICS = ("euclidean", "sqeuclidean", "cosine")


def pairwise_distance(z: torch.Tensor, p: torch.Tensor, metric: str = "euclidean",
                      eps: float = 1e-8) -> torch.Tensor:
    r"""试次表示与原型之间的距离矩阵，``(B,d) x (K,d) -> (B,K)``。

    * ``"sqeuclidean"``: :math:`d(z,p)=\lVert z-p\rVert_2^2 / d`（按维度归一，
      避免 :math:`d` 变化时温度需要重新调）
    * ``"euclidean"``: :math:`d(z,p)=\lVert z-p\rVert_2/\sqrt{d}`
    * ``"cosine"``: :math:`d(z,p)=1-\cos(z,p)\in[0,2]`
    """
    if metric not in _METRICS:
        raise ValueError("metric 只能是 %s，收到 %r" % (list(_METRICS), metric))
    d = z.shape[-1]
    if metric == "cosine":
        zn = F.normalize(z, dim=-1, eps=eps)
        pn = F.normalize(p, dim=-1, eps=eps)
        return 1.0 - zn @ pn.t()
    sq = (z * z).sum(dim=-1, keepdim=True) - 2.0 * (z @ p.t()) + (p * p).sum(dim=-1)[None, :]
    sq = sq.clamp_min(0.0)
    if metric == "sqeuclidean":
        return sq / float(d)
    return torch.sqrt(sq + eps) / float(d) ** 0.5


class CommandSectionHead(nn.Module):
    r"""命令截面原型头：``z (B,d) -> {"logits": (B,K), "proto_dist": (B,K)}``。

    .. math::
        \mathrm{logits} = -\,\frac{d(z, p_c)}{\tau},\qquad \tau=\exp(\log\tau)

    原型 :math:`P\in\mathbb{R}^{K\times d}` 是可学习参数，初始化为
    :math:`\mathcal{N}(0, (1/\sqrt{d})^2)`（与线性层同量级，避免初期 logits 饱和）。

    Parameters
    ----------
    dim : int
        试次表示维度 :math:`d`。
    n_classes : int
        命令数 :math:`K`。
    tau : float
        初始温度（必须 > 0）。
    metric : str
        ``"euclidean"`` / ``"sqeuclidean"`` / ``"cosine"``。
    learnable_tau : bool
        ``True`` 时 :math:`\log\tau` 参与优化；``False`` 时作为 buffer 固定。

    Notes
    -----
    与普通 ``nn.Linear`` 头的区别：本头**没有偏置项**，且 logits 完全由"到各截面的
    距离"决定，因此 H3 的消融（``use_section_head=False``）就是把它换成
    ``nn.Linear(d, K)``。
    """

    def __init__(self, dim: int, n_classes: int, tau: float = 1.0,
                 metric: str = "euclidean", learnable_tau: bool = True) -> None:
        super().__init__()
        if tau <= 0:
            raise ValueError("tau 必须 > 0，收到 %r" % tau)
        if metric not in _METRICS:
            raise ValueError("metric 只能是 %s，收到 %r" % (list(_METRICS), metric))
        self.dim = int(dim)
        self.n_classes = int(n_classes)
        self.metric = metric
        self._prototypes = nn.Parameter(torch.randn(n_classes, dim) / float(dim) ** 0.5)
        log_tau = torch.log(torch.tensor(float(tau)))
        if learnable_tau:
            self.log_tau = nn.Parameter(log_tau)
        else:
            self.register_buffer("log_tau", log_tau)

    @property
    def prototypes(self) -> torch.Tensor:
        """命令原型矩阵 :math:`P\\in\\mathbb{R}^{K\\times d}`。"""
        return self._prototypes

    @property
    def tau(self) -> torch.Tensor:
        r""":math:`\tau=\exp(\log\tau) > 0`。"""
        return torch.exp(self.log_tau)

    def forward(self, z: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        dist = pairwise_distance(z, self._prototypes, self.metric)
        return {"logits": -dist / self.tau.clamp_min(1e-4), "proto_dist": dist}


# ====================================================================== 损失
def prototype_loss(z: torch.Tensor, y: torch.Tensor, prototypes: torch.Tensor,
                   metric: str = "sqeuclidean", margin: float = 0.0) -> torch.Tensor:
    r"""命令原型损失 :math:`\mathcal{L}_{\mathrm{proto}}`。

    吸引项让每个试次表示靠近**自己命令**的截面原型；可选的间隔项把它推离
    最近的**其他**命令原型：

    .. math::
        \mathcal{L}_{\mathrm{proto}}
        = \frac{1}{B}\sum_{i=1}^{B}\Big[\,
              d(z_i, p_{y_i})
            + \big[\,\gamma - \min_{c\neq y_i} d(z_i, p_c)\,\big]_{+}
          \Big]

    其中 :math:`[\cdot]_+=\max(\cdot,0)`，:math:`\gamma` = ``margin``；
    ``margin=0`` 时第二项恒为 0，退化为纯吸引（默认）。距离按
    :func:`pairwise_distance` 定义（默认 ``sqeuclidean``，已按 :math:`d` 归一）。

    Parameters
    ----------
    z : Tensor ``(B,d)``
    y : Tensor ``(B,)`` int64
    prototypes : Tensor ``(K,d)``
    """
    if z.dim() != 2:
        raise ValueError("z 应为 (B,d)，收到 %s" % (tuple(z.shape),))
    if prototypes.shape[-1] != z.shape[-1]:
        raise ValueError("原型维度 %d 与 z 维度 %d 不符"
                         % (prototypes.shape[-1], z.shape[-1]))
    y = y.long().view(-1)
    dist = pairwise_distance(z, prototypes, metric)                 # (B,K)
    own = dist.gather(1, y.view(-1, 1)).squeeze(1)                  # (B,)
    loss = own
    if margin > 0:
        masked = dist.clone()
        masked.scatter_(1, y.view(-1, 1), float("inf"))
        other = masked.min(dim=1).values
        loss = loss + F.relu(margin - other)
    return loss.mean()


def base_stability_loss(H: torch.Tensor, y: torch.Tensor, mode: str = "mean",
                        eps: float = 1e-8, **kw) -> torch.Tensor:
    r"""共享底空间稳定性损失 :math:`\mathcal{L}_{\mathrm{base}}`。

    **语义**：命令之间的差异应当体现在"全局截面"上，而**共享底空间**（节点嵌入
    所张成的结构）应在不同命令间保持稳定。若不同命令把底空间几何本身改写了，
    "共享底空间 + 命令截面"的分解就失去意义。

    记类条件节点嵌入均值

    .. math::
        \bar H_c = \frac{1}{|\mathcal{I}_c|}\sum_{i\in\mathcal{I}_c} H_i
        \;\in\;\mathbb{R}^{N\times d},\qquad
        \mathcal{I}_c=\{i: y_i=c\}.

    ``mode="mean"``（默认）——惩罚类条件节点嵌入均值之间的差异：

    .. math::
        \mathcal{L}_{\mathrm{base}}^{\mathrm{mean}}
        = \frac{2}{K'(K'-1)}\sum_{c<c'}
          \frac{\lVert \bar H_c - \bar H_{c'}\rVert_F^2}{N d}

    ``mode="graph"``——惩罚各命令的**节点关系图**偏离共享结构。对每个命令由
    :math:`\bar H_c` 构造余弦节点关系图
    :math:`G_c = \hat{\bar H_c}\hat{\bar H_c}^{\top}\in\mathbb{R}^{N\times N}`
    （:math:`\hat{\cdot}` 表示逐行 L2 归一化），共享结构取
    :math:`\bar G=\frac{1}{K'}\sum_c G_c`，则

    .. math::
        \mathcal{L}_{\mathrm{base}}^{\mathrm{graph}}
        = \frac{1}{K'}\sum_c \frac{\lVert G_c - \bar G\rVert_F^2}{N^2}

    ``mode="both"`` 为两项之和。:math:`K'` 是当前 batch 中**实际出现**的命令数；
    :math:`K'<2` 时（例如 batch 里只有一类）损失定义为 0。

    Parameters
    ----------
    H : Tensor ``(B,N,d)``
        节点嵌入。
    y : Tensor ``(B,)``
    mode : str
        ``"mean"`` / ``"graph"`` / ``"both"``。
    """
    if mode not in ("mean", "graph", "both"):
        raise ValueError("mode 只能是 'mean'/'graph'/'both'，收到 %r" % mode)
    if H.dim() != 3:
        raise ValueError("H 应为 (B,N,d)，收到 %s" % (tuple(H.shape),))
    y = y.long().view(-1)
    classes = torch.unique(y)
    if classes.numel() < 2:
        return torch.zeros((), dtype=H.dtype, device=H.device)
    means = torch.stack([H[y == c].mean(dim=0) for c in classes], dim=0)  # (K',N,d)
    Kp, N, d = means.shape

    total = torch.zeros((), dtype=H.dtype, device=H.device)
    if mode in ("mean", "both"):
        diff = means.unsqueeze(1) - means.unsqueeze(0)               # (K',K',N,d)
        sq = (diff * diff).sum(dim=(-1, -2)) / float(N * d)         # (K',K')
        iu = torch.triu_indices(Kp, Kp, offset=1, device=H.device)
        total = total + sq[iu[0], iu[1]].mean()
    if mode in ("graph", "both"):
        Mn = F.normalize(means, dim=-1, eps=eps)                    # (K',N,d)
        G = Mn @ Mn.transpose(1, 2)                                 # (K',N,N)
        Gbar = G.mean(dim=0, keepdim=True)
        total = total + ((G - Gbar) ** 2).sum(dim=(-1, -2)).div(float(N * N)).mean()
    return total
