r"""深度 EEG 基线：EEGNet / ShallowConvNet / FBCNet / ATCNet / EEG Conformer。

统一遵守 :class:`src.models.BaseMIModel` 契约。每个类的 docstring 注明原论文出处与
本实现的取舍；为适配本任务（4 类 / 22 通道 / ~1000 采样点 / 每被试数百试次）
规模有缩减的地方都会明确写出。

⚠️ 范围说明：``ATCNet`` 与 ``EEGConformer`` 原本就含注意力 / Transformer 编码器，
它们是**基线**，照原论文实现即可。PAPER_BRIEF §7 第 9 条"本篇无 Transformer /
注意力"约束的是 **RibNex-MI 主体**（``src/models/ribnex_mi.py``），不是基线。

⚠️ 本文件不含任何"参考准确率"数字——基线性能一律由实验脚本实测。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import BaseMIModel, register_model

__all__ = ["EEGNet", "ShallowConvNet", "FBCNet", "ATCNet", "EEGConformer"]


def _same_pad_1d(kernel: int, dilation: int = 1) -> int:
    return ((kernel - 1) * dilation) // 2


class _Constrain:
    """带最大范数约束的层的辅助函数（EEGNet 原文用 max-norm 约束卷积核与全连接）。

    ``dim`` 给出**求范数的轴**（可以是 int 或 tuple），其余轴逐位保持独立约束。
    """

    @staticmethod
    def clip_(weight: torch.Tensor, max_norm: float, dim=0) -> None:
        with torch.no_grad():
            norm = weight.norm(2, dim=dim, keepdim=True).clamp_min(1e-8)
            desired = norm.clamp(max=max_norm)
            weight.mul_(desired / norm)


# ====================================================================== EEGNet
@register_model("eegnet")
class EEGNet(BaseMIModel):
    r"""EEGNet（Lawhern et al., *J. Neural Eng.* 2018）。

    ``input_kind = "raw"``，输入 ``(B, N, T)``。

    结构（EEGNet-8,2）：

    .. math::
        \begin{aligned}
        &\text{Block1: } \mathrm{Conv2d}_{(1,k_1)}^{1\to F_1}
          \to \mathrm{BN} \to \mathrm{DWConv2d}_{(N,1)}^{F_1\to F_1 D}
          \to \mathrm{BN} \to \mathrm{ELU} \to \mathrm{AvgPool}_{(1,4)} \to \mathrm{Drop}\\
        &\text{Block2: } \mathrm{SeparableConv2d}_{(1,k_2)}^{F_1D\to F_2}
          \to \mathrm{BN} \to \mathrm{ELU} \to \mathrm{AvgPool}_{(1,8)} \to \mathrm{Drop}\\
        &\text{Head: } \mathrm{Linear}(F_2\lfloor T/32\rfloor \to K)
        \end{aligned}

    实现取舍
    --------

    * :math:`k_1` 原文取"半个采样率"。这里默认 ``kernel_1=64``（250 Hz 下即 0.25 s），
      构造时可通过 ``kernel_1=int(sfreq//2)`` 改成原文设定。
    * 原文对 depthwise 空间卷积用 max-norm 1、对分类层用 max-norm 0.25 约束。
      本实现提供 :meth:`apply_max_norm`，由训练引擎在每步优化后调用
      （引擎通过 ``hasattr(model, "apply_max_norm")`` 检测）。
    * 时间轴用**等长填充**而不是原文的 ``padding="same"`` 手写实现，效果等价。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 F1: int = 8, D: int = 2, F2: Optional[int] = None,
                 kernel_1: int = 64, kernel_2: int = 16, dropout: float = 0.25,
                 **kw) -> None:
        super().__init__()
        F2 = F1 * D if F2 is None else int(F2)
        self.n_channels, self.n_classes, self.n_times = int(n_channels), int(n_classes), int(n_times)
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_1), padding=(0, _same_pad_1d(kernel_1)),
                               bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, kernel_2), groups=F1 * D,
                                padding=(0, _same_pad_1d(kernel_2)), bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        self.feat_dim = F2 * max(1, (self.n_times // 32))
        self.classifier = nn.Linear(self.feat_dim, self.n_classes)

    def apply_max_norm(self) -> None:
        """EEGNet 原文的 max-norm 约束（空间卷积核 1.0、分类层行 0.25）。"""
        _Constrain.clip_(self.depthwise.weight, 1.0, dim=(1, 2, 3))
        _Constrain.clip_(self.classifier.weight, 0.25, dim=1)

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.bn1(self.conv1(x))
        h = self.drop1(self.pool1(F.elu(self.bn2(self.depthwise(h)))))
        h = self.drop2(self.pool2(F.elu(self.bn3(self.sep_pw(self.sep_dw(h))))))
        z = h.flatten(1)
        return {"logits": self.classifier(z), "z": z}


# ====================================================================== ShallowConvNet
@register_model("shallow_convnet")
class ShallowConvNet(BaseMIModel):
    r"""ShallowConvNet（Schirrmeister et al., *Hum. Brain Mapp.* 2017）。

    ``input_kind = "raw"``。FBCSP 的"可微版本"：时间卷积 → 空间卷积 → 平方 →
    平均池化 → 对数 → 线性。

    .. math::
        h = \log\Big(\mathrm{AvgPool}_{p}\big[(W_s \ast W_t \ast x)^2\big] + \epsilon\Big)

    平方-池化-对数正是频带功率（log band power）的可微近似，与 CSP 的对数方差特征对应。

    实现取舍
    --------

    * 原文时间核 25 点、空间核覆盖全部电极、池化 75 步长 15（250 Hz）。本实现保留
      这些默认值。
    * 原文用 ``SafeLog``（先 clamp 再取 log）避免数值问题，本实现用
      ``clamp_min(eps)``，``eps=1e-6``。
    * 原文对分类层用 max-norm 0.5，本实现同样通过 :meth:`apply_max_norm` 提供。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 n_filters_time: int = 40, n_filters_spat: int = 40,
                 kernel_time: int = 25, pool_size: int = 75, pool_stride: int = 15,
                 dropout: float = 0.5, eps: float = 1e-6, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes, self.n_times = int(n_channels), int(n_classes), int(n_times)
        self.eps = float(eps)
        self.conv_time = nn.Conv2d(1, n_filters_time, (1, kernel_time), bias=False)
        self.conv_spat = nn.Conv2d(n_filters_time, n_filters_spat, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters_spat)
        self.pool = nn.AvgPool2d((1, pool_size), stride=(1, pool_stride))
        self.drop = nn.Dropout(dropout)
        t_out = (self.n_times - kernel_time + 1)
        t_out = max(1, (t_out - pool_size) // pool_stride + 1)
        self.feat_dim = n_filters_spat * t_out
        self.classifier = nn.Linear(self.feat_dim, self.n_classes)

    def apply_max_norm(self) -> None:
        _Constrain.clip_(self.classifier.weight, 0.5, dim=1)

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.bn(self.conv_spat(self.conv_time(x)))
        h = torch.log(self.pool(h * h).clamp_min(self.eps))
        z = self.drop(h).flatten(1)
        return {"logits": self.classifier(z), "z": z}


# ====================================================================== FBCNet
@register_model("fbcnet")
class FBCNet(BaseMIModel):
    r"""FBCNet（Mane et al., 2021, arXiv:2104.01233）。

    ``input_kind = "bands"``，输入 ``(B, Nb, N, T)``——**多频带**输入是 FBCNet 的关键，
    因此它直接消费 :func:`src.preprocessing.filtering.bandpass_filter_bank` 的输出。

    结构：

    1. **逐频带空间卷积**（Spatial Convolution Block）：对每个频带用 :math:`m` 个
       covering 全部电极的空间滤波器，分组卷积保证频带间不混合：

       .. math:: u^{(b)} = W_s^{(b)} x^{(b)},\quad W_s^{(b)}\in\mathbb{R}^{m\times N}

    2. **Variance Layer**（时间变差层）：把时间轴切成 :math:`n_s` 段，每段取对数方差

       .. math:: v^{(b)}_{j,s} = \log\Big(\frac{1}{|\mathcal{T}_s|}
                 \sum_{t\in\mathcal{T}_s} \big(u^{(b)}_{j,t}-\bar u\big)^2 + \epsilon\Big)

    3. 展平 → BN → Dropout → 线性分类器。

    实现取舍
    --------

    * 原文的 Variance Layer 用 ``LogVarLayer``；本实现等价地用 ``unfold`` 分段后
      算逐段方差再取对数（``clamp_min(eps)`` 保数值稳定）。
    * 原文 :math:`m=32`；本实现默认 ``n_spatial=16`` 以配合本任务较小的训练集
      （在 docstring 里显式记下这一缩减）。
    * 原文频带为 9 个 4 Hz 带（4–40 Hz）；本仓库统一用
      ``src.preprocessing.filtering.DEFAULT_BANDS`` 的 4 个带（8–30 Hz），
      因此 FBCNet 的频带数比原文少——这属于**全仓统一预处理**带来的差异，
      在论文实现细节里必须写明。
    """

    input_kind = "bands"

    def __init__(self, n_channels: int, n_classes: int, n_bands: int = 4,
                 n_times: int = 1000, n_spatial: int = 16, n_segments: int = 4,
                 dropout: float = 0.5, eps: float = 1e-4, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes = int(n_channels), int(n_classes)
        self.n_bands, self.n_times = int(n_bands), int(n_times)
        self.n_spatial, self.n_segments = int(n_spatial), int(n_segments)
        self.eps = float(eps)
        self.spatial = nn.Conv2d(self.n_bands, self.n_bands * self.n_spatial,
                                 (self.n_channels, 1), groups=self.n_bands, bias=False)
        self.bn_spat = nn.BatchNorm2d(self.n_bands * self.n_spatial)
        self.feat_dim = self.n_bands * self.n_spatial * self.n_segments
        self.bn_feat = nn.BatchNorm1d(self.feat_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feat_dim, self.n_classes)

    def _log_var(self, u: torch.Tensor) -> torch.Tensor:
        """``u``: ``(B, C, T)`` -> ``(B, C, n_segments)`` 逐段对数方差。"""
        B, C, T = u.shape
        seg = max(1, T // self.n_segments)
        u = u[..., : seg * self.n_segments].reshape(B, C, self.n_segments, seg)
        return torch.log(u.var(dim=-1, unbiased=False).clamp_min(self.eps))

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        if x.dim() != 4:
            raise ValueError("FBCNet 期望 (B,Nb,N,T)，收到 %s" % (tuple(x.shape),))
        h = self.bn_spat(self.spatial(x)).squeeze(2)       # (B, Nb*m, T)
        z = self._log_var(h).flatten(1)                    # (B, Nb*m*n_seg)
        z = self.drop(self.bn_feat(z))
        return {"logits": self.classifier(z), "z": z}


# ====================================================================== ATCNet
class _TCNBlock(nn.Module):
    """ATCNet 的因果 TCN 残差块（膨胀因果卷积 + 权重归一化 + 残差）。"""

    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.c1 = nn.Conv1d(ch, ch, kernel, dilation=dilation)
        self.c2 = nn.Conv1d(ch, ch, kernel, dilation=dilation)
        self.b1, self.b2 = nn.BatchNorm1d(ch), nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.elu(self.b1(self.c1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.elu(self.b2(self.c2(F.pad(h, (self.pad, 0))))))
        return F.elu(h + x)


@register_model("atcnet")
class ATCNet(BaseMIModel):
    r"""ATCNet（Altaheri et al., *IEEE Trans. Ind. Inform.* 2023）。

    ``input_kind = "raw"``。三段式：**卷积块**（EEGNet 式）→ **注意力块**（多头自注意力）
    → **时间卷积块**（因果 TCN），并用**滑动窗口**在时间轴上取多个窗，各窗预测求和。

    .. math::
        \begin{aligned}
        &U = \mathrm{ConvBlock}(x) \in \mathbb{R}^{B\times F_2\times T'}\\
        &\text{对第 } w \text{ 个窗 } U_w:\quad
          A_w = U_w + \mathrm{MHA}(U_w, U_w, U_w),\quad
          V_w = \mathrm{TCN}(A_w)\\
        &\mathrm{logits} = \sum_{w=1}^{n_w} W_w\, V_w[:, :, -1]
        \end{aligned}

    实现取舍
    --------

    * 原文注意力块用 Multi-Head Self-Attention（MHA），本实现直接用
      ``nn.MultiheadAttention``（``batch_first=True``）。**注意力在此处是基线原设计**。
    * 原文 5 个滑动窗；本实现默认 ``n_windows_att=5``，窗长按 :math:`T'` 自动推导。
    * 原文每个窗有独立的 TCN 与分类头。本实现让所有窗**共享** TCN（减少参数、
      在小样本上更稳），但每个窗有独立的线性分类头——这是明确的缩减，写在此处。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 F1: int = 16, D: int = 2, F2: Optional[int] = None,
                 kernel_1: int = 64, pool_1: int = 8, pool_2: int = 7,
                 n_windows_att: int = 5, n_heads: int = 2,
                 tcn_kernel: int = 4, tcn_depth: int = 2,
                 dropout: float = 0.3, **kw) -> None:
        super().__init__()
        F2 = F1 * D if F2 is None else int(F2)
        self.n_channels, self.n_classes, self.n_times = int(n_channels), int(n_classes), int(n_times)
        self.F2 = F2
        # --- 卷积块（EEGNet 式）
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_1), padding=(0, _same_pad_1d(kernel_1)),
                               bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.dw = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, pool_1))
        self.conv2 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, _same_pad_1d(16)), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, pool_2))
        self.drop = nn.Dropout(dropout)
        # --- 注意力块
        self.attn = nn.MultiheadAttention(F2, n_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(F2)
        # --- TCN（各窗共享）
        self.tcn = nn.Sequential(*[
            _TCNBlock(F2, tcn_kernel, 2 ** i, dropout) for i in range(int(tcn_depth))
        ])
        self.n_windows_att = int(n_windows_att)
        self.heads = nn.ModuleList([nn.Linear(F2, n_classes)
                                    for _ in range(self.n_windows_att)])

    def _conv_block(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn1(self.conv1(x))
        h = self.pool1(F.elu(self.bn2(self.dw(h))))
        h = self.drop(h)
        h = self.pool2(F.elu(self.bn3(self.conv2(h))))
        return self.drop(h).squeeze(2)                     # (B, F2, T')

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        u = self._conv_block(x)                            # (B,F2,T')
        T = u.shape[-1]
        n_w = max(1, min(self.n_windows_att, T))
        win = T - n_w + 1
        logits = 0.0
        zs: List[torch.Tensor] = []
        for w in range(n_w):
            uw = u[..., w:w + win].transpose(1, 2)         # (B, win, F2)
            a, _ = self.attn(uw, uw, uw, need_weights=False)
            aw = self.attn_norm(uw + a).transpose(1, 2)    # (B,F2,win)
            v = self.tcn(aw)[..., -1]                      # (B,F2) 因果读出
            zs.append(v)
            logits = logits + self.heads[w](v)
        return {"logits": logits, "z": torch.stack(zs, dim=1).mean(dim=1)}


# ====================================================================== EEG Conformer
@register_model("eeg_conformer")
class EEGConformer(BaseMIModel):
    r"""EEG Conformer（Song et al., *IEEE Trans. Neural Syst. Rehabil. Eng.* 2023）。

    ``input_kind = "raw"``。卷积 patch embedding（时间卷积 + 空间卷积 + 平均池化）
    产生 token 序列，再过若干层 Transformer 编码器，最后 MLP 分类。

    .. math::
        \begin{aligned}
        &E = \mathrm{PatchEmbed}(x)\in\mathbb{R}^{B\times L\times d_e}\\
        &Z^{(l)} = \mathrm{TransformerEncoderLayer}(Z^{(l-1)}),\quad Z^{(0)}=E\\
        &\mathrm{logits} = \mathrm{MLP}\big(\mathrm{vec}(Z^{(L)})\big)
        \end{aligned}

    实现取舍
    --------

    * patch embedding 与原文一致：``Conv2d(1,d_e,(1,25))`` → ``Conv2d(d_e,d_e,(N,1))``
      → BN → ELU → ``AvgPool2d((1,75),stride=(1,15))``。
    * Transformer 部分直接用 ``nn.TransformerEncoder``（``batch_first=True``,
      ``norm_first=False``, GELU），层数默认 ``depth=2``（原文 6 层）。
      **这是明确的缩减**：本任务每被试仅数百试次，6 层容易过拟合且耗时。
    * 原文分类头是两层 MLP + 展平全部 token；本实现保留展平 + 两层 MLP，
      隐层 ``mlp_hidden=64``（原文 256），同样是为小样本缩减。
    * **注意力/Transformer 在此处是基线原设计**，不受"RibNex-MI 主体无 Transformer"
      的约束。
    """

    input_kind = "raw"

    def __init__(self, n_channels: int, n_classes: int, n_times: int = 1000,
                 d_embed: int = 40, depth: int = 2, n_heads: int = 4,
                 ff_dim: int = 80, kernel_time: int = 25,
                 pool_size: int = 75, pool_stride: int = 15,
                 mlp_hidden: int = 64, dropout: float = 0.3, **kw) -> None:
        super().__init__()
        self.n_channels, self.n_classes, self.n_times = int(n_channels), int(n_classes), int(n_times)
        self.d_embed = int(d_embed)
        self.conv_time = nn.Conv2d(1, d_embed, (1, kernel_time), bias=False)
        self.conv_spat = nn.Conv2d(d_embed, d_embed, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(d_embed)
        self.pool = nn.AvgPool2d((1, pool_size), stride=(1, pool_stride))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_embed, n_heads, dim_feedforward=ff_dim,
                                           dropout=dropout, activation="gelu",
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(depth))
        t_out = self.n_times - kernel_time + 1
        self.n_tokens = max(1, (t_out - pool_size) // pool_stride + 1)
        self.mlp = nn.Sequential(
            nn.Linear(self.n_tokens * d_embed, mlp_hidden), nn.ELU(),
            nn.Dropout(dropout), nn.Linear(mlp_hidden, n_classes),
        )

    def forward(self, x: torch.Tensor, **kw) -> Dict[str, torch.Tensor]:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = F.elu(self.bn(self.conv_spat(self.conv_time(x))))
        h = self.drop(self.pool(h)).squeeze(2)             # (B, d_e, L)
        tokens = h.transpose(1, 2)                         # (B, L, d_e)
        z = self.encoder(tokens)
        flat = z.flatten(1)
        return {"logits": self.mlp(flat), "z": z.mean(dim=1)}
