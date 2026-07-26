r"""纤维编码器：把节点纤维 :math:`F\in\mathbb{R}^{B\times N\times S\times N}` 压成节点嵌入
:math:`H\in\mathbb{R}^{B\times N\times d}`。

数学设定
--------

按 ``SPEC.md`` §1，节点 :math:`v_n` 在试次 :math:`i` 的纤维是切空间矩阵的第 :math:`n` 行

.. math::
    t_{i,n}^{b,m} = T_i^{b,m}[n,:] \in \mathbb{R}^{N},\qquad
    F[i,n,s,:] = t_{i,n}^{b(s),m(s)},\quad s = b\cdot N_w + m .

因此 :math:`S` 轴是 **(频带外、子窗内) 的行主序**，编码器必须先

.. code-block:: python

    F.reshape(B, N, Nb, Nw, N)

再在 :math:`N_w` 轴上做时间算子——直接在 :math:`S` 轴上卷积会跨频带边界串味。

两种编码器
----------

* :class:`FiberStatEncoder`：**手工统计读取**（PathoGeoNet 式）。对每个 (节点, 频带)
  在 :math:`N_w` 轴上算均值/标准差/线性趋势斜率/三分位数（逐维，共 :math:`6N` 项）
  与相邻窗欧氏形变/相邻窗相关性（标量，共 2 项），得 :math:`D_{\mathrm{stat}}=6N+2`，
  再逐频带线性投影、按频带加权求和。**无时序卷积**，是"去掉纤维编码器"之外的
  另一个对照点。
* :class:`FiberTCNEncoder`：小型 **TCN**（因果、等长、深度可分离，dilation 1/2/(4)），
  在 :math:`N_w` 轴上建模子窗动力学，再在 :math:`N_b` 轴上用可学习 softmax 权重聚合。

⚠️ 范围约束（PAPER_BRIEF §7 第 9 条）：本篇 RibNex-MI 主体**不含** Transformer /
注意力 / SNN / 专家路由。本文件只用卷积与线性层。

时间轴长度退化
--------------

``n_windows == 1``（"去掉时间子窗口"消融）时，因果卷积的等长填充保证输出长度仍为 1，
标准差/斜率/形变/相关性统计量按定义取 0，不会出现 NaN。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FiberStatEncoder",
    "FiberTCNEncoder",
    "fiber_stats_torch",
    "fiber_stat_names_torch",
    "reshape_fiber",
    "build_fiber_encoder",
]


# ====================================================================== 工具
def reshape_fiber(x: torch.Tensor, n_bands: int, n_windows: int) -> torch.Tensor:
    r"""``(B,N,S,Nf) -> (B,N,Nb,Nw,Nf)``，其中 ``S = Nb*Nw`` 且 ``s = b*Nw + m``。

    这是 ``SPEC.md`` §1 的硬约定：``reshape`` 的最后两维顺序必须是 ``(Nb, Nw)``。
    正常情况下 ``Nf == N``（切空间矩阵的一整行）；消融对照里 ``Nf`` 可以不同
    （见各编码器的 ``fiber_dim`` 参数）。
    """
    if x.dim() != 4:
        raise ValueError("纤维张量应为 (B,N,S,Nf)，收到 %s" % (tuple(x.shape),))
    B, N, S, Nf = x.shape
    if S != n_bands * n_windows:
        raise ValueError("S=%d != n_bands*n_windows=%d*%d" % (S, n_bands, n_windows))
    return x.reshape(B, N, n_bands, n_windows, Nf)


def fiber_stat_names_torch(n_fiber: int) -> List[str]:
    """与 :func:`fiber_stats_torch` 输出逐位对应的特征名（供可解释性分析）。

    顺序：``mean_0..mean_{N-1}, std_*, slope_*, q25_*, q50_*, q75_*, deform, autocorr``
    """
    names: List[str] = []
    for tag in ("mean", "std", "slope", "q25", "q50", "q75"):
        names.extend(["%s_%d" % (tag, j) for j in range(n_fiber)])
    names.extend(["deform", "autocorr"])
    return names


def fiber_stats_torch(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    r"""对 ``(..., Nw, Nf)`` 的纤维序列在 ``Nw`` 轴上做手工统计读取。

    返回 ``(..., 6*Nf + 2)``。逐项定义（记 :math:`v_m\in\mathbb{R}^{N_f}`，
    :math:`m=0..N_w-1`）：

    1. 均值 :math:`\mu = \frac{1}{N_w}\sum_m v_m`（``Nf`` 维）
    2. 标准差 :math:`\sigma` （有偏，``Nw=1`` 时为 0）
    3. 线性趋势斜率 :math:`\beta = \frac{\sum_m (m-\bar m)(v_m-\mu)}{\sum_m (m-\bar m)^2}`
       （``Nw=1`` 时分母为 0，定义为 0）
    4-6. 分位数 :math:`q_{0.25}, q_{0.5}, q_{0.75}`
    7. 相邻窗欧氏形变 :math:`\delta = \frac{1}{N_w-1}\sum_m \lVert v_{m+1}-v_m\rVert_2`
       （标量，``Nw=1`` 时为 0）
    8. 相邻窗相关性 :math:`\rho = \frac{1}{N_w-1}\sum_m \mathrm{corr}(v_{m+1}, v_m)`
       （标量，``Nw=1`` 时为 0）

    这一组统计量对应 ``SPEC.md`` §2 中 :func:`src.geometry.fiber.fiber_statistics`
    的语义（均值、标准差、相邻窗欧氏形变、相邻窗相关性、线性趋势斜率、三分位数），
    但这里是**可微的 torch 实现**，用于在网络内部即时计算。
    """
    nw = v.shape[-2]
    mean = v.mean(dim=-2)
    if nw > 1:
        std = v.std(dim=-2, unbiased=False)
        t = torch.arange(nw, dtype=v.dtype, device=v.device)
        tc = t - t.mean()
        denom = (tc * tc).sum().clamp_min(eps)
        slope = torch.einsum("m,...mf->...f", tc, v - mean.unsqueeze(-2)) / denom
        q = torch.quantile(
            v, torch.tensor([0.25, 0.5, 0.75], dtype=v.dtype, device=v.device), dim=-2
        )  # (3, ..., Nf)
        q25, q50, q75 = q[0], q[1], q[2]
        dv = v[..., 1:, :] - v[..., :-1, :]
        deform = dv.norm(dim=-1).mean(dim=-1, keepdim=True)
        a, b = v[..., 1:, :], v[..., :-1, :]
        a = a - a.mean(dim=-1, keepdim=True)
        b = b - b.mean(dim=-1, keepdim=True)
        num = (a * b).sum(dim=-1)
        den = a.norm(dim=-1) * b.norm(dim=-1) + eps
        autocorr = (num / den).mean(dim=-1, keepdim=True)
    else:
        std = torch.zeros_like(mean)
        slope = torch.zeros_like(mean)
        q25 = q50 = q75 = mean
        zero = mean[..., :1] * 0.0
        deform = zero
        autocorr = zero
    return torch.cat([mean, std, slope, q25, q50, q75, deform, autocorr], dim=-1)


class _BandAggregate(nn.Module):
    r"""在频带轴上做可学习的凸组合：:math:`H = \sum_b \mathrm{softmax}(w)_b H^{(b)}`。

    ``mode="mean"`` 时退化为等权平均（``n_bands=1`` 时两者等价）。
    """

    def __init__(self, n_bands: int, mode: str = "learned") -> None:
        super().__init__()
        if mode not in ("learned", "mean"):
            raise ValueError("mode 只能是 'learned' 或 'mean'，收到 %r" % mode)
        self.mode = mode
        self.n_bands = int(n_bands)
        if mode == "learned":
            self.weight = nn.Parameter(torch.zeros(n_bands))
        else:
            self.register_parameter("weight", None)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """``h``: ``(B, N, Nb, d)`` -> ``(B, N, d)``。"""
        if self.mode == "mean" or self.weight is None:
            return h.mean(dim=2)
        w = torch.softmax(self.weight, dim=0).view(1, 1, self.n_bands, 1)
        return (h * w).sum(dim=2)

    def band_weights(self) -> torch.Tensor:
        """当前频带权重（供可解释性可视化）。"""
        if self.weight is None:
            return torch.full((self.n_bands,), 1.0 / self.n_bands)
        return torch.softmax(self.weight.detach(), dim=0)


# ====================================================================== 统计编码器
class FiberStatEncoder(nn.Module):
    r"""手工统计版纤维编码器：``(B,N,S,N) -> (B,N,d)``。

    流程

    .. code-block:: text

        F (B,N,S,Nf) --reshape--> (B,N,Nb,Nw,Nf)
          --fiber_stats_torch(Nw 轴)--> (B,N,Nb,6*Nf+2)
          --LayerNorm + Linear--> (B,N,Nb,d) --band aggregate--> (B,N,d)

    参数量与 :math:`N_w` 无关，只随 :math:`N_f=N` 增长：
    :math:`(6N+2)\cdot d + d`（外加 LayerNorm 的 :math:`2(6N+2)`）。

    Parameters
    ----------
    n_channels : int
        节点数 :math:`N`。默认也是纤维向量维度 :math:`N_f`。
    n_bands, n_windows : int
        用于 ``reshape``，必须满足 ``S = n_bands * n_windows``。
    d_model : int
        输出节点嵌入维度 :math:`d`。
    band_agg : str
        ``"learned"``（可学习 softmax 权重）或 ``"mean"``。
    fiber_dim : int, optional
        纤维向量维度 :math:`N_f`。默认 ``None`` 即 :math:`N_f=N`（切空间矩阵的一整行，
        这是论文的正式配置）。消融对照里可以不同：``no_riemann`` 用频带对数功率
        （:math:`N_f=1`）、``dynamic_conn_stats`` 用动态连接统计量维度。
    """

    def __init__(self, n_channels: int, n_bands: int, n_windows: int,
                 d_model: int = 32, band_agg: str = "learned",
                 dropout: float = 0.1, fiber_dim: Optional[int] = None) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_bands = int(n_bands)
        self.n_windows = int(n_windows)
        self.d_model = int(d_model)
        self.fiber_dim = int(fiber_dim) if fiber_dim else self.n_channels
        self.d_stat = 6 * self.fiber_dim + 2
        self.norm = nn.LayerNorm(self.d_stat)
        self.proj = nn.Linear(self.d_stat, self.d_model)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.agg = _BandAggregate(self.n_bands, band_agg)
        self.out_dim = self.d_model

    def stat_names(self) -> List[str]:
        return fiber_stat_names_torch(self.fiber_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = reshape_fiber(x, self.n_bands, self.n_windows)      # (B,N,Nb,Nw,Nf)
        s = fiber_stats_torch(v)                                # (B,N,Nb,D_stat)
        h = self.drop(self.act(self.proj(self.norm(s))))        # (B,N,Nb,d)
        return self.agg(h)                                      # (B,N,d)


# ====================================================================== TCN 编码器
class _CausalDepthwiseBlock(nn.Module):
    r"""因果、等长、深度可分离的 1D 卷积块。

    .. math::
        u = \mathrm{DWConv}_{k,\text{dil}}(x),\quad
        h = \mathrm{ELU}(\mathrm{BN}(\mathrm{PWConv}(u))),\quad
        \text{out} = h + P(x)

    因果性通过**左侧填充** :math:`(k-1)\cdot \mathrm{dil}` 后裁掉右端多余部分实现，
    因此输出长度恒等于输入长度（等长），且 :math:`h_m` 只依赖 :math:`x_{\le m}`。
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.dw = nn.Conv1d(in_ch, in_ch, kernel_size, dilation=dilation,
                            groups=in_ch, bias=False)
        self.pw = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.res = None if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = F.pad(x, (self.pad, 0))
        u = self.dw(u)
        h = self.drop(self.act(self.bn(self.pw(u))))
        r = x if self.res is None else self.res(x)
        return h + r


class FiberTCNEncoder(nn.Module):
    r"""TCN 版纤维编码器：``(B,N,S,N) -> (B,N,d)``。

    流程

    .. code-block:: text

        F (B,N,S,Nf) --reshape--> (B,N,Nb,Nw,Nf)
          --permute/flatten--> (B*N*Nb, Nf, Nw)      # 通道=纤维维, 长度=子窗
          --TCN(dil 1,2[,4])--> (B*N*Nb, h, Nw)
          --时间聚合(mean|last)--> (B,N,Nb,h)
          [--concat 纤维统计量 (use_stats)--]
          --Linear--> (B,N,Nb,d) --band aggregate--> (B,N,d)

    Parameters
    ----------
    n_channels, n_bands, n_windows, d_model, band_agg, dropout
        同 :class:`FiberStatEncoder`。
    hidden : int
        TCN 隐藏通道数。
    n_layers : int
        TCN 层数（2 或 3），dilation 依次为 ``1, 2, 4``。
    kernel_size : int
        时间卷积核长度（默认 3）。
    temporal_pool : str
        ``"mean"``（全窗平均）或 ``"last"``（取最后一个子窗，因果读出）。
    use_stats : bool
        是否把纤维统计量拼到 TCN 输出后面。优先尝试**延迟导入**
        :func:`src.geometry.fiber.fiber_statistics`（Agent C 名下），
        若该模块尚不存在或形状不匹配，则回落到本文件的
        :func:`fiber_stats_torch`。两条路径的实际使用情况记录在
        ``self.stats_backend_used`` 里，便于在实验报告中如实说明。
    stats_backend : str
        ``"auto"`` | ``"torch"`` | ``"geometry"``。``"geometry"`` 强制使用 Agent C
        的 numpy 实现（不可导，但纤维统计量是输入的函数、无需回传梯度）。
    fiber_dim : int, optional
        纤维向量维度 :math:`N_f`，默认 :math:`N`。见 :class:`FiberStatEncoder`。
    """

    def __init__(self, n_channels: int, n_bands: int, n_windows: int,
                 d_model: int = 32, hidden: int = 32, n_layers: int = 2,
                 kernel_size: int = 3, dropout: float = 0.1,
                 band_agg: str = "learned", temporal_pool: str = "mean",
                 use_stats: bool = False, stats_backend: str = "auto",
                 fiber_dim: Optional[int] = None) -> None:
        super().__init__()
        if n_layers < 1 or n_layers > 3:
            raise ValueError("n_layers 应在 1..3，收到 %d" % n_layers)
        if temporal_pool not in ("mean", "last"):
            raise ValueError("temporal_pool 只能是 'mean' 或 'last'")
        if stats_backend not in ("auto", "torch", "geometry"):
            raise ValueError("stats_backend 只能是 'auto'/'torch'/'geometry'")
        self.n_channels = int(n_channels)
        self.n_bands = int(n_bands)
        self.n_windows = int(n_windows)
        self.d_model = int(d_model)
        self.hidden = int(hidden)
        self.fiber_dim = int(fiber_dim) if fiber_dim else self.n_channels
        self.temporal_pool = temporal_pool
        self.use_stats = bool(use_stats)
        self.stats_backend = stats_backend
        self.stats_backend_used = "none"

        dils = [1, 2, 4][:n_layers]
        blocks: List[nn.Module] = []
        c_in = self.fiber_dim
        for d in dils:
            blocks.append(_CausalDepthwiseBlock(c_in, self.hidden, kernel_size, d, dropout))
            c_in = self.hidden
        self.tcn = nn.Sequential(*blocks)

        self.d_stat = 6 * self.fiber_dim + 2 if self.use_stats else 0
        feat = self.hidden + self.d_stat
        self.norm = nn.LayerNorm(feat)
        self.proj = nn.Linear(feat, self.d_model)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.agg = _BandAggregate(self.n_bands, band_agg)
        self.out_dim = self.d_model

    # -------------------------------------------------------------- 统计量后端
    def _stats(self, v: torch.Tensor) -> torch.Tensor:
        """``v``: ``(B,N,Nb,Nw,Nf)`` -> ``(B,N,Nb,D_stat)``。"""
        if self.stats_backend in ("auto", "geometry"):
            out = self._stats_from_geometry(v)
            if out is not None:
                self.stats_backend_used = "geometry"
                return out
            if self.stats_backend == "geometry":
                raise ImportError(
                    "stats_backend='geometry' 但 src.geometry.fiber.fiber_statistics 不可用"
                )
        self.stats_backend_used = "torch"
        return fiber_stats_torch(v)

    def _stats_from_geometry(self, v: torch.Tensor) -> Optional[torch.Tensor]:
        """尝试用 Agent C 的 numpy 实现算统计量；不可用或形状不符时返回 ``None``。"""
        try:
            from src.geometry.fiber import fiber_statistics  # 延迟导入
        except Exception:
            return None
        B, N, Nb, Nw, Nf = v.shape
        try:
            # fiber_statistics 期望 (B,N,S,N)；把频带并回 S 轴（s = b*Nw+m）
            arr = v.reshape(B, N, Nb * Nw, Nf).detach().cpu().numpy()
            st = np.asarray(fiber_statistics(arr), dtype=np.float32)
        except Exception:
            return None
        if st.ndim != 3 or st.shape[:2] != (B, N):
            return None
        t = torch.as_tensor(st, dtype=v.dtype, device=v.device)   # (B,N,D)
        if t.shape[-1] != self.d_stat:
            # 维度与本类声明的 6N+2 不一致：接口尚未对齐，安全回落
            return None
        return t.unsqueeze(2).expand(B, N, Nb, t.shape[-1])

    # -------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = reshape_fiber(x, self.n_bands, self.n_windows)       # (B,N,Nb,Nw,Nf)
        B, N, Nb, Nw, Nf = v.shape
        u = v.permute(0, 1, 2, 4, 3).reshape(B * N * Nb, Nf, Nw)  # (BNNb, Nf, Nw)
        h = self.tcn(u)                                           # (BNNb, hidden, Nw)
        h = h[..., -1] if self.temporal_pool == "last" else h.mean(dim=-1)
        h = h.reshape(B, N, Nb, self.hidden)
        if self.use_stats:
            h = torch.cat([h, self._stats(v)], dim=-1)
        h = self.drop(self.act(self.proj(self.norm(h))))          # (B,N,Nb,d)
        return self.agg(h)                                        # (B,N,d)


# ====================================================================== 工厂
class _NoFiberEncoder(nn.Module):
    r""""去掉纤维编码"消融：直接在 :math:`S` 轴取平均再线性投影。

    .. math:: H[:,n,:] = W\Big(\frac{1}{S}\sum_s F[:,n,s,:]\Big) + b

    没有任何时序算子与频带区分——这正是 H1 消融要对照的"退化读取"。
    """

    def __init__(self, n_channels: int, d_model: int, dropout: float = 0.1,
                 fiber_dim: Optional[int] = None) -> None:
        super().__init__()
        nf = int(fiber_dim) if fiber_dim else int(n_channels)
        self.fiber_dim = nf
        self.norm = nn.LayerNorm(nf)
        self.proj = nn.Linear(nf, d_model)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.out_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.proj(self.norm(x.mean(dim=2)))))


def build_fiber_encoder(kind: str, n_channels: int, n_bands: int, n_windows: int,
                        d_model: int = 32, **kw) -> nn.Module:
    """按名字构造纤维编码器。

    ``kind`` ∈ ``{"tcn", "stat", "none"}``；``"none"`` 返回 :class:`_NoFiberEncoder`
    （消融用）。多余的 ``kw`` 会按目标类签名过滤。
    """
    kind = str(kind).lower()
    if kind == "tcn":
        allowed = ("hidden", "n_layers", "kernel_size", "dropout", "band_agg",
                   "temporal_pool", "use_stats", "stats_backend", "fiber_dim")
        return FiberTCNEncoder(n_channels, n_bands, n_windows, d_model,
                               **{k: v for k, v in kw.items() if k in allowed})
    if kind == "stat":
        allowed = ("band_agg", "dropout", "fiber_dim")
        return FiberStatEncoder(n_channels, n_bands, n_windows, d_model,
                                **{k: v for k, v in kw.items() if k in allowed})
    if kind in ("none", "off", "identity"):
        return _NoFiberEncoder(n_channels, d_model, float(kw.get("dropout", 0.1)),
                               kw.get("fiber_dim"))
    raise ValueError("未知 fiber_encoder=%r，可选 'tcn'/'stat'/'none'" % kind)
