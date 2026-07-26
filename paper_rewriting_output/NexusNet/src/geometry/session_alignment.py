"""黎曼会话重心化（Riemannian session recentering）。

跨会话/跨被试 MI 解码的主要困难是 SPD 协方差的**分布整体平移**（阻抗、
电极佩戴位置、皮肤状态、当日心理状态）。会话重心化把每个会话的协方差
分布"拉回"到单位矩阵附近：

.. math::
   \\tilde C_i = M_{g(i)}^{-1/2}\\, C_i\\, M_{g(i)}^{-1/2},
   \\qquad M_g = \\mathfrak{G}\\big(\\{C_j : g(j)=g\\}\\big),

其中 $g(i)$ 是试次 $i$ 所属的组（``level="session"`` 时是
``(subject, session)``；``level="subject"`` 时是 ``subject``），
$\\mathfrak{G}$ 为 Karcher 均值。变换后 $\\mathfrak{G}(\\{\\tilde C\\})=I$，
即每个会话的重心被对齐到流形上同一点。该做法即文献中的
*Riemannian Procrustes / recentering*（Zanini et al. 2018；Rodrigues et al. 2019）
的第一步（仅重心化，不做尺度与旋转对齐）。

.. warning::
   **数据泄漏边界（必须在论文 5.2 明确写出）。**

   * 训练会话的 $M_g$ 只用该会话的**训练部分**（``train_idx``）计算。
   * 测试会话在 ``transform`` 时若其试次完全不在 ``train_idx`` 内，则 $M_g$
     由该会话**自身的无标注 SPD** 计算。这**用到了测试会话的输入分布，
     但完全没有用到测试标签**，属于 *transductive / unsupervised domain
     adaptation* 假设：它要求测试会话的一批试次可同时获得（离线评估或
     在线校准阶段），因此**不是**严格的即时在线设置。
   * ``level="none"`` 时本类退化为恒等变换，用于「去掉会话对齐」消融。
   * 若需要严格归纳（inductive）设置，用 ``fallback="train_global"``，
     此时未见组使用**训练折的全局均值**，不接触任何测试数据。
"""
from __future__ import annotations

from typing import Any, Dict, Hashable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .riemann_mean import invsqrtm_spd, riemannian_mean

__all__ = ["RiemannianSessionRecentering", "ALIGN_LEVELS", "ALIGN_FALLBACKS"]

ALIGN_LEVELS = ("session", "subject", "none")
ALIGN_FALLBACKS = ("transductive", "train_global", "identity")


class RiemannianSessionRecentering:
    """按会话/被试做黎曼白化重心化。

    Parameters
    ----------
    level : {"session", "subject", "none"}
        分组粒度。``"none"`` 为恒等变换（消融）。
    metric : str
        Karcher 均值度量，默认 ``"riemann"``。
    per_band : bool
        ``True``（默认）每个频带独立重心化（不同频带的漂移量级不同）。
    fallback : {"transductive", "train_global", "identity"}
        ``transform`` 遇到 ``fit`` 时未见过的组时的处理方式，见类 docstring 的
        泄漏边界说明。
    """

    def __init__(self, level: str = "session", metric: str = "riemann",
                 per_band: bool = True, fallback: str = "transductive",
                 tol: float = 1e-8, max_iter: int = 100) -> None:
        if level not in ALIGN_LEVELS:
            raise ValueError("level 必须是 %s，收到 %r" % (list(ALIGN_LEVELS), level))
        if fallback not in ALIGN_FALLBACKS:
            raise ValueError("fallback 必须是 %s，收到 %r" % (list(ALIGN_FALLBACKS), fallback))
        self.level = level
        self.metric = metric
        self.per_band = bool(per_band)
        self.fallback = fallback
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self._means: Dict[Hashable, np.ndarray] = {}     # group -> (Nb,N,N)
        self._global_mean: Optional[np.ndarray] = None   # (Nb,N,N) 训练折全局
        self._fitted = False
        self.n_bands_: Optional[int] = None
        self.n_channels_: Optional[int] = None

    # ------------------------------------------------------------------ 工具
    @staticmethod
    def _check_input(C: np.ndarray) -> np.ndarray:
        C = np.asarray(C, dtype=np.float64)
        if C.ndim != 5:
            raise ValueError("期望 (B,Nb,Nw,N,N)，收到 %s" % (C.shape,))
        return C

    def _keys(self, meta: pd.DataFrame) -> np.ndarray:
        """把 meta 映射成分组键数组（**字符串** dtype，长度 = 试次数）。

        用字符串而不是元组，是为了让 ``keys == k`` 的逐元素比较在 numpy 下
        行为明确（object 数组与元组比较会触发广播，是个陷阱）。
        """
        if self.level == "session":
            need = ["subject", "session"]
        elif self.level == "subject":
            need = ["subject"]
        else:
            return np.zeros(len(meta), dtype="<U1")
        missing = [c for c in need if c not in meta.columns]
        if missing:
            raise KeyError("meta 缺少列 %s（会话对齐需要）" % missing)
        vals = ["|".join("%s=%s" % (c, v) for c, v in zip(need, row))
                for row in meta[need].to_numpy()]
        return np.asarray(vals, dtype=object)

    def _group_mean(self, Csub: np.ndarray) -> np.ndarray:
        """``(b,Nb,Nw,N,N)`` -> ``(Nb,N,N)`` 每频带 Karcher 均值。"""
        nb, n = Csub.shape[1], Csub.shape[3]
        out = np.empty((nb, n, n), dtype=np.float64)
        if self.per_band:
            for jb in range(nb):
                out[jb] = riemannian_mean(Csub[:, jb].reshape((-1, n, n)),
                                          metric=self.metric, tol=self.tol,
                                          max_iter=self.max_iter)
        else:
            g = riemannian_mean(Csub.reshape((-1, n, n)), metric=self.metric,
                                tol=self.tol, max_iter=self.max_iter)
            out[:] = g
        return out

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "RiemannianSessionRecentering 尚未 fit；请先用训练折索引调用 "
                "fit(C, meta, train_idx)。")

    # ------------------------------------------------------------------- fit
    def fit(self, C: np.ndarray, meta: pd.DataFrame,
            train_idx: Sequence[int]) -> "RiemannianSessionRecentering":
        """用**训练折**试次估计每组的黎曼均值。

        ``train_idx`` 是 :class:`~src.training.splits.Fold` 的 ``train`` 索引。
        测试折所在的组不会在此出现（除少样本协议的校准试次），其均值在
        ``transform`` 中按 ``fallback`` 策略处理。
        """
        C = self._check_input(C)
        self.n_bands_, self.n_channels_ = C.shape[1], C.shape[3]
        self._means = {}
        self._global_mean = None
        if self.level == "none":
            self._fitted = True
            return self
        train_idx = np.asarray(train_idx, dtype=int)
        if train_idx.size == 0:
            raise ValueError("train_idx 为空")
        if len(meta) != C.shape[0]:
            raise ValueError("meta 行数 %d 与 SPD 试次数 %d 不符" % (len(meta), C.shape[0]))
        keys = self._keys(meta)
        for k in pd.unique(keys[train_idx]):
            sel = train_idx[keys[train_idx] == k]
            self._means[k] = self._group_mean(C[sel])
        self._global_mean = self._group_mean(C[train_idx])
        self._fitted = True
        return self

    # -------------------------------------------------------------- transform
    def transform(self, C: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
        """``(B,Nb,Nw,N,N)`` -> 同形状，已重心化。"""
        self._check_fitted()
        C = self._check_input(C)
        if self.level == "none":
            return C.copy()
        if len(meta) != C.shape[0]:
            raise ValueError("meta 行数 %d 与 SPD 试次数 %d 不符" % (len(meta), C.shape[0]))
        nb, n = C.shape[1], C.shape[3]
        if nb != self.n_bands_ or n != self.n_channels_:
            raise ValueError("transform 的 (Nb,N)=(%d,%d) 与 fit 的 (%d,%d) 不符"
                             % (nb, n, self.n_bands_, self.n_channels_))
        keys = self._keys(meta)
        out = np.empty_like(C)
        self.unseen_groups_: list = []
        for k in pd.unique(keys):
            sel = np.flatnonzero(keys == k)
            if k in self._means:
                M = self._means[k]
            elif self.fallback == "transductive":
                # 未见组（测试会话）：用该会话自身的**无标注** SPD 计算均值。
                M = self._group_mean(C[sel])
                self.unseen_groups_.append(k)
            elif self.fallback == "train_global":
                M = self._global_mean
                self.unseen_groups_.append(k)
            else:  # identity
                M = np.tile(np.eye(n), (nb, 1, 1))
                self.unseen_groups_.append(k)
            W = invsqrtm_spd(M)                      # (Nb,N,N)
            Wb = W[None, :, None, :, :]              # 广播到 (b,Nb,Nw,N,N)
            out[sel] = Wb @ C[sel] @ Wb
        return out

    # ------------------------------------------------------------------ 属性
    @property
    def group_means_(self) -> Dict[Hashable, np.ndarray]:
        self._check_fitted()
        return {k: v.copy() for k, v in self._means.items()}

    def describe(self) -> Dict[str, Any]:
        """供 ``02_build_spd_features.py`` 落盘"每折 fit 参数来源"标注。"""
        return {
            "level": self.level,
            "metric": self.metric,
            "per_band": self.per_band,
            "fallback": self.fallback,
            "fitted_groups": [str(k) for k in sorted(self._means, key=str)],
            "leakage_note": (
                "训练组均值仅用 train_idx；未见组按 fallback 处理"
                "（transductive=用测试会话自身无标注 SPD，不使用标签）。"
            ),
        }

    def __repr__(self) -> str:  # pragma: no cover
        return "RiemannianSessionRecentering(level=%r, fallback=%r, n_groups=%d)" % (
            self.level, self.fallback, len(self._means))
