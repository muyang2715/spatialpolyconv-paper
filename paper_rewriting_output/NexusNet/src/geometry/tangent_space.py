"""切空间映射（SPD -> 对称矩阵线性空间）。

对每个频带 $b$ 计算参考点（黎曼均值）$G^b$，把该频带所有 SPD 协方差
白化后取矩阵对数：

.. math::
   T_i^{b,m} = \\log\\Big[(G^b)^{-1/2}\\, C_i^{b,m}\\, (G^b)^{-1/2}\\Big]
   \\ \\in\\ \\mathcal{S}^N \\quad(\\text{对称矩阵}) .

这与 PAPER_BRIEF §2 的定义逐字一致。注意本实现返回的是 $\\mathrm{Log}$ 的
**白化坐标**形式（即 $\\mathrm{Log}_{G}(C)$ 去掉两侧的 $G^{1/2}$），因为
下游节点纤维需要在同一组坐标下比较不同频带 —— 白化坐标使不同频带的
参考点都被映射到 $0$，从而 $T$ 的第 $n$ 行可直接解释为"节点 $n$ 相对该
频带参考状态的偏移"。

防泄漏
------
:class:`TangentSpaceMapper.fit` 是本文流水线中**唯一**允许估计跨试次统计量的
入口，必须只喂**训练折**的 SPD。``transform`` 在未 ``fit`` 时抛
:class:`RuntimeError`。评估脚本对每一折重新构造一个 mapper。
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .riemann_mean import invsqrtm_spd, logm_spd, riemannian_mean

__all__ = ["TangentSpaceMapper", "vectorize_tangent", "unvectorize_tangent",
           "tangent_vector_dim"]


class TangentSpaceMapper:
    """sklearn 风格的切空间映射器。

    Parameters
    ----------
    metric : str
        参考均值的度量，见 :func:`~src.geometry.riemann_mean.riemannian_mean`。
    per_band : bool
        ``True``（默认）时每个频带独立估计参考均值 $G^b$；``False`` 时所有
        频带共用一个全局参考（消融对照用）。
    tol, max_iter : float, int
        Karcher 均值迭代参数。

    Attributes
    ----------
    references_ : np.ndarray
        ``(Nb, N, N)`` 每频带参考均值。``per_band=False`` 时 ``Nb`` 行相同。
    """

    def __init__(self, metric: str = "riemann", per_band: bool = True,
                 tol: float = 1e-8, max_iter: int = 100) -> None:
        self.metric = metric
        self.per_band = bool(per_band)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self._references: Optional[np.ndarray] = None
        self._whiteners: Optional[np.ndarray] = None
        self.n_bands_: Optional[int] = None
        self.n_channels_: Optional[int] = None

    # ------------------------------------------------------------------ 工具
    @staticmethod
    def _check_input(C: np.ndarray) -> np.ndarray:
        C = np.asarray(C, dtype=np.float64)
        if C.ndim != 5:
            raise ValueError("TangentSpaceMapper 期望 (B,Nb,Nw,N,N)，收到 %s" % (C.shape,))
        if C.shape[-1] != C.shape[-2]:
            raise ValueError("最后两维必须为方阵，收到 %s" % (C.shape,))
        return C

    def _check_fitted(self) -> None:
        if self._references is None:
            raise RuntimeError(
                "TangentSpaceMapper 尚未 fit。请先在**训练折**上调用 fit(C_train)，"
                "再对训练/测试折调用 transform —— 这是本流水线唯一的防泄漏保证点。"
            )

    # ------------------------------------------------------------------- fit
    def fit(self, C: np.ndarray, band_index: Optional[int] = None) -> "TangentSpaceMapper":
        """在**训练折** SPD 上估计参考均值。

        .. warning::
           **只能喂训练折数据。** 这是整条流水线里唯一估计跨试次统计量的地方，
           把测试折 SPD 传进来即构成 PAPER_BRIEF §7 第 5 条禁止的数据泄漏。
           ``src/geometry/session_alignment.py`` 中的会话重心化是另一个
           （无监督、transductive）例外，其边界在该文件中单独说明。

        Parameters
        ----------
        C : np.ndarray
            ``(B, Nb, Nw, N, N)`` 训练折 SPD 协方差。
        band_index : int, optional
            只更新指定频带的参考（增量式使用），``None`` 表示全部频带。
        """
        C = self._check_input(C)
        b, nb, nw, n, _ = C.shape
        if b == 0:
            raise ValueError("fit 收到空的训练折 SPD 集合")
        if self._references is None or self.n_bands_ != nb or self.n_channels_ != n:
            self._references = np.tile(np.eye(n), (nb, 1, 1))
        self.n_bands_, self.n_channels_ = nb, n

        if self.per_band:
            bands = range(nb) if band_index is None else [int(band_index)]
            for jb in bands:
                pool = C[:, jb].reshape((-1, n, n))       # (B*Nw, N, N)
                self._references[jb] = riemannian_mean(
                    pool, metric=self.metric, tol=self.tol, max_iter=self.max_iter)
        else:
            pool = C.reshape((-1, n, n))
            g = riemannian_mean(pool, metric=self.metric, tol=self.tol,
                                max_iter=self.max_iter)
            self._references = np.tile(g, (nb, 1, 1))
        self._whiteners = invsqrtm_spd(self._references)   # (Nb,N,N)
        return self

    # -------------------------------------------------------------- transform
    def transform(self, C: np.ndarray) -> np.ndarray:
        """``(B,Nb,Nw,N,N)`` -> ``(B,Nb,Nw,N,N)`` 切空间**对称矩阵**（非向量化）。"""
        self._check_fitted()
        C = self._check_input(C)
        nb, n = C.shape[1], C.shape[3]
        if nb != self.n_bands_ or n != self.n_channels_:
            raise ValueError(
                "transform 输入的 (Nb,N)=(%d,%d) 与 fit 时的 (%d,%d) 不符"
                % (nb, n, self.n_bands_, self.n_channels_))
        W = self._whiteners                               # (Nb,N,N)
        Wb = W[None, :, None, :, :]                       # (1,Nb,1,N,N) 广播到 (B,Nb,Nw,N,N)
        return logm_spd(Wb @ C @ Wb)

    def fit_transform(self, C: np.ndarray) -> np.ndarray:
        """便捷方法。**只在训练折上使用**；测试折必须走 ``transform``。"""
        return self.fit(C).transform(C)

    # ------------------------------------------------------------------ 属性
    @property
    def references_(self) -> np.ndarray:
        """``(Nb,N,N)`` 每频带参考均值 $G^b$。"""
        self._check_fitted()
        return self._references.copy()

    @property
    def whiteners_(self) -> np.ndarray:
        """``(Nb,N,N)`` $(G^b)^{-1/2}$。"""
        self._check_fitted()
        return self._whiteners.copy()

    def __repr__(self) -> str:  # pragma: no cover - 仅日志
        return "TangentSpaceMapper(metric=%r, per_band=%r, fitted=%s)" % (
            self.metric, self.per_band, self._references is not None)


# ------------------------------------------------------------------ 向量化
def tangent_vector_dim(n_bands: int, n_windows: int, n_channels: int) -> int:
    """``vectorize_tangent`` 输出维度 $N_b N_w N(N+1)/2$。"""
    return int(n_bands * n_windows * n_channels * (n_channels + 1) // 2)


def vectorize_tangent(Tan: np.ndarray, use_sqrt2: bool = True) -> np.ndarray:
    """``(B,Nb,Nw,N,N)`` -> ``(B, Nb*Nw*N*(N+1)/2)`` 上三角向量化。

    非对角元乘 $\\sqrt2$（``use_sqrt2=True``，默认），使向量的欧氏内积等于
    矩阵 Frobenius 内积（与 pyriemann ``TangentSpace`` 的约定一致）。

    .. note::
       本函数**仅**供两个用途：(a) 「全局切空间向量」消融对照
       （PAPER_BRIEF §6），(b) Tangent Space + LDA 传统基线。
       RibNex-MI 主模型**不使用**它 —— 把整个矩阵拉平成一个全局向量正是
       SPEC §1 明令禁止的做法（会让所有电极的初始特征相同）。
    """
    Tan = np.asarray(Tan, dtype=np.float64)
    if Tan.ndim != 5:
        raise ValueError("vectorize_tangent 期望 (B,Nb,Nw,N,N)，收到 %s" % (Tan.shape,))
    b, nb, nw, n, _ = Tan.shape
    iu = np.triu_indices(n)
    coef = np.ones(iu[0].shape[0])
    if use_sqrt2:
        coef[iu[0] != iu[1]] = np.sqrt(2.0)
    flat = Tan.reshape((b, nb * nw, n, n))
    vec = flat[:, :, iu[0], iu[1]] * coef[None, None, :]
    return np.ascontiguousarray(vec.reshape((b, -1)))


def unvectorize_tangent(V: np.ndarray, n_bands: int, n_windows: int, n_channels: int,
                        use_sqrt2: bool = True) -> np.ndarray:
    """:func:`vectorize_tangent` 的逆映射（供单元测试与可视化）。"""
    V = np.asarray(V, dtype=np.float64)
    n = int(n_channels)
    d = n * (n + 1) // 2
    b = V.shape[0]
    iu = np.triu_indices(n)
    coef = np.ones(d)
    if use_sqrt2:
        coef[iu[0] != iu[1]] = np.sqrt(2.0)
    blocks = V.reshape((b, n_bands * n_windows, d)) / coef[None, None, :]
    out = np.zeros((b, n_bands * n_windows, n, n), dtype=np.float64)
    out[:, :, iu[0], iu[1]] = blocks
    out = out + np.swapaxes(out, -1, -2)
    diag = np.arange(n)
    out[:, :, diag, diag] *= 0.5
    return out.reshape((b, n_bands, n_windows, n, n))
