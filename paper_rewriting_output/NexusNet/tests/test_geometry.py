"""几何模块测试：矩阵函数、Karcher 均值、切空间、会话对齐、纤维。

包含
----
1. 数学性质自检（对合性、SPD 保持、仿射不变性、纤维索引精确性）。
2. **与 pyriemann 的交叉校验**（``pytest.importorskip``，最小环境自动跳过）。
3. **泄漏回归测试**：``TangentSpaceMapper`` 只 fit 训练折时，其
   ``references_`` 必须等于手工用训练折算出的 Karcher 均值，且与用
   「训练+测试折」算出的均值**不同**。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.geometry.covariance import (COV_ESTIMATORS, covariance_matrix, is_spd,
                                     regularize_spd, trial_covariance)
from src.geometry.fiber import (DFC_STAT_NAMES, FIBER_STAT_NAMES,
                                build_node_fibers, dfc_stat_names,
                                dynamic_connectivity_stats, fiber_stat_dim,
                                fiber_stat_names, fiber_statistics, unfold_fiber)
from src.geometry.riemann_mean import (distance_logeuclid, distance_riemann,
                                       expm_spd, invsqrtm_spd, logm_spd,
                                       powm_spd, riemannian_mean, sqrtm_spd)
from src.geometry.session_alignment import RiemannianSessionRecentering
from src.geometry.tangent_space import (TangentSpaceMapper, tangent_vector_dim,
                                        unvectorize_tangent, vectorize_tangent)

RNG = np.random.default_rng(20240727)


# ------------------------------------------------------------------ 工具
def rand_spd(n=8, m=None, cond=None, seed=None):
    rng = np.random.default_rng(seed) if seed is not None else RNG
    shape = (n, n) if m is None else (m, n, n)
    A = rng.normal(size=shape[:-2] + (n, 3 * n))
    C = A @ np.swapaxes(A, -1, -2) / (3 * n)
    return C + 0.5 * np.eye(n)


def rand_signal(b=6, nb=2, nw=3, n=6, tw=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(b, nb, nw, n, tw))


# ============================================================ 矩阵函数
class TestMatrixFunctions:
    def test_logm_expm_roundtrip(self):
        C = rand_spd(7, 5, seed=1)
        assert np.allclose(expm_spd(logm_spd(C)), C, atol=1e-10)

    def test_sqrtm_squared(self):
        C = rand_spd(7, 5, seed=2)
        S = sqrtm_spd(C)
        assert np.allclose(S @ S, C, atol=1e-10)

    def test_invsqrtm_is_inverse_of_sqrtm(self):
        C = rand_spd(6, 4, seed=3)
        assert np.allclose(sqrtm_spd(C) @ invsqrtm_spd(C),
                           np.tile(np.eye(6), (4, 1, 1)), atol=1e-10)

    def test_powm(self):
        C = rand_spd(5, seed=4)
        assert np.allclose(powm_spd(C, 0.5), sqrtm_spd(C), atol=1e-12)
        assert np.allclose(powm_spd(C, -1.0) @ C, np.eye(5), atol=1e-10)

    def test_batch_shapes_preserved(self):
        for shape in [(4, 4), (3, 4, 4), (2, 3, 4, 4), (2, 3, 2, 4, 4)]:
            n = shape[-1]
            C = rand_spd(n, int(np.prod(shape[:-2])) or None, seed=5)
            C = C.reshape(shape)
            assert logm_spd(C).shape == shape
            assert sqrtm_spd(C).shape == shape

    def test_output_is_symmetric(self):
        C = rand_spd(9, 3, seed=6)
        for f in (logm_spd, sqrtm_spd, invsqrtm_spd):
            out = f(C)
            assert np.allclose(out, np.swapaxes(out, -1, -2), atol=1e-12)

    def test_handles_near_singular(self):
        """特征值 clip 必须让接近奇异的矩阵也能算 log/sqrt 而不出 NaN。"""
        V = np.linalg.qr(RNG.normal(size=(6, 6)))[0]
        C = (V * np.array([1.0, 1e-1, 1e-3, 1e-9, 1e-16, -1e-18])[None, :]) @ V.T
        C = 0.5 * (C + C.T)
        for f in (logm_spd, sqrtm_spd, invsqrtm_spd):
            out = f(C)
            assert np.all(np.isfinite(out)), f.__name__

    def test_rejects_non_square(self):
        with pytest.raises(ValueError):
            logm_spd(RNG.normal(size=(3, 4)))


# ========================================================== 距离与均值
class TestRiemannianMean:
    def test_distance_zero_and_symmetric(self):
        A, B = rand_spd(6, seed=7), rand_spd(6, seed=8)
        assert distance_riemann(A, A) < 1e-8
        assert abs(distance_riemann(A, B) - distance_riemann(B, A)) < 1e-9
        assert distance_riemann(A, B) > 0

    def test_distance_affine_invariance(self):
        """AIRM 的仿射不变性：$\\delta_R(GAG^T, GBG^T)=\\delta_R(A,B)$。"""
        A, B = rand_spd(6, seed=9), rand_spd(6, seed=10)
        G = RNG.normal(size=(6, 6)) + 2 * np.eye(6)
        d0 = distance_riemann(A, B)
        d1 = distance_riemann(G @ A @ G.T, G @ B @ G.T)
        assert abs(d0 - d1) < 1e-7 * max(1.0, d0)

    def test_distance_logeuclid_positive(self):
        A, B = rand_spd(5, seed=11), rand_spd(5, seed=12)
        assert distance_logeuclid(A, A) < 1e-9
        assert distance_logeuclid(A, B) > 0

    def test_mean_of_identical_is_itself(self):
        C = rand_spd(6, seed=13)
        M = riemannian_mean(np.tile(C, (5, 1, 1)))
        assert np.allclose(M, C, atol=1e-8)

    def test_mean_is_spd_and_zero_gradient(self):
        C = rand_spd(7, 12, seed=14)
        M = riemannian_mean(C, tol=1e-10, max_iter=200)
        assert is_spd(M)
        Mi = invsqrtm_spd(M)
        J = logm_spd(Mi @ C @ Mi).mean(axis=0)
        assert np.linalg.norm(J) < 1e-8

    def test_mean_affine_equivariance(self):
        """$\\mathfrak{G}(\\{GC_kG^T\\}) = G\\,\\mathfrak{G}(\\{C_k\\})\\,G^T$。"""
        C = rand_spd(6, 8, seed=15)
        G = RNG.normal(size=(6, 6)) + 2.5 * np.eye(6)
        M1 = riemannian_mean(G @ C @ G.T, tol=1e-12, max_iter=300)
        M2 = G @ riemannian_mean(C, tol=1e-12, max_iter=300) @ G.T
        assert np.allclose(M1, M2, rtol=1e-5, atol=1e-7)

    def test_two_point_mean_is_geometric_midpoint(self):
        A, B = rand_spd(5, seed=16), rand_spd(5, seed=17)
        M = riemannian_mean(np.stack([A, B]), tol=1e-12, max_iter=300)
        As = sqrtm_spd(A)
        Ai = invsqrtm_spd(A)
        mid = As @ sqrtm_spd(Ai @ B @ Ai) @ As     # A^{1/2}(A^{-1/2}BA^{-1/2})^{1/2}A^{1/2}
        assert np.allclose(M, mid, atol=1e-8)

    def test_other_metrics(self):
        C = rand_spd(5, 6, seed=18)
        assert np.allclose(riemannian_mean(C, metric="euclid"), C.mean(axis=0))
        assert np.allclose(riemannian_mean(C, metric="logeuclid"),
                           expm_spd(logm_spd(C).mean(axis=0)))
        assert is_spd(riemannian_mean(C, metric="harmonic"))
        with pytest.raises(ValueError):
            riemannian_mean(C, metric="nope")

    def test_weights(self):
        C = rand_spd(5, 4, seed=19)
        w = np.array([1.0, 0.0, 0.0, 0.0])
        assert np.allclose(riemannian_mean(C, weights=w, tol=1e-12), C[0], atol=1e-8)
        with pytest.raises(ValueError):
            riemannian_mean(C, weights=np.ones(3))

    def test_nonconvergence_warns_not_raises(self):
        C = rand_spd(6, 10, seed=20)
        with pytest.warns(RuntimeWarning):
            M = riemannian_mean(C, tol=1e-30, max_iter=2)
        assert np.all(np.isfinite(M))


# =============================================================== 协方差
class TestCovariance:
    def test_shapes_and_spd_all_estimators(self):
        X = rand_signal(b=4, nb=2, nw=2, n=6, tw=40, seed=21)
        for est in COV_ESTIMATORS:
            C = trial_covariance(X, estimator=est, shrinkage=0.3)
            assert C.shape == (4, 2, 2, 6, 6), est
            assert is_spd(C), est

    def test_batched_matches_single(self):
        """向量化的 trial_covariance 必须与逐矩阵 covariance_matrix 数值一致。"""
        X = rand_signal(b=3, nb=2, nw=2, n=5, tw=37, seed=22)
        for est in COV_ESTIMATORS:
            C = trial_covariance(X, estimator=est, shrinkage=0.25)
            for i in range(3):
                for jb in range(2):
                    for jw in range(2):
                        ref = covariance_matrix(X[i, jb, jw], estimator=est,
                                                shrinkage=0.25)
                        assert np.allclose(C[i, jb, jw], ref, atol=1e-12), (est, i)

    def test_spd_when_undersampled(self):
        """$T_w < N$ 时样本协方差奇异，收缩 + eps 必须仍给出 SPD。"""
        X = rand_signal(b=2, nb=1, nw=1, n=20, tw=8, seed=23)
        for est in ("oas", "lwf", "scm"):
            assert is_spd(trial_covariance(X, estimator=est)), est

    def test_is_spd_detects_bad_input(self):
        n = 5
        assert not is_spd(np.zeros((n, n)))
        assert not is_spd(-np.eye(n))
        A = np.eye(n).copy()
        A[0, 1] = 0.5                          # 非对称
        assert not is_spd(A)
        assert not is_spd(np.full((n, n), np.nan))
        assert is_spd(np.eye(n))
        # 至少一个矩阵不合格 -> 整体 False
        batch = np.stack([np.eye(n), np.zeros((n, n))])
        assert not is_spd(batch)

    def test_is_spd_scale_invariant(self):
        C = rand_spd(6, seed=24)
        assert is_spd(C) and is_spd(C * 1e-6) and is_spd(C * 1e6)

    def test_shrinkage_range_validated(self):
        X = rand_signal(b=2, nb=1, nw=1, n=4, tw=30, seed=25)
        with pytest.raises(ValueError):
            trial_covariance(X, estimator="shrinkage", shrinkage=1.5)
        with pytest.raises(ValueError):
            trial_covariance(X, estimator="bogus")
        with pytest.raises(ValueError):
            trial_covariance(np.zeros((2, 3, 4)))

    def test_regularize_spd_lifts_negative_eigenvalues(self):
        V = np.linalg.qr(RNG.normal(size=(6, 6)))[0]
        C = (V * np.array([1.0, 0.5, 0.1, 0.0, -0.2, -1.0])[None, :]) @ V.T
        assert is_spd(regularize_spd(0.5 * (C + C.T), eps=1e-4))


# ============================================================== 切空间
class TestTangentSpace:
    def test_fit_transform_shape(self):
        C = trial_covariance(rand_signal(b=8, nb=3, nw=2, n=6, tw=50, seed=26))
        m = TangentSpaceMapper()
        Tan = m.fit_transform(C)
        assert Tan.shape == C.shape
        assert m.references_.shape == (3, 6, 6)
        assert np.allclose(Tan, np.swapaxes(Tan, -1, -2), atol=1e-10)

    def test_transform_before_fit_raises_runtime_error(self):
        C = trial_covariance(rand_signal(b=2, nb=1, nw=1, n=4, tw=40, seed=27))
        m = TangentSpaceMapper()
        with pytest.raises(RuntimeError):
            m.transform(C)
        with pytest.raises(RuntimeError):
            _ = m.references_

    def test_reference_maps_to_zero(self):
        """参考点本身映射到 0（白化坐标的定义性质）。"""
        C = trial_covariance(rand_signal(b=10, nb=2, nw=1, n=5, tw=60, seed=28))
        m = TangentSpaceMapper().fit(C)
        G = m.references_
        ref_in = G[None, :, None, :, :]                     # (1,Nb,1,N,N)
        assert np.allclose(m.transform(ref_in), 0.0, atol=1e-8)

    def test_per_band_false_shares_reference(self):
        C = trial_covariance(rand_signal(b=6, nb=3, nw=1, n=5, tw=50, seed=29))
        m = TangentSpaceMapper(per_band=False).fit(C)
        R = m.references_
        assert np.allclose(R[0], R[1]) and np.allclose(R[1], R[2])

    def test_shape_mismatch_raises(self):
        C = trial_covariance(rand_signal(b=4, nb=2, nw=1, n=5, tw=40, seed=30))
        m = TangentSpaceMapper().fit(C)
        bad = trial_covariance(rand_signal(b=4, nb=3, nw=1, n=5, tw=40, seed=31))
        with pytest.raises(ValueError):
            m.transform(bad)

    def test_vectorize_roundtrip_and_dim(self):
        Tan = np.zeros((3, 2, 2, 5, 5))
        A = RNG.normal(size=(3, 2, 2, 5, 5))
        Tan = A + np.swapaxes(A, -1, -2)
        V = vectorize_tangent(Tan)
        assert V.shape == (3, tangent_vector_dim(2, 2, 5))
        back = unvectorize_tangent(V, 2, 2, 5)
        assert np.allclose(back, Tan, atol=1e-12)

    def test_vectorize_preserves_frobenius_inner_product(self):
        A = RNG.normal(size=(2, 1, 1, 6, 6))
        T = A + np.swapaxes(A, -1, -2)
        V = vectorize_tangent(T)
        assert abs(float(V[0] @ V[1]) - float(np.sum(T[0] * T[1]))) < 1e-9


# ================================================== 泄漏回归测试（核心）
class TestNoLeakage:
    """SPEC §4 第 2 条 / PAPER_BRIEF §7 第 5 条的回归测试。"""

    @staticmethod
    def _data(seed=40):
        rng = np.random.default_rng(seed)
        n, nb, nw, tw = 6, 2, 2, 60
        b = 24
        X = rng.normal(size=(b, nb, nw, n, tw))
        # 让"测试折"分布明显不同：乘一个空间混合矩阵
        mix = np.eye(n) + 0.8 * rng.normal(size=(n, n)) / np.sqrt(n)
        X[b // 2:] = np.einsum("ij,bmwjt->bmwit", mix, X[b // 2:])
        C = trial_covariance(X)
        train = np.arange(b // 2)
        test = np.arange(b // 2, b)
        return C, train, test

    def test_references_come_from_train_fold_only(self):
        """``references_`` 必须逐元素等于手工用**训练折**算的 Karcher 均值。"""
        C, train, test = self._data()
        m = TangentSpaceMapper(per_band=True).fit(C[train])
        nb, n = C.shape[1], C.shape[3]
        for jb in range(nb):
            manual = riemannian_mean(C[train][:, jb].reshape((-1, n, n)),
                                     metric="riemann", tol=1e-8, max_iter=100)
            assert np.allclose(m.references_[jb], manual, atol=1e-10), jb

    def test_references_differ_from_all_data_mean(self):
        """若不小心把测试折也 fit 进去，参考均值会明显不同 —— 反向确认。"""
        C, train, test = self._data()
        m_train = TangentSpaceMapper().fit(C[train])
        m_all = TangentSpaceMapper().fit(C)
        diff = np.max(np.abs(m_train.references_ - m_all.references_))
        scale = np.max(np.abs(m_train.references_))
        assert diff > 1e-3 * scale, "构造的训练/测试分布差异太小，测试无判别力"

    def test_transform_does_not_change_references(self):
        C, train, test = self._data()
        m = TangentSpaceMapper().fit(C[train])
        before = m.references_.copy()
        m.transform(C)                      # 对全部试次（含测试）做 transform
        m.transform(C[test])
        assert np.array_equal(before, m.references_)

    def test_fit_transform_on_test_fold_is_not_the_same_as_transform(self):
        """``fit_transform(C_test)`` 与 ``transform(C_test)`` 必须不同
        —— 证明 transform 真的用了训练折参考点。"""
        C, train, test = self._data()
        m = TangentSpaceMapper().fit(C[train])
        proper = m.transform(C[test])
        leaky = TangentSpaceMapper().fit_transform(C[test])
        assert not np.allclose(proper, leaky, atol=1e-6)

    def test_session_alignment_fits_only_train_groups(self):
        C, train, test = self._data(41)
        meta = pd.DataFrame({
            "subject": [1] * len(C),
            "session": [1] * len(train) + [2] * len(test),
            "run": 1, "trial_idx": np.arange(len(C)), "label": "a",
        })
        al = RiemannianSessionRecentering(level="session").fit(C, meta, train)
        keys = list(al.group_means_)
        assert len(keys) == 1 and "session=1" in keys[0]
        # 手工核对训练组均值
        n = C.shape[3]
        for jb in range(C.shape[1]):
            manual = riemannian_mean(C[train][:, jb].reshape((-1, n, n)))
            assert np.allclose(al.group_means_[keys[0]][jb], manual, atol=1e-10)

    def test_session_alignment_transform_before_fit_raises(self):
        C, train, _ = self._data(42)
        meta = pd.DataFrame({"subject": 1, "session": 1, "run": 1,
                             "trial_idx": np.arange(len(C)), "label": "a"})
        with pytest.raises(RuntimeError):
            RiemannianSessionRecentering().transform(C, meta)


# ========================================================== 会话对齐
class TestSessionAlignment:
    @staticmethod
    def _make(seed=50, n_sub=2, n_ses=2, per=6):
        rng = np.random.default_rng(seed)
        n, nb, nw, tw = 5, 2, 1, 60
        rows, blocks = [], []
        for s in range(1, n_sub + 1):
            for ses in range(1, n_ses + 1):
                mix = np.eye(n) + 0.7 * rng.normal(size=(n, n)) / np.sqrt(n)
                Xg = rng.normal(size=(per, nb, nw, n, tw))
                blocks.append(np.einsum("ij,bmwjt->bmwit", mix, Xg))
                for t in range(per):
                    rows.append({"subject": s, "session": ses, "run": 1,
                                 "trial_idx": t, "label": "a"})
        C = trial_covariance(np.concatenate(blocks, axis=0))
        return C, pd.DataFrame(rows)

    def test_recentering_makes_group_mean_identity(self):
        C, meta = self._make()
        al = RiemannianSessionRecentering(level="session").fit(
            C, meta, np.arange(len(C)))
        Ca = al.transform(C, meta)
        n = C.shape[3]
        keys = al._keys(meta)
        for k in pd.unique(keys):
            sel = np.flatnonzero(keys == k)
            for jb in range(C.shape[1]):
                M = riemannian_mean(Ca[sel][:, jb].reshape((-1, n, n)),
                                    tol=1e-10, max_iter=200)
                assert np.allclose(M, np.eye(n), atol=1e-5), (k, jb)

    def test_level_none_is_identity(self):
        C, meta = self._make(51)
        al = RiemannianSessionRecentering(level="none").fit(C, meta, np.arange(4))
        assert np.array_equal(al.transform(C, meta), C)

    def test_output_still_spd(self):
        C, meta = self._make(52)
        for level in ("session", "subject"):
            for fb in ("transductive", "train_global", "identity"):
                al = RiemannianSessionRecentering(level=level, fallback=fb)
                al.fit(C, meta, np.arange(len(C) // 2))
                assert is_spd(al.transform(C, meta)), (level, fb)

    def test_train_global_fallback_ignores_test_data(self):
        """``fallback="train_global"`` 下，未见组的白化矩阵必须来自训练折全局均值。"""
        C, meta = self._make(53)
        tr = np.flatnonzero((meta["session"] == 1).to_numpy())
        al = RiemannianSessionRecentering(level="session", fallback="train_global")
        al.fit(C, meta, tr)
        out = al.transform(C, meta)
        # 改变测试会话的数据不应改变训练会话的输出
        C2 = C.copy()
        C2[meta["session"].to_numpy() == 2] *= 3.0
        al2 = RiemannianSessionRecentering(level="session", fallback="train_global")
        al2.fit(C2, meta, tr)
        out2 = al2.transform(C2, meta)
        assert np.allclose(out[tr], out2[tr], atol=1e-10)

    def test_bad_level_and_fallback_rejected(self):
        with pytest.raises(ValueError):
            RiemannianSessionRecentering(level="bogus")
        with pytest.raises(ValueError):
            RiemannianSessionRecentering(fallback="bogus")


# ================================================================ 纤维
class TestFiber:
    def test_build_node_fibers_exact_index_mapping(self):
        """SPEC §1 的核心约定：``F[i,n,b*Nw+m,:] == Tan[i,b,m][n,:]``（精确相等）。"""
        b, nb, nw, n = 3, 4, 3, 5
        # 手工构造可辨识的 Tan：每个元素编码其完整索引
        Tan = np.zeros((b, nb, nw, n, n))
        for i in range(b):
            for jb in range(nb):
                for jw in range(nw):
                    for r in range(n):
                        for c in range(n):
                            Tan[i, jb, jw, r, c] = (((i * 100 + jb) * 10 + jw) * 10
                                                    + r) * 10 + c
        F = build_node_fibers(Tan)
        assert F.shape == (b, n, nb * nw, n)
        for i in range(b):
            for jb in range(nb):
                for jw in range(nw):
                    s = jb * nw + jw
                    for node in range(n):
                        assert np.array_equal(F[i, node, s, :],
                                              Tan[i, jb, jw, node, :].astype(np.float32)), \
                            (i, jb, jw, node)

    def test_fibers_differ_across_nodes(self):
        """禁止把全局向量复制给所有节点：不同节点的纤维必须不同。"""
        C = trial_covariance(rand_signal(b=4, nb=2, nw=2, n=6, tw=50, seed=60))
        Tan = TangentSpaceMapper().fit_transform(C)
        F = build_node_fibers(Tan)
        for a in range(F.shape[1]):
            for bb in range(a + 1, F.shape[1]):
                assert not np.allclose(F[:, a], F[:, bb]), (a, bb)

    def test_unfold_fiber_inverse(self):
        Tan = RNG.normal(size=(2, 3, 4, 5, 5))
        Tan = Tan + np.swapaxes(Tan, -1, -2)
        F = build_node_fibers(Tan)
        G = unfold_fiber(F, 3, 4)
        assert G.shape == (2, 5, 3, 4, 5)
        assert np.allclose(G, np.transpose(Tan, (0, 3, 1, 2, 4)).astype(np.float32))
        with pytest.raises(ValueError):
            unfold_fiber(F, 3, 5)

    def test_fiber_statistics_shape_and_names(self):
        nb, nw, n = 3, 4, 6
        F = RNG.normal(size=(5, n, nb * nw, n)).astype(np.float32)
        S = fiber_statistics(F, n_bands=nb, n_windows=nw)
        assert S.shape == (5, n, fiber_stat_dim(nb, n))
        names = fiber_stat_names(nb, n)
        assert len(names) == S.shape[2]
        assert len(FIBER_STAT_NAMES) == 9
        assert len(set(names)) == len(names)

    def test_fiber_statistics_adjacent_ops_are_within_band(self):
        """相邻窗差分必须在 $N_w$ 轴上，**不跨频带** —— 用常数窗内数据验证。

        构造：每个频带内的 3 个子窗完全相同（窗内差分应为 0），但不同频带
        取值不同（若错误地跨频带差分，abs_diff 就不会是 0）。
        """
        nb, nw, n = 3, 3, 4
        g = np.zeros((2, n, nb, nw, n))
        for jb in range(nb):
            g[:, :, jb, :, :] = float(jb + 1)     # 频带内恒定，频带间不同
        F = g.reshape((2, n, nb * nw, n)).astype(np.float32)
        S = fiber_statistics(F, n_bands=nb, n_windows=nw)
        names = fiber_stat_names(nb, n)
        idx = [i for i, s in enumerate(names) if s.startswith("abs_diff")]
        assert np.allclose(S[:, :, idx], 0.0), "abs_diff 不为 0 说明跨频带做了差分"
        idx = [i for i, s in enumerate(names) if s.startswith("adj_deform")]
        assert np.allclose(S[:, :, idx], 0.0)
        idx = [i for i, s in enumerate(names) if s.startswith("slope")]
        assert np.allclose(S[:, :, idx], 0.0)
        idx = [i for i, s in enumerate(names) if s.startswith("mean[b0")]
        assert np.allclose(S[:, :, idx], 1.0)
        idx = [i for i, s in enumerate(names) if s.startswith("mean[b2")]
        assert np.allclose(S[:, :, idx], 3.0)

    def test_fiber_statistics_slope_is_least_squares(self):
        nb, nw, n = 1, 5, 3
        m = np.arange(nw, dtype=float)
        g = np.zeros((1, n, nb, nw, n))
        g[0, :, 0, :, :] = (2.0 * m)[:, None]              # 斜率恒为 2
        F = g.reshape((1, n, nb * nw, n)).astype(np.float32)
        S = fiber_statistics(F, n_bands=nb, n_windows=nw)
        names = fiber_stat_names(nb, n)
        idx = [i for i, s in enumerate(names) if s.startswith("slope")]
        assert np.allclose(S[0, :, idx], 2.0, atol=1e-5)

    def test_fiber_statistics_single_window(self):
        S = fiber_statistics(RNG.normal(size=(2, 4, 3, 4)).astype(np.float32),
                             n_bands=3, n_windows=1)
        assert S.shape == (2, 4, fiber_stat_dim(3, 4))
        assert np.all(np.isfinite(S))

    def test_fiber_statistics_rejects_bad_shape(self):
        with pytest.raises(ValueError):
            fiber_statistics(RNG.normal(size=(2, 4, 3)).astype(np.float32))
        with pytest.raises(ValueError):
            fiber_statistics(RNG.normal(size=(2, 4, 7, 4)).astype(np.float32),
                             n_bands=2, n_windows=3)

    def test_dynamic_connectivity_stats(self):
        Xb = RNG.normal(size=(4, 2, 5, 200))
        D = dynamic_connectivity_stats(Xb, sfreq=250.0, n_windows=3)
        assert D.shape == (4, 5, len(DFC_STAT_NAMES) * 2 * 5)
        assert len(dfc_stat_names(2, 5)) == D.shape[2]
        assert np.all(np.isfinite(D))

    def test_dynamic_connectivity_stats_overlap_and_measure(self):
        Xb = RNG.normal(size=(3, 1, 4, 128))
        for ov in (0.0, 0.5):
            for meas in ("corr", "cov"):
                D = dynamic_connectivity_stats(Xb, n_windows=4, overlap=ov,
                                               measure=meas)
                assert D.shape == (3, 4, len(DFC_STAT_NAMES) * 1 * 4)
        with pytest.raises(ValueError):
            dynamic_connectivity_stats(Xb, measure="bogus")
        with pytest.raises(ValueError):
            dynamic_connectivity_stats(Xb, overlap=1.0)

    def test_dfc_is_not_riemannian(self):
        """关键对照的定义性质：dFC 特征对 SPD 的仿射变换**不**不变
        （黎曼切空间特征则在会话重心化后近似不变）。"""
        Xb = RNG.normal(size=(3, 1, 5, 128))
        G = np.eye(5) + 0.5 * RNG.normal(size=(5, 5)) / np.sqrt(5)
        D0 = dynamic_connectivity_stats(Xb, n_windows=3)
        D1 = dynamic_connectivity_stats(np.einsum("ij,bmjt->bmit", G, Xb), n_windows=3)
        assert not np.allclose(D0, D1, atol=1e-3)


# ================================================ 与 pyriemann 交叉校验
class TestAgainstPyriemann:
    """用 pyriemann 作为参考实现交叉校验（最小环境自动跳过）。"""

    def test_base_matrix_functions(self):
        pr = pytest.importorskip("pyriemann")
        from pyriemann.utils.base import expm, invsqrtm, logm, sqrtm

        C = rand_spd(8, seed=70)
        assert np.allclose(logm_spd(C), logm(C), atol=1e-10)
        assert np.allclose(sqrtm_spd(C), sqrtm(C), atol=1e-10)
        assert np.allclose(invsqrtm_spd(C), invsqrtm(C), atol=1e-10)
        S = logm_spd(C)
        assert np.allclose(expm_spd(S), expm(S), atol=1e-10)

    def test_base_matrix_functions_batched(self):
        pytest.importorskip("pyriemann")
        from pyriemann.utils.base import logm, sqrtm

        C = rand_spd(6, 7, seed=71)
        assert np.allclose(logm_spd(C), logm(C), atol=1e-10)
        assert np.allclose(sqrtm_spd(C), sqrtm(C), atol=1e-10)

    def test_distance_riemann(self):
        pytest.importorskip("pyriemann")
        from pyriemann.utils.distance import distance_riemann as pr_dist

        for seed in (72, 73, 74):
            A, B = rand_spd(7, seed=seed), rand_spd(7, seed=seed + 100)
            mine = distance_riemann(A, B)
            ref = float(np.asarray(pr_dist(A, B)).reshape(-1)[0])
            assert abs(mine - ref) < 1e-8 * max(1.0, ref), (seed, mine, ref)

    def test_riemannian_mean(self):
        pytest.importorskip("pyriemann")
        from pyriemann.utils.mean import mean_riemann

        C = rand_spd(8, 20, seed=75)
        mine = riemannian_mean(C, tol=1e-12, max_iter=300)
        ref = mean_riemann(C, tol=1e-12, maxiter=300)
        assert np.allclose(mine, ref, rtol=1e-6, atol=1e-9), \
            "与 pyriemann 的 Karcher 均值偏差过大: %.3e" % np.max(np.abs(mine - ref))

    def test_tangent_space_layer(self):
        """比较 ``logm(G^{-1/2} C G^{-1/2})`` 这一层（pyriemann 还会额外做
        上三角向量化并对非对角元乘 sqrt(2)，约定不同，故在矩阵层比较）。"""
        pytest.importorskip("pyriemann")
        from pyriemann.tangentspace import TangentSpace
        from pyriemann.utils.base import invsqrtm, logm

        C = trial_covariance(rand_signal(b=20, nb=1, nw=1, n=6, tw=80, seed=76))
        mine = TangentSpaceMapper(per_band=True).fit(C)
        flat = C[:, 0, 0]                                  # (B,N,N)

        ts = TangentSpace(metric="riemann").fit(flat)
        # 1) 参考点一致
        assert np.allclose(mine.references_[0], ts.reference_, rtol=1e-6, atol=1e-9)
        # 2) 白化 + logm 一层一致
        Gi = invsqrtm(ts.reference_)
        ref_mat = logm(np.einsum("ij,bjk,kl->bil", Gi, flat, Gi))
        assert np.allclose(mine.transform(C)[:, 0, 0], ref_mat, atol=1e-9)

    def test_tangent_space_vectorization_convention(self):
        """我们的 ``vectorize_tangent`` 与 pyriemann ``TangentSpace.transform``
        在 sqrt(2) 约定下应当一致（上三角顺序也需一致）。"""
        pytest.importorskip("pyriemann")
        from pyriemann.tangentspace import TangentSpace

        C = trial_covariance(rand_signal(b=15, nb=1, nw=1, n=5, tw=80, seed=77))
        flat = C[:, 0, 0]
        ts = TangentSpace(metric="riemann").fit(flat)
        ref_vec = ts.transform(flat)
        mine = TangentSpaceMapper().fit(C)
        my_vec = vectorize_tangent(mine.transform(C), use_sqrt2=True)
        assert my_vec.shape == ref_vec.shape
        assert np.allclose(my_vec, ref_vec, atol=1e-8), \
            "上三角/sqrt(2) 约定与 pyriemann 不一致，最大偏差 %.3e" % \
            np.max(np.abs(my_vec - ref_vec))
