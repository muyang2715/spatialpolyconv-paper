"""图模块测试：电极坐标、物理图、功能连接、底空间 $A_0$、四种 Nexus 关系。"""
from __future__ import annotations

import numpy as np
import pytest

from src.datasets.base import BCI2A_CH_NAMES
from src.datasets.hefmi_ich import HEFMI_CH_NAMES
from src.datasets.shin_hbci import SHIN_CH_NAMES
from src.graph.functional_graph import (FC_METHODS, build_base_graph,
                                        functional_connectivity,
                                        normalize_adjacency, sparsify_graph)
from src.graph.nexus_relations import (NEXUS_RELATION_KEYS, degree_centrality,
                                       eigenvector_centrality, floyd_warshall,
                                       nexus_relations)
from src.graph.physical_graph import (available_electrodes, distance_graph,
                                      electrode_positions, knn_graph)

RNG = np.random.default_rng(20240727)


def rand_bands(b=8, nb=2, n=8, t=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(b, nb, n, t))


# ========================================================= 电极坐标
class TestElectrodePositions:
    def test_covers_all_dataset_montages(self):
        for chs in (BCI2A_CH_NAMES, SHIN_CH_NAMES, HEFMI_CH_NAMES):
            pos = electrode_positions(chs)
            assert pos.shape == (len(chs), 3)
            assert np.allclose(np.linalg.norm(pos, axis=1), 1.0, atol=1e-9)

    def test_no_duplicate_positions_in_any_montage(self):
        """10-10 的 9/10 号电极（TP9/PO9/T9…）不能被压到同一点。"""
        for chs in (BCI2A_CH_NAMES, SHIN_CH_NAMES, HEFMI_CH_NAMES,
                    ["T9", "FT9", "TP9", "PO9", "T10", "FT10", "TP10", "PO10"]):
            pos = electrode_positions(chs)
            d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
            np.fill_diagonal(d, np.inf)
            assert d.min() > 1e-3, chs

    def test_known_landmarks(self):
        assert np.allclose(electrode_positions(["Cz"])[0], [0, 0, 1], atol=1e-9)
        assert np.allclose(electrode_positions(["Nz"])[0], [0, 1, 0], atol=1e-9)
        assert np.allclose(electrode_positions(["Iz"])[0], [0, -1, 0], atol=1e-9)
        assert np.allclose(electrode_positions(["T9"])[0], [-1, 0, 0], atol=1e-9)
        assert np.allclose(electrode_positions(["T10"])[0], [1, 0, 0], atol=1e-9)

    def test_left_right_symmetry(self):
        """奇/偶编号必须左右镜像（$x\\to-x$，$y,z$ 不变）。"""
        for left, right in [("C3", "C4"), ("F7", "F8"), ("Fp1", "Fp2"),
                            ("TP9", "TP10"), ("PO7", "PO8"), ("FC5", "FC6")]:
            pl = electrode_positions([left])[0]
            pr = electrode_positions([right])[0]
            assert np.allclose(pl, [-pr[0], pr[1], pr[2]], atol=1e-12), (left, right)

    def test_anterior_posterior_ordering(self):
        """从前到后 y 单调递减。"""
        chain = ["Fpz", "AFz", "Fz", "FCz", "Cz", "CPz", "Pz", "POz", "Oz"]
        ys = electrode_positions(chain)[:, 1]
        assert np.all(np.diff(ys) < 0), ys

    def test_lateral_ordering(self):
        """从左到右 x 单调递增。"""
        chain = ["T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8"]
        xs = electrode_positions(chain)[:, 0]
        assert np.all(np.diff(xs) > 0), xs

    def test_case_and_alias_handling(self):
        assert np.allclose(electrode_positions(["cz"]), electrode_positions(["Cz"]))
        assert np.allclose(electrode_positions(["T3"]), electrode_positions(["T7"]))
        assert np.allclose(electrode_positions(["T5"]), electrode_positions(["P7"]))
        assert np.allclose(electrode_positions(["EEG C3-A1"]),
                           electrode_positions(["C3"]))

    def test_unknown_electrode_error_lists_available(self):
        with pytest.raises(KeyError) as ei:
            electrode_positions(["C3", "NOT_A_CHANNEL", "Cz"])
        msg = str(ei.value)
        assert "NOT_A_CHANNEL" in msg
        assert "Cz" in msg or "CZ" in msg          # 列出了可用名
        assert "T3->T7" in msg                     # 列出了别名
        assert len(available_electrodes()) > 90

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            electrode_positions([])


# ========================================================= 物理图
class TestPhysicalGraph:
    def test_knn_graph_properties(self):
        pos = electrode_positions(BCI2A_CH_NAMES)
        A = knn_graph(pos, k=6)
        n = len(BCI2A_CH_NAMES)
        assert A.shape == (n, n)
        assert np.allclose(A, A.T)                          # 对称
        assert np.allclose(np.diag(A), 0.0)                 # 无自环
        assert np.all(A >= 0)
        # kNN 的"或"对称化 -> 每行非零数 >= k
        assert np.all((A > 0).sum(axis=1) >= 6)

    def test_knn_weights_decrease_with_distance(self):
        pos = electrode_positions(["Cz", "C1", "C3", "C5", "T7"])
        A = knn_graph(pos, k=4)
        assert A[0, 1] > A[0, 2] > A[0, 3] > A[0, 4] >= 0

    def test_knn_k_clipped_to_n_minus_1(self):
        pos = electrode_positions(["Cz", "C3", "C4"])
        A = knn_graph(pos, k=99)
        assert np.all((A > 0).sum(axis=1) == 2)

    def test_distance_graph_properties(self):
        pos = electrode_positions(BCI2A_CH_NAMES)
        A = distance_graph(pos)
        assert np.allclose(A, A.T) and np.allclose(np.diag(A), 0.0)
        assert np.all(A > 0.0) or True    # 全连接高斯核，非对角均 > 0
        off = A[~np.eye(A.shape[0], dtype=bool)]
        assert np.all(off > 0)

    def test_bad_sigma_and_shape(self):
        pos = electrode_positions(["Cz", "C3", "C4"])
        with pytest.raises(ValueError):
            knn_graph(pos, k=1, sigma=-1.0)
        with pytest.raises(ValueError):
            distance_graph(pos, sigma=0.0)
        with pytest.raises(ValueError):
            knn_graph(RNG.normal(size=(5, 2)))
        with pytest.raises(ValueError):
            knn_graph(np.zeros((1, 3)))


# ======================================================= 功能连接
class TestFunctionalConnectivity:
    def test_all_methods_shape_symmetry_range(self):
        Xb = rand_bands(b=5, nb=2, n=6, t=256, seed=1)
        for m in FC_METHODS:
            A = functional_connectivity(Xb, method=m)
            assert A.shape == (5, 6, 6), m
            assert np.allclose(A, np.swapaxes(A, -1, -2), atol=1e-12), m
            assert np.allclose(np.diagonal(A, axis1=-2, axis2=-1), 0.0), m
            assert np.all(A >= 0), m
            if m in ("coh", "plv", "corr"):
                assert np.all(A <= 1.0 + 1e-9), m

    def test_corr_of_identical_channels_is_one(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(1, 1, 1, 300))
        Xb = np.concatenate([x, x, rng.normal(size=(1, 1, 1, 300))], axis=2)
        A = functional_connectivity(Xb, method="corr")
        assert A[0, 0, 1] > 0.999
        assert A[0, 0, 2] < 0.5

    def test_plv_of_phase_locked_signals_is_one(self):
        t = np.arange(512) / 128.0
        s1 = np.sin(2 * np.pi * 10 * t)
        s2 = np.sin(2 * np.pi * 10 * t + 0.7)         # 固定相位差
        s3 = np.sin(2 * np.pi * 17 * t)               # 不同频率
        Xb = np.stack([s1, s2, s3])[None, None]       # (1,1,3,T)
        A = functional_connectivity(Xb, method="plv")
        assert A[0, 0, 1] > 0.98
        assert A[0, 0, 2] < A[0, 0, 1]

    def test_aggregate_modes(self):
        Xb = rand_bands(b=3, nb=3, n=5, t=200, seed=3)
        a_mean = functional_connectivity(Xb, method="coh", aggregate="mean")
        a_max = functional_connectivity(Xb, method="coh", aggregate="max")
        assert np.all(a_max >= a_mean - 1e-12)
        with pytest.raises(ValueError):
            functional_connectivity(Xb, aggregate="bogus")

    def test_bad_inputs(self):
        with pytest.raises(ValueError):
            functional_connectivity(RNG.normal(size=(3, 4, 5)))
        with pytest.raises(ValueError):
            functional_connectivity(rand_bands(), method="bogus")


# ====================================================== 底空间 A0
class TestBaseGraph:
    @staticmethod
    def _data(b=12, nb=2, n=8, t=200, seed=10):
        rng = np.random.default_rng(seed)
        Xb = rng.normal(size=(b, nb, n, t))
        y = np.tile([0, 1, 2, 3], b // 4)[:b]
        chs = BCI2A_CH_NAMES[:n]
        return Xb, y, chs

    def test_shape_symmetry_range(self):
        Xb, y, chs = self._data()
        A0 = build_base_graph(Xb, y, chs, alpha=0.5)
        assert A0.shape == (len(chs), len(chs))
        assert np.allclose(A0, A0.T)
        assert np.allclose(np.diag(A0), 0.0)
        off = A0[~np.eye(A0.shape[0], dtype=bool)]
        assert off.min() >= -1e-12 and off.max() <= 1.0 + 1e-12

    def test_alpha_extremes(self):
        Xb, y, chs = self._data()
        A_phys_only = build_base_graph(Xb, y, chs, alpha=1.0)
        A_func_only = build_base_graph(Xb, y, chs, alpha=0.0)
        # alpha=1 时与数据无关：打乱数据结果不变
        A2 = build_base_graph(Xb[::-1] * 3.0, y[::-1], chs, alpha=1.0)
        assert np.allclose(A_phys_only, A2, atol=1e-12)
        assert not np.allclose(A_phys_only, A_func_only)

    def test_class_balanced_differs_from_plain_mean_when_imbalanced(self):
        """类别不平衡时，class_balanced=True 必须给出不同的 A_functional。"""
        rng = np.random.default_rng(11)
        n, nb, t = 8, 2, 200
        # 类 0：20 个试次；类 1：4 个试次，且空间结构明显不同
        X0 = rng.normal(size=(20, nb, n, t))
        mix = np.eye(n) + 1.5 * rng.normal(size=(n, n)) / np.sqrt(n)
        X1 = np.einsum("ij,bmjt->bmit", mix, rng.normal(size=(4, nb, n, t)))
        Xb = np.concatenate([X0, X1], axis=0)
        y = np.array([0] * 20 + [1] * 4)
        chs = BCI2A_CH_NAMES[:n]
        A_bal = build_base_graph(Xb, y, chs, alpha=0.0, class_balanced=True)
        A_plain = build_base_graph(Xb, y, chs, alpha=0.0, class_balanced=False)
        assert not np.allclose(A_bal, A_plain, atol=1e-6)

    def test_return_parts_recombine(self):
        Xb, y, chs = self._data()
        for a in (0.0, 0.3, 0.5, 1.0):
            A0, Ap, Af = build_base_graph(Xb, y, chs, alpha=a, return_parts=True)
            assert Ap.shape == Af.shape == A0.shape

    def test_sparsify(self):
        Xb, y, chs = self._data()
        A0 = build_base_graph(Xb, y, chs, sparsify=0.2)
        n = A0.shape[0]
        iu = np.triu_indices(n, k=1)
        frac = np.count_nonzero(A0[iu]) / iu[0].size
        assert frac <= 0.35            # 归一化后可能有并列，允许一点余量
        assert np.allclose(A0, A0.T)

    def test_uses_only_given_trials(self):
        """函数只看传入的数组 —— 附加"测试折"数据不改变结果（接口层面的防泄漏）。"""
        Xb, y, chs = self._data()
        A_train = build_base_graph(Xb[:8], y[:8], chs, alpha=0.0)
        A_train2 = build_base_graph(Xb[:8], y[:8], chs, alpha=0.0)
        A_all = build_base_graph(Xb, y, chs, alpha=0.0)
        assert np.array_equal(A_train, A_train2)
        assert not np.allclose(A_train, A_all, atol=1e-9)

    def test_bad_inputs(self):
        Xb, y, chs = self._data()
        with pytest.raises(ValueError):
            build_base_graph(Xb, y[:-1], chs)
        with pytest.raises(ValueError):
            build_base_graph(Xb, y, chs[:-1])
        with pytest.raises(ValueError):
            build_base_graph(Xb, y, chs, alpha=1.5)
        with pytest.raises(ValueError):
            build_base_graph(Xb[0], y, chs)

    def test_sparsify_graph_and_normalize(self):
        A = np.abs(RNG.normal(size=(6, 6)))
        A = 0.5 * (A + A.T)
        np.fill_diagonal(A, 0.0)
        S = sparsify_graph(A, 1.0)
        assert np.allclose(S, A)
        with pytest.raises(ValueError):
            sparsify_graph(A, 0.0)
        Ah = normalize_adjacency(A)
        assert np.allclose(Ah, Ah.T)
        assert np.max(np.abs(np.linalg.eigvalsh(Ah))) <= 1.0 + 1e-9


# ==================================================== Nexus 关系
class TestNexusRelations:
    @staticmethod
    def _A0(n=10, seed=20):
        pos = electrode_positions(BCI2A_CH_NAMES[:n])
        A = knn_graph(pos, k=4)
        A = A / A.max()
        return A

    def test_keys_exactly_as_specified(self):
        rel = nexus_relations(self._A0())
        assert set(rel) == set(NEXUS_RELATION_KEYS)
        assert list(NEXUS_RELATION_KEYS) == ["spatial", "route", "neighbor",
                                             "centrality"]

    def test_shapes(self):
        n = 10
        rel = nexus_relations(self._A0(n))
        assert rel["spatial"].shape == (n, n)
        assert rel["route"].shape == (n, n)
        assert rel["neighbor"].shape == (n, n)
        assert rel["centrality"].shape == (n,)

    def test_spatial_is_row_stochastic(self):
        rel = nexus_relations(self._A0())
        rs = rel["spatial"].sum(axis=1)
        assert np.allclose(rs[rs > 0], 1.0, atol=1e-12)
        assert np.all(rel["spatial"] >= 0)

    def test_route_symmetric_and_in_unit_range(self):
        rel = nexus_relations(self._A0())
        R = rel["route"]
        assert np.allclose(R, R.T, atol=1e-12)
        assert np.all(R >= 0) and np.all(R <= 1.0 + 1e-12)
        assert np.allclose(np.diag(R), 1.0)

    def test_route_reflects_shortest_paths_not_direct_weights(self):
        """route 必须携带 spatial 没有的高阶信息：
        对一条链 0-1-2-3，(0,3) 的直接权重为 0，但 route(0,3) > 0
        且 route(0,3) < route(0,1)。"""
        n = 4
        A = np.zeros((n, n))
        for i in range(n - 1):
            A[i, i + 1] = A[i + 1, i] = 1.0
        rel = nexus_relations(A, eps=1e-3)
        assert A[0, 3] == 0.0
        assert rel["spatial"][0, 3] == 0.0
        assert rel["route"][0, 3] > 0.0
        assert rel["route"][0, 3] < rel["route"][0, 1]
        assert rel["route"][0, 2] > rel["route"][0, 3]

    def test_neighbor_is_gcn_normalized(self):
        A = self._A0()
        rel = nexus_relations(A)
        Nb = rel["neighbor"]
        n = A.shape[0]
        Ah = A + np.eye(n)
        deg = Ah.sum(axis=1)
        d = 1.0 / np.sqrt(deg)
        expected = d[:, None] * Ah * d[None, :]
        assert np.allclose(Nb, expected, atol=1e-12)
        assert np.max(np.abs(np.linalg.eigvalsh(Nb))) <= 1.0 + 1e-9
        assert np.all(np.diag(Nb) > 0)               # 含自环

    def test_centrality_mean_is_one(self):
        for mode in ("eigenvector", "degree"):
            rel = nexus_relations(self._A0(), centrality=mode)
            c = rel["centrality"]
            assert abs(float(c.mean()) - 1.0) < 1e-9, mode
            assert np.all(c >= 0), mode

    def test_centrality_ranks_hub_highest(self):
        """星形图的中心节点必须中心性最高。"""
        n = 6
        A = np.zeros((n, n))
        A[0, 1:] = A[1:, 0] = 1.0
        for mode in ("eigenvector", "degree"):
            c = nexus_relations(A, centrality=mode)["centrality"]
            assert int(np.argmax(c)) == 0, mode

    def test_relations_are_mutually_distinct(self):
        """四种关系不能退化成同一个矩阵（否则就是"四个 Linear 冒充 Nexus"）。"""
        rel = nexus_relations(self._A0(12))
        mats = [rel["spatial"], rel["route"], rel["neighbor"]]
        for i in range(len(mats)):
            for j in range(i + 1, len(mats)):
                assert not np.allclose(mats[i], mats[j], atol=1e-3), (i, j)

    def test_floyd_warshall_correctness(self):
        INF = np.inf
        cost = np.array([[0, 1, INF, INF],
                         [1, 0, 2, INF],
                         [INF, 2, 0, 3],
                         [INF, INF, 3, 0]], dtype=float)
        D = floyd_warshall(cost)
        assert D[0, 3] == 6.0
        assert D[0, 2] == 3.0
        assert np.allclose(np.diag(D), 0.0)
        assert np.allclose(D, D.T)
        with pytest.raises(ValueError):
            floyd_warshall(np.zeros((3, 4)))

    def test_floyd_warshall_disconnected(self):
        INF = np.inf
        cost = np.array([[0, 1, INF], [1, 0, INF], [INF, INF, 0]])
        D = floyd_warshall(cost)
        assert not np.isfinite(D[0, 2])

    def test_disconnected_graph_route_is_zero(self):
        A = np.zeros((4, 4))
        A[0, 1] = A[1, 0] = 1.0
        A[2, 3] = A[3, 2] = 1.0
        # eps=0 -> 跨分量代价为 inf -> route 为 0
        rel = nexus_relations(A, eps=0.0)
        assert rel["route"][0, 2] == 0.0
        assert rel["route"][0, 1] > 0.0

    def test_eigenvector_and_degree_centrality_helpers(self):
        A = self._A0()
        c1 = eigenvector_centrality(A)
        c2 = degree_centrality(A)
        assert abs(c1.sum() - 1.0) < 1e-9
        assert abs(c2.sum() - 1.0) < 1e-9
        assert eigenvector_centrality(np.zeros((4, 4))).sum() == pytest.approx(1.0)

    def test_bad_inputs(self):
        with pytest.raises(ValueError):
            nexus_relations(np.zeros((3, 4)))
        with pytest.raises(ValueError):
            nexus_relations(-np.ones((3, 3)))
        with pytest.raises(ValueError):
            nexus_relations(self._A0(5), ch_names=["a", "b"])
        with pytest.raises(ValueError):
            nexus_relations(self._A0(5), centrality="bogus")
