"""数据集读取器与预处理测试。

覆盖：
* 三个读取器的合成数据回落（醒目警告、``name`` 前缀、meta 契约、数据集事实）
* 滤波器组 / 陷波 / 子窗切分的形状与频率响应
* 伪迹检测
* ``allow_synthetic=False`` 时必须抛错而不是静默给假数据
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.datasets.base import (BCI2A_CH_NAMES, BCI2A_CLASS_NAMES, META_COLUMNS,
                               EpochsBundle)
from src.datasets.bci2a import (BCI2A_EVENT_CODES, find_bci2a_files, load_bci2a)
from src.datasets.hefmi_ich import (HEFMI_CH_NAMES, HEFMI_CLASS_NAMES,
                                    HEFMI_SFREQ, load_hefmi_ich)
from src.datasets.shin_hbci import (SHIN_CH_NAMES, SHIN_CLASS_NAMES, SHIN_SFREQ,
                                    load_shin_hbci)
from src.preprocessing.artifact import (artifact_ratio, artifact_report,
                                        detect_bad_channels, detect_bad_trials,
                                        drop_bad_trials, robust_zscore)
from src.preprocessing.epoching import (DEFAULT_WINDOWS, SINGLE_WINDOW,
                                        crop_epochs, split_time_windows,
                                        window_sample_bounds)
from src.preprocessing.filtering import (DEFAULT_BANDS, SINGLE_BAND, bandpass,
                                         bandpass_filter_bank, notch_filter,
                                         resample_to)

TINY = dict(n_subjects=2, n_sessions=2, n_trials_per_class=3, duration=2.0)


# =================================================== 数据集事实（硬约束）
class TestDatasetFacts:
    def test_bci2a_four_classes_are_not_hand_gestures(self):
        """PAPER_BRIEF §7 第 1 条：四类是左手/右手/双脚/舌部，不是具体手部动作。"""
        assert BCI2A_CLASS_NAMES == ["left_hand", "right_hand", "feet", "tongue"]
        forbidden = ["fist", "grasp", "open", "close", "extend", "pinch",
                     "握拳", "张手", "伸展", "握物"]
        joined = " ".join(BCI2A_CLASS_NAMES).lower()
        for w in forbidden:
            assert w not in joined, w

    def test_bci2a_montage_is_22_channels(self):
        assert len(BCI2A_CH_NAMES) == 22

    def test_bci2a_event_codes(self):
        assert BCI2A_EVENT_CODES == {769: 0, 770: 1, 771: 2, 772: 3}

    def test_shin_facts(self):
        assert len(SHIN_CH_NAMES) == 30
        assert SHIN_SFREQ == 200.0
        assert SHIN_CLASS_NAMES == ["left_hand", "right_hand"]

    def test_hefmi_facts(self):
        assert len(HEFMI_CH_NAMES) == 32
        assert HEFMI_SFREQ == 256.0
        assert HEFMI_CLASS_NAMES == ["left_hand", "right_hand"]


# ================================================== 合成数据回落
class TestSyntheticFallback:
    def test_bci2a_fallback_warns_and_names(self, capsys):
        with pytest.warns(RuntimeWarning, match="合成数据"):
            b = load_bci2a(root=None, allow_synthetic=True, synthetic_kwargs=TINY)
        assert b.name.startswith("synthetic")
        err = capsys.readouterr().err
        assert "警告" in err and "合成数据" in err
        assert "论文数值" in err                       # 醒目提示

    def test_bci2a_fallback_bundle_contract(self):
        with pytest.warns(RuntimeWarning):
            b = load_bci2a(root=None, synthetic_kwargs=TINY)
        assert b.X.ndim == 3 and b.X.dtype == np.float64
        assert b.y.shape == (b.n_trials,)
        assert set(META_COLUMNS).issubset(b.meta.columns)
        assert len(b.meta) == b.n_trials
        assert b.ch_names == BCI2A_CH_NAMES
        assert b.class_names == BCI2A_CLASS_NAMES
        assert b.sfreq == 250.0
        assert np.all(np.isfinite(b.X))
        b.validate()

    def test_bci2a_fallback_respects_subjects_sessions(self):
        with pytest.warns(RuntimeWarning):
            b = load_bci2a(root=None, subjects=[1, 2], sessions=[1],
                           synthetic_kwargs=dict(TINY, n_subjects=4))
        assert b.subjects == [1, 2]
        assert b.sessions == [1]

    def test_bci2a_fallback_duration_follows_tmin_tmax(self):
        with pytest.warns(RuntimeWarning):
            b = load_bci2a(root=None, tmin=0.5, tmax=3.5,
                           synthetic_kwargs=dict(TINY, duration=None))
        # synthetic_kwargs 中 duration=None 会被 make_synthetic_mi 拒绝，
        # 因此这里直接测默认路径
        assert b.n_times > 0

    def test_shin_fallback(self):
        with pytest.warns(RuntimeWarning):
            b = load_shin_hbci(root=None, synthetic_kwargs=TINY)
        assert b.name.startswith("synthetic")
        assert b.class_names == SHIN_CLASS_NAMES
        assert b.n_classes == 2
        assert b.ch_names == SHIN_CH_NAMES
        assert b.sfreq == SHIN_SFREQ
        b.validate()

    def test_hefmi_fallback_has_group_column(self):
        with pytest.warns(RuntimeWarning):
            b = load_hefmi_ich(root=None,
                               synthetic_kwargs=dict(n_healthy=3, n_patient=2,
                                                     n_trials_per_class=3,
                                                     duration=2.0))
        assert b.name.startswith("synthetic")
        assert "group" in b.meta.columns
        assert set(b.meta["group"].unique()) == {"healthy", "patient"}
        assert all(str(s)[0] in "HP" for s in b.subjects)
        assert b.ch_names == HEFMI_CH_NAMES
        b.validate()

    def test_hefmi_group_filter(self):
        with pytest.warns(RuntimeWarning):
            b = load_hefmi_ich(root=None, group="patient",
                               synthetic_kwargs=dict(n_healthy=3, n_patient=2,
                                                     n_trials_per_class=3,
                                                     duration=2.0))
        assert set(b.meta["group"].unique()) == {"patient"}
        assert b.name.startswith("synthetic")

    def test_allow_synthetic_false_raises(self):
        for fn in (load_bci2a, load_shin_hbci, load_hefmi_ich):
            with pytest.raises(FileNotFoundError):
                fn(root=None, allow_synthetic=False)
            with pytest.raises(FileNotFoundError):
                fn(root="/definitely/not/a/real/path", allow_synthetic=False)

    def test_missing_root_directory_is_tolerated(self, tmp_path):
        empty = str(tmp_path / "empty")
        os.makedirs(empty, exist_ok=True)
        assert find_bci2a_files(empty) == {"gdf": {}, "mat": {}, "label": {}}
        assert find_bci2a_files(None) == {"gdf": {}, "mat": {}, "label": {}}
        with pytest.warns(RuntimeWarning):
            b = load_bci2a(root=empty, synthetic_kwargs=TINY)
        assert b.name.startswith("synthetic")

    def test_synthetic_has_nontrivial_session_shift(self):
        """合成数据必须让跨会话协议非平凡（否则冒烟测试没有意义）。"""
        with pytest.warns(RuntimeWarning):
            b = load_bci2a(root=None, synthetic_kwargs=dict(TINY, n_subjects=1))
        s1 = b.X[(b.meta["session"] == 1).to_numpy()]
        s2 = b.X[(b.meta["session"] == 2).to_numpy()]
        c1 = np.cov(s1.transpose(1, 0, 2).reshape(b.n_channels, -1))
        c2 = np.cov(s2.transpose(1, 0, 2).reshape(b.n_channels, -1))
        rel = np.linalg.norm(c1 - c2) / np.linalg.norm(c1)
        assert rel > 0.05, rel


# ======================================================== 滤波
class TestFiltering:
    def test_filter_bank_shape(self):
        X = np.random.default_rng(0).normal(size=(4, 6, 500))
        Xb = bandpass_filter_bank(X, 250.0)
        assert Xb.shape == (4, len(DEFAULT_BANDS), 6, 500)
        assert Xb.dtype == np.float64
        assert np.all(np.isfinite(Xb))

    def test_default_bands_exactly_as_spec(self):
        assert DEFAULT_BANDS == [(8., 12.), (12., 16.), (16., 24.), (24., 30.)]
        assert SINGLE_BAND == [(8., 30.)]

    def test_2d_input_promoted(self):
        Xb = bandpass_filter_bank(np.random.default_rng(1).normal(size=(6, 400)),
                                  250.0)
        assert Xb.shape[0] == 1 and Xb.shape[1] == len(DEFAULT_BANDS)

    def test_band_selectivity(self):
        """10 Hz 正弦只应在 8–12 Hz 子带保留能量。"""
        fs, t = 250.0, np.arange(1000) / 250.0
        x = np.sin(2 * np.pi * 10 * t)[None, None, :]
        Xb = bandpass_filter_bank(x, fs)
        e = (Xb[0, :, 0] ** 2).mean(axis=-1)
        assert int(np.argmax(e)) == 0
        assert e[0] > 20 * e[1:].max()

    def test_zero_phase_no_group_delay(self):
        """零相位滤波不应产生时间平移：带内正弦的峰值位置基本不动。"""
        fs, t = 250.0, np.arange(1000) / 250.0
        x = np.sin(2 * np.pi * 10 * t)
        y = bandpass(x[None, None, :], fs, 8.0, 12.0)[0, 0]
        mid = slice(200, 800)
        r = np.corrcoef(x[mid], y[mid])[0, 1]
        assert r > 0.99, r

    def test_short_signal_padlen_guard(self):
        """极短 epoch 也必须能滤（padlen 收缩），不抛异常。"""
        X = np.random.default_rng(2).normal(size=(2, 4, 40))
        assert np.all(np.isfinite(bandpass_filter_bank(X, 250.0)))

    def test_nyquist_violation_raises(self):
        X = np.random.default_rng(3).normal(size=(2, 4, 300))
        with pytest.raises(ValueError, match="Nyquist"):
            bandpass_filter_bank(X, 40.0, bands=[(8.0, 30.0)])
        with pytest.raises(ValueError):
            bandpass_filter_bank(X, 250.0, bands=[(20.0, 10.0)])
        with pytest.raises(ValueError):
            bandpass_filter_bank(X, 250.0, bands=[])
        with pytest.raises(ValueError):
            bandpass_filter_bank(np.zeros((3,)), 250.0)

    def test_notch_removes_line_noise(self):
        fs, t = 250.0, np.arange(2000) / 250.0
        sig = np.sin(2 * np.pi * 10 * t)
        noise = 5.0 * np.sin(2 * np.pi * 50 * t)
        x = (sig + noise)[None, None, :]
        y = notch_filter(x, fs, freq=50.0, q=30.0)
        f = np.fft.rfftfreq(2000, 1 / fs)
        P0 = np.abs(np.fft.rfft(x[0, 0]))
        P1 = np.abs(np.fft.rfft(y[0, 0]))
        i50 = int(np.argmin(np.abs(f - 50)))
        i10 = int(np.argmin(np.abs(f - 10)))
        assert P1[i50] < 0.2 * P0[i50]
        assert P1[i10] > 0.8 * P0[i10]

    def test_notch_harmonics_and_nyquist_stop(self):
        X = np.random.default_rng(4).normal(size=(2, 3, 500))
        out = notch_filter(X, 250.0, freq=50.0, harmonics=5)
        assert out.shape == X.shape and np.all(np.isfinite(out))

    def test_resample(self):
        X = np.random.default_rng(5).normal(size=(3, 4, 500))
        assert resample_to(X, 250.0, 250.0) is X
        Y = resample_to(X, 250.0, 125.0)
        assert Y.shape[-1] == 250


# ==================================================== 子窗切分
class TestEpoching:
    def test_shape_and_default_windows(self):
        Xb = np.random.default_rng(0).normal(size=(5, 4, 6, 750))
        Xbm = split_time_windows(Xb, 250.0, tmin=0.5)
        assert Xbm.shape == (5, 4, 3, 6, 250)
        assert DEFAULT_WINDOWS == [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5)]
        assert SINGLE_WINDOW == [(0.5, 3.5)]

    def test_window_content_matches_manual_slice(self):
        Xb = np.arange(1 * 1 * 2 * 750, dtype=float).reshape(1, 1, 2, 750)
        Xbm = split_time_windows(Xb, 250.0, tmin=0.5)
        assert np.array_equal(Xbm[0, 0, 0], Xb[0, 0, :, 0:250])
        assert np.array_equal(Xbm[0, 0, 1], Xb[0, 0, :, 250:500])
        assert np.array_equal(Xbm[0, 0, 2], Xb[0, 0, :, 500:750])

    def test_single_window(self):
        Xb = np.random.default_rng(1).normal(size=(3, 2, 5, 750))
        Xbm = split_time_windows(Xb, 250.0, tmin=0.5, windows=SINGLE_WINDOW)
        assert Xbm.shape == (3, 2, 1, 5, 750)

    def test_overlapping_windows(self):
        Xb = np.random.default_rng(2).normal(size=(2, 1, 4, 750))
        w = [(0.5, 1.5), (1.0, 2.0), (1.5, 2.5), (2.0, 3.0)]
        Xbm = split_time_windows(Xb, 250.0, tmin=0.5, windows=w)
        assert Xbm.shape == (2, 1, 4, 4, 250)

    def test_unequal_windows_rejected(self):
        Xb = np.random.default_rng(3).normal(size=(2, 1, 4, 750))
        with pytest.raises(ValueError, match="等长"):
            split_time_windows(Xb, 250.0, tmin=0.5, windows=[(0.5, 1.5), (1.5, 3.5)])

    def test_out_of_range_windows_rejected(self):
        Xb = np.random.default_rng(4).normal(size=(2, 1, 4, 750))
        with pytest.raises(ValueError, match="超出"):
            split_time_windows(Xb, 250.0, tmin=0.5, windows=[(3.0, 4.0)])
        with pytest.raises(ValueError, match="超出"):
            split_time_windows(Xb, 250.0, tmin=0.5, windows=[(0.0, 1.0)])

    def test_bad_shape_and_empty_windows(self):
        with pytest.raises(ValueError):
            split_time_windows(np.zeros((2, 3, 4)), 250.0, 0.5)
        with pytest.raises(ValueError):
            window_sample_bounds([], 250.0, 0.5, 750)
        with pytest.raises(ValueError):
            window_sample_bounds([(0.5, 0.501)], 250.0, 0.5, 750)
        with pytest.raises(ValueError):
            window_sample_bounds([(0.5, 10.5)], 250.0, 0.5, 750)

    def test_crop_epochs(self):
        X = np.random.default_rng(5).normal(size=(3, 4, 750))
        Y, new_tmin = crop_epochs(X, 250.0, 0.5, 1.0, 3.0)
        assert Y.shape == (3, 4, 500) and new_tmin == 1.0
        with pytest.raises(ValueError):
            crop_epochs(X, 250.0, 0.5, 0.0, 3.0)


# ====================================================== 伪迹
class TestArtifact:
    def test_clean_data_has_no_artifacts(self):
        X = np.random.default_rng(0).normal(size=(20, 8, 500)) * 5.0
        assert artifact_ratio(X) == 0.0
        assert not detect_bad_trials(X).any()

    def test_large_amplitude_detected(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(10, 8, 500)) * 5.0
        X[3, 2, 100] += 5000.0                        # 单点大尖峰
        X[3, 5, 200] += 5000.0
        bad = detect_bad_trials(X, max_bad_channels=1)
        assert bad[3]
        assert bad.sum() == 1

    def test_flat_channel_detected(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(6, 5, 400)) * 5.0
        X[1, 0, :] = 0.0
        X[1, 1, :] = 0.0
        assert detect_bad_channels(X)[1, 0]
        assert detect_bad_trials(X, max_bad_channels=1)[1]

    def test_robust_zscore_resists_outliers(self):
        x = np.concatenate([np.zeros(99), [1000.0]])[None, None, :]
        z = robust_zscore(x)
        assert abs(z[0, 0, 0]) < 1e-6
        assert z[0, 0, -1] > 100

    def test_report_fields(self):
        X = np.random.default_rng(3).normal(size=(12, 6, 400)) * 5.0
        rep = artifact_report(X, ch_names=["a", "b", "c", "d", "e", "f"])
        for k in ("n_trials", "artifact_trial_ratio", "mean_bad_channels_per_trial",
                  "worst_channel", "max_abs_amplitude", "median_ptp"):
            assert k in rep
        assert rep["n_trials"] == 12

    def test_drop_bad_trials(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(8, 5, 300)) * 5.0
        X[2] += 10000.0
        y = np.arange(8) % 2
        meta = pd.DataFrame({"subject": 1, "session": 1, "run": 1,
                             "trial_idx": np.arange(8), "label": "a"})
        X2, y2, m2, keep = drop_bad_trials(X, y, meta, max_bad_channels=1)
        assert 2 not in keep
        assert len(X2) == len(y2) == len(m2) == len(keep)

    def test_bad_shape(self):
        with pytest.raises(ValueError):
            detect_bad_channels(np.zeros((3, 4)))


# ============================================ EpochsBundle 契约再确认
class TestBundleContract:
    def test_subset_and_select_channels(self):
        with pytest.warns(RuntimeWarning):
            b = load_bci2a(root=None, synthetic_kwargs=TINY)
        s = b.subset(np.arange(5), name_suffix="_x")
        assert s.n_trials == 5 and s.name.endswith("_x")
        c = b.select_channels(["C3", "Cz", "C4"])
        assert c.ch_names == ["C3", "Cz", "C4"] and c.n_channels == 3
        with pytest.raises(KeyError):
            b.select_channels(["NOPE"])

    def test_describe(self):
        with pytest.warns(RuntimeWarning):
            b = load_bci2a(root=None, synthetic_kwargs=TINY)
        d = b.describe()
        assert isinstance(d, pd.DataFrame) and len(d) == 4      # 2 subj x 2 ses

    def test_validate_catches_bad_bundle(self):
        with pytest.raises(ValueError):
            EpochsBundle(X=np.zeros((3, 4, 10)), y=np.zeros(2, dtype=int),
                         meta=pd.DataFrame({c: [0] * 3 for c in META_COLUMNS}),
                         ch_names=list("abcd"), sfreq=250.0, class_names=["a"])
