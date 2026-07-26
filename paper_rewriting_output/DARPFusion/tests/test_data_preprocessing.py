"""Signal-content tests for the preprocessing pipelines.

These are the regression tests for the errors the 13-referee review found. Each
one fails if the corresponding step is reverted to the "obvious" implementation:

* filtering after decimation instead of before,
* a 70 Hz cutoff that eats the low-gamma band,
* no mains notch,
* Welch instead of multitaper, so theta and alpha smear into each other,
* no per-block fNIRS baseline, so the block mean is a session offset,
* no systemic regression, so a common-mode 0.1 Hz Mayer wave survives into the
  feature that the delay-alignment claim depends on.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from darp.constants import (  # noqa: E402
    EEG_BANDS,
    EEG_SFREQ,
    EEG_SFREQ_RAW,
    FNIRS_SFREQ,
    FNIRS_SFREQ_RAW,
    T_F,
)
from darp.data.eeg import (  # noqa: E402
    band_powers,
    bandpass_filter,
    common_average_reference,
    decimate_polyphase,
    detect_bad_channels,
    multitaper_psd,
    notch_filter,
    reduce_rank_pca,
    spherical_spline_interpolate,
)
from darp.data.fnirs import (  # noqa: E402
    baseline_correct_block,
    beer_lambert_law,
    dpf_scholkmann,
    optical_density,
    scalp_coupling_index,
    systemic_pca_regression,
    tddr,
)
from darp.data.synthetic import (  # noqa: E402
    make_synthetic_fnirs_intensity,
    make_synthetic_recording,
)
from darp.data.shin2018 import BlockEvent, DEFAULT_WAVELENGTHS_NM  # noqa: E402
from darp.data.windows import fnirs_block_features, window_mean_slope  # noqa: E402


def amplitude_at(x: np.ndarray, freq: float, sfreq: float) -> float:
    """Amplitude of a sinusoid at ``freq``, by projection onto a complex exponential."""
    n = x.shape[-1]
    t = np.arange(n) / sfreq
    return float(np.abs(2.0 * np.sum(x * np.exp(-2j * np.pi * freq * t), axis=-1) / n).max())


def tone(freq: float, seconds: float, sfreq: float, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(int(round(seconds * sfreq))) / sfreq
    return (amplitude * np.sin(2 * np.pi * freq * t))[None, :]


# ---------------------------------------------------------------------------
# EEG steps 1-3: filter BEFORE decimate
# ---------------------------------------------------------------------------

def test_filtering_happens_before_decimation():
    """A 300 Hz tone aliases onto exactly 50 Hz under naive 4x decimation.

    ``|300 - 250| = 50``. The 220-470 Hz band carries most of the scalp EMG
    power, and it lands on 30-20 Hz -- inside the low-gamma feature -- if the
    pipeline decimates first.
    """
    x = tone(300.0, 10.0, EEG_SFREQ_RAW)

    naive = x[:, ::4]
    correct = decimate_polyphase(
        notch_filter(bandpass_filter(x, EEG_SFREQ_RAW), EEG_SFREQ_RAW),
        EEG_SFREQ_RAW, EEG_SFREQ,
    )

    assert amplitude_at(naive, 50.0, EEG_SFREQ) > 0.9
    assert amplitude_at(correct, 50.0, EEG_SFREQ) < 0.01
    assert amplitude_at(correct, 50.0, EEG_SFREQ) < 0.01 * amplitude_at(naive, 50.0, EEG_SFREQ)


def test_emg_band_does_not_fold_into_low_gamma():
    """Sweep the EMG band: nothing may appear anywhere in [30, 45) Hz."""
    for f0 in (220.0, 260.0, 300.0, 400.0, 470.0):
        x = tone(f0, 8.0, EEG_SFREQ_RAW)
        y = decimate_polyphase(
            notch_filter(bandpass_filter(x, EEG_SFREQ_RAW), EEG_SFREQ_RAW),
            EEG_SFREQ_RAW, EEG_SFREQ,
        )
        freqs, psd = multitaper_psd(y, EEG_SFREQ)
        low_gamma = band_powers(freqs, psd, {"low_gamma": EEG_BANDS["low_gamma"]},
                                log=False)
        assert low_gamma.max() < 1e-4, f"{f0} Hz leaked into low gamma"


def test_low_gamma_band_is_not_attenuated_by_the_seventy_hertz_cutoff():
    """The upper cutoff sits 25 Hz above the top analysis band for this reason."""
    for f0 in (30.0, 40.0, 44.0):
        x = tone(f0, 10.0, EEG_SFREQ_RAW)
        y = decimate_polyphase(
            notch_filter(bandpass_filter(x, EEG_SFREQ_RAW), EEG_SFREQ_RAW),
            EEG_SFREQ_RAW, EEG_SFREQ,
        )
        ratio = amplitude_at(y, f0, EEG_SFREQ) / amplitude_at(x, f0, EEG_SFREQ_RAW)
        assert 0.95 < ratio < 1.05, f"{f0} Hz attenuated to {ratio:.3f}"


def test_mains_is_suppressed():
    """European recordings: 50 Hz and its second harmonic."""
    for f0 in (50.0, 100.0):
        x = tone(f0, 10.0, EEG_SFREQ_RAW)
        y = notch_filter(bandpass_filter(x, EEG_SFREQ_RAW), EEG_SFREQ_RAW)
        assert amplitude_at(y, f0, EEG_SFREQ_RAW) < 0.01


def test_theta_and_alpha_survive_the_bandpass():
    for f0 in (6.0, 10.0, 20.0):
        x = tone(f0, 10.0, EEG_SFREQ_RAW)
        y = decimate_polyphase(
            notch_filter(bandpass_filter(x, EEG_SFREQ_RAW), EEG_SFREQ_RAW),
            EEG_SFREQ_RAW, EEG_SFREQ,
        )
        ratio = amplitude_at(y, f0, EEG_SFREQ) / amplitude_at(x, f0, EEG_SFREQ_RAW)
        assert 0.95 < ratio < 1.05


# ---------------------------------------------------------------------------
# EEG step 9: multitaper resolution
# ---------------------------------------------------------------------------

def test_multitaper_bin_spacing_and_taper_count():
    n = int(4.0 * EEG_SFREQ)
    freqs, psd = multitaper_psd(np.zeros((1, n)), EEG_SFREQ)
    assert psd.shape == (1, n // 2 + 1)
    assert np.isclose(freqs[1] - freqs[0], 0.25)


def test_theta_and_alpha_are_separable_at_the_multitaper_resolution():
    """A 1 s Welch window has a ~4 Hz main lobe -- as wide as the whole theta band."""
    n_samples = int(4.0 * EEG_SFREQ)
    for f0, in_band, other_band in ((6.0, "theta", "alpha"), (10.0, "alpha", "theta")):
        x = tone(f0, 4.0, EEG_SFREQ)
        assert x.shape[-1] == n_samples
        freqs, psd = multitaper_psd(x, EEG_SFREQ)
        powers = band_powers(freqs, psd, EEG_BANDS, log=False)[0]
        names = list(EEG_BANDS)
        p_in = powers[names.index(in_band)]
        p_other = powers[names.index(other_band)]
        assert p_in > 100 * p_other, (
            f"{f0} Hz gives {in_band}={p_in:.4g}, {other_band}={p_other:.4g}"
        )
        assert p_in == powers.max()


def test_bands_are_half_open_so_no_bin_is_double_counted():
    n_samples = int(4.0 * EEG_SFREQ)
    freqs, psd = multitaper_psd(np.ones((1, n_samples)) * 0.0, EEG_SFREQ)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in EEG_BANDS.values()]
    stacked = np.stack(masks)
    assert stacked.sum(axis=0).max() <= 1
    # The band edges 8, 13, 30 fall in exactly one band each.
    for edge, expected in ((8.0, "alpha"), (13.0, "beta"), (30.0, "low_gamma")):
        owners = [name for name, (lo, hi) in EEG_BANDS.items() if lo <= edge < hi]
        assert owners == [expected]


def test_band_power_tracks_injected_amplitude():
    weak = tone(6.0, 4.0, EEG_SFREQ, amplitude=1.0)
    strong = tone(6.0, 4.0, EEG_SFREQ, amplitude=2.0)
    freqs, psd_w = multitaper_psd(weak, EEG_SFREQ)
    _, psd_s = multitaper_psd(strong, EEG_SFREQ)
    theta = {"theta": EEG_BANDS["theta"]}
    ratio = band_powers(freqs, psd_s, theta, log=False) / band_powers(
        freqs, psd_w, theta, log=False
    )
    assert np.allclose(ratio, 4.0, rtol=1e-3)


# ---------------------------------------------------------------------------
# EEG steps 4-5
# ---------------------------------------------------------------------------

def test_common_average_reference_and_rank_reduction():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((28, 2000))
    car = common_average_reference(x)
    assert np.allclose(car.sum(axis=0), 0.0, atol=1e-9)
    reduced = reduce_rank_pca(car)
    assert np.linalg.matrix_rank(reduced - reduced.mean(axis=1, keepdims=True)) == 27


def test_bad_channel_detection_and_spline_interpolation():
    rng = np.random.default_rng(1)
    n_ch, n_t = 16, 4000
    angles = np.linspace(0, np.pi, n_ch)
    pos = np.stack([np.cos(angles), np.sin(angles), np.zeros(n_ch)], axis=1)
    source = rng.standard_normal(n_t)
    x = np.stack([source * (1.0 + 0.1 * i) + 0.1 * rng.standard_normal(n_t)
                  for i in range(n_ch)])
    x[5] = 50.0 * rng.standard_normal(n_t)

    bad = detect_bad_channels(x, pos)
    assert bad[5]
    fixed = spherical_spline_interpolate(x, pos, bad)
    assert np.corrcoef(fixed[5], source)[0, 1] > 0.9
    assert np.array_equal(fixed[~bad], x[~bad])


# ---------------------------------------------------------------------------
# fNIRS step 1: mBLL
# ---------------------------------------------------------------------------

def test_dpf_is_age_and_wavelength_dependent():
    assert dpf_scholkmann(760.0, 26.1) != dpf_scholkmann(850.0, 26.1)
    assert dpf_scholkmann(760.0, 20.0) < dpf_scholkmann(760.0, 60.0)
    assert 4.0 < dpf_scholkmann(760.0, 26.1) < 8.0


def test_beer_lambert_inverts_the_forward_model():
    """Round-trip HbO/HbR -> intensity -> HbO/HbR, up to the OD mean reference."""
    events = [BlockEvent("2-back", 20.0, 0)]
    n = int(round(200.0 * FNIRS_SFREQ_RAW))
    intensity, hbo, hbr = make_synthetic_fnirs_intensity(
        events, n, FNIRS_SFREQ_RAW, seed=3, noise_um=0.0,
    )
    od = optical_density(intensity)
    rec_hbo, rec_hbr = beer_lambert_law(od, DEFAULT_WAVELENGTHS_NM, 26.1)
    for truth, recovered in ((hbo, rec_hbo), (hbr, rec_hbr)):
        a = truth - truth.mean(axis=-1, keepdims=True)
        b = recovered - recovered.mean(axis=-1, keepdims=True)
        assert np.allclose(a, b, atol=1e-3 * np.abs(a).max())


# ---------------------------------------------------------------------------
# fNIRS step 2-3: quality and motion
# ---------------------------------------------------------------------------

def test_scalp_coupling_index_separates_coupled_from_dead_channels():
    events = [BlockEvent("0-back", 20.0, 0)]
    n = int(round(120.0 * FNIRS_SFREQ_RAW))
    intensity, _, _ = make_synthetic_fnirs_intensity(events, n, FNIRS_SFREQ_RAW, seed=4)
    od = optical_density(intensity)
    rng = np.random.default_rng(5)
    od[0] = rng.standard_normal(od[0].shape) * od.std()

    sci = scalp_coupling_index(od, FNIRS_SFREQ_RAW)
    assert sci[0] < 0.75
    assert (sci[1:] > 0.75).mean() > 0.9


def test_tddr_suppresses_a_motion_spike_and_keeps_the_slow_signal():
    sfreq = FNIRS_SFREQ_RAW
    t = np.arange(int(60 * sfreq)) / sfreq
    clean = np.sin(2 * np.pi * 0.05 * t)[None, :]
    corrupted = clean.copy()
    corrupted[0, 300:] += 8.0

    fixed = tddr(corrupted, sfreq)
    err_before = np.abs(corrupted - clean).mean()
    err_after = np.abs(fixed - fixed.mean() - (clean - clean.mean())).mean()
    assert err_after < 0.2 * err_before


# ---------------------------------------------------------------------------
# fNIRS step 5: PCA systemic regression (no short channels available)
# ---------------------------------------------------------------------------

def test_pca_systemic_regression_attenuates_a_common_mode_mayer_wave():
    """Mayer waves at ~0.1 Hz sit inside any passband reaching 0.2 Hz.

    Their 10 s period spans four fifths of the candidate delay range, so residual
    vasomotion can manufacture the delay profile the alignment module claims as
    validation. Shin 2018 has no short-separation channels, so this PC-based
    regression is the only available control.
    """
    rng = np.random.default_rng(6)
    n_ch, sfreq, seconds = 36, FNIRS_SFREQ, 200.0
    t = np.arange(int(seconds * sfreq)) / sfreq
    mayer = np.sin(2 * np.pi * 0.1 * t)
    weights = 1.0 + 0.05 * rng.standard_normal((n_ch, 1))
    idiosyncratic = 0.2 * rng.standard_normal((n_ch, t.size))
    x = weights * mayer + idiosyncratic

    cleaned, comps = systemic_pca_regression(x)

    before = amplitude_at(x, 0.1, sfreq)
    after = amplitude_at(cleaned, 0.1, sfreq)
    assert after < 0.1 * before
    assert comps.shape == (1, t.size)
    assert abs(abs(np.corrcoef(comps[0], mayer)[0, 1]) - 1.0) < 0.05


def test_pca_systemic_regression_preserves_channel_specific_structure():
    rng = np.random.default_rng(7)
    sfreq, seconds = FNIRS_SFREQ, 200.0
    t = np.arange(int(seconds * sfreq)) / sfreq
    common = np.sin(2 * np.pi * 0.1 * t)
    unique = np.sin(2 * np.pi * 0.03 * t + np.arange(36)[:, None])
    x = common + 0.5 * unique + 0.05 * rng.standard_normal((36, t.size))

    cleaned, _ = systemic_pca_regression(x)
    kept = np.mean([np.corrcoef(cleaned[i], unique[i])[0, 1] for i in range(36)])
    assert kept > 0.8


# ---------------------------------------------------------------------------
# fNIRS step 6: per-block baseline against the preceding rest
# ---------------------------------------------------------------------------

def test_baseline_correction_removes_a_constant_session_offset():
    """fNIRS is a relative measure; without this the block mean is drift."""
    rng = np.random.default_rng(8)
    sfreq = FNIRS_SFREQ
    n = int(round(120.0 * sfreq))
    base = rng.standard_normal((36, n)) * 0.1
    onset = int(round(40.0 * sfreq))
    offset = rng.uniform(-20.0, 20.0, size=(36, 1))

    a = baseline_correct_block(base, onset, sfreq)
    b = baseline_correct_block(base + offset, onset, sfreq)
    assert np.allclose(a, b, atol=1e-9)

    stop = int(round(onset - 2.0 * sfreq))
    start = int(round(stop - 5.0 * sfreq))
    assert np.allclose(b[:, start:stop].mean(axis=1), 0.0, atol=1e-9)


def test_baseline_window_is_the_preceding_rest_not_the_cue():
    """The window ends at cue onset, i.e. 2 s before task onset."""
    sfreq = FNIRS_SFREQ
    n = int(round(120.0 * sfreq))
    onset = int(round(40.0 * sfreq))
    x = np.zeros((1, n))
    x[0, int(round(38.0 * sfreq)):onset] = 1000.0  # the instruction cue period

    corrected = baseline_correct_block(x, onset, sfreq)
    assert np.allclose(corrected[0, :int(round(33.0 * sfreq))], 0.0)


def test_block_features_are_invariant_to_the_session_offset():
    rng = np.random.default_rng(9)
    sfreq = FNIRS_SFREQ
    n = int(round(140.0 * sfreq))
    hbo = rng.standard_normal((36, n)) * 0.1
    hbr = rng.standard_normal((36, n)) * 0.1
    onset = int(round(30.0 * sfreq))
    off = rng.uniform(-15.0, 15.0, size=(36, 1))

    f1 = fnirs_block_features(hbo, hbr, onset, sfreq)
    f2 = fnirs_block_features(hbo + off, hbr + off, onset, sfreq)
    assert f1.shape == (T_F, 144)
    assert np.allclose(f1, f2, atol=1e-9)

    raw1 = fnirs_block_features(hbo, hbr, onset, sfreq, apply_baseline=False)
    raw2 = fnirs_block_features(hbo + off, hbr + off, onset, sfreq, apply_baseline=False)
    assert not np.allclose(raw1, raw2)


def test_baseline_correction_requires_the_preceding_rest_to_exist():
    with pytest.raises(ValueError, match="rest period"):
        baseline_correct_block(np.zeros((2, 100)), task_onset_sample=10)


# ---------------------------------------------------------------------------
# Window features
# ---------------------------------------------------------------------------

def test_window_slope_is_in_units_per_second():
    sfreq = FNIRS_SFREQ
    t = np.arange(20) / sfreq
    ramp = (3.0 * t + 5.0)[None, :]
    mean, slope = window_mean_slope(ramp, sfreq)
    assert np.allclose(slope, 3.0)
    assert np.allclose(mean, ramp.mean())


def test_slope_separates_windows_a_mean_cannot():
    """The rising phase is what the delay alignment exists to exploit."""
    sfreq = FNIRS_SFREQ
    t = np.arange(20) / sfreq
    rising = (t - t.mean())[None, :]
    falling = -(t - t.mean())[None, :]
    m_r, s_r = window_mean_slope(rising, sfreq)
    m_f, s_f = window_mean_slope(falling, sfreq)
    assert np.allclose(m_r, m_f, atol=1e-12)
    assert s_r > 0 > s_f


# ---------------------------------------------------------------------------
# End-to-end on the synthetic fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline_output():
    from darp.data import recording_to_tensors

    rec = make_synthetic_recording(blocks_per_condition=2, seed=11)
    return recording_to_tensors(rec, use_ica=False)


def test_pipeline_reports_the_corrected_step_order(pipeline_output):
    report = pipeline_output[4]
    eeg_order = report["eeg"]["order"]
    assert eeg_order.index("bandpass") < eeg_order.index("decimate")
    assert eeg_order.index("notch") < eeg_order.index("decimate")
    fnirs_order = report["fnirs"]["order"]
    assert fnirs_order.index("bandpass") < fnirs_order.index("resample")
    assert "PCA systemic regression" in fnirs_order


def test_frontal_theta_carries_the_load_contrast(pipeline_output):
    """The synthetic fixture scales frontal theta with n-back level; the feature
    pipeline must preserve that ordering, otherwise the band features are
    measuring something else."""
    x_e, _, y, _, report = pipeline_output
    names = report["eeg_channels"]
    frontal = [i for i, n in enumerate(names)
               if n in {"Fp1", "Fp2", "AFF5h", "AFF6h", "AFF1h", "AFF2h", "AFz",
                        "F1", "F2"}]
    theta_idx = list(EEG_BANDS).index("theta")
    theta = x_e.reshape(x_e.shape[0], x_e.shape[1], len(names), 4)[..., theta_idx]
    frontal_theta = theta[:, :, frontal].mean(axis=(1, 2))
    assert frontal_theta[y == 1].mean() > frontal_theta[y == 0].mean()


def test_fnirs_features_are_nonzero_in_the_rest_windows(pipeline_output):
    """If the grid stopped at the task the last five rows would not exist."""
    x_f = pipeline_output[1]
    assert x_f.shape[1] == T_F
    rest_rows = x_f[:, 20:, :]
    assert np.abs(rest_rows).max() > 0
    assert np.isfinite(rest_rows).all()
