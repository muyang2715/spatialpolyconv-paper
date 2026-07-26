"""Synthetic Shin 2018 fixtures with the real shapes, rates and event structure.

The real dataset is a multi-gigabyte download from TU Berlin and is not present
in this repository. This module generates recordings that match it in every
structural respect -- 30 EEG channels at 1000 Hz, 36 fNIRS channels at two
wavelengths at 10.4 Hz, 2 s cue / 40 s task / 20 s rest blocks -- so the whole
pipeline and every test runs today.

The signals are also physiologically shaped, because several of the pipeline's
correctness properties are only testable against content, not shape:

============================  ==========================================
component                     what it lets a test check
============================  ==========================================
frontal theta scaled by load  the band features carry the load contrast
posterior alpha at 10 Hz      theta and alpha are separable at the
                              multitaper resolution
50 Hz mains (+ 100 Hz)        the notch works
optional 220-470 Hz tone      filtering happens before decimation -- a
                              300 Hz tone aliases onto exactly 50 Hz at
                              a 4x naive decimation
1/f drift                     the highpass works
task-locked HRF, ~5 s peak    the fNIRS windows reach into the rest
                              period where the delayed response lives
common-mode 0.1 Hz Mayer      PCA systemic regression attenuates it
per-channel session offset    baseline correction removes it
============================  ==========================================
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..constants import (
    CUE_S,
    EEG_N_ELECTRODES_TOTAL,
    EEG_SFREQ_RAW,
    FNIRS_COVERAGE,
    FNIRS_N_CHANNELS,
    FNIRS_SD_SEPARATION_MM,
    FNIRS_SFREQ_RAW,
    REST_S,
    TASK_S,
)
from .fnirs import dpf_scholkmann, extinction_coefficients
from .shin2018 import DEFAULT_WAVELENGTHS_NM, BlockEvent, Recording

__all__ = [
    "DEFAULT_EEG_MONTAGE",
    "canonical_hrf",
    "make_synthetic_recording",
    "make_synthetic_eeg",
    "make_synthetic_fnirs_intensity",
]

#: ASSUMPTION, used only by the fixtures: a 30-label 10-5 montage of the family
#: Shin et al. used, with TP9 as reference and TP10 as ground. The **verified**
#: facts are the count (30, of which 28 carry signal) and the two special
#: electrodes; the individual labels below have not been confirmed against the
#: released ``cnt.clab`` and a human should check them. Nothing in the pipeline
#: hardcodes this list -- :func:`darp.data.shin2018.load_recording` reads the
#: labels from the file -- so a mismatch affects the fixtures only.
DEFAULT_EEG_MONTAGE: Tuple[str, ...] = (
    "Fp1", "Fp2", "AFF5h", "AFF6h", "AFF1h", "AFF2h", "AFz",
    "F1", "F2",
    "FC5", "FC6", "FC1", "FC2",
    "T7", "T8", "Cz", "C3", "C4",
    "CP5", "CP6", "CP1", "CP2",
    "P3", "P4", "Pz", "POz", "O1", "O2",
    "TP9", "TP10",
)
if len(DEFAULT_EEG_MONTAGE) != EEG_N_ELECTRODES_TOTAL:
    raise AssertionError(
        f"DEFAULT_EEG_MONTAGE has {len(DEFAULT_EEG_MONTAGE)} labels, expected "
        f"{EEG_N_ELECTRODES_TOTAL} including TP9 and TP10"
    )

_FRONTAL_EEG = {"Fp1", "Fp2", "AFF5h", "AFF6h", "AFF1h", "AFF2h", "AFz", "F1", "F2"}
_POSTERIOR_EEG = {"P3", "P4", "Pz", "POz", "O1", "O2", "CP1", "CP2", "CP5", "CP6"}

#: Relative theta gain per condition; monotone in load, matching the behavioural
#: gradient reported by Shin et al. (99.0 / 88.1 / 73.5 % accuracy).
_LOAD_GAIN: Dict[str, float] = {"0-back": 1.0, "2-back": 1.8, "3-back": 2.4}


def canonical_hrf(sfreq: float, duration_s: float = 32.0) -> np.ndarray:
    """Canonical double-gamma haemodynamic response function.

    Parameters
    ----------
    sfreq : float
        Sampling rate in Hz.
    duration_s : float, default 32.0
        Kernel length.

    Returns
    -------
    ndarray, shape (int(duration_s * sfreq),)
        Unit-peak HRF. The positive lobe peaks near 5 s, which is what puts the
        response to the last seconds of task into the rest period and makes the
        ``T_F = 25`` extension necessary.
    """
    from scipy.stats import gamma

    t = np.arange(0.0, duration_s, 1.0 / sfreq)
    h = gamma.pdf(t, 6.0) - gamma.pdf(t, 16.0) / 6.0
    return h / np.max(np.abs(h))


def _pink_noise(rng: np.random.Generator, n: int, sfreq: float) -> np.ndarray:
    """White noise shaped to a 1/f amplitude spectrum."""
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / sfreq)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    out = np.fft.irfft(spec * scale, n=n)
    return out / (out.std() + 1e-12)


def _spatial_mixing(
    ch_names: Sequence[str], n_sources: int, rng: np.random.Generator,
    sigma: float = 0.07,
) -> np.ndarray:
    """Smooth channel-by-source mixing weights from the 10-5 electrode geometry.

    Volume conduction makes neighbouring electrodes correlated; a random mixing
    matrix does not, and the bad-channel detector would then flag most of the
    montage on an otherwise clean fixture.

    Parameters
    ----------
    ch_names : sequence of str
    n_sources : int
    rng : numpy.random.Generator
    sigma : float, default 0.07
        Gaussian spread in metres, of the order of the head radius.

    Returns
    -------
    ndarray, shape (n_channels, n_sources)
    """
    from .eeg import _montage_positions

    pos = _montage_positions(ch_names)
    if pos is None:
        pos = rng.standard_normal((len(ch_names), 3))
        pos /= np.linalg.norm(pos, axis=1, keepdims=True) * 12.0
    idx = rng.choice(len(ch_names), size=n_sources, replace=n_sources > len(ch_names))
    centres = pos[idx] + 0.01 * rng.standard_normal((n_sources, 3))
    dist = np.linalg.norm(pos[:, None, :] - centres[None, :, :], axis=-1)
    weights = np.exp(-(dist ** 2) / (2 * sigma ** 2))
    # Row-normalise so every channel carries comparable shared power; only the
    # *pattern* of source contributions varies across the scalp.
    return weights / np.linalg.norm(weights, axis=1, keepdims=True)


def make_synthetic_eeg(
    events: Sequence[BlockEvent],
    n_samples: int,
    ch_names: Sequence[str] = DEFAULT_EEG_MONTAGE,
    sfreq: float = EEG_SFREQ_RAW,
    seed: int = 0,
    mains_uv: float = 8.0,
    theta_uv: float = 6.0,
    alpha_uv: float = 10.0,
    noise_uv: float = 12.0,
    drift_uv: float = 20.0,
    emg_tone_hz: Optional[float] = None,
    emg_tone_uv: float = 15.0,
    n_sources: int = 5,
) -> np.ndarray:
    """Generate a continuous synthetic EEG recording in microvolts.

    Parameters
    ----------
    events : sequence of BlockEvent
        Blocks; frontal theta is amplified during each task period by a gain
        monotone in the n-back level.
    n_samples : int
    ch_names : sequence of str, default :data:`DEFAULT_EEG_MONTAGE`
    sfreq : float, default 1000.0
    seed : int
    mains_uv : float, default 8.0
        Amplitude of the 50 Hz line component; a 100 Hz harmonic at half this
        amplitude is added too.
    theta_uv, alpha_uv, noise_uv, drift_uv : float
        Component amplitudes.
    n_sources : int, default 5
        Number of latent 1/f sources mixed into every channel. Channels share
        these sources, which is what gives neighbouring channels the correlation
        that the bad-channel detector expects; independent per-channel noise
        alone would make every channel look bad after average referencing.
    emg_tone_hz : float or None
        If set, a pure tone at this frequency is added to every channel. Passing
        300 Hz makes the filter-before-decimate property testable: naive 4x
        decimation folds it onto ``|300 - 250| = 50`` Hz.
    emg_tone_uv : float, default 15.0

    Returns
    -------
    ndarray, shape (len(ch_names), n_samples)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    x = np.empty((len(ch_names), n_samples))

    task_gain = np.ones(n_samples)
    for event in events:
        lo = int(round(event.task_onset_s * sfreq))
        hi = int(round((event.task_onset_s + TASK_S) * sfreq))
        task_gain[lo:hi] = _LOAD_GAIN.get(event.condition, 1.0)

    sources = np.stack([_pink_noise(rng, n_samples, sfreq) for _ in range(n_sources)])
    mixing = _spatial_mixing(ch_names, n_sources, rng)

    for i, name in enumerate(ch_names):
        sig = noise_uv * (
            mixing[i] @ sources + 0.25 * _pink_noise(rng, n_samples, sfreq)
        )
        sig += drift_uv * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 2 * np.pi))
        if name in _FRONTAL_EEG:
            sig += theta_uv * task_gain * np.sin(
                2 * np.pi * 6.0 * t + rng.uniform(0, 2 * np.pi)
            )
        if name in _POSTERIOR_EEG:
            sig += alpha_uv * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi))
        sig += mains_uv * np.sin(2 * np.pi * 50.0 * t)
        sig += 0.5 * mains_uv * np.sin(2 * np.pi * 100.0 * t)
        if emg_tone_hz is not None:
            sig += emg_tone_uv * np.sin(2 * np.pi * emg_tone_hz * t)
        x[i] = sig
    return x


def _fnirs_channel_areas(n_channels: int = FNIRS_N_CHANNELS) -> List[str]:
    areas: List[str] = []
    for area in ("frontal", "motor", "parietal", "occipital"):
        areas.extend([area] * FNIRS_COVERAGE[area])
    return areas[:n_channels]


def make_synthetic_fnirs_intensity(
    events: Sequence[BlockEvent],
    n_samples: int,
    sfreq: float = FNIRS_SFREQ_RAW,
    n_channels: int = FNIRS_N_CHANNELS,
    wavelengths: Tuple[float, float] = DEFAULT_WAVELENGTHS_NM,
    age_years: float = 26.1,
    seed: int = 0,
    response_um: float = 0.6,
    mayer_um: float = 0.8,
    cardiac_um: float = 0.3,
    respiration_um: float = 0.2,
    drift_um: float = 1.0,
    offset_um: float = 12.0,
    noise_um: float = 0.05,
    extra_lag_s: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic raw fNIRS intensity at two wavelengths.

    The concentration ground truth is built first, then pushed through the
    forward Beer-Lambert model and exponentiated, so that the pipeline's inverse
    (:func:`darp.data.fnirs.beer_lambert_law`) recovers it up to the filtering.

    Parameters
    ----------
    events : sequence of BlockEvent
        Task boxcars are convolved with :func:`canonical_hrf`, so the response
        peaks about 5 s after onset and decays into the rest period.
    n_samples : int
    sfreq : float, default 10.4
    n_channels : int, default 36
    wavelengths : tuple of float
    age_years : float
    seed : int
    response_um : float, default 0.6
        Peak HbO change in micromolar for a 0-back block; frontal channels get
        3x this and the load gain multiplies it.
    mayer_um : float, default 0.8
        Amplitude of the **common-mode** 0.1 Hz Mayer oscillation. It is
        identical across channels up to a small per-channel weight, which is what
        makes it the first principal component and therefore removable.
    cardiac_um, respiration_um, drift_um, noise_um : float
        Other nuisance components.
    offset_um : float, default 12.0
        Per-channel constant session offset. fNIRS is a relative measure, so this
        offset is arbitrary; it is what per-block baseline correction removes.
    extra_lag_s : float, default 0.0
        Pure delay added on top of the HRF's own ~5 s peak latency.

    Returns
    -------
    intensity : ndarray, shape (n_channels, 2, n_samples)
    hbo, hbr : ndarray, shape (n_channels, n_samples)
        The concentration ground truth in micromolar, before the forward model.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    areas = _fnirs_channel_areas(n_channels)

    boxcar = np.zeros(n_samples)
    for event in events:
        lo = int(round((event.task_onset_s + extra_lag_s) * sfreq))
        hi = int(round((event.task_onset_s + extra_lag_s + TASK_S) * sfreq))
        boxcar[max(0, lo):max(0, hi)] = _LOAD_GAIN.get(event.condition, 1.0)
    hrf = canonical_hrf(sfreq)
    response = np.convolve(boxcar, hrf, mode="full")[:n_samples]
    response /= max(np.max(np.abs(response)), 1e-12)

    mayer = np.sin(2 * np.pi * 0.1 * t + 0.7)
    hbo = np.empty((n_channels, n_samples))
    hbr = np.empty((n_channels, n_samples))
    for i, area in enumerate(areas):
        amp = response_um * (3.0 if area == "frontal" else 1.0)
        common = mayer_um * (1.0 + 0.05 * rng.standard_normal()) * mayer
        nuisance = (
            common
            + cardiac_um * np.sin(2 * np.pi * 1.1 * t + rng.uniform(0, 2 * np.pi))
            + respiration_um * np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 2 * np.pi))
            + drift_um * (t / max(t[-1], 1e-12))
            + noise_um * rng.standard_normal(n_samples)
        )
        hbo[i] = amp * response + nuisance + offset_um * (1.0 + 0.1 * rng.standard_normal())
        hbr[i] = -0.35 * amp * response + 0.4 * nuisance - 0.5 * offset_um

    ext = extinction_coefficients(wavelengths)
    dpf = np.array([dpf_scholkmann(w, age_years) for w in wavelengths])
    path_cm = dpf * (FNIRS_SD_SEPARATION_MM / 10.0)
    eff = ext * path_cm[:, None]
    conc = np.stack([hbo, hbr], axis=1) * 1e-6
    od = np.einsum("wc,nct->nwt", eff, conc)
    i0 = rng.uniform(0.8, 1.2, size=(n_channels, 1, 1))
    return i0 * np.exp(-od), hbo, hbr


def make_synthetic_recording(
    subject: int = 1,
    session: int = 0,
    blocks_per_condition: int = 1,
    conditions: Sequence[str] = ("0-back", "2-back"),
    age_years: float = 26.1,
    seed: int = 0,
    eeg_sfreq: float = EEG_SFREQ_RAW,
    fnirs_sfreq: float = FNIRS_SFREQ_RAW,
    ch_names: Sequence[str] = DEFAULT_EEG_MONTAGE,
    wavelengths: Tuple[float, float] = DEFAULT_WAVELENGTHS_NM,
    lead_in_s: float = REST_S,
    emg_tone_hz: Optional[float] = None,
    eeg_kwargs: Optional[Dict[str, float]] = None,
    fnirs_kwargs: Optional[Dict[str, float]] = None,
) -> Recording:
    """Build a complete synthetic :class:`~darp.data.shin2018.Recording`.

    The session layout is ``lead_in_s`` of rest followed by
    ``blocks_per_condition * len(conditions)`` blocks of 2 s cue + 40 s task +
    20 s rest, in a randomised condition order. The lead-in exists because every
    block needs a preceding rest period: fNIRS baseline correction reads its
    final 5 s and the EEG analysis window reaches 1 s before task onset.

    Parameters
    ----------
    subject, session : int
    blocks_per_condition : int, default 1
        The real dataset has 3 per condition per session. The default of 1 keeps
        fixtures small; a 1000 Hz EEG session costs about 17 MB per block.
    conditions : sequence of str, default ("0-back", "2-back")
    age_years : float, default 26.1
        Cohort mean; feeds the age-dependent DPF.
    seed : int
    eeg_sfreq, fnirs_sfreq : float
    ch_names : sequence of str
    wavelengths : tuple of float
    lead_in_s : float, default 20.0
    emg_tone_hz : float or None
        Passed to :func:`make_synthetic_eeg`.
    eeg_kwargs, fnirs_kwargs : dict, optional
        Extra keyword arguments for the two generators.

    Returns
    -------
    Recording
        With ``fnirs`` holding raw intensity, i.e. the pipeline enters at
        fNIRS step 1.
    """
    rng = np.random.default_rng(seed)
    order = list(conditions) * blocks_per_condition
    rng.shuffle(order)

    events: List[BlockEvent] = []
    cursor = float(lead_in_s)
    for condition in order:
        events.append(BlockEvent(condition, cursor, session))
        cursor += CUE_S + TASK_S + REST_S
    duration_s = cursor

    eeg = make_synthetic_eeg(
        events, int(round(duration_s * eeg_sfreq)), ch_names, eeg_sfreq,
        seed=seed, emg_tone_hz=emg_tone_hz, **(eeg_kwargs or {}),
    )
    intensity, _, _ = make_synthetic_fnirs_intensity(
        events, int(round(duration_s * fnirs_sfreq)), fnirs_sfreq,
        wavelengths=wavelengths, age_years=age_years, seed=seed,
        **(fnirs_kwargs or {}),
    )

    return Recording(
        subject=subject,
        session=session,
        age_years=age_years,
        eeg=eeg,
        eeg_ch_names=list(ch_names),
        eeg_sfreq=eeg_sfreq,
        fnirs=intensity,
        fnirs_ch_names=[f"S{i // 2 + 1}-D{i % 2 + 1}" for i in range(FNIRS_N_CHANNELS)],
        fnirs_sfreq=fnirs_sfreq,
        fnirs_wavelengths=wavelengths,
        fnirs_is_concentration=False,
        events=events,
    )
