"""EEG preprocessing, steps 1-10 of SPEC Sec. 2 (paper Sec. III-C).

The order of the first three steps is load-bearing and was corrected during
review: **filter, then decimate**. Decimating 1000 Hz to 250 Hz without an
anti-alias filter folds 220-470 Hz -- the band where scalp EMG has most of its
power -- onto 30-20 Hz, i.e. straight into the low-gamma feature. See
:func:`decimate_polyphase`.

All functions take and return plain arrays shaped ``(n_channels, n_times)`` so
they can be tested without file I/O.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sps
from scipy.special import eval_legendre

from ..constants import (
    EEG_BANDPASS_HZ,
    EEG_BANDS,
    EEG_DECIM_ANTIALIAS_HZ,
    EEG_GROUND,
    EEG_NOTCH_HZ,
    EEG_N_CHANNELS,
    EEG_PTP_REJECT_UV,
    EEG_REFERENCE,
    EEG_SFREQ,
    EEG_SFREQ_RAW,
    ICLABEL_ARTIFACT_P,
    ICLABEL_BRAIN_P,
    MULTITAPER_ANALYSIS_S,
    MULTITAPER_NW,
    MULTITAPER_N_TAPERS,
)

__all__ = [
    "bandpass_filter",
    "notch_filter",
    "decimate_polyphase",
    "drop_reference_channels",
    "common_average_reference",
    "reduce_rank_pca",
    "detect_bad_channels",
    "spherical_spline_interpolate",
    "run_ica_cleaning",
    "preprocess_eeg_continuous",
    "multitaper_psd",
    "band_powers",
    "peak_to_peak",
    "reject_ptp",
    "analysis_window_samples",
]


# ---------------------------------------------------------------------------
# Steps 1-3: filtering, then decimation
# ---------------------------------------------------------------------------

def bandpass_filter(
    x: np.ndarray,
    sfreq: float = EEG_SFREQ_RAW,
    band: Tuple[float, float] = EEG_BANDPASS_HZ,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass (SPEC Sec. 2 EEG step 1).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Continuous recording.
    sfreq : float
        Sampling frequency in Hz.
    band : tuple of float, default (0.5, 70.0)
        Passband edges. The upper edge sits 25 Hz above the top of the highest
        analysis band (45 Hz) so that low gamma is not measured on the roll-off.
    order : int, default 4
        Butterworth order per direction; ``filtfilt`` doubles the effective
        order and gives zero phase.

    Returns
    -------
    ndarray
        Filtered signal, same shape as ``x``.
    """
    sos = sps.butter(order, band, btype="bandpass", fs=sfreq, output="sos")
    return sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def notch_filter(
    x: np.ndarray,
    sfreq: float = EEG_SFREQ_RAW,
    freqs: Sequence[float] = EEG_NOTCH_HZ,
    half_width: float = 2.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase band-stop notches at the mains line and harmonics (step 2).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Continuous recording.
    sfreq : float
        Sampling frequency in Hz.
    freqs : sequence of float, default (50.0, 100.0)
        Notch centre frequencies. The Shin 2018 recordings are European, so the
        mains line is 50 Hz, not 60 Hz.
    half_width : float, default 2.0
        Half-width of each stop band, giving 48-52 Hz and 98-102 Hz.
    order : int
        Butterworth order per direction.

    Returns
    -------
    ndarray
        Filtered signal, same shape as ``x``.
    """
    out = np.asarray(x, dtype=np.float64)
    nyq = sfreq / 2.0
    for f0 in freqs:
        if f0 + half_width >= nyq:
            continue
        sos = sps.butter(
            order, (f0 - half_width, f0 + half_width), btype="bandstop",
            fs=sfreq, output="sos",
        )
        out = sps.sosfiltfilt(sos, out, axis=-1)
    return out


def decimate_polyphase(
    x: np.ndarray,
    sfreq_in: float = EEG_SFREQ_RAW,
    sfreq_out: float = EEG_SFREQ,
    antialias_hz: float = EEG_DECIM_ANTIALIAS_HZ,
    n_taps_per_phase: int = 32,
) -> np.ndarray:
    """Polyphase FIR decimation with an explicit anti-alias lowpass (step 3).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Signal that has **already** been bandpass filtered. Calling this on
        unfiltered data still anti-aliases (the FIR below is the guard), but the
        pipeline order in :func:`preprocess_eeg_continuous` is filter-then-
        decimate because that is what the corrected specification requires.
    sfreq_in, sfreq_out : float
        Input and output sampling rates; their ratio must be rational.
    antialias_hz : float, default 100.0
        Lowpass cutoff of the FIR, below the 125 Hz output Nyquist.
    n_taps_per_phase : int
        Controls FIR length; ``n_taps = 2 * n_taps_per_phase * down + 1``.

    Returns
    -------
    ndarray, shape (n_channels, ceil(n_times * up / down))
        Decimated signal.
    """
    ratio = sfreq_out / sfreq_in
    up, down = _rational(ratio)
    n_taps = 2 * n_taps_per_phase * down + 1
    fir = sps.firwin(n_taps, antialias_hz, fs=sfreq_in * up, window="hamming")
    return sps.resample_poly(
        np.asarray(x, dtype=np.float64), up, down, axis=-1, window=fir * up
    )


def _rational(ratio: float, max_denominator: int = 1000) -> Tuple[int, int]:
    """Return ``(up, down)`` integers with ``up / down == ratio``."""
    from fractions import Fraction

    frac = Fraction(ratio).limit_denominator(max_denominator)
    return frac.numerator, frac.denominator


# ---------------------------------------------------------------------------
# Steps 4-6: montage, referencing, bad channels, ICA
# ---------------------------------------------------------------------------

def drop_reference_channels(
    x: np.ndarray,
    ch_names: Sequence[str],
    drop: Sequence[str] = (EEG_REFERENCE, EEG_GROUND),
) -> Tuple[np.ndarray, List[str]]:
    """Remove the reference and ground electrodes (step 4).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Continuous recording.
    ch_names : sequence of str
        Channel labels, same length as ``x``'s first axis.
    drop : sequence of str, default ("TP9", "TP10")
        Labels to remove. TP9 is the reference and TP10 the ground in Shin 2018,
        so neither carries signal; the manuscript originally counted them as
        usable and reported 30 channels.

    Returns
    -------
    x_out : ndarray, shape (n_channels - len(drop), n_times)
    names_out : list of str
    """
    lower = {d.lower() for d in drop}
    keep = [i for i, n in enumerate(ch_names) if n.strip().lower() not in lower]
    return np.asarray(x, dtype=np.float64)[keep], [ch_names[i] for i in keep]


def common_average_reference(x: np.ndarray) -> np.ndarray:
    """Subtract the instantaneous mean across channels (step 4).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)

    Returns
    -------
    ndarray
        Re-referenced signal; its channel-wise sum is zero at every sample, so
        the rank is ``n_channels - 1``.
    """
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=0, keepdims=True)


def reduce_rank_pca(x: np.ndarray, n_components: Optional[int] = None) -> np.ndarray:
    """Project onto the leading principal components and back (step 4).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Common-average-referenced signal.
    n_components : int, optional
        Defaults to ``n_channels - 1``, the rank left by average referencing.

    Returns
    -------
    ndarray
        Rank-reduced signal, same shape as ``x``. Making the deficiency explicit
        keeps ICA from fitting a spurious component in the null space.
    """
    x = np.asarray(x, dtype=np.float64)
    k = x.shape[0] - 1 if n_components is None else n_components
    mean = x.mean(axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    return (u[:, :k] * s[:k]) @ vt[:k] + mean


def detect_bad_channels(
    x: np.ndarray,
    positions: Optional[np.ndarray] = None,
    n_neighbours: int = 4,
    mad_threshold: float = 3.0,
    corr_threshold: float = 0.4,
) -> np.ndarray:
    """Flag channels by robust amplitude and by neighbour correlation (step 5).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
    positions : ndarray, shape (n_channels, 3), optional
        Electrode coordinates. If None, the neighbour-correlation criterion uses
        the ``n_neighbours`` most correlated channels instead of the spatially
        nearest ones, and only the amplitude criterion is spatially exact.
    n_neighbours : int, default 4
    mad_threshold : float, default 3.0
        Channels whose robust SD lies more than this many median absolute
        deviations from the channel median are bad.
    corr_threshold : float, default 0.4
        Channels whose maximum neighbour correlation is below this are bad.

    Returns
    -------
    ndarray of bool, shape (n_channels,)
        True where the channel is bad.
    """
    x = np.asarray(x, dtype=np.float64)
    n_ch = x.shape[0]
    robust_sd = 1.4826 * np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)
    med = np.median(robust_sd)
    mad = 1.4826 * np.median(np.abs(robust_sd - med))
    bad_amp = np.abs(robust_sd - med) > mad_threshold * mad if mad > 0 else np.zeros(n_ch, bool)

    corr = np.corrcoef(x)
    np.fill_diagonal(corr, -np.inf)
    if positions is not None:
        dist = np.linalg.norm(
            np.asarray(positions)[:, None, :] - np.asarray(positions)[None, :, :], axis=-1
        )
        np.fill_diagonal(dist, np.inf)
        nn = np.argsort(dist, axis=1)[:, :n_neighbours]
    else:
        nn = np.argsort(-corr, axis=1)[:, :n_neighbours]
    max_neighbour_corr = np.array(
        [np.max(corr[i, nn[i]]) for i in range(n_ch)]
    )
    bad_corr = max_neighbour_corr < corr_threshold
    return bad_amp | bad_corr


def spherical_spline_interpolate(
    x: np.ndarray,
    positions: np.ndarray,
    bad: np.ndarray,
    stiffness: int = 4,
    n_legendre: int = 50,
    reg: float = 1e-5,
) -> np.ndarray:
    """Replace bad channels by a Perrin spherical spline fit (step 5).

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
    positions : ndarray, shape (n_channels, 3)
        Electrode coordinates; projected onto the unit sphere internally.
    bad : ndarray of bool, shape (n_channels,)
    stiffness : int, default 4
        The ``m`` of Perrin et al. (1989).
    n_legendre : int, default 50
        Number of Legendre terms in the kernel expansion.
    reg : float, default 1e-5
        Ridge added to the good-channel Gram matrix.

    Returns
    -------
    ndarray
        Copy of ``x`` with bad rows replaced.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    bad = np.asarray(bad, dtype=bool)
    if not bad.any():
        return x
    good = ~bad
    if good.sum() < 3:
        raise ValueError("need at least 3 good channels for spline interpolation")

    pos = np.asarray(positions, dtype=np.float64)
    pos = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    cos_gg = np.clip(pos[good] @ pos[good].T, -1.0, 1.0)
    cos_bg = np.clip(pos[bad] @ pos[good].T, -1.0, 1.0)
    g_gg = _perrin_g(cos_gg, stiffness, n_legendre)
    g_bg = _perrin_g(cos_bg, stiffness, n_legendre)

    n_good = int(good.sum())
    lhs = np.zeros((n_good + 1, n_good + 1))
    lhs[:n_good, :n_good] = g_gg + reg * np.eye(n_good)
    lhs[:n_good, n_good] = 1.0
    lhs[n_good, :n_good] = 1.0
    rhs = np.vstack([x[good], np.zeros((1, x.shape[1]))])
    coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    x[bad] = g_bg @ coef[:n_good] + coef[n_good]
    return x


def _perrin_g(cos_angle: np.ndarray, m: int, n_terms: int) -> np.ndarray:
    """Perrin spherical spline kernel ``g_m`` evaluated at ``cos_angle``."""
    n = np.arange(1, n_terms + 1, dtype=np.float64)
    weights = (2 * n + 1) / (n ** m * (n + 1) ** m)
    out = np.zeros_like(cos_angle, dtype=np.float64)
    for order, w in zip(n.astype(int), weights):
        out += w * eval_legendre(order, cos_angle)
    return out / (4.0 * np.pi)


def run_ica_cleaning(
    x: np.ndarray,
    ch_names: Sequence[str],
    sfreq: float = EEG_SFREQ,
    artifact_p: float = ICLABEL_ARTIFACT_P,
    brain_p: float = ICLABEL_BRAIN_P,
    random_state: int = 0,
    on_missing: str = "warn",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Extended-Infomax ICA with ICLabel-guided component rejection (step 6).

    Components labelled eye, muscle, heart, line noise or channel noise with
    posterior probability above ``artifact_p`` **and** brain probability below
    ``brain_p`` are removed.

    ``mne_icalabel`` is not installed in the project environment. Without a
    classifier there is no defensible automatic rejection rule, so this function
    does not invent one: with ``on_missing="warn"`` it returns the input
    unchanged and records that fact in the report, so the rest of the pipeline
    stays runnable on synthetic fixtures. Install ``mne-icalabel`` before
    running on the real recordings.

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Referenced, rank-reduced, bad-channel-interpolated signal in microvolts.
    ch_names : sequence of str
    sfreq : float
    artifact_p, brain_p : float
    random_state : int
    on_missing : {"warn", "raise", "ignore"}
        Behaviour when ``mne_icalabel`` is unavailable.

    Returns
    -------
    x_clean : ndarray
    report : dict
        Keys ``n_components``, ``n_removed``, ``removed`` (indices), ``labels``,
        and ``skipped`` (str reason or None).
    """
    try:
        import mne
        from mne_icalabel import label_components
    except ImportError as exc:
        msg = (
            f"ICA/ICLabel unavailable ({exc}); EEG returned without component "
            "rejection. Install mne-icalabel before processing real recordings."
        )
        if on_missing == "raise":
            raise RuntimeError(msg) from exc
        if on_missing == "warn":
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return np.asarray(x, dtype=np.float64), {
            "n_components": 0, "n_removed": 0, "removed": [], "labels": [],
            "skipped": msg,
        }

    info = mne.create_info(list(ch_names), sfreq, ch_types="eeg")
    # MNE stores EEG in volts; the rest of this package works in microvolts.
    raw = mne.io.RawArray(np.asarray(x, dtype=np.float64) * 1e-6, info, verbose="ERROR")
    raw.set_montage("standard_1005", on_missing="warn", verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    ica = mne.preprocessing.ICA(
        n_components=x.shape[0] - 1,
        method="infomax",
        fit_params=dict(extended=True),
        random_state=random_state,
        max_iter="auto",
    )
    ica.fit(raw, verbose="ERROR")
    labels = label_components(raw, ica, method="iclabel")
    probs = np.asarray(labels["y_pred_proba"], dtype=np.float64)
    names = list(labels["labels"])
    artifact_classes = {"eye blink", "muscle artifact", "heart beat",
                        "line noise", "channel noise"}
    brain_prob = np.asarray(labels.get("y_brain", np.zeros_like(probs)), dtype=np.float64)
    exclude = [
        i for i, (name, p, pb) in enumerate(zip(names, probs, brain_prob))
        if name in artifact_classes and p > artifact_p and pb < brain_p
    ]
    ica.exclude = exclude
    cleaned = ica.apply(raw.copy(), verbose="ERROR").get_data() * 1e6
    return cleaned, {
        "n_components": int(ica.n_components_), "n_removed": len(exclude),
        "removed": exclude, "labels": names, "skipped": None,
    }


def preprocess_eeg_continuous(
    x: np.ndarray,
    ch_names: Sequence[str],
    sfreq: float = EEG_SFREQ_RAW,
    positions: Optional[np.ndarray] = None,
    use_ica: bool = True,
    random_state: int = 0,
) -> Tuple[np.ndarray, List[str], float, Dict[str, object]]:
    """Run EEG steps 1-6 on a continuous recording.

    The step order is the corrected one: bandpass and notch at the **native
    1000 Hz**, then decimate. Reversing steps 1-3 aliases 220-470 Hz muscle
    activity onto 30-20 Hz, i.e. into the low-gamma feature the model reads.

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Raw continuous EEG at ``sfreq``, including TP9 and TP10.
    ch_names : sequence of str
        Recorded labels in the 10-5 system.
    sfreq : float, default 1000.0
    positions : ndarray, shape (n_channels, 3), optional
        Electrode coordinates in the same order as ``ch_names``, used for
        neighbour definition and spline interpolation. If None, positions are
        looked up from MNE's ``standard_1005`` montage; channels absent from
        that montage disable the interpolation step.
    use_ica : bool, default True
    random_state : int

    Returns
    -------
    x_out : ndarray, shape (28, n_times_decimated)
    names_out : list of str
    sfreq_out : float
        250.0 Hz.
    report : dict
        Interpolated channels, ICA summary, and the applied step order.
    """
    x = np.asarray(x, dtype=np.float64)
    x = bandpass_filter(x, sfreq)
    x = notch_filter(x, sfreq)
    x = decimate_polyphase(x, sfreq, EEG_SFREQ)
    sfreq_out = EEG_SFREQ

    x, names = drop_reference_channels(x, list(ch_names))
    if len(names) != EEG_N_CHANNELS:
        warnings.warn(
            f"expected {EEG_N_CHANNELS} signal channels after dropping "
            f"{EEG_REFERENCE}/{EEG_GROUND}, got {len(names)}",
            RuntimeWarning, stacklevel=2,
        )
    x = common_average_reference(x)
    x = reduce_rank_pca(x)

    if positions is None:
        positions = _montage_positions(names)
    else:
        positions = np.asarray(positions, dtype=np.float64)
        keep = [i for i, n in enumerate(ch_names) if n in names]
        if positions.shape[0] == len(ch_names):
            positions = positions[keep]

    bad = detect_bad_channels(x, positions)
    interpolated: List[str] = []
    max_bad = max(1, len(names) // 4)
    if bad.sum() > max_bad:
        # Interpolating a quarter of the montage would be inventing data, not
        # repairing it; the recording needs manual inspection instead.
        warnings.warn(
            f"{int(bad.sum())} of {len(names)} channels flagged bad "
            f"(limit {max_bad}); skipping interpolation",
            RuntimeWarning, stacklevel=2,
        )
    elif bad.any() and positions is not None:
        x = spherical_spline_interpolate(x, positions, bad)
        interpolated = [names[i] for i in np.flatnonzero(bad)]

    ica_report: Dict[str, object] = {"skipped": "use_ica=False"}
    if use_ica:
        x, ica_report = run_ica_cleaning(
            x, names, sfreq_out, random_state=random_state
        )

    report = {
        "order": "bandpass -> notch -> decimate -> drop ref -> CAR -> PCA rank-1 "
                 "-> bad channels -> ICA",
        "n_channels": len(names),
        "interpolated": interpolated,
        "ica": ica_report,
    }
    return x, names, sfreq_out, report


def _montage_positions(ch_names: Sequence[str]) -> Optional[np.ndarray]:
    """Look up 10-5 coordinates from MNE's standard montage, or return None."""
    try:
        import mne

        montage = mne.channels.make_standard_montage("standard_1005")
    except Exception:  # pragma: no cover - mne always present in this project
        return None
    pos = montage.get_positions()["ch_pos"]
    lower = {k.lower(): v for k, v in pos.items()}
    out = []
    for name in ch_names:
        p = lower.get(name.strip().lower())
        if p is None:
            return None
        out.append(p)
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Steps 7-10: rejection, spectra, band powers
# ---------------------------------------------------------------------------

def peak_to_peak(window: np.ndarray) -> float:
    """Maximum peak-to-peak amplitude across channels in a window (step 7).

    Parameters
    ----------
    window : ndarray, shape (n_channels, n_samples)

    Returns
    -------
    float
        ``max_ch (max_t - min_t)`` in the units of the input.
    """
    window = np.asarray(window, dtype=np.float64)
    return float(np.max(window.max(axis=-1) - window.min(axis=-1)))


def multitaper_psd(
    x: np.ndarray,
    sfreq: float = EEG_SFREQ,
    nw: float = MULTITAPER_NW,
    n_tapers: int = MULTITAPER_N_TAPERS,
) -> Tuple[np.ndarray, np.ndarray]:
    """One-sided multitaper power spectral density with DPSS tapers (step 9).

    Welch is not used: a 1 s Welch segment inside a 2 s record yields three
    segments, 1 Hz bins and a main lobe about 4 Hz wide -- the width of the whole
    theta band. With a 4 s analysis window, ``NW = 3`` and ``K = 5`` the
    resolution bandwidth is ``2 * NW / T = 1.5`` Hz at 0.25 Hz bin spacing and
    ``2K = 10`` degrees of freedom.

    Parameters
    ----------
    x : ndarray, shape (..., n_samples)
        Signal; the spectrum is taken along the last axis. The mean is removed
        per segment before tapering.
    sfreq : float, default 250.0
    nw : float, default 3.0
        Time-bandwidth product.
    n_tapers : int, default 5

    Returns
    -------
    freqs : ndarray, shape (n_samples // 2 + 1,)
        Bin centres in Hz, spaced ``sfreq / n_samples``.
    psd : ndarray, shape (..., n_freqs)
        Power spectral density in units of ``x**2 / Hz``.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    tapers = sps.windows.dpss(n, nw, n_tapers)
    tapers = tapers / np.linalg.norm(tapers, axis=-1, keepdims=True)
    xd = x - x.mean(axis=-1, keepdims=True)
    spec = np.fft.rfft(xd[..., None, :] * tapers, axis=-1)
    psd = (np.abs(spec) ** 2).mean(axis=-2) / sfreq
    if n % 2 == 0:
        psd[..., 1:-1] *= 2.0
    else:
        psd[..., 1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    return freqs, psd


def band_powers(
    freqs: np.ndarray,
    psd: np.ndarray,
    bands: Dict[str, Tuple[float, float]] = EEG_BANDS,
    log: bool = True,
    eps: float = 1e-20,
) -> np.ndarray:
    """Integrate the PSD over half-open frequency bands (step 10).

    Intervals are half-open ``[lo, hi)`` so that no bin contributes to two
    bands. Delta is absent from :data:`darp.constants.EEG_BANDS` on purpose: the
    0.5 Hz highpass transition overlaps its lower edge.

    Parameters
    ----------
    freqs : ndarray, shape (n_freqs,)
    psd : ndarray, shape (..., n_freqs)
    bands : dict of str to (float, float)
    log : bool, default True
        Return ``log(power + eps)``.
    eps : float

    Returns
    -------
    ndarray, shape (..., n_bands)
        Band powers in the order of ``bands``.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    df = float(freqs[1] - freqs[0])
    out = np.empty(psd.shape[:-1] + (len(bands),))
    for i, (lo, hi) in enumerate(bands.values()):
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            raise ValueError(f"no FFT bin falls in band [{lo}, {hi})")
        out[..., i] = psd[..., mask].sum(axis=-1) * df
    return np.log(out + eps) if log else out


def analysis_window_samples(
    sfreq: float = EEG_SFREQ, analysis_s: float = MULTITAPER_ANALYSIS_S
) -> int:
    """Number of samples in the multitaper analysis window.

    Parameters
    ----------
    sfreq : float
    analysis_s : float

    Returns
    -------
    int
    """
    return int(round(sfreq * analysis_s))


def reject_ptp(windows: np.ndarray, threshold_uv: float = EEG_PTP_REJECT_UV) -> np.ndarray:
    """Flag windows whose peak-to-peak amplitude exceeds the threshold (step 7).

    Parameters
    ----------
    windows : ndarray, shape (n_windows, n_channels, n_samples)
        Amplitudes in microvolts.
    threshold_uv : float, default 150.0

    Returns
    -------
    ndarray of bool, shape (n_windows,)
        True where the window is valid.
    """
    windows = np.asarray(windows, dtype=np.float64)
    ptp = (windows.max(axis=-1) - windows.min(axis=-1)).max(axis=-1)
    return ptp <= threshold_uv
