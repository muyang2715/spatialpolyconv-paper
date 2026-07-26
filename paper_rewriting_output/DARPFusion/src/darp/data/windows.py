"""Windowing and window-level feature extraction for both modalities.

Produces the two tensors of the SPEC Sec. 1 shape contract::

    X_E : (T_E = 20, 112)   28 channels x 4 bands
    X_F : (T_F = 25, 144)   36 channels x 2 chromophores x 2 features

``T_F > T_E`` is load-bearing. The delay-alignment stage pairs EEG window ``t``
with fNIRS window ``t + k`` for ``k`` up to 4, so the fNIRS grid must extend
``4 * 2 = 8`` s -- rounded up to the first 10 s of rest -- beyond the task. With
``T_F == T_E`` the shift would have to truncate the EEG instead, which is the
defect the review caught. Both grids share their origin at task onset, i.e.
after the 2 s instruction cue.

Feature layouts (C order, so they can be reshaped back for interpretation)::

    X_E[t] -> (28 channels, 4 bands)         .reshape(28, 4)
    X_F[t] -> (36 channels, 2 chromo, 2 ft)  .reshape(36, 2, 2)

with band order :data:`darp.constants.EEG_BANDS`, chromophore order
``("HbO", "HbR")`` and feature order ``("mean", "slope")``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from ..constants import (
    CHROMOPHORES,
    CUE_S,
    EEG_BANDS,
    EEG_MIN_VALID_WINDOWS,
    EEG_PTP_REJECT_UV,
    EEG_SFREQ,
    FNIRS_BASELINE_S,
    FNIRS_SFREQ,
    FNIRS_WINDOW_FEATURES,
    MULTITAPER_ANALYSIS_S,
    N_EEG_FEATURES,
    N_FNIRS_FEATURES,
    N_REST_WINDOWS,
    REST_S,
    SHAPE_X_E,
    SHAPE_X_F,
    T_E,
    T_F,
    WINDOW_S,
)
from .eeg import band_powers, multitaper_psd
from .fnirs import baseline_correct_block

__all__ = [
    "window_starts_seconds",
    "eeg_window_grid",
    "fnirs_window_grid",
    "eeg_block_features",
    "fnirs_block_features",
    "window_mean_slope",
    "assert_shape_contract",
]


def window_starts_seconds(n_windows: int, window_s: float = WINDOW_S) -> np.ndarray:
    """Window start times in seconds relative to task onset.

    Parameters
    ----------
    n_windows : int
    window_s : float, default 2.0
        Chosen to equal the 2 s stimulus-onset asynchrony, so each window holds
        exactly one digit presentation.

    Returns
    -------
    ndarray, shape (n_windows,)
    """
    return np.arange(n_windows, dtype=np.float64) * window_s


def eeg_window_grid(
    n_windows: int = T_E, window_s: float = WINDOW_S, sfreq: float = EEG_SFREQ
) -> np.ndarray:
    """Sample offsets of the EEG feature windows relative to task onset.

    Parameters
    ----------
    n_windows : int, default 20
    window_s : float, default 2.0
    sfreq : float, default 250.0

    Returns
    -------
    ndarray of int, shape (n_windows, 2)
        ``[start, stop)`` sample offsets. The grid covers exactly the 40 s task.
    """
    step = int(round(window_s * sfreq))
    starts = np.arange(n_windows, dtype=int) * step
    return np.stack([starts, starts + step], axis=1)


def fnirs_window_grid(
    n_windows: int = T_F, window_s: float = WINDOW_S, sfreq: float = FNIRS_SFREQ
) -> np.ndarray:
    """Sample offsets of the fNIRS feature windows relative to task onset.

    Parameters
    ----------
    n_windows : int, default 25
    window_s : float, default 2.0
    sfreq : float, default 10.0
        The resampled rate. At the native 10.4 Hz a 2 s window is 20.8 samples.

    Returns
    -------
    ndarray of int, shape (n_windows, 2)
        ``[start, stop)`` sample offsets. With the defaults the grid spans
        ``[0, 50)`` s: the 40 s task plus the first 10 s of the following rest,
        which is where the hemodynamic responses to the last 8 s of task live.
    """
    step = int(round(window_s * sfreq))
    starts = np.arange(n_windows, dtype=int) * step
    return np.stack([starts, starts + step], axis=1)


def _slice_reflect(x: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Slice ``x[..., start:stop]``, reflecting at the recording boundaries."""
    n = x.shape[-1]
    if start >= 0 and stop <= n:
        return x[..., start:stop]
    pad_left = max(0, -start)
    pad_right = max(0, stop - n)
    pad = [(0, 0)] * (x.ndim - 1) + [(pad_left, pad_right)]
    padded = np.pad(x, pad, mode="reflect")
    return padded[..., start + pad_left: stop + pad_left]


def eeg_block_features(
    x: np.ndarray,
    task_onset_sample: int,
    sfreq: float = EEG_SFREQ,
    n_windows: int = T_E,
    analysis_s: float = MULTITAPER_ANALYSIS_S,
    bands: Dict[str, Tuple[float, float]] = EEG_BANDS,
    ptp_threshold_uv: Optional[float] = EEG_PTP_REJECT_UV,
    min_valid_windows: int = EEG_MIN_VALID_WINDOWS,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Log band powers per 2 s window for one block (EEG steps 7-10).

    Each 2 s feature window gets a multitaper PSD over a **4 s analysis window
    centred on it**, so consecutive windows overlap in their spectral support
    but not in their feature grid. At the block edges the analysis window reaches
    1 s into the instruction cue and 1 s into the rest period; both exist in the
    continuous recording, and reflection padding is used only if the caller
    passes a segment that does not contain them.

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Cleaned continuous EEG at ``sfreq``, in microvolts.
    task_onset_sample : int
        Sample index of task onset (end of the 2 s cue).
    sfreq : float, default 250.0
    n_windows : int, default 20
    analysis_s : float, default 4.0
    bands : dict of str to (float, float), default :data:`darp.constants.EEG_BANDS`
    ptp_threshold_uv : float or None, default 150.0
        Peak-to-peak rejection threshold on the 2 s feature window. ``None``
        disables rejection.
    min_valid_windows : int, default 16

    Returns
    -------
    features : ndarray, shape (n_windows, n_channels * n_bands)
        Log band power, channel-major. Rejected windows are filled by linear
        interpolation from the surrounding valid windows (edge-held at the
        boundaries) so the tensor keeps its contract shape.
    valid : ndarray of bool, shape (n_windows,)
    keep_block : bool
        False when fewer than ``min_valid_windows`` windows survive; the block
        is then to be dropped by the caller.
    """
    x = np.asarray(x, dtype=np.float64)
    grid = eeg_window_grid(n_windows, WINDOW_S, sfreq)
    half = int(round(analysis_s * sfreq)) // 2
    n_ch = x.shape[0]

    feats = np.empty((n_windows, n_ch, len(bands)))
    valid = np.ones(n_windows, dtype=bool)
    for t, (w0, w1) in enumerate(grid):
        centre = task_onset_sample + (w0 + w1) // 2
        seg = _slice_reflect(x, centre - half, centre + half)
        freqs, psd = multitaper_psd(seg, sfreq)
        feats[t] = band_powers(freqs, psd, bands, log=True)
        if ptp_threshold_uv is not None:
            win = _slice_reflect(x, task_onset_sample + w0, task_onset_sample + w1)
            ptp = float(np.max(win.max(axis=-1) - win.min(axis=-1)))
            valid[t] = ptp <= ptp_threshold_uv

    feats = _fill_invalid(feats, valid)
    features = feats.reshape(n_windows, n_ch * len(bands))
    return features, valid, bool(valid.sum() >= min_valid_windows)


def _fill_invalid(feats: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolate feature rows flagged invalid; edge-hold at the ends."""
    if valid.all() or not valid.any():
        return feats
    out = feats.copy()
    idx = np.arange(feats.shape[0])
    good = idx[valid]
    flat_good = feats[valid].reshape(good.size, -1)
    filled = np.empty((idx.size, flat_good.shape[1]))
    for j in range(flat_good.shape[1]):
        filled[:, j] = np.interp(idx, good, flat_good[:, j])
    out = filled.reshape(feats.shape)
    out[valid] = feats[valid]
    return out


def window_mean_slope(window: np.ndarray, sfreq: float) -> Tuple[np.ndarray, np.ndarray]:
    """Window mean and least-squares temporal slope.

    The slope carries the rising phase of the hemodynamic response that a window
    mean discards, and it is the rising phase the delay alignment exists to
    exploit.

    Parameters
    ----------
    window : ndarray, shape (..., n_samples)
    sfreq : float
        Sampling rate, so the slope is in units per **second**.

    Returns
    -------
    mean : ndarray, shape (...,)
    slope : ndarray, shape (...,)
    """
    window = np.asarray(window, dtype=np.float64)
    n = window.shape[-1]
    t = np.arange(n, dtype=np.float64) / sfreq
    t = t - t.mean()
    mean = window.mean(axis=-1)
    slope = (window * t).sum(axis=-1) / (t ** 2).sum()
    return mean, slope


def fnirs_block_features(
    hbo: np.ndarray,
    hbr: np.ndarray,
    task_onset_sample: int,
    sfreq: float = FNIRS_SFREQ,
    n_windows: int = T_F,
    baseline_s: float = FNIRS_BASELINE_S,
    cue_s: float = CUE_S,
    apply_baseline: bool = True,
) -> np.ndarray:
    """Mean and slope per 2 s window for one block (fNIRS steps 6, 8, 9).

    Parameters
    ----------
    hbo, hbr : ndarray, shape (n_channels, n_times)
        Continuous, preprocessed concentration traces at ``sfreq`` (10 Hz).
    task_onset_sample : int
        Sample index of task onset in those traces.
    sfreq : float, default 10.0
    n_windows : int, default 25
        20 task windows plus 5 rest windows.
    baseline_s : float, default 5.0
    cue_s : float, default 2.0
    apply_baseline : bool, default True
        Subtract the mean of the final ``baseline_s`` of the preceding rest
        period. Disable only when the caller has already baselined.

    Returns
    -------
    ndarray, shape (n_windows, n_channels * 2 * 2)
        Layout ``(channel, chromophore, feature)`` in C order, with chromophores
        ``("HbO", "HbR")`` and features ``("mean", "slope")``. Total hemoglobin
        is excluded: it is an exact linear combination of HbO and HbR and is
        therefore redundant under the linear projection in front of the fNIRS
        encoder.
    """
    hbo = np.asarray(hbo, dtype=np.float64)
    hbr = np.asarray(hbr, dtype=np.float64)
    if apply_baseline:
        hbo = baseline_correct_block(hbo, task_onset_sample, sfreq, baseline_s, cue_s)
        hbr = baseline_correct_block(hbr, task_onset_sample, sfreq, baseline_s, cue_s)

    grid = fnirs_window_grid(n_windows, WINDOW_S, sfreq)
    n_ch = hbo.shape[0]
    out = np.empty((n_windows, n_ch, len(CHROMOPHORES), len(FNIRS_WINDOW_FEATURES)))
    for t, (w0, w1) in enumerate(grid):
        for c, trace in enumerate((hbo, hbr)):
            seg = _slice_reflect(trace, task_onset_sample + w0, task_onset_sample + w1)
            mean, slope = window_mean_slope(seg, sfreq)
            out[t, :, c, 0] = mean
            out[t, :, c, 1] = slope
    return out.reshape(n_windows, n_ch * len(CHROMOPHORES) * len(FNIRS_WINDOW_FEATURES))


def assert_shape_contract(x_e: np.ndarray, x_f: np.ndarray) -> None:
    """Check a block's tensors against the SPEC Sec. 1 shape contract.

    Parameters
    ----------
    x_e : ndarray
        Expected ``(20, 112)``.
    x_f : ndarray
        Expected ``(25, 144)``.

    Raises
    ------
    AssertionError
    """
    assert x_e.shape == SHAPE_X_E, f"X_E is {x_e.shape}, contract says {SHAPE_X_E}"
    assert x_f.shape == SHAPE_X_F, f"X_F is {x_f.shape}, contract says {SHAPE_X_F}"
    assert x_f.shape[0] - x_e.shape[0] == N_REST_WINDOWS, (
        "the fNIRS grid must extend past the task by the maximum delay shift"
    )
    assert N_REST_WINDOWS * WINDOW_S <= REST_S
    assert x_e.shape[1] == N_EEG_FEATURES and x_f.shape[1] == N_FNIRS_FEATURES
