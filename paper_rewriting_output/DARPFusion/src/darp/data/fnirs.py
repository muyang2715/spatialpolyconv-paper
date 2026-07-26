"""fNIRS preprocessing, steps 1-9 of SPEC Sec. 2 (paper Sec. III-D).

Three points here were corrected during review and are not the defaults a
generic pipeline would pick:

1. The bandpass runs on the **continuous** recording, before epoching. A 0.01 Hz
   highpass has a settling time longer than one 62 s block.
2. Shin 2018 uses a uniform 30 mm separation and has **no short-separation
   channels**, so short-channel regression is unavailable. Mayer waves sit at
   ~0.1 Hz, inside any passband reaching 0.2 Hz, and their 10 s period spans
   four fifths of the candidate delay range -- residual vasomotion can
   manufacture the very delay profile the alignment module claims to find. The
   systemic component is therefore estimated as the first principal component
   across channels and regressed out of each channel
   (:func:`systemic_pca_regression`).
3. Resampling 10.4 -> 10 Hz happens **before** windowing, because 10.4 x 2 s is
   20.8 samples.

Concentrations are returned in micromolar.
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import interpolate as spi
from scipy import signal as sps

from ..constants import (
    CUE_S,
    FNIRS_BANDPASS_HZ,
    FNIRS_BASELINE_S,
    FNIRS_MAYER_BAND_HZ,
    FNIRS_SCI_THRESHOLD,
    FNIRS_SD_SEPARATION_MM,
    FNIRS_SFREQ,
    FNIRS_SFREQ_RAW,
)

__all__ = [
    "optical_density",
    "dpf_scholkmann",
    "extinction_coefficients",
    "beer_lambert_law",
    "scalp_coupling_index",
    "tddr",
    "spline_baseline_shift_correction",
    "bandpass_fnirs",
    "mayer_band_stop",
    "systemic_pca_regression",
    "resample_fnirs",
    "baseline_correct_block",
    "preprocess_fnirs_continuous",
]


# ---------------------------------------------------------------------------
# Step 1: intensity -> optical density -> concentration
# ---------------------------------------------------------------------------

def optical_density(intensity: np.ndarray, axis: int = -1) -> np.ndarray:
    """Convert raw optical intensity to optical density.

    Parameters
    ----------
    intensity : ndarray, shape (..., n_times)
        Strictly positive raw intensities. Non-positive samples are clipped to
        the smallest positive value in the same trace before the logarithm.
    axis : int, default -1
        Time axis; the reference level is the mean along it.

    Returns
    -------
    ndarray
        ``-log(I / mean(I))``, same shape as the input.
    """
    intensity = np.asarray(intensity, dtype=np.float64)
    floor = np.where(intensity > 0, intensity, np.inf).min(axis=axis, keepdims=True)
    safe = np.maximum(intensity, np.where(np.isfinite(floor), floor, 1e-12))
    return -np.log(safe / safe.mean(axis=axis, keepdims=True))


def dpf_scholkmann(wavelength_nm: float, age_years: float) -> float:
    """Differential pathlength factor from the Scholkmann & Wolf (2013) equation.

    ``DPF(lambda, A) = alpha + beta * A**gamma + delta * lambda**3
    + epsilon * lambda**2 + zeta * lambda`` with the published coefficients.

    Parameters
    ----------
    wavelength_nm : float
        Wavelength in nanometres, valid over roughly 690-832 nm.
    age_years : float
        Subject age. The Shin 2018 cohort is 26.1 +/- 3.5 years.

    Returns
    -------
    float
        Dimensionless DPF.
    """
    alpha, beta, gamma = 223.3, 0.05624, 0.8493
    delta, epsilon, zeta = -5.723e-7, 0.001245, -0.9025
    lam = float(wavelength_nm)
    return float(
        alpha
        + beta * float(age_years) ** gamma
        + delta * lam ** 3
        + epsilon * lam ** 2
        + zeta * lam
    )


def _load_extinction_table() -> np.ndarray:
    """Return the Prahl extinction table as ``(n_rows, 3)`` = wavelength, HbO, HbR.

    Prefers MNE's bundled ``extinction_coef.mat`` (Gratzer/Kollias via Prahl,
    units cm^-1 / (mol/l)). Falls back to a small embedded table sampled from the
    same source, so the module works without MNE.
    """
    try:
        import mne
        from scipy.io import loadmat

        path = os.path.join(os.path.dirname(mne.__file__), "data", "extinction_coef.mat")
        if os.path.exists(path):
            return np.asarray(loadmat(path)["extinct_coef"], dtype=np.float64)
    except Exception:  # pragma: no cover - exercised only without MNE
        pass
    return np.array(
        [
            [690.0, 276.0, 2051.96],
            [700.0, 290.0, 1794.28],
            [710.0, 314.0, 1540.24],
            [720.0, 348.0, 1359.24],
            [730.0, 390.0, 1231.28],
            [740.0, 446.0, 1102.20],
            [750.0, 518.0, 1405.24],
            [760.0, 586.0, 1548.52],
            [770.0, 650.0, 1311.88],
            [780.0, 710.0, 1102.20],
            [790.0, 764.0, 942.64],
            [800.0, 816.0, 761.72],
            [810.0, 864.0, 723.36],
            [820.0, 906.0, 693.04],
            [830.0, 946.0, 693.04],
            [840.0, 980.0, 692.36],
            [850.0, 1058.0, 691.32],
            [860.0, 1092.0, 704.00],
            [870.0, 1128.0, 718.00],
            [880.0, 1154.0, 726.00],
        ],
        dtype=np.float64,
    )


def extinction_coefficients(wavelengths: Sequence[float]) -> np.ndarray:
    """Molar extinction coefficients of HbO and HbR at the given wavelengths.

    Parameters
    ----------
    wavelengths : sequence of float
        Wavelengths in nanometres, typically ``(760.0, 850.0)`` for the NIRx
        system used by Shin 2018.

    Returns
    -------
    ndarray, shape (n_wavelengths, 2)
        Columns are HbO and HbR, units cm^-1 / (mol/l), linearly interpolated
        from the tabulated spectra.
    """
    table = _load_extinction_table()
    lam = np.asarray(wavelengths, dtype=np.float64)
    hbo = np.interp(lam, table[:, 0], table[:, 1])
    hbr = np.interp(lam, table[:, 0], table[:, 2])
    return np.stack([hbo, hbr], axis=-1)


def beer_lambert_law(
    od: np.ndarray,
    wavelengths: Sequence[float],
    age_years: float,
    separation_mm: float = FNIRS_SD_SEPARATION_MM,
) -> Tuple[np.ndarray, np.ndarray]:
    """Modified Beer-Lambert law: optical density to HbO / HbR (step 1).

    Solves ``od[w] = sum_c E[w, c] * DPF[w] * L * dC[c]`` per channel and sample,
    with ``L`` the 30 mm source-detector separation in centimetres.

    Parameters
    ----------
    od : ndarray, shape (n_channels, n_wavelengths, n_times)
        Optical density.
    wavelengths : sequence of float
        System wavelengths in nanometres, matching axis 1 of ``od``.
    age_years : float
        Used by the age-dependent DPF.
    separation_mm : float, default 30.0

    Returns
    -------
    hbo, hbr : ndarray, shape (n_channels, n_times)
        Concentration changes in micromolar.
    """
    od = np.asarray(od, dtype=np.float64)
    if od.ndim != 3 or od.shape[1] != len(wavelengths):
        raise ValueError(
            f"od must be (n_channels, {len(wavelengths)}, n_times), got {od.shape}"
        )
    ext = extinction_coefficients(wavelengths)
    dpf = np.array([dpf_scholkmann(w, age_years) for w in wavelengths])
    path_cm = dpf * (separation_mm / 10.0)
    eff = ext * path_cm[:, None]
    inv = np.linalg.pinv(eff)
    conc = np.einsum("cw,nwt->nct", inv, od) * 1e6
    return conc[:, 0, :], conc[:, 1, :]


# ---------------------------------------------------------------------------
# Step 2: signal quality
# ---------------------------------------------------------------------------

def scalp_coupling_index(
    od: np.ndarray,
    sfreq: float = FNIRS_SFREQ_RAW,
    cardiac_band: Tuple[float, float] = (0.7, 1.5),
    order: int = 3,
) -> np.ndarray:
    """Scalp coupling index: cardiac-band correlation between the wavelengths.

    Parameters
    ----------
    od : ndarray, shape (n_channels, 2, n_times)
        Optical density at the two wavelengths.
    sfreq : float, default 10.4
    cardiac_band : tuple of float, default (0.7, 1.5)
        Heart-rate band. At 10.4 Hz the Nyquist is 5.2 Hz, so this band is
        resolved.
    order : int, default 3

    Returns
    -------
    ndarray, shape (n_channels,)
        Pearson correlation per channel. Channels below
        :data:`darp.constants.FNIRS_SCI_THRESHOLD` (0.75) are excluded.
    """
    od = np.asarray(od, dtype=np.float64)
    sos = sps.butter(order, cardiac_band, btype="bandpass", fs=sfreq, output="sos")
    filt = sps.sosfiltfilt(sos, od, axis=-1)
    a = filt[:, 0, :] - filt[:, 0, :].mean(axis=-1, keepdims=True)
    b = filt[:, 1, :] - filt[:, 1, :].mean(axis=-1, keepdims=True)
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sci = np.where(denom > 0, (a * b).sum(axis=-1) / denom, 0.0)
    return sci


# ---------------------------------------------------------------------------
# Step 3: motion correction
# ---------------------------------------------------------------------------

def tddr(
    x: np.ndarray,
    sfreq: float = FNIRS_SFREQ_RAW,
    tune: float = 4.685,
    max_iter: int = 50,
    tol: float = 1e-8,
    split_hz: float = 0.5,
) -> np.ndarray:
    """Temporal derivative distribution repair (Fishburn et al., 2019), step 3.

    Motion artifacts are outliers in the distribution of the temporal
    derivative. Tukey biweight IRLS down-weights those samples, and the signal is
    reconstructed by cumulative sum of the re-weighted derivative. High-frequency
    content above ``split_hz`` is separated first and added back untouched, so
    the cardiac component survives (it is what the SCI is computed from).

    Parameters
    ----------
    x : ndarray, shape (..., n_times)
        Optical density or concentration traces; corrected along the last axis.
    sfreq : float, default 10.4
    tune : float, default 4.685
        Tukey biweight tuning constant (95 % efficiency under normality).
    max_iter : int, default 50
    tol : float, default 1e-8
        Relative change in the weighted mean at which iteration stops.
    split_hz : float, default 0.5

    Returns
    -------
    ndarray
        Motion-corrected signal, same shape as ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1, x.shape[-1])
    out = np.empty_like(flat)
    for i, sig in enumerate(flat):
        out[i] = _tddr_1d(sig, sfreq, tune, max_iter, tol, split_hz)
    return out.reshape(x.shape)


def _tddr_1d(
    sig: np.ndarray, sfreq: float, tune: float, max_iter: int, tol: float,
    split_hz: float,
) -> np.ndarray:
    mean = sig.mean()
    centred = sig - mean
    if sfreq > 2 * split_hz and centred.size > 24:
        sos = sps.butter(3, split_hz, btype="lowpass", fs=sfreq, output="sos")
        low = sps.sosfiltfilt(sos, centred)
    else:
        low = centred
    high = centred - low

    deriv = np.diff(low)
    if deriv.size == 0 or not np.any(np.abs(deriv) > 0):
        return sig.copy()
    w = np.ones_like(deriv)
    mu = 0.0
    for _ in range(max_iter):
        mu_new = float(np.sum(w * deriv) / np.sum(w))
        dev = deriv - mu_new
        sigma = 1.4826 * np.median(np.abs(dev - np.median(dev)))
        if sigma <= 0:
            mu = mu_new
            break
        r = dev / (sigma * tune)
        w = np.where(np.abs(r) < 1.0, (1.0 - r ** 2) ** 2, 0.0)
        if abs(mu_new - mu) <= tol * max(abs(mu_new), 1e-12):
            mu = mu_new
            break
        mu = mu_new
    corrected = np.concatenate([[0.0], np.cumsum(w * (deriv - mu))])
    return corrected + high + mean


def spline_baseline_shift_correction(
    x: np.ndarray,
    sfreq: float = FNIRS_SFREQ_RAW,
    window_s: float = 5.0,
    z_threshold: float = 4.0,
) -> np.ndarray:
    """Remove residual step-like baseline shifts by cubic-spline detrending.

    Applied after :func:`tddr`, which suppresses spikes but can leave a residual
    level change across a large motion event.

    Parameters
    ----------
    x : ndarray, shape (..., n_times)
    sfreq : float, default 10.4
    window_s : float, default 5.0
        Length of the moving window whose local means anchor the spline.
    z_threshold : float, default 4.0
        A channel is corrected only if some window-to-window jump exceeds this
        many robust standard deviations of the jump distribution, so clean
        channels are returned unchanged.

    Returns
    -------
    ndarray
        Corrected signal, same shape as ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    flat = x.reshape(-1, x.shape[-1])
    n = flat.shape[-1]
    win = max(2, int(round(window_s * sfreq)))
    if n < 3 * win:
        return x.copy()
    edges = np.arange(0, n - win + 1, win)
    centres = edges + win // 2
    out = np.empty_like(flat)
    for i, sig in enumerate(flat):
        means = np.array([sig[e:e + win].mean() for e in edges])
        jumps = np.diff(means)
        mad = 1.4826 * np.median(np.abs(jumps - np.median(jumps)))
        if mad <= 0 or np.max(np.abs(jumps - np.median(jumps))) <= z_threshold * mad:
            out[i] = sig
            continue
        spline = spi.CubicSpline(centres, means, extrapolate=True)
        out[i] = sig - spline(np.arange(n)) + sig.mean()
    return out.reshape(x.shape)


# ---------------------------------------------------------------------------
# Steps 4-5: band-limiting and systemic regression
# ---------------------------------------------------------------------------

def bandpass_fnirs(
    x: np.ndarray,
    sfreq: float = FNIRS_SFREQ_RAW,
    band: Tuple[float, float] = FNIRS_BANDPASS_HZ,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass on the continuous recording (step 4).

    Must be applied to the whole session, not to epochs: the 0.01 Hz highpass
    settles more slowly than one 62 s block, so per-block filtering leaves a
    block-shaped transient in the very features the classifier reads.

    Parameters
    ----------
    x : ndarray, shape (..., n_times)
    sfreq : float, default 10.4
    band : tuple of float, default (0.01, 0.09)
        Removes drift below 0.01 Hz, cardiac pulsation near 1 Hz and respiration
        near 0.2-0.3 Hz. It does **not** remove Mayer waves at ~0.1 Hz, which sit
        at the upper edge -- that is what step 5 is for.
    order : int, default 3

    Returns
    -------
    ndarray
        Filtered signal, same shape as ``x``.
    """
    sos = sps.butter(order, band, btype="bandpass", fs=sfreq, output="sos")
    return sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def mayer_band_stop(
    x: np.ndarray,
    sfreq: float = FNIRS_SFREQ_RAW,
    band: Tuple[float, float] = FNIRS_MAYER_BAND_HZ,
    order: int = 3,
) -> np.ndarray:
    """Band-stop over the Mayer-wave band, for the Sec. V-D control only.

    Parameters
    ----------
    x : ndarray, shape (..., n_times)
    sfreq : float
    band : tuple of float, default (0.08, 0.12)
    order : int, default 3

    Returns
    -------
    ndarray
        Filtered signal. This is a *control*, not part of the main pipeline: it
        bounds residual vasomotion by removing the band outright, at the cost of
        also removing genuine response energy there.
    """
    sos = sps.butter(order, band, btype="bandstop", fs=sfreq, output="sos")
    return sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def systemic_pca_regression(
    x: np.ndarray,
    good: Optional[np.ndarray] = None,
    n_components: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Regress the leading across-channel principal component out of each channel.

    This replaces short-channel regression, which Shin 2018 cannot support: the
    montage is uniformly 30 mm and contains no short-separation reference. The
    component being removed is the systemic one -- Mayer waves near 0.1 Hz,
    blood-pressure and global blood-flow fluctuations -- which is common across
    channels by construction and whose 10 s period spans four fifths of the
    candidate delay range.

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Band-limited concentration traces of one chromophore.
    good : ndarray of bool, shape (n_channels,), optional
        Channels used to estimate the component. Defaults to all. Bad channels
        are still cleaned, using the component estimated from the good ones.
    n_components : int, default 1
        Number of leading components removed.

    Returns
    -------
    x_clean : ndarray, shape (n_channels, n_times)
    components : ndarray, shape (n_components, n_times)
        The removed temporal components, unit-norm.
    """
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=1, keepdims=True)
    centred = x - mean
    mask = np.ones(x.shape[0], bool) if good is None else np.asarray(good, bool)
    if mask.sum() < 2:
        raise ValueError("need at least 2 good channels to estimate a systemic component")
    _, _, vt = np.linalg.svd(centred[mask], full_matrices=False)
    comps = vt[:n_components]
    beta = centred @ comps.T
    return centred - beta @ comps + mean, comps


# ---------------------------------------------------------------------------
# Steps 6-7: baseline and resampling
# ---------------------------------------------------------------------------

def baseline_correct_block(
    x: np.ndarray,
    task_onset_sample: int,
    sfreq: float = FNIRS_SFREQ,
    baseline_s: float = FNIRS_BASELINE_S,
    cue_s: float = CUE_S,
) -> np.ndarray:
    """Subtract the mean of the final ``baseline_s`` of the preceding rest (step 6).

    fNIRS concentration is a relative measure. Without this the block mean is an
    arbitrary session offset, and a classifier can separate blocks by drift
    rather than by the response.

    The baseline window ends at the block's **cue** onset, i.e. ``cue_s`` before
    task onset, and covers ``[onset - cue_s - baseline_s, onset - cue_s)``.

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        Continuous concentration traces at ``sfreq``.
    task_onset_sample : int
        Index of task onset, i.e. the end of the 2 s instruction cue.
    sfreq : float, default 10.0
    baseline_s : float, default 5.0
    cue_s : float, default 2.0

    Returns
    -------
    ndarray
        ``x`` with the per-channel baseline mean subtracted.

    Raises
    ------
    ValueError
        If the preceding rest period is not present in ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    stop = int(round(task_onset_sample - cue_s * sfreq))
    start = int(round(stop - baseline_s * sfreq))
    if start < 0:
        raise ValueError(
            f"baseline window [{start}, {stop}) precedes the start of the "
            "recording; the loader must retain the rest period before each block"
        )
    return x - x[:, start:stop].mean(axis=1, keepdims=True)


def resample_fnirs(
    x: np.ndarray,
    sfreq_in: float = FNIRS_SFREQ_RAW,
    sfreq_out: float = FNIRS_SFREQ,
) -> np.ndarray:
    """Anti-aliased polyphase resampling 10.4 -> 10 Hz (step 7).

    Applied before windowing and in every experiment, not only the cross-device
    one: at 10.4 Hz a 2 s window is 20.8 samples, so a window grid on the native
    rate either drifts or rounds inconsistently.

    Parameters
    ----------
    x : ndarray, shape (..., n_times)
    sfreq_in : float, default 10.4
    sfreq_out : float, default 10.0

    Returns
    -------
    ndarray, shape (..., n_times * 25 // 26)
        Resampled signal; ``10.4 -> 10`` is exactly ``up=25, down=26``.
    """
    from fractions import Fraction

    frac = Fraction(sfreq_out / sfreq_in).limit_denominator(1000)
    return sps.resample_poly(
        np.asarray(x, dtype=np.float64), frac.numerator, frac.denominator, axis=-1
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def preprocess_fnirs_continuous(
    intensity: np.ndarray,
    wavelengths: Sequence[float],
    age_years: float,
    sfreq: float = FNIRS_SFREQ_RAW,
    sci_threshold: float = FNIRS_SCI_THRESHOLD,
    separation_mm: float = FNIRS_SD_SEPARATION_MM,
    mayer_control: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Dict[str, object]]:
    """Run fNIRS steps 1-7 on a continuous recording.

    Parameters
    ----------
    intensity : ndarray, shape (n_channels, 2, n_times)
        Raw optical intensity at the two system wavelengths.
    wavelengths : sequence of float
        Wavelengths in nanometres.
    age_years : float
        Subject age, for the DPF.
    sfreq : float, default 10.4
    sci_threshold : float, default 0.75
    separation_mm : float, default 30.0
    mayer_control : bool, default False
        If True, additionally band-stop 0.08-0.12 Hz (Sec. V-D control).

    Returns
    -------
    hbo, hbr : ndarray, shape (n_channels, n_times_10hz)
        Concentration in micromolar at 10 Hz, band-limited, systemic component
        removed. Channels failing the SCI check are zero-filled rather than
        deleted, so the 36-channel feature layout stays fixed; ``good`` records
        which are valid.
    good : ndarray of bool, shape (n_channels,)
    sfreq_out : float
        10.0 Hz.
    report : dict
        SCI values, rejected channel indices, and the applied step order.

    Notes
    -----
    Baseline correction (step 6) is deliberately *not* applied here: it is
    defined per block against the preceding rest period, so it belongs to
    epoching and is applied by
    :func:`darp.data.windows.fnirs_block_features`.
    """
    intensity = np.asarray(intensity, dtype=np.float64)
    od = optical_density(intensity)
    sci = scalp_coupling_index(od, sfreq)
    good = sci >= sci_threshold
    if not good.any():
        warnings.warn(
            "every fNIRS channel failed the scalp coupling index check; "
            "keeping all channels so the pipeline stays defined",
            RuntimeWarning, stacklevel=2,
        )
        good = np.ones_like(good)

    od = tddr(od, sfreq)
    od = spline_baseline_shift_correction(od, sfreq)
    hbo, hbr = beer_lambert_law(od, wavelengths, age_years, separation_mm)

    out = []
    for conc in (hbo, hbr):
        conc = bandpass_fnirs(conc, sfreq)
        if mayer_control:
            conc = mayer_band_stop(conc, sfreq)
        conc, _ = systemic_pca_regression(conc, good=good)
        conc = resample_fnirs(conc, sfreq, FNIRS_SFREQ)
        conc[~good] = 0.0
        out.append(conc)

    report = {
        "order": "OD -> SCI -> TDDR -> spline -> mBLL -> bandpass -> "
                 "PCA systemic regression -> resample 10 Hz",
        "sci": sci,
        "rejected_channels": np.flatnonzero(~good).tolist(),
        "mayer_control": mayer_control,
    }
    return out[0], out[1], good, FNIRS_SFREQ, report
