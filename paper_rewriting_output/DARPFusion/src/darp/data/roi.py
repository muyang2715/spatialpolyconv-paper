"""Shared four-ROI vocabulary for EEG and fNIRS (paper Sec. III-E, SPEC Sec. 5).

The ROI vocabulary ``{prefrontal, central_motor, parietal, occipital}`` is the
common feature space in which the cross-device probe is defined. Both modalities
and both devices are projected into it, so the mapping has to be total: every
recorded channel label must land in exactly one ROI.

Why an explicit table and not pattern matching
----------------------------------------------
The Shin 2018 EEG montage is a 10-5 montage. It contains positions such as
``AFF5h`` and ``AFF6h`` that have no 10-20 equivalent. A lookup keyed on 10-20
names (``F3``, ``Fz``, ...) silently drops them, and those two electrodes sit
over exactly the frontal-midline region whose theta response the paper's load
argument rests on. The table below is therefore keyed on full 10-5 labels and
:func:`assign_eeg_rois` raises rather than dropping an unknown label.

The membership boundaries follow the electrode-row prefixes of the 10-5 system:

=================  ==================================================
ROI                rows
=================  ==================================================
prefrontal         Fp, AFp, AF, AFF, F, FFC, FFT, FT
central_motor      FC, FCC, FTT, C, T7/T8/T9/T10, TTP, CCP, CP, TP
parietal           CPP, TPP, P, PPO
occipital          PO, POO, O, OI, I
=================  ==================================================

The rows themselves are enumerated explicitly below rather than derived by a
prefix regex, so that a mis-parsed label fails loudly instead of being routed by
an accidental prefix match (``P7`` vs ``PO7`` vs ``POO7h``).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from ..constants import FNIRS_COVERAGE, FNIRS_N_CHANNELS, ROI_VOCABULARY

__all__ = [
    "ROI_VOCABULARY",
    "EEG_ROI_MEMBERSHIP",
    "EEG_ROI_TABLE",
    "assign_eeg_rois",
    "assign_fnirs_rois",
    "roi_average",
    "roi_availability",
    "check_montage_covered",
]


_PREFRONTAL: Tuple[str, ...] = (
    # Fp row
    "Fpz", "Fp1", "Fp2", "Fp1h", "Fp2h",
    # AFp row
    "AFpz", "AFp1", "AFp2", "AFp3", "AFp4", "AFp5", "AFp6", "AFp7", "AFp8",
    "AFp1h", "AFp2h", "AFp3h", "AFp4h", "AFp5h", "AFp6h", "AFp7h", "AFp8h",
    "AFp9h", "AFp10h",
    # AF row
    "AFz", "AF1", "AF2", "AF3", "AF4", "AF5", "AF6", "AF7", "AF8",
    "AF1h", "AF2h", "AF3h", "AF4h", "AF5h", "AF6h", "AF7h", "AF8h",
    # AFF row -- the row the 10-20 lookup would have dropped
    "AFFz", "AFF1", "AFF2", "AFF3", "AFF4", "AFF5", "AFF6", "AFF7", "AFF8",
    "AFF1h", "AFF2h", "AFF3h", "AFF4h", "AFF5h", "AFF6h", "AFF7h", "AFF8h",
    "AFF9h", "AFF10h",
    # F row
    "Fz", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10",
    "F1h", "F2h", "F3h", "F4h", "F5h", "F6h", "F7h", "F8h", "F9h", "F10h",
    # FFC row
    "FFCz", "FFC1", "FFC2", "FFC3", "FFC4", "FFC5", "FFC6",
    "FFC1h", "FFC2h", "FFC3h", "FFC4h", "FFC5h", "FFC6h",
    # FFT row
    "FFT7", "FFT8", "FFT9", "FFT10", "FFT7h", "FFT8h", "FFT9h", "FFT10h",
    # FT row
    "FT7", "FT8", "FT9", "FT10", "FT7h", "FT8h", "FT9h", "FT10h",
)

_CENTRAL_MOTOR: Tuple[str, ...] = (
    # FC row
    "FCz", "FC1", "FC2", "FC3", "FC4", "FC5", "FC6",
    "FC1h", "FC2h", "FC3h", "FC4h", "FC5h", "FC6h",
    # FCC row
    "FCCz", "FCC1", "FCC2", "FCC3", "FCC4", "FCC5", "FCC6",
    "FCC1h", "FCC2h", "FCC3h", "FCC4h", "FCC5h", "FCC6h",
    # FTT row
    "FTT7", "FTT8", "FTT9", "FTT10", "FTT7h", "FTT8h", "FTT9h", "FTT10h",
    # C row (T7/T8 are the temporal ends of the C row in 10-5)
    "Cz", "C1", "C2", "C3", "C4", "C5", "C6",
    "C1h", "C2h", "C3h", "C4h", "C5h", "C6h",
    "T7", "T8", "T9", "T10", "T7h", "T8h",
    # CCP row
    "CCPz", "CCP1", "CCP2", "CCP3", "CCP4", "CCP5", "CCP6",
    "CCP1h", "CCP2h", "CCP3h", "CCP4h", "CCP5h", "CCP6h",
    # TTP row
    "TTP7", "TTP8", "TTP9", "TTP10", "TTP7h", "TTP8h",
    # CP row
    "CPz", "CP1", "CP2", "CP3", "CP4", "CP5", "CP6",
    "CP1h", "CP2h", "CP3h", "CP4h", "CP5h", "CP6h",
    # TP row -- TP9/TP10 are the Shin 2018 reference and ground; they are dropped
    # by the EEG pipeline but must still be assignable, because assign_eeg_rois
    # is also called on the raw recorded label list for the coverage assertion.
    "TP7", "TP8", "TP9", "TP10", "TP7h", "TP8h",
)

_PARIETAL: Tuple[str, ...] = (
    # CPP row
    "CPPz", "CPP1", "CPP2", "CPP3", "CPP4", "CPP5", "CPP6",
    "CPP1h", "CPP2h", "CPP3h", "CPP4h", "CPP5h", "CPP6h",
    # TPP row
    "TPP7", "TPP8", "TPP9", "TPP10", "TPP7h", "TPP8h", "TPP9h", "TPP10h",
    # P row
    "Pz", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10",
    "P1h", "P2h", "P3h", "P4h", "P5h", "P6h", "P7h", "P8h", "P9h", "P10h",
    # PPO row
    "PPOz", "PPO1", "PPO2", "PPO3", "PPO4", "PPO5", "PPO6", "PPO7", "PPO8",
    "PPO1h", "PPO2h", "PPO3h", "PPO4h", "PPO5h", "PPO6h", "PPO9h", "PPO10h",
)

_OCCIPITAL: Tuple[str, ...] = (
    # PO row
    "POz", "PO1", "PO2", "PO3", "PO4", "PO5", "PO6", "PO7", "PO8", "PO9", "PO10",
    "PO1h", "PO2h", "PO3h", "PO4h", "PO5h", "PO6h", "PO7h", "PO8h", "PO9h", "PO10h",
    # POO row
    "POOz", "POO1", "POO2", "POO3", "POO4", "POO5", "POO6",
    "POO1h", "POO2h", "POO3h", "POO4h", "POO9h", "POO10h",
    # O row
    "Oz", "O1", "O2", "O1h", "O2h", "O9h", "O10h",
    # OI row
    "OIz", "OI1", "OI2", "OI1h", "OI2h",
    # I row
    "Iz", "I1", "I2", "I1h", "I2h",
)

EEG_ROI_MEMBERSHIP: Mapping[str, Tuple[str, ...]] = {
    "prefrontal": _PREFRONTAL,
    "central_motor": _CENTRAL_MOTOR,
    "parietal": _PARIETAL,
    "occipital": _OCCIPITAL,
}


def _build_table() -> Dict[str, str]:
    table: Dict[str, str] = {}
    for roi, labels in EEG_ROI_MEMBERSHIP.items():
        for label in labels:
            if label in table:
                raise ValueError(
                    f"electrode {label!r} appears in both {table[label]!r} and {roi!r}"
                )
            table[label] = roi
    return table


#: Flat ``{10-5 label -> ROI}`` lookup. Every label appears exactly once; the
#: module fails at import time if the per-ROI tuples overlap.
EEG_ROI_TABLE: Dict[str, str] = _build_table()

_CANONICAL: Dict[str, str] = {label.lower(): label for label in EEG_ROI_TABLE}


def _canonical(label: str) -> str:
    """Return the table's spelling of ``label``, matching case-insensitively."""
    return _CANONICAL.get(label.strip().lower(), "")


def assign_eeg_rois(labels: Sequence[str], strict: bool = True) -> List[str]:
    """Map recorded 10-5 electrode labels to ROI names.

    Parameters
    ----------
    labels : sequence of str
        Electrode labels exactly as recorded (e.g. from the BBCI ``cnt.clab``
        field). Matching is case-insensitive but otherwise exact; no prefix or
        substring matching is performed.
    strict : bool, default True
        If True, raise :class:`KeyError` listing every label absent from
        :data:`EEG_ROI_TABLE`. If False, unknown labels map to ``""``.

    Returns
    -------
    list of str
        ROI name per input label, in input order.

    Raises
    ------
    KeyError
        If ``strict`` and any label is unknown. Failing loudly is the point: a
        silently dropped ``AFF5h`` removes a frontal-midline electrode from the
        region the workload effect is expected in.
    """
    out: List[str] = []
    unknown: List[str] = []
    for label in labels:
        canon = _canonical(label)
        if not canon:
            unknown.append(label)
            out.append("")
        else:
            out.append(EEG_ROI_TABLE[canon])
    if strict and unknown:
        raise KeyError(
            f"{len(unknown)} electrode label(s) not present in EEG_ROI_TABLE: "
            f"{sorted(set(unknown))}. Add them to the explicit membership table "
            "in darp.data.roi; do not fall back to 10-20 pattern matching."
        )
    return out


def check_montage_covered(labels: Sequence[str]) -> None:
    """Assert every recorded label is assigned to exactly one ROI.

    Parameters
    ----------
    labels : sequence of str
        Recorded electrode labels.

    Raises
    ------
    KeyError
        If any label is unassigned.
    AssertionError
        If any label resolves to more than one ROI (impossible unless
        :data:`EEG_ROI_TABLE` was mutated after import).
    """
    rois = assign_eeg_rois(labels, strict=True)
    for label, roi in zip(labels, rois):
        matches = [r for r, members in EEG_ROI_MEMBERSHIP.items()
                   if _canonical(label) in members]
        assert len(matches) == 1, f"{label!r} resolves to {matches}, expected exactly 1"
        assert matches[0] == roi


def assign_fnirs_rois(
    n_channels: int = FNIRS_N_CHANNELS,
    coverage: Mapping[str, int] = FNIRS_COVERAGE,
) -> List[str]:
    """Map fNIRS channel indices to ROI names by montage coverage counts.

    ASSUMPTION (verify against ``mnt_nback.mat`` when the data is downloaded):
    the released Shin 2018 channel order groups channels by area in the order
    frontal, motor, parietal, occipital, with the counts in
    :data:`darp.constants.FNIRS_COVERAGE` (16/8/8/4). The paper's ROI assignment
    is nominally by MNI projection of the source--detector midpoint; the counts
    per area are what that projection is stated to yield, so this function
    reproduces the stated outcome without requiring the optode coordinates. If
    the recorded channel order differs, replace this function with a table keyed
    on the ``mnt`` channel labels -- the counts must still be 16/8/8/4.

    Parameters
    ----------
    n_channels : int, default 36
        Number of fNIRS channels.
    coverage : mapping of str to int
        Area name to channel count. Area names are mapped onto the ROI
        vocabulary via ``frontal -> prefrontal`` and ``motor -> central_motor``.

    Returns
    -------
    list of str
        ROI name per channel index.
    """
    area_to_roi = {
        "frontal": "prefrontal",
        "motor": "central_motor",
        "parietal": "parietal",
        "occipital": "occipital",
    }
    if sum(coverage.values()) != n_channels:
        raise ValueError(
            f"coverage counts sum to {sum(coverage.values())}, expected {n_channels}"
        )
    out: List[str] = []
    for area in ("frontal", "motor", "parietal", "occipital"):
        out.extend([area_to_roi[area]] * coverage[area])
    return out


def roi_average(
    features: np.ndarray,
    channel_rois: Sequence[str],
    vocabulary: Sequence[str] = ROI_VOCABULARY,
) -> np.ndarray:
    """Average per-channel features within each ROI.

    Parameters
    ----------
    features : ndarray, shape (..., n_channels, n_feat)
        Per-channel feature array. Any leading dimensions (time, blocks) are
        preserved.
    channel_rois : sequence of str
        ROI name per channel, length ``n_channels``.
    vocabulary : sequence of str, default :data:`darp.constants.ROI_VOCABULARY`
        ROI output order.

    Returns
    -------
    ndarray, shape (..., n_roi, n_feat)
        ROI means. An ROI with no contributing channel is zero-filled; use
        :func:`roi_availability` to obtain the accompanying indicator so the
        model can tell an absent ROI from a null response.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.shape[-2] != len(channel_rois):
        raise ValueError(
            f"features has {features.shape[-2]} channels, channel_rois has "
            f"{len(channel_rois)}"
        )
    out = np.zeros(features.shape[:-2] + (len(vocabulary), features.shape[-1]))
    rois = np.asarray(channel_rois)
    for i, roi in enumerate(vocabulary):
        idx = np.flatnonzero(rois == roi)
        if idx.size:
            out[..., i, :] = features[..., idx, :].mean(axis=-2)
    return out


def roi_availability(
    channel_rois: Iterable[str],
    vocabulary: Sequence[str] = ROI_VOCABULARY,
) -> np.ndarray:
    """Binary availability indicator, one entry per ROI.

    Parameters
    ----------
    channel_rois : iterable of str
        ROI name per channel.
    vocabulary : sequence of str
        ROI order.

    Returns
    -------
    ndarray, shape (n_roi,), dtype float64
        1.0 where at least one channel contributes, else 0.0.
    """
    present = set(channel_rois)
    return np.array([1.0 if roi in present else 0.0 for roi in vocabulary])
