"""Data loading and preprocessing for DARP-Fusion.

Modules
-------
:mod:`~darp.data.shin2018`
    Raw loading, block segmentation, event and label extraction.
:mod:`~darp.data.eeg`
    EEG pipeline, SPEC Sec. 2 EEG steps 1-10.
:mod:`~darp.data.fnirs`
    fNIRS pipeline, SPEC Sec. 2 fNIRS steps 1-9.
:mod:`~darp.data.windows`
    Windowing and window-level features, producing ``X_E (20, 112)`` and
    ``X_F (25, 144)``.
:mod:`~darp.data.roi`
    The shared four-ROI vocabulary for the cross-device probe.
:mod:`~darp.data.synthetic`
    Structurally faithful fixtures, so the pipeline runs before the real data is
    downloaded.

The single end-to-end entry point is :func:`recording_to_tensors`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..constants import CONDITIONS, PRIMARY_TASK, SHAPE_X_E, SHAPE_X_F
from . import eeg, fnirs, roi, shin2018, synthetic, windows
from .shin2018 import BlockEvent, Recording, block_labels, segment_blocks
from .windows import assert_shape_contract, eeg_block_features, fnirs_block_features

__all__ = [
    "eeg",
    "fnirs",
    "roi",
    "shin2018",
    "synthetic",
    "windows",
    "BlockEvent",
    "Recording",
    "block_labels",
    "segment_blocks",
    "recording_to_tensors",
]


def recording_to_tensors(
    recording: Recording,
    conditions: Sequence[str] = PRIMARY_TASK,
    use_ica: bool = True,
    mayer_control: bool = False,
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[BlockEvent], Dict[str, object]]:
    """Run both pipelines over one recording and stack the per-block tensors.

    Parameters
    ----------
    recording : Recording
        Raw session, from :func:`darp.data.shin2018.load_recording` or
        :func:`darp.data.synthetic.make_synthetic_recording`.
    conditions : sequence of str, default ``("0-back", "2-back")``
        Conditions to keep. The primary task is the 0-back / 2-back contrast.
    use_ica : bool, default True
        Passed to :func:`darp.data.eeg.preprocess_eeg_continuous`.
    mayer_control : bool, default False
        Adds the 0.08-0.12 Hz band-stop of the Sec. V-D control.
    random_state : int

    Returns
    -------
    x_e : ndarray, shape (n_blocks, 20, 112)
    x_f : ndarray, shape (n_blocks, 25, 144)
    y : ndarray of int, shape (n_blocks,)
        Class index into ``conditions``.
    blocks : list of BlockEvent
        The retained blocks, in recording order.
    report : dict
        Merged EEG and fNIRS preprocessing reports plus the dropped-block count.

    Notes
    -----
    Both grids share their origin at task onset, i.e. after the 2 s instruction
    cue. Blocks are dropped when fewer than 16 of the 20 EEG windows survive
    peak-to-peak rejection.
    """
    if recording.fnirs_is_concentration:
        raise NotImplementedError(
            "this recording holds HbO/HbR rather than raw intensity, so fNIRS "
            "steps 1-3 (mBLL, SCI, TDDR on optical density) cannot run; use the "
            "NIRx intensity export, or call the step-4-onward functions in "
            "darp.data.fnirs directly and document the deviation"
        )

    eeg_clean, eeg_names, eeg_sfreq, eeg_report = eeg.preprocess_eeg_continuous(
        recording.eeg, recording.eeg_ch_names, recording.eeg_sfreq,
        use_ica=use_ica, random_state=random_state,
    )
    hbo, hbr, good, fnirs_sfreq, fnirs_report = fnirs.preprocess_fnirs_continuous(
        recording.fnirs, recording.fnirs_wavelengths, recording.age_years,
        recording.fnirs_sfreq, mayer_control=mayer_control,
    )

    blocks = segment_blocks(recording, conditions)
    x_e_list, x_f_list, kept = [], [], []
    n_dropped = 0
    for block in blocks:
        onset_e = int(round(block.task_onset_s * eeg_sfreq))
        onset_f = int(round(block.task_onset_s * fnirs_sfreq))
        feats_e, _, keep = eeg_block_features(eeg_clean, onset_e, eeg_sfreq)
        if not keep:
            n_dropped += 1
            continue
        feats_f = fnirs_block_features(hbo, hbr, onset_f, fnirs_sfreq)
        assert_shape_contract(feats_e, feats_f)
        x_e_list.append(feats_e)
        x_f_list.append(feats_f)
        kept.append(block)

    x_e = np.stack(x_e_list) if x_e_list else np.empty((0,) + SHAPE_X_E)
    x_f = np.stack(x_f_list) if x_f_list else np.empty((0,) + SHAPE_X_F)
    report = {
        "eeg": eeg_report,
        "fnirs": fnirs_report,
        "eeg_channels": eeg_names,
        "fnirs_good_channels": good,
        "n_blocks_dropped": n_dropped,
    }
    return x_e, x_f, block_labels(kept, conditions), kept, report
