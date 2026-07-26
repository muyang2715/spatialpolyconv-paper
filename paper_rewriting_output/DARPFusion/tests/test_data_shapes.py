"""Shape and grid contract for the data package (SPEC Sec. 1 and Sec. 2).

Every assertion here corresponds to something the 13-referee review found wrong
in the original description: the EEG channel count, the asymmetric window grids,
and the non-integer fNIRS window length at the native sampling rate.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from darp.constants import (  # noqa: E402
    EEG_N_CHANNELS,
    EEG_N_ELECTRODES_TOTAL,
    FNIRS_N_CHANNELS,
    FNIRS_SFREQ,
    FNIRS_SFREQ_RAW,
    N_REST_WINDOWS,
    REST_S,
    SHAPE_X_E,
    SHAPE_X_F,
    TASK_S,
    T_E,
    T_F,
    WINDOW_S,
)
from darp.data import recording_to_tensors  # noqa: E402
from darp.data.fnirs import resample_fnirs  # noqa: E402
from darp.data.roi import (  # noqa: E402
    EEG_ROI_MEMBERSHIP,
    EEG_ROI_TABLE,
    ROI_VOCABULARY,
    assign_eeg_rois,
    assign_fnirs_rois,
    check_montage_covered,
    roi_availability,
    roi_average,
)
from darp.data.synthetic import DEFAULT_EEG_MONTAGE, make_synthetic_recording  # noqa: E402
from darp.data.windows import eeg_window_grid, fnirs_window_grid  # noqa: E402


@pytest.fixture(scope="module")
def tensors():
    """End-to-end tensors from one synthetic session (one block per condition)."""
    rec = make_synthetic_recording(blocks_per_condition=1, seed=0)
    x_e, x_f, y, blocks, report = recording_to_tensors(rec, use_ica=False)
    return x_e, x_f, y, blocks, report


# --- the two tensors -------------------------------------------------------

def test_x_e_shape(tensors):
    x_e = tensors[0]
    assert x_e.shape[1:] == (20, 112) == SHAPE_X_E
    assert x_e.shape[2] == EEG_N_CHANNELS * 4


def test_x_f_shape(tensors):
    x_f = tensors[1]
    assert x_f.shape[1:] == (25, 144) == SHAPE_X_F
    assert x_f.shape[2] == FNIRS_N_CHANNELS * 2 * 2


def test_tensors_are_finite(tensors):
    x_e, x_f = tensors[0], tensors[1]
    assert np.isfinite(x_e).all()
    assert np.isfinite(x_f).all()


def test_one_tensor_pair_per_block(tensors):
    x_e, x_f, y, blocks, _ = tensors
    assert x_e.shape[0] == x_f.shape[0] == y.shape[0] == len(blocks) == 2
    assert set(y.tolist()) == {0, 1}


def test_eeg_has_28_not_30_channels(tensors):
    """TP9 is the reference and TP10 the ground; neither carries signal."""
    names = tensors[4]["eeg_channels"]
    assert len(names) == EEG_N_CHANNELS == EEG_N_ELECTRODES_TOTAL - 2
    assert "TP9" not in names and "TP10" not in names


# --- the asymmetric window grids ------------------------------------------

def test_t_f_exceeds_t_e_by_the_max_delay_shift():
    assert T_F - T_E == N_REST_WINDOWS == 5
    assert (T_F - T_E) * WINDOW_S == 10.0


def test_eeg_grid_covers_exactly_the_task():
    grid = eeg_window_grid()
    assert grid.shape == (T_E, 2)
    assert grid[0, 0] == 0
    assert grid[-1, 1] / 250.0 == TASK_S


def test_fnirs_grid_reaches_ten_seconds_into_the_rest_period():
    """The delayed hemodynamic responses to the last 8 s of task live there."""
    grid = fnirs_window_grid()
    assert grid.shape == (T_F, 2)
    end_s = grid[-1, 1] / FNIRS_SFREQ
    assert end_s == TASK_S + 10.0 == 50.0
    assert end_s - TASK_S <= REST_S
    n_beyond_task = int(np.sum(grid[:, 0] / FNIRS_SFREQ >= TASK_S))
    assert n_beyond_task == N_REST_WINDOWS


def test_fnirs_grid_supports_every_delay_candidate():
    """F[k : k + T_E] must be defined for k in {0..4} without truncating EEG."""
    for k in range(5):
        assert k + T_E <= T_F


def test_both_grids_share_the_task_onset_origin():
    assert eeg_window_grid()[0, 0] == fnirs_window_grid()[0, 0] == 0


# --- resampling ------------------------------------------------------------

def test_two_second_fnirs_window_is_exactly_twenty_samples():
    """10.4 x 2 s = 20.8 samples, which is why the resampling exists."""
    assert not float(FNIRS_SFREQ_RAW * WINDOW_S).is_integer()
    n_raw = int(round(120.0 * FNIRS_SFREQ_RAW))
    x = np.zeros((FNIRS_N_CHANNELS, n_raw))
    y = resample_fnirs(x)
    assert y.shape[-1] == 1200
    grid = fnirs_window_grid()
    widths = grid[:, 1] - grid[:, 0]
    assert set(widths.tolist()) == {20}


def test_resampling_preserves_duration():
    n_raw = int(round(300.0 * FNIRS_SFREQ_RAW))
    y = resample_fnirs(np.zeros((2, n_raw)))
    assert abs(y.shape[-1] / FNIRS_SFREQ - 300.0) < 0.2


# --- ROI vocabulary --------------------------------------------------------

def test_every_montage_label_maps_to_exactly_one_roi():
    check_montage_covered(DEFAULT_EEG_MONTAGE)
    rois = assign_eeg_rois(DEFAULT_EEG_MONTAGE)
    assert len(rois) == len(DEFAULT_EEG_MONTAGE)
    assert all(r in ROI_VOCABULARY for r in rois)


def test_ten_five_labels_without_a_ten_twenty_equivalent_are_assigned():
    """A 10-20 keyed lookup would silently drop these frontal-midline positions."""
    for label in ("AFF5h", "AFF6h", "AFF1h", "AFF2h", "POz", "AFz"):
        assert label in EEG_ROI_TABLE
        assert assign_eeg_rois([label])[0] != ""
    assert assign_eeg_rois(["AFF5h", "AFF6h"]) == ["prefrontal", "prefrontal"]


def test_roi_membership_tuples_are_disjoint():
    seen = {}
    for roi, labels in EEG_ROI_MEMBERSHIP.items():
        assert len(labels) == len(set(labels)), f"{roi} has duplicate labels"
        for label in labels:
            assert label not in seen, f"{label} in both {seen.get(label)} and {roi}"
            seen[label] = roi
    assert len(seen) == len(EEG_ROI_TABLE)


def test_unknown_label_raises_rather_than_being_dropped():
    with pytest.raises(KeyError, match="EEG_ROI_TABLE"):
        assign_eeg_rois(["Fp1", "NotAnElectrode"])
    assert assign_eeg_rois(["NotAnElectrode"], strict=False) == [""]


def test_assignment_is_case_insensitive_but_not_prefix_matching():
    assert assign_eeg_rois(["aff5h"]) == ["prefrontal"]
    # Labels sharing a prefix belong to different ROIs, so a prefix rule would
    # be wrong; the table is keyed on the full label.
    assert assign_eeg_rois(["P7", "PPO7", "PO7", "POO1"]) == [
        "parietal", "parietal", "occipital", "occipital"
    ]
    with pytest.raises(KeyError):
        assign_eeg_rois(["F11"])


def test_fnirs_roi_assignment_uses_all_four_rois():
    rois = assign_fnirs_rois()
    assert len(rois) == FNIRS_N_CHANNELS
    counts = {r: rois.count(r) for r in ROI_VOCABULARY}
    assert counts == {"prefrontal": 16, "central_motor": 8, "parietal": 8,
                      "occipital": 4}
    assert roi_availability(rois).tolist() == [1.0, 1.0, 1.0, 1.0]


def test_roi_average_shape_and_zero_fill():
    feats = np.arange(2 * FNIRS_N_CHANNELS * 4, dtype=float).reshape(2, FNIRS_N_CHANNELS, 4)
    rois = assign_fnirs_rois()
    out = roi_average(feats, rois)
    assert out.shape == (2, len(ROI_VOCABULARY), 4)
    partial = ["prefrontal"] * FNIRS_N_CHANNELS
    out2 = roi_average(feats, partial)
    assert np.all(out2[:, 1:, :] == 0.0)
    assert roi_availability(partial).tolist() == [1.0, 0.0, 0.0, 0.0]


# --- loader against the documented release format --------------------------

def _write_bbci_fixture(root, n_eeg_channels=EEG_N_ELECTRODES_TOTAL):
    """Write a minimal file tree in the format documented in shin2018.py (A1-A5)."""
    from scipy.io import savemat

    from darp.constants import CONDITIONS, CUE_S, N_SESSIONS, REST_S, TASK_S

    eeg_dir = os.path.join(root, "EEG", "subject 01", "with occular artifact")
    nirs_dir = os.path.join(root, "NIRS", "subject 01")
    os.makedirs(eeg_dir)
    os.makedirs(nirs_dir)

    block_s = CUE_S + TASK_S + REST_S
    order = list(CONDITIONS) * 3
    onsets = 20.0 + np.arange(len(order)) * block_s
    duration = float(onsets[-1] + block_s)
    clab = np.array(list(DEFAULT_EEG_MONTAGE[:n_eeg_channels]), dtype=object)

    y = np.zeros((len(CONDITIONS), len(order)))
    for j, cond in enumerate(order):
        y[list(CONDITIONS).index(cond), j] = 1.0

    cnt = [{"x": np.zeros((int(duration * 1000.0), n_eeg_channels)),
            "clab": clab, "fs": 1000.0} for _ in range(N_SESSIONS)]
    mrk = [{"time": onsets * 1000.0, "y": y,
            "className": np.array(list(CONDITIONS), dtype=object)}
           for _ in range(N_SESSIONS)]
    n_nirs = int(duration * FNIRS_SFREQ_RAW)
    nirs = [{"wl1": np.ones((n_nirs, FNIRS_N_CHANNELS)),
             "wl2": np.ones((n_nirs, FNIRS_N_CHANNELS)),
             "fs": FNIRS_SFREQ_RAW,
             "clab": np.array([f"ch{i}" for i in range(FNIRS_N_CHANNELS)], dtype=object)}
            for _ in range(N_SESSIONS)]

    savemat(os.path.join(eeg_dir, "cnt_nback.mat"), {"cnt_nback": cnt})
    savemat(os.path.join(eeg_dir, "mrk_nback.mat"), {"mrk_nback": mrk})
    savemat(os.path.join(nirs_dir, "cnt_nback.mat"), {"cnt_nback": nirs})
    return onsets


def test_loader_reads_the_documented_release_format(tmp_path):
    from darp.constants import CUE_S
    from darp.data.shin2018 import load_recording

    onsets = _write_bbci_fixture(str(tmp_path))
    rec = load_recording(str(tmp_path), subject=1, session=0, age_years=26.1)

    assert rec.eeg.shape[0] == EEG_N_ELECTRODES_TOTAL
    assert rec.eeg_sfreq == 1000.0
    assert rec.fnirs.shape[0] == FNIRS_N_CHANNELS and rec.fnirs.shape[1] == 2
    assert rec.fnirs_sfreq == FNIRS_SFREQ_RAW
    assert not rec.fnirs_is_concentration
    assert len(rec.events) == 9
    assert np.allclose([e.cue_onset_s for e in rec.events], onsets)
    assert rec.events[0].task_onset_s == rec.events[0].cue_onset_s + CUE_S
    assert rec.events[0].end_s - rec.events[0].cue_onset_s == 62.0


def test_loader_rejects_a_recording_with_the_wrong_channel_count(tmp_path):
    from darp.data.shin2018 import load_recording

    _write_bbci_fixture(str(tmp_path), n_eeg_channels=EEG_N_CHANNELS)
    with pytest.raises(AssertionError, match="assumption A4"):
        load_recording(str(tmp_path), subject=1, session=0, age_years=26.1)


def test_loader_points_at_the_synthetic_fixture_when_data_is_missing(tmp_path):
    from darp.data.shin2018 import load_recording

    with pytest.raises(FileNotFoundError, match="download_shin2018.md"):
        load_recording(str(tmp_path), subject=1, session=0, age_years=26.1)


def test_segment_blocks_requires_a_preceding_rest_period():
    from darp.data.shin2018 import BlockEvent, segment_blocks

    rec = make_synthetic_recording(blocks_per_condition=1, seed=2)
    rec.events = [BlockEvent("0-back", 0.0, 0)] + list(rec.events)
    kept = segment_blocks(rec)
    assert all(b.cue_onset_s >= 5.0 for b in kept)
    assert len(kept) == 2


# --- feature layout --------------------------------------------------------

def test_feature_layout_is_reshapeable(tensors):
    x_e, x_f = tensors[0], tensors[1]
    assert x_e[0, 0].reshape(EEG_N_CHANNELS, 4).shape == (28, 4)
    assert x_f[0, 0].reshape(FNIRS_N_CHANNELS, 2, 2).shape == (36, 2, 2)
