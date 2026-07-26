"""Loader for the Shin 2018 simultaneous EEG--NIRS n-back dataset.

Shin, von Luehmann, Kim, Mehnert, Hwang & Mueller, *Sci. Data* **5**, 180003
(2018); data at <https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/>. This is
**not** the Shin 2017 hybrid-BCI set (29 subjects, motor imagery / mental
arithmetic, 12.5 Hz NIRS); loaders written for that set must not be reused.

Format assumptions
------------------
The dataset was not available locally when this module was written, so the
released format is encoded here as explicit, checkable assumptions. Every one of
them is asserted at load time with a message naming the assumption, so a
mismatch against the real files fails loudly and points at the line to fix.
See ``scripts/download_shin2018.md`` for the expected directory layout.

A1. The MATLAB release uses the BBCI toolbox convention:

    ``cnt``  struct with ``.x``   (n_times, n_channels) DOUBLE
                        ``.clab`` cell of channel labels
                        ``.fs``   sampling rate in Hz
    ``mrk``  struct with ``.time``      event onsets in **milliseconds**
                        ``.y``         (n_classes, n_events) logical class matrix
                        ``.className`` cell of class names
                        ``.event.desc`` numeric event codes
    ``mnt``  struct with electrode/optode positions and ``.clab``

A2. Files are named ``cnt_nback.mat`` / ``mrk_nback.mat`` / ``mnt_nback.mat``,
    each holding a 1 x 3 struct array over the three sessions of the visit.

A3. The n-back marker class names contain the strings ``0-back``, ``2-back`` and
    ``3-back`` (case-insensitive, hyphen optional). Each marker onset is the
    **instruction cue** onset; task onset is 2 s later.

A4. EEG channel labels are 10-5 names including ``TP9`` (reference) and ``TP10``
    (ground), 30 labels in total. The pipeline reads the labels from the file and
    never hardcodes them; only the count and the presence of TP9/TP10 are
    asserted.

A5. NIRS is released in two forms. The NIRx export carries raw wavelength
    intensities (``.wl1`` / ``.wl2``); the MATLAB export may instead carry
    already-converted ``oxy`` / ``deoxy`` concentrations. Both are supported:
    :func:`load_recording` sets ``Recording.fnirs_is_concentration`` accordingly,
    and the pipeline enters at step 1 or step 4 of the fNIRS contract. Prefer the
    intensity form -- with concentrations the DPF, the SCI check and TDDR on
    optical density are all out of reach.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..constants import (
    BLOCKS_PER_COND,
    CONDITIONS,
    CUE_S,
    EEG_GROUND,
    EEG_N_ELECTRODES_TOTAL,
    EEG_REFERENCE,
    EEG_SFREQ_RAW,
    FNIRS_N_CHANNELS,
    FNIRS_SFREQ_RAW,
    N_SESSIONS,
    N_SUBJECTS,
    REST_S,
    TASK_S,
)

__all__ = [
    "BlockEvent",
    "Recording",
    "DEFAULT_WAVELENGTHS_NM",
    "subject_dir",
    "load_recording",
    "segment_blocks",
    "block_labels",
]

#: NIRx NIRScout wavelengths. ASSUMPTION: confirm against the ``*.hdr`` of the
#: NIRx export or the ``nfo`` field of the MATLAB export before publication.
DEFAULT_WAVELENGTHS_NM: Tuple[float, float] = (760.0, 850.0)

_COND_PATTERNS = {
    "0-back": re.compile(r"0\s*-?\s*back", re.IGNORECASE),
    "2-back": re.compile(r"2\s*-?\s*back", re.IGNORECASE),
    "3-back": re.compile(r"3\s*-?\s*back", re.IGNORECASE),
}


@dataclass(frozen=True)
class BlockEvent:
    """One n-back block within a session.

    Attributes
    ----------
    condition : str
        One of :data:`darp.constants.CONDITIONS`.
    cue_onset_s : float
        Onset of the 2 s instruction cue, relative to the start of the session
        recording.
    session : int
        Zero-based session index within the visit.

    Notes
    -----
    ``task_onset_s`` is the origin of both window grids; ``rest_onset_s`` starts
    the 20 s rest, of which the fNIRS grid uses the first 10 s and the *next*
    block's baseline uses the last 5 s.
    """

    condition: str
    cue_onset_s: float
    session: int

    @property
    def task_onset_s(self) -> float:
        return self.cue_onset_s + CUE_S

    @property
    def rest_onset_s(self) -> float:
        return self.task_onset_s + TASK_S

    @property
    def end_s(self) -> float:
        return self.rest_onset_s + REST_S


@dataclass
class Recording:
    """One session of one subject, both modalities, unepoched.

    Attributes
    ----------
    subject : int
        One-based subject number, 1..26.
    session : int
        Zero-based session index, 0..2. All three sessions are recorded inside a
        single ~3.5 h visit, so between-session analyses measure within-day
        drift, not day-to-day generalisation.
    age_years : float
        Used by the age-dependent DPF.
    eeg : ndarray, shape (30, n_eeg_times)
        Raw EEG in microvolts at ``eeg_sfreq``, including TP9 and TP10.
    eeg_ch_names : list of str
    eeg_sfreq : float
    fnirs : ndarray
        ``(36, 2, n_nirs_times)`` raw intensity at the two wavelengths, or
        ``(36, 2, n_nirs_times)`` HbO/HbR concentration when
        ``fnirs_is_concentration``.
    fnirs_ch_names : list of str
    fnirs_sfreq : float
    fnirs_wavelengths : tuple of float
    fnirs_is_concentration : bool
    events : list of BlockEvent
    """

    subject: int
    session: int
    age_years: float
    eeg: np.ndarray
    eeg_ch_names: List[str]
    eeg_sfreq: float
    fnirs: np.ndarray
    fnirs_ch_names: List[str]
    fnirs_sfreq: float
    fnirs_wavelengths: Tuple[float, float]
    fnirs_is_concentration: bool
    events: List[BlockEvent] = field(default_factory=list)

    def sample_index(self, seconds: float, modality: str) -> int:
        """Convert a time in seconds to a sample index.

        Parameters
        ----------
        seconds : float
        modality : {"eeg", "fnirs"}

        Returns
        -------
        int
        """
        sfreq = self.eeg_sfreq if modality == "eeg" else self.fnirs_sfreq
        return int(round(seconds * sfreq))


def subject_dir(root: str, subject: int, modality: str) -> str:
    """Path to one subject's directory.

    Parameters
    ----------
    root : str
        Dataset root, e.g. ``data/raw/shin2018``.
    subject : int
        One-based subject number.
    modality : {"EEG", "NIRS"}

    Returns
    -------
    str
        ``<root>/<modality>/subject 01`` -- the layout produced by extracting
        ``EEG_01-26_MATLAB.zip`` and ``NIRS_01-26_MATLAB.zip`` into per-modality
        directories (see ``scripts/download_shin2018.md``).
    """
    return os.path.join(root, modality, f"subject {subject:02d}")


def _loadmat(path: str) -> Dict[str, object]:
    from scipy.io import loadmat

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. The Shin 2018 dataset is not bundled with this "
            "repository; see scripts/download_shin2018.md. For development "
            "without the data use darp.data.synthetic.make_synthetic_recording."
        )
    return loadmat(path, squeeze_me=True, struct_as_record=False)


def _pick(mat: Dict[str, object], stem: str) -> object:
    """Return the variable whose name starts with ``stem`` (BBCI files hold one)."""
    keys = [k for k in mat if not k.startswith("__") and k.startswith(stem)]
    if not keys:
        raise KeyError(
            f"no variable starting with {stem!r} in the .mat file; assumption A1/A2 "
            f"violated. Present: {[k for k in mat if not k.startswith('__')]}"
        )
    return mat[keys[0]]


def _session_entry(var: object, session: int) -> object:
    """Index the 1 x 3 session struct array of assumption A2."""
    arr = np.atleast_1d(np.asarray(var, dtype=object))
    if arr.size == 1:
        return arr.item()
    if session >= arr.size:
        raise IndexError(
            f"session {session} requested but the file holds {arr.size} sessions "
            f"(assumption A2 says {N_SESSIONS})"
        )
    return arr[session]


def _as_labels(clab: object) -> List[str]:
    return [str(c).strip() for c in np.atleast_1d(np.asarray(clab, dtype=object))]


def _events_from_mrk(mrk: object, session: int) -> List[BlockEvent]:
    """Build :class:`BlockEvent` list from a BBCI ``mrk`` struct (assumption A3)."""
    times_ms = np.atleast_1d(np.asarray(getattr(mrk, "time"), dtype=np.float64))
    y = np.atleast_2d(np.asarray(getattr(mrk, "y"), dtype=np.float64))
    names = _as_labels(getattr(mrk, "className"))
    if y.shape[0] != len(names):
        y = y.T
    if y.shape[1] != times_ms.size:
        raise ValueError(
            f"mrk.y is {y.shape} but mrk.time has {times_ms.size} entries; "
            "assumption A1 violated"
        )
    class_of_row = []
    for name in names:
        matched = [c for c, pat in _COND_PATTERNS.items() if pat.search(name)]
        class_of_row.append(matched[0] if len(matched) == 1 else None)
    events: List[BlockEvent] = []
    for j in range(times_ms.size):
        rows = np.flatnonzero(y[:, j] > 0)
        conds = {class_of_row[r] for r in rows if class_of_row[r] is not None}
        if len(conds) != 1:
            continue
        events.append(BlockEvent(conds.pop(), float(times_ms[j]) / 1000.0, session))
    return sorted(events, key=lambda e: e.cue_onset_s)


def load_recording(
    root: str,
    subject: int,
    session: int,
    age_years: float,
    wavelengths: Tuple[float, float] = DEFAULT_WAVELENGTHS_NM,
    strict: bool = True,
) -> Recording:
    """Load one subject-session of raw EEG and NIRS.

    Parameters
    ----------
    root : str
        Dataset root containing ``EEG/`` and ``NIRS/`` (see
        ``scripts/download_shin2018.md``).
    subject : int
        One-based, 1..26.
    session : int
        Zero-based, 0..2.
    age_years : float
        Subject age from the released demographics table; needed by the
        age-dependent DPF. The cohort mean is 26.1 y.
    wavelengths : tuple of float
        System wavelengths in nanometres.
    strict : bool, default True
        Assert the documented channel counts, sampling rates and block counts.
        Setting this False downgrades those assertions to warnings, which is
        appropriate only while reverse-engineering an unexpected release.

    Returns
    -------
    Recording

    Raises
    ------
    FileNotFoundError
        If the dataset is not present. Use
        :func:`darp.data.synthetic.make_synthetic_recording` for development.
    AssertionError
        If ``strict`` and a documented format assumption fails.
    """
    if not 1 <= subject <= N_SUBJECTS:
        raise ValueError(f"subject must be in 1..{N_SUBJECTS}, got {subject}")
    if not 0 <= session < N_SESSIONS:
        raise ValueError(f"session must be in 0..{N_SESSIONS - 1}, got {session}")

    eeg_dir = subject_dir(root, subject, "EEG")
    nirs_dir = subject_dir(root, subject, "NIRS")

    cnt = _session_entry(_pick(_loadmat(_find(eeg_dir, "cnt_nback.mat")), "cnt"), session)
    mrk = _session_entry(_pick(_loadmat(_find(eeg_dir, "mrk_nback.mat")), "mrk"), session)
    eeg = np.asarray(getattr(cnt, "x"), dtype=np.float64).T
    eeg_names = _as_labels(getattr(cnt, "clab"))
    eeg_sfreq = float(np.asarray(getattr(cnt, "fs")).reshape(-1)[0])

    ncnt = _session_entry(_pick(_loadmat(_find(nirs_dir, "cnt_nback.mat")), "cnt"), session)
    fnirs, fnirs_names, fnirs_sfreq, is_conc = _read_nirs(ncnt)

    events = _events_from_mrk(mrk, session)

    _check(strict, eeg.shape[0] == EEG_N_ELECTRODES_TOTAL,
           f"assumption A4: expected {EEG_N_ELECTRODES_TOTAL} EEG channels, got {eeg.shape[0]}")
    _check(strict, {EEG_REFERENCE.lower(), EEG_GROUND.lower()} <= {n.lower() for n in eeg_names},
           f"assumption A4: {EEG_REFERENCE} and {EEG_GROUND} must be present in cnt.clab")
    _check(strict, abs(eeg_sfreq - EEG_SFREQ_RAW) < 1.0,
           f"expected EEG at {EEG_SFREQ_RAW} Hz, got {eeg_sfreq}")
    _check(strict, fnirs.shape[0] == FNIRS_N_CHANNELS,
           f"expected {FNIRS_N_CHANNELS} fNIRS channels, got {fnirs.shape[0]}")
    _check(strict, abs(fnirs_sfreq - FNIRS_SFREQ_RAW) < 0.5,
           f"expected fNIRS at {FNIRS_SFREQ_RAW} Hz, got {fnirs_sfreq}; "
           "10.4 Hz is the 2018 n-back set, 12.5 Hz would mean Shin 2017")
    per_cond = {c: sum(e.condition == c for e in events) for c in CONDITIONS}
    _check(strict, all(v == BLOCKS_PER_COND // N_SESSIONS for v in per_cond.values()),
           f"assumption A3: expected {BLOCKS_PER_COND // N_SESSIONS} blocks per "
           f"condition per session, got {per_cond}")

    return Recording(
        subject=subject, session=session, age_years=float(age_years),
        eeg=eeg, eeg_ch_names=eeg_names, eeg_sfreq=eeg_sfreq,
        fnirs=fnirs, fnirs_ch_names=fnirs_names, fnirs_sfreq=fnirs_sfreq,
        fnirs_wavelengths=wavelengths, fnirs_is_concentration=is_conc,
        events=events,
    )


def _find(directory: str, filename: str) -> str:
    """Locate ``filename`` under ``directory``, tolerating one nesting level.

    The EEG archive nests the n-back files under ``with occular artifact/``
    (the vendor's spelling); the NIRS archive does not.
    """
    direct = os.path.join(directory, filename)
    if os.path.exists(direct):
        return direct
    if os.path.isdir(directory):
        for entry in sorted(os.listdir(directory)):
            candidate = os.path.join(directory, entry, filename)
            if os.path.exists(candidate):
                return candidate
    return direct


def _read_nirs(cnt: object) -> Tuple[np.ndarray, List[str], float, bool]:
    """Extract the NIRS array from a BBCI ``cnt`` struct (assumption A5)."""
    sfreq = float(np.asarray(getattr(cnt, "fs", FNIRS_SFREQ_RAW)).reshape(-1)[0])
    names = _as_labels(getattr(cnt, "clab", []))
    for pair, is_conc in ((("wl1", "wl2"), False), (("oxy", "deoxy"), True)):
        if all(hasattr(cnt, p) for p in pair):
            parts = []
            for p in pair:
                sub = getattr(cnt, p)
                arr = np.asarray(getattr(sub, "x", sub), dtype=np.float64)
                parts.append(arr.T if arr.shape[0] > arr.shape[1] else arr)
                if not names:
                    names = _as_labels(getattr(sub, "clab", []))
            return np.stack(parts, axis=1), names, sfreq, is_conc
    x = np.asarray(getattr(cnt, "x"), dtype=np.float64)
    x = x.T if x.shape[0] > x.shape[1] else x
    if x.shape[0] == 2 * FNIRS_N_CHANNELS:
        return x.reshape(2, FNIRS_N_CHANNELS, -1).transpose(1, 0, 2), names, sfreq, False
    raise ValueError(
        f"could not identify the NIRS layout: cnt has no wl1/wl2 or oxy/deoxy "
        f"fields and cnt.x is {x.shape}; assumption A5 violated"
    )


def _check(strict: bool, condition: bool, message: str) -> None:
    if condition:
        return
    if strict:
        raise AssertionError(message)
    import warnings

    warnings.warn(message, RuntimeWarning, stacklevel=3)


def segment_blocks(
    recording: Recording,
    conditions: Sequence[str] = CONDITIONS,
    require_preceding_rest: bool = True,
) -> List[BlockEvent]:
    """Select the blocks of a recording that are usable as samples.

    Parameters
    ----------
    recording : Recording
    conditions : sequence of str, default all three
        Conditions to keep; the primary task uses ``("0-back", "2-back")``.
    require_preceding_rest : bool, default True
        Drop blocks whose preceding rest period is not fully contained in the
        recording. fNIRS baseline correction needs the final 5 s of that rest,
        and the multitaper analysis window needs 1 s before task onset, so a
        block starting at sample 0 cannot be processed.

    Returns
    -------
    list of BlockEvent
        In recording order.
    """
    out: List[BlockEvent] = []
    for event in recording.events:
        if event.condition not in conditions:
            continue
        if require_preceding_rest and event.cue_onset_s < 5.0:
            continue
        if event.end_s * recording.eeg_sfreq > recording.eeg.shape[-1]:
            continue
        out.append(event)
    return out


def block_labels(
    blocks: Sequence[BlockEvent], classes: Sequence[str]
) -> np.ndarray:
    """Integer class labels for a list of blocks.

    Parameters
    ----------
    blocks : sequence of BlockEvent
    classes : sequence of str
        Class order, e.g. ``("0-back", "2-back")``.

    Returns
    -------
    ndarray of int, shape (n_blocks,)
    """
    index = {c: i for i, c in enumerate(classes)}
    return np.array([index[b.condition] for b in blocks], dtype=int)
