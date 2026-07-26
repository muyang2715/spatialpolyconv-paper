# Downloading the Shin 2018 simultaneous EEG--NIRS dataset

This repository does not ship the data. Until it is downloaded, use
`darp.data.synthetic.make_synthetic_recording()`, which produces recordings with
the same shapes, sampling rates, channel counts and event structure.

## What to download

**Source:** <https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/>

**Citation:** Shin, J., von Lühmann, A., Kim, D.-W., Mehnert, J., Hwang, H.-J. &
Müller, K.-R. *Simultaneous acquisition of EEG and NIRS during cognitive tasks
for an open access dataset.* Scientific Data **5**, 180003 (2018).

> This is **not** the Shin 2017 hybrid-BCI dataset (29 subjects, motor imagery
> and mental arithmetic, 12.5 Hz NIRS). If your NIRS sampling rate reads 12.5 Hz
> you have downloaded the wrong set. The 2018 n-back set is 26 subjects and
> 10.4 Hz.

| File | Size | Contents |
|---|---|---|
| `EEG_01-26_MATLAB.zip` | ~5.7 GB | all 26 subjects, all three tasks, BBCI `cnt`/`mrk`/`mnt` structs |
| `NIRS_01-26_MATLAB.zip` | ~760 MB | all 26 subjects, NIRS in the same struct convention |
| `NIRS_01-26_NIRx.zip` *(optional)* | ~60 MB/subject | vendor export with raw `.wl1`/`.wl2` wavelength intensities |

Prefer a NIRS export that carries **raw wavelength intensities**. The
preprocessing contract starts at intensity: without it the modified
Beer–Lambert law, the age-dependent DPF, the scalp coupling index and TDDR on
optical density are all unavailable, and the pipeline can only be entered at
step 4 (bandpass). `darp.data.shin2018.load_recording` detects which form it has
and sets `Recording.fnirs_is_concentration`.

Only the `*_nback.*` files are needed. The DSR and word-generation tasks in the
same archives are not used by this work.

## Expected layout

Extract so that the tree looks like this. `subject_dir()` in
`src/darp/data/shin2018.py` builds exactly these paths, and `_find()` tolerates
one extra nesting level (the EEG archive nests the recordings under
`with occular artifact/` — the vendor's spelling, not a typo here).

```
DARPFusion/data/raw/shin2018/
├── EEG/
│   ├── subject 01/
│   │   └── with occular artifact/
│   │       ├── cnt_nback.mat
│   │       ├── mrk_nback.mat
│   │       └── mnt_nback.mat
│   ├── subject 02/
│   └── ... subject 26/
├── NIRS/
│   ├── subject 01/
│   │   ├── cnt_nback.mat
│   │   ├── mrk_nback.mat
│   │   └── mnt_nback.mat
│   └── ... subject 26/
└── demographics.csv          # subject,age_years,sex   (see below)
```

```bash
ROOT="$(git rev-parse --show-toplevel)/data/raw/shin2018"
mkdir -p "$ROOT/EEG" "$ROOT/NIRS"
unzip -q EEG_01-26_MATLAB.zip  -d "$ROOT/EEG"
unzip -q NIRS_01-26_MATLAB.zip -d "$ROOT/NIRS"
# collapse a redundant top-level folder if the archive adds one
```

### `demographics.csv`

The modified Beer–Lambert law uses an **age-dependent** differential pathlength
factor (Scholkmann & Wolf 2013), so each subject's age is a required input, not a
cosmetic field. Transcribe it from the dataset description PDF into:

```csv
subject,age_years,sex
1,25,F
2,31,M
...
```

Cohort reference values from the paper: age 26.1 ± 3.5 years, range 17–33,
9 male / 17 female. If per-subject ages turn out to be unavailable, pass
`age_years=26.1` and record that substitution in the results — the DPF varies by
roughly 3 % across the cohort's age range, which is a scale factor on the
concentrations and is absorbed by z-scoring, but it must still be stated.

## Verifying the format assumptions

`load_recording(..., strict=True)` asserts each of the assumptions documented in
the module docstring of `src/darp/data/shin2018.py` (A1–A5) and names the failing
one. After extracting, run:

```bash
PYTHONPATH=src ../NexusNet/.venv/bin/python - <<'PY'
from darp.data.shin2018 import load_recording
rec = load_recording("data/raw/shin2018", subject=1, session=0, age_years=26.1)
print(rec.eeg.shape, rec.eeg_sfreq, rec.eeg_ch_names)
print(rec.fnirs.shape, rec.fnirs_sfreq, rec.fnirs_is_concentration)
print([(e.condition, e.cue_onset_s) for e in rec.events])
PY
```

Expected: EEG `(30, ~n)` at 1000 Hz with `TP9` and `TP10` among the labels;
fNIRS `(36, 2, ~n)` at 10.4 Hz; three events per condition per session, cue
onsets about 62 s apart.

Two things a human must check against the real files, because they could not be
verified without the download:

1. **The 30 EEG labels.** The loader reads them from `cnt.clab` and never
   hardcodes them, but `darp.data.roi.EEG_ROI_TABLE` must contain every one.
   `check_montage_covered(rec.eeg_ch_names)` raises with the missing labels
   listed. Add them to the explicit membership table — do **not** fall back to
   10-20 pattern matching, which silently drops 10-5 positions such as `AFF5h`.
2. **The fNIRS channel order.** `darp.data.roi.assign_fnirs_rois` assumes the
   released order groups channels 16 frontal / 8 motor / 8 parietal / 4
   occipital. Check `mnt_nback.mat`; if the order differs, replace that function
   with a table keyed on the `mnt` channel labels.
