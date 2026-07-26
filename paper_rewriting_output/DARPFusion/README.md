# DARP-Fusion

Implementation of the manuscript in [`../final_paper/main.tex`](../final_paper/main.tex):
delay-aware residual polynomial fusion for cross-subject EEG–fNIRS mental
workload recognition on the Shin 2018 n-back dataset.

**Read [`SPEC.md`](SPEC.md) before writing any code.** It is the contract:
array shapes, preprocessing steps, evaluation protocol, and the verified
dataset constants. Several of those constants were wrong in the original
manuscript and were corrected during a 13-referee review
([`../final_paper/REVIEW_13_REFEREES.md`](../final_paper/REVIEW_13_REFEREES.md)).
If this code and the paper ever disagree, one of them is a bug — fix both.

## Status

| Component | State |
|---|---|
| Data loading + preprocessing | in progress |
| Model + evaluation framework | in progress |
| Paper results scaffolding | in progress |
| Shin 2018 data | **not downloaded** — see `scripts/download_shin2018.md` |
| Experiments | not started |

## Layout

```
SPEC.md                    implementation contract — read first
RESULTS_PLAN.md            which experiment fills which table/figure/claim
src/darp/
  constants.py             verified dataset + model constants; import, never duplicate
  seed.py                  deterministic seeding
  data/                    loading, EEG/fNIRS preprocessing, windowing, ROI mapping
  models/                  encoders, DAA, LSRPF, full model, baselines
  eval/                    protocols, metrics, statistics, trainer
  experiments/             runnable entry points
tests/                     shape, preprocessing and regression tests
configs/                   experiment configuration
data/{raw,interim,processed}
outputs/
scripts/
```

## Environment

Python 3.9.6 with numpy 1.26, scipy 1.13, mne 1.8, scikit-learn 1.6, torch 2.8,
pandas 2.3, statsmodels 0.14. `mne_nirs` is not installed — the modified
Beer–Lambert law and TDDR are implemented directly.

The existing interpreter at `../NexusNet/.venv/bin/python` has all of these.

```bash
../NexusNet/.venv/bin/python -m pytest tests/ -v
```

## Three things this codebase is deliberately careful about

**1. The fusion layer pools after the product, not before.** Mean pooling is
linear and the delay-attention weight is time-invariant, so
`MeanPool(Σ_k α_k F^(k)) = Σ_k α_k MeanPool(F^(k))` exactly. Pooling first
cancels the alignment the whole paper is about. `tests/test_models.py` contains
a regression test that shifts one input in time and asserts the output changes —
and asserts that a deliberately pool-first variant does *not* change, so the
failure mode stays visible.

**2. fNIRS windows run past the end of the task.** `T_F = 25` against
`T_E = 20`, i.e. the 40 s task plus the first 10 s of rest. The delayed
hemodynamic responses to the last 8 s of task live in the rest period; with
`T_F == T_E` the shift would truncate EEG instead of reaching them. This
asymmetry is load-bearing.

**3. Mayer waves can fake the result.** They sit at ~0.1 Hz — inside any
passband reaching 0.2 Hz — and their 10 s period spans four fifths of the
candidate delay range, so residual vasomotion can manufacture exactly the
"4–6 s delay profile" the paper offers as physiological validation. Shin 2018
has no short-separation channels, so systemic regression is PCA-based, and a
dedicated Mayer-band control bounds what is left.

## Dataset

Shin et al., *Sci. Data* **5**, 180003 (2018) — 26 subjects, n-back.
<https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/>

⚠️ This is **not** the Shin 2017 dataset (29 subjects, motor imagery / mental
arithmetic, 12.5 Hz fNIRS). The two are frequently confused, and
`../NexusNet/README.md` describes the 2017 one — do not reuse that loader.
