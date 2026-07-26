# DARP-Fusion — Implementation Contract

Single source of truth for module boundaries and array shapes. Derived from the
post-review `final_paper/main.tex`. **If the paper and this file disagree, the
paper is wrong — fix both.**

Every constant below was verified by a referee against Shin et al.,
*Sci. Data* **5**, 180003 (2018). Do not "correct" them from memory.

---

## 0. Dataset facts (verified — do not change without a source)

| Fact | Value | Note |
|---|---|---|
| Subjects | 26, right-handed | age 26.1 ± 3.5 y (17–33), 9M / 17F |
| Dataset | Shin **2018** n-back, `Sci. Data 5:180003` | **NOT** Shin 2017 (29 subj, motor imagery / mental arithmetic, 12.5 Hz) |
| Sessions | 3, **all within one ~3.5 h visit** | not separate days — any "cross-session" analysis measures within-day drift |
| Blocks | 3 per condition per session → 9 per condition per subject | 27 blocks/subject total |
| Block timing | 2 s instruction + 40 s task + 20 s rest | |
| Stimuli | 20 single **digits**, 0.5 s on + 1.5 s fixation, 2 s SOA, 30 % targets | not letters |
| EEG | 30 active electrodes @ 1000 Hz, international **10-5** | TP9 = reference, TP10 = ground → **28 usable channels** |
| fNIRS | 16 src + 16 det = **36 channels @ 10.4 Hz**, 30 mm separation | frontal 16 / motor 8 / parietal 8 / **occipital 4** |
| Behaviour | 0-back 99.0 ± 1.8 %, 2-back 88.1 ± 11.1 %, 3-back 73.5 ± 14.5 % | |
| Primary task | 0-back vs 2-back | 18 blocks/subject, **468 total**, exactly balanced (234/class) |
| Per LOSO fold | train 450 blocks, test 18 | per-fold BA quantised to 1/18 = 5.56 pp |

Source: <https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/>
Open-access full text: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5810421/>

### Montage — verified verbatim against PMC5810421

> "Thirty EEG active electrodes were placed on a stretchy fabric cap (EASYCAP
> GmbH) according to the international 10-5 system (Fp1, Fp2, AFF5h, AFF6h,
> AFz, F1, F2, FC1, FC2, FC5, FC6, Cz, C3, C4, T7, T8, CP1, CP2, CP5, CP6, Pz,
> P3, P4, P7, P8, POz, O1, O2, TP9 (reference) and TP10 (ground))."

Encoded as `constants.EEG_MONTAGE_10_5`. `AFF5h`/`AFF6h` have no 10-20
equivalent — a lookup keyed on 10-20 names drops exactly the two frontal
electrodes nearest the midline theta the paper's argument rests on.

> "Sixteen sources and sixteen detectors were placed at frontal (sixteen
> channels around AFz, AF3, AF4, AF7 and AF8), motor (four channels each around
> C3 and C4), parietal (four channels each around P3 and P4), and occipital
> (four channels around POz) areas. An adjacent source-detector pair configures
> a NIRS channel; 36 channels were configured." Separation 30 mm, 10.4 Hz.

⚠️ **The paper does not state the two wavelengths.** The code assumes the
NIRScout default 760/850 nm (`DEFAULT_WAVELENGTHS_NM`). Confirm against the
header of the real recordings before any run — the extinction coefficients, and
therefore every HbO/HbR value, depend on it.

---

## 1. Array-shape contract

```
raw EEG   ──▶ preprocess ──▶ X_E : (n_blocks, T_E=20, 112)   28 ch × 4 bands
raw fNIRS ──▶ preprocess ──▶ X_F : (n_blocks, T_F=25, 144)   36 ch × 2 chromo × 2 feats
                                   └─ 25 = 20 task windows + 5 rest windows
```

`T_F > T_E` is **load-bearing**, not an accident: the delay shift
`F[k : k+T_E]` for `k ∈ {0..4}` must reach forward into the rest period where
the delayed hemodynamic responses live. With `T_F == T_E` the shift would
truncate EEG instead, which is the defect the review caught.

```
X_E ─▶ TCN encoder   ─▶ E : (B, T_E=20, d=64)
X_F ─▶ BiGRU encoder ─▶ F : (B, T_F=25, d=64)
(E, F) ─▶ DAA        ─▶ F̃ : (B, T_E=20, d=64)      Ẽ = E, unmodified
(Ẽ, F̃) ─▶ LSRPF     ─▶ h : (B, d=64)               per-timestep, then mean over t
h ─▶ linear          ─▶ logits : (B, C)
```

### DAA (paper §IV-C)
```
F^(k) = F[:, k : k+T_E, :]        k ∈ K = {0,1,2,3,4} ↔ {0,2,4,6,8} s
                                   all candidates have length T_E — sum is well defined
ē      = mean_t E                  (B, d)     — does NOT depend on k
f̄^(k)  = mean_t F^(k)              (B, d)     — same normaliser for every k
α      = softmax_k g_θ([ē ; f̄^(k)])          g_θ shared across k (2d→d→1)
F̃      = Σ_k α_k · F^(k)           (B, T_E, d)
```
Row `t` of `F^(k)` is the fNIRS window observed `2k` s **after** EEG window `t`.
fNIRS lags EEG — this direction was verified correct and must not be flipped.

### LSRPF (paper §IV-D) — per timestep, then pool
```
for each t:
  h_lin  = W_e e_t + W_f f_t
  h_poly = Σ_r g_r (u_rᵀ e_t)(v_rᵀ f_t) w_r        u_r,v_r,w_r on the unit sphere
  h_res  = W_2 GELU(W_1 [e_t ; f_t] + b_1) + b_2    W_1 : (d, 2d)   ← not (2d, d)
h = mean_t (h_lin + h_poly + h_res)
```
Pooling **after** the product is essential. Pooling first makes the alignment
cancel algebraically (`MeanPool` is linear, `α` is time-invariant) and reduces
DAA to edge re-weighting.

### Gate — hard concrete, not plain Gumbel-Sigmoid
```
s_r = σ((g̃_r + log u − log(1−u)) / τ),  u ~ U(0,1)   resampled per sample
g_r = clip(s_r (ζ − γ) + γ, 0, 1)                     γ = −0.1, ζ = 1.1
penalty = Σ_r σ(g̃_r − τ log(−γ/ζ))                   closed-form E[‖g‖₀]
```
Plain `σ(·) ∈ (0,1)` with an L1 penalty can never reach exact zero, so the
retained-component analysis would be vacuous. The stretch-and-clip is what
permits pruning.

### Parameter budget (recomputed; assert in tests)
| Module | Params |
|---|---|
| EEG branch (112→64 proj + 3 × dilated residual conv) | 44,672 |
| fNIRS branch (BiGRU 144→32×2) | 34,176 |
| DAA scorer g_θ (128→64→1) | 8,321 |
| LSRPF + classifier, R = 8 / 32 | 22,282 / 26,914 |
| **Total (C = 2)** | **109,451 / 114,083** |

---

## 2. Preprocessing contract

### EEG (paper §III-C)
1. bandpass 0.5–70 Hz, 4th-order Butterworth, **zero-phase** (`filtfilt`)
2. notch 48–52 Hz and 98–102 Hz (recordings are European, 50 Hz mains)
3. **then** decimate 1000 → 250 Hz, polyphase FIR, anti-alias LP at 100 Hz
   — filter *before* decimating; naive decimation folds 220–470 Hz EMG onto 30 Hz, i.e. into low γ
4. drop TP9/TP10 → 28 ch; re-reference to common average; PCA rank −1
5. bad channels: robust SD > 3 MAD from median, or max neighbour corr < 0.4 → spherical spline interpolation
6. extended-Infomax ICA + ICLabel; reject eye/muscle/heart/line/channel with p > 0.8 and brain < 0.2
7. reject windows with p-p > 150 µV; drop blocks with < 16 valid windows
8. window: 20 × 2 s over the 40 s task, origin at task onset (after the 2 s cue)
9. PSD: **multitaper**, 4 s analysis window centred on each 2 s feature window,
   NW = 3, K = 5 → 0.25 Hz bins, 10 dof
   — a 1 s Welch window inside a 2 s record gives 3 segments, 1 Hz bins and a
     4 Hz main lobe, i.e. as wide as the whole θ band
10. bands **half-open**: θ [4,8), α [8,13), β [13,30), low γ [30,45); log-transform
    — δ excluded (0.5 Hz highpass transition overlaps it; too few resolution elements)

### fNIRS (paper §III-D)
1. intensity → optical density → mBLL; 30 mm separation; DPF from Scholkmann & Wolf (2013), age-dependent
2. drop channels with scalp coupling index < 0.75
3. motion: TDDR, then spline for residual baseline shifts
4. bandpass 0.01–0.09 Hz, zero-phase, **on the continuous recording before epoching**
   — a 0.01 Hz highpass settles slower than one 62 s block
5. **systemic regression**: first PC across all channels, regressed out per channel
   — Shin 2018 has **no short-separation channels** (uniform 30 mm), so short-channel
     regression is unavailable. Mayer waves sit at ~0.1 Hz, i.e. *inside* any passband
     reaching 0.2 Hz, and their 10 s period spans 4/5 of the candidate delay range —
     residual vasomotion can manufacture the 4–6 s delay profile we claim as validation.
6. baseline: subtract mean of the final 5 s of the **preceding** rest period, per block per channel
   — fNIRS is a relative measure; without this, block-mean HbO is session offset
7. resample 10.4 → 10 Hz (anti-aliased polyphase) so a 2 s window is exactly 20 samples
   — 10.4 × 2 = 20.8 is non-integer; applies **everywhere**, not just cross-device
8. window: 25 × 2 s = 40 s task + first 10 s of rest
9. features per window per channel per chromophore: **mean and least-squares slope**
   — slope carries the rising phase the alignment exists to exploit
   — HbT excluded: exact linear combination of HbO/HbR, redundant under a linear projection

---

## 3. Evaluation contract (paper §V)

- **Outer**: 26 LOSO folds. All 18 blocks of the held-out subject are the test set.
- **Inner**: subject-grouped 5-fold over the 25 training subjects. Grid `R ∈ {8,16,32}` × `λ ∈ {1e-4,1e-3,1e-2}` = 9.
  → 26 × 5 × 9 = 1,170 selection fits + 26 × 3 = 78 outer refits per model.
- **Early stopping** uses the inner-validation fold only. The outer refit fixes
  the epoch count to the median best epoch of that iteration's inner folds, so
  the held-out subject is touched exactly once.
- **Leakage**: within-recording ICA is unsupervised and label-free → **not**
  leakage; do not "fix" it. The only fold-dependent step is z-scoring, fitted on
  training subjects only.
- **Protocol ladder**: (i) window-level random 80/20 (reproduces the criticised
  protocol) → (ii) within-subject block-wise 80/20, 20 repeats → (iii) cross-subject
  nested LOSO. (i)−(ii) = within-block temporal leakage; (ii)−(iii) = subject-identity
  leakage. Plus a size-matched (iii).
- **Stats**: seeds averaged **within fold before testing** (n = 26, not 78).
  Friedman omnibus → Holm-corrected Wilcoxon vs DARP-Fusion as control classifier.
  Ties by Pratt's method (per-fold BA is quantised). Primary inference =
  subject-level permutation test, 10⁴ permutations.
- **Metrics**: BA ≡ accuracy here (exact balance); chance = 50.0 %; also macro-F1,
  AUC on pooled block scores, 95 % bootstrap CI, per-subject distribution.
  Smallest effect of interest pre-specified at **3 pp**.

### Alignment controls (paper §V-D) — the ablation alone proves nothing
| Control | Removes | Purpose |
|---|---|---|
| parameter-matched | shift only (scorer kept, applied to 5 unshifted copies) | isolates capacity |
| reverse-delay | `k ∈ {0,−1,−2,−3,−4}` | physiologically impossible; a comparable gain ⇒ artifact |
| shift-permutation | candidate↔delay assignment randomised per batch | destroys physiological ordering |
| Mayer-band | extra 0.08–0.12 Hz band-stop on fNIRS | bounds residual vasomotion |

---

## 4. Environment

Python 3.9, numpy 1.26, scipy 1.13, mne 1.8, scikit-learn 1.6, torch 2.8,
pandas 2.3, statsmodels 0.14. `mne_nirs` is **not** installed — implement mBLL
and TDDR directly.

Seeds `{0,1,2}` fixed for python/numpy/torch, deterministic algorithms on.

---

## 5. Second device (cross-device probe)

Huichuang **NirScan**: 90-channel fNIRS, fNIRS 11 Hz (EEG 256 Hz).
*(Recovered from `../NexusNet/README.md`; confirm against the actual recordings
before it goes into the paper — §III-E currently marks this as unspecified.)*

⚠️ `../NexusNet/README.md` describes "Shin hBCI — 29 subjects". That is the
**Shin 2017** dataset, not the one used here. Do not reuse that loader.

---

## 6. Open judgement calls

Decisions the implementation had to make that the manuscript does not pin down.
Each is implemented one way, tested, and listed here so it is a decision rather
than an accident. Items marked **PAPER** need a sentence added to `main.tex`.

### Resolved
| Was open | Resolution |
|---|---|
| 30 EEG electrode labels | Verified verbatim from PMC5810421; now `constants.EEG_MONTAGE_10_5`, full ROI coverage asserted |
| fNIRS area distribution | Verified: frontal 16 (AFz/AF3/AF4/AF7/AF8), motor 4+4 (C3,C4), parietal 4+4 (P3,P4), occipital 4 (POz) |

### Open — data pipeline
1. **fNIRS wavelengths** assumed 760/850 nm; not stated in the paper. Blocks nothing until real data arrives, then must be read from the file header.
2. **"Average power integrated over half-open intervals"** — read as the integral `sum(psd)·df`, not the mean. The two differ by a per-band additive constant after the log, absorbed by z-scoring. **PAPER**: state which.
3. **Baseline window anchoring** — "final 5 s of the preceding rest period" implemented as ending at *cue* onset, i.e. `[onset−7, onset−2)`. The other reading includes the 2 s instruction. A test pins the current choice. **PAPER**: state which.
4. **Rejected windows / SCI-failed channels** cannot literally be dropped without breaking the fixed `(20,112)`/`(25,144)` contract. Rejected windows are interpolated from neighbours; failed channels are zero-filled, excluded from the PCA fit, and flagged in a `good` mask. **PAPER**: state this.
5. **SCI is computed on optical density, before mBLL**, though SPEC §2 lists mBLL first — mBLL collapses the two wavelengths the SCI needs. Order is correct as implemented; SPEC §2 wording is the thing that is loose.
6. **Spline baseline-shift parameters** are unpublished; 5 s moving-mean cubic spline, 4-MAD trigger, so clean channels pass through untouched.
7. **T7/T8 assigned to `central_motor`.** They are temporal electrodes, but neither the ROI vocabulary nor the fNIRS montage has temporal coverage. Defensible, but it is a choice.

### Open — model and evaluation
8. **Shift-permutation control.** A plain relabelling of candidates is a no-op: softmax over a set is permutation-equivariant and the mixture sum permutation-invariant. Implemented as *decoupling* score from sequence — α computed from candidate `k` multiplies sequence `π(k)`. **PAPER**: §V-D currently admits the no-op reading and must be reworded.
9. **Reverse-delay control** zero-pads on the left; edge replication is the alternative.
10. **EEGNet adaptation.** Input is window-level band power, not raw samples, so 112 features act as channels and 20 windows as time. At default width it is only 2,418 parameters; the "matched parameter budget" the paper promises needs a widened config that is not yet pre-specified. **PAPER**.
11. **Shallow baselines mean-pool over time** (112/144 features) rather than flattening (2,240/3,600). Defensible at 450 training blocks, and it makes them slightly *stronger* than a naive flatten.
12. **`w/o LSRPF`** is a per-timestep linear map of `[e_t; f_t]` then pool, keeping the pooling order so the ablation isolates polynomial structure rather than pooling position.
13. **`LateFusion` combiner** is fitted on the inner-validation partition when available, else on training (the usual optimistic bias of stacked generalisation).
14. **`ConcatMLP` matches to 109,127 vs 109,451** (0.30 % under); hidden width 250 is the closest integer.
15. **`w/o sparsity` drops the R gate logits**, so its count is `full − R`. The §1 budget table holds only for the sparsity-enabled model.
16. **Early stopping suppressed until τ reaches its floor** (paper §V-E) means no stopping before epoch 100 of 200. Intended, but it sets a floor on the cost of every fold — relevant to the compute estimate.
17. **`use_deterministic_algorithms(warn_only=True)`** — cuDNN GRU backward has no deterministic kernel. Fully deterministic on CPU; warns rather than fails on GPU. **PAPER**: the reproducibility statement should say this.

### Import convention
`tests/conftest.py` puts the project root on `sys.path` (`src.darp.…`) while some
tests add `src` (`darp.…`). Both work, but mixing them in one file would create
duplicate module objects. Unify on `PYTHONPATH=src` + `darp.…`.
