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
