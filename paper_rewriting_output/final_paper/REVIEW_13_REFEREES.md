# DARP-Fusion — 13-Referee Review and Revision Record

Manuscript: `main.tex` · Original preserved at `main_prereview_backup.tex`
Review date: 2026-07-27 · 13 independent referees, one per dimension

---

## Verdict

The original manuscript could not have survived review. Three problems were
disqualifying independently of each other:

1. **Eight of forty references describe papers that do not exist.** Not "could
   not be found" — positively disproven (404 DOIs, page ranges verified to be
   occupied by unrelated articles, exhaustive enumeration of target journal
   volumes by ISSN). All four references carrying the paper's stated
   theoretical foundation were among them, as was every 2023–2024 citation in
   the list.
2. **The architecture could not do what the paper claimed.** Three referees
   working independently (math, method, discussion) reached the same
   conclusion: because both modalities were mean-pooled before any cross-modal
   term was formed, the delay alignment cancelled algebraically.
3. **Reported dataset facts contradicted the cited source**, including
   behavioral accuracies attributed to Shin 2018 that appear nowhere in it.

All three are now fixed or, where fixing requires the author's decision,
explicitly flagged below.

---

## What was changed

### Fabricated / unverifiable references — REMOVED

Each disproven positively, not by search failure alone.

| Old # | Entry | Disproof |
|---|---|---|
| [15] | Kwon & Im, IEEE TNSRE 27(12):2446–2455, 2019 | TNSRE vol. 27 ends at p. 2386; pp. 2446–2455 do not exist in that volume |
| [17] | Roy et al., IEEE Access 10:78576–78598, 2022 | That page range is occupied by an unrelated database paper (“MGR: … Reverse *k* Nearest Neighbors Queries”) |
| [20] | Yan et al., “ResMTN”, IEEE JBHI 27(5):2340–2351, 2023 | JBHI 27(5) pp. 2334–2344 and 2345–2352 are two other papers; 2340–2351 straddles both |
| [21] | Yan et al., “IDSRN”, IEEE TNNLS early access 2024 | No such TNNLS paper; the only real IDSRN is a 2025 *Applied Sciences* driver-fatigue paper, different expansion/venue/authors |
| [22] | Yan et al., Med. Image Anal. 92:103063, 2024 | Article 103063 is in vol. 93 and is a basal-cell-carcinoma histopathology paper |
| [30] | Saadati et al., Front. Hum. Neurosci. 17:1176343, 2023 | DOI 10.3389/fnhum.2023.1176343 → 404; absent from Crossref/OpenAlex/EuropePMC |
| [31] | Kohl et al., Front. Neuroergonomics 5:1412779, 2024 | DOI 10.3389/fnrgo.2024.1412779 → 404; all 2024 records in that journal enumerated, no match |
| [35] | Yan et al., “MTN”, IEEE TNSRE 28(9):1983–1993, 2020 | TNSRE 28(9) pp. 1984–1993 is a gait-exoskeleton paper; p. 1983 is another paper's last page |

**Consequence.** §2.4 and the Introduction's second motivating pillar rested
entirely on [20]/[21]/[22]/[35]. They have been rewritten against the real
polynomial and bilinear-fusion literature (Factorization Machines, Π-nets, TFN,
LMF, MFB, MUTAN). The claim previously attributed to [31] — that evaluation
protocol matters more than fusion architecture — was removed and replaced by
the weaker claim that Benerradi et al. 2023 actually supports.

**Nothing was silently substituted.** Where a fabricated reference supported a
claim and no verified source exists for that claim, the claim was deleted or
weakened rather than re-pointed at a different paper.

### Corrupted metadata — CORRECTED

| Entry | Was | Is |
|---|---|---|
| [19] `gao2019` | Gao et al., *Multilinear Subspace Learning*, CRC 2019 | Lu, Plataniotis & Venetsanopoulos, 2013 — none of the five listed names is an author |
| [16] `zhang2022` | IEEE TBME 69(9):2788–2797, 2022 | *Sci. Rep.* 7:6530, 2017 — and removed entirely from the cross-attention claim, being a resting-state fMRI MCI paper |
| [13] `sun2021` | IEEE Sensors J. 21(13), 2021 | *Brain Sci.* 10(2):85, 2020 |
| [26] `wang2020` | Biomed. Signal Process. Control 61:102051, 2020 | *Neural Comput. Appl.* 33(15):9061–9073, 2021 |
| [27] `ganin2016` | pp. 2096–**2030** (descending) | vol. 17, no. 59, pp. 1–35 |
| [7] `lan2018` | 2018 | 2019 (TCDS 11(1) is the March 2019 issue) |
| [24] `ding2022` | 2022 | 2023 (TAFFC 14(3) is Jul–Sep 2023) |
| [28] `li2022` | ACM MM 2022 | ACM MM **2021** |
| [6] `gevensleben2009` | listed "C. Vogel", who is not an author | **Removed entirely** — it is an ADHD neurofeedback RCT whose findings run *opposite* to the θ/α workload claim it was cited for, twice |
| [25]/[33] | byte-identical duplicate | deduplicated |
| [8][9][23][32][39] | titles silently truncated | full published titles restored |

### Dataset facts — CORRECTED against Shin et al., Sci. Data 5:180003

| Claim | Was | Is |
|---|---|---|
| Behavioral accuracy | 95.2±4.1 / 91.8±5.3 / 88.4±6.7 | **99.0±1.8 / 88.1±11.1 / 73.5±14.5** — none of the six original numbers appears in the cited paper |
| Demographics | 26.2±5.3 y, 14 male | 26.1±3.5 y, **9 male / 17 female**, all right-handed |
| Sessions | "separated by at least one day" | **all within one ~3.5 h visit** — this removes the basis for the cross-session analysis, now relabelled *within-visit drift* |
| EEG channels | 30, 10–20 system | 30 electrodes of which TP9=ref, TP10=ground → **28 usable**, international **10-5** system |
| EEG feature tensor | ℝ^{20×120} | **ℝ^{20×112}** |
| Stimuli | "20 letter stimuli" | 20 **single digits**, 0.5 s on + 1.5 s fixation, 30% targets |
| fNIRS coverage | prefrontal/frontal/motor/parietal | frontal 16 / motor 8 / parietal 8 / **occipital 4** (the occipital channels were being silently dropped) |
| Sample counts | never stated | 18 blocks/subject, 468 total, 450 train / 18 test per fold |

Confirmed correct and left alone: 26 subjects, 9 blocks/condition, 2/40/20 s
block timing, EEG 1000 Hz, and — notably — fNIRS **36 channels at 10.4 Hz**,
where the common error is importing 12.5 Hz from the different Shin 2017
dataset.

### Mathematics — CORRECTED

- **Ill-defined sum.** `Σ_k α_k F^(k)` added five tensors of lengths 20/19/18/17/16.
  Now every candidate is `F[k : k+T_E]` drawn from an extended fNIRS sequence,
  giving a common length with no EEG truncation at all.
- **`W₁ ∈ ℝ^{2d×d}`** was non-conformable → `ℝ^{d×2d}`.
- **`Ẽ` was used but never defined** (it was the argument of LSRPF's first
  pooling operation) → defined explicitly.
- **Gumbel noise distribution unspecified** → hard-concrete gate with
  `log u − log(1−u) ~ Logistic(0,1)` stated in full.
- **`λΣ|g_r|` was vacuous** (`g_r = σ(·) > 0`, so `|g_r| = g_r`) and could
  never produce exact zeros, undermining the retained-component analysis →
  replaced by the closed-form expected-L0 penalty.
- **Gate scale was unidentifiable**: `(g_r, w_r) → (g_r/c, c·w_r)` left the
  function unchanged while shrinking the penalty. Factors are now constrained
  to the unit sphere.
- **Parameter counts did not close.** Claimed 80K encoders + 8K scorer + LSRPF
  = "~100K" actually summed to 110–115K. Recomputed from the corrected
  dimensions: 44,672 + 34,176 = 79K encoders, 8,321 scorer, 22.3–26.9K LSRPF →
  **109K–114K**, now stated as such.
- Both equations previously had no `\label` and were never referenced; all
  equations are now labelled and cited.

Two things the referees checked and found **correct**: the direction of the
shift is physiologically right (fNIRS lags EEG), and the 2 s quantization is
consistent with the T=20 / 40 s block structure.

### Architecture — CHANGED (author ratification required, see below)

### Signal processing — CORRECTED

- **"the 0.01–0.2 Hz bandpass attenuates Mayer waves" is false.** Mayer waves
  sit at ~0.1 Hz, mid-passband. Worse: a 0.1 Hz oscillation has a 10 s period,
  spanning four fifths of the candidate delay range, so residual vasomotion can
  *manufacture* the "4–6 s delay profile" the paper offered as physiological
  validation. Shin 2018 has no short-separation channels, so PCA-based systemic
  regression is specified instead, plus a dedicated Mayer-band control.
- **No baseline correction existed.** fNIRS is a relative measure; block-mean
  HbO was measuring session offset. Pre-task baseline subtraction added.
- **Low γ (30–45 Hz) terminated exactly at the 45 Hz filter cutoff** — 28% of
  power lost at 40 Hz, 50% at 45 Hz (48%/75% if zero-phase). Cutoff raised to
  70 Hz.
- **Downsampling was described before filtering with no anti-aliasing** —
  EMG at 220/280/470 Hz folds to 30 Hz, i.e. into low γ. Reordered.
- **Line noise never addressed** despite European (50 Hz) recordings. Notches
  added.
- **Welch parameters were unusable**: 1 s window in a 2 s record = 3 segments,
  1 Hz bins, 4 Hz Hamming main lobe — as wide as the entire θ band, so θ and α
  were not separable and per-window θ power had ~38% relative SD. Replaced with
  multitaper over a 4 s analysis window.
- **No reference scheme, no bad-channel handling, no epoch rejection** — all
  added.
- **10.4 Hz × 2 s = 20.8 samples** (non-integer) was never addressed →
  resampled to 10 Hz throughout, not only for cross-device.
- **fNIRS features were mean-only**, discarding slope — the standard workload
  feature and the one carrying the rising phase the alignment exists to
  exploit. Mean + slope now, ℝ^{25×144}.
- `"average 2.8 ± 1.1 components removed"` was an **empirical result in a paper
  with no results** → replaced by the rejection criterion.

### Protocol and statistics — CORRECTED

- **The ICA leakage claim was incoherent.** An unmixing matrix is
  recording-specific and cannot be "fitted on training subjects and applied to
  a held-out subject". The paper's own §3.3 said *per recording*. Within-recording
  ICA is unsupervised and is **not** leakage; the text now says so and correctly
  identifies z-scoring as the one fold-dependent step.
- **Early stopping had no stated validation set** — an open leakage channel
  directly beneath the leakage-freedom claim. Now fully specified.
- **The leakage control did not reproduce the criticized leakage.** With
  block-level samples, a block-wise split *is* the non-leaky protocol. Replaced
  by a three-level ladder (window-level random → within-subject block-wise →
  cross-subject LOSO) that separates the two leakage sources, plus a
  size-matched variant.
- **Inner LOSO cost** (5,850 fits/model) reduced to grouped 5-fold (1,170) at
  equivalent selection variance.
- **Two overlapping test schemes with no declared primary** → Friedman omnibus
  + Holm-corrected control-classifier post-hoc, with seeds averaged within fold
  *before* testing (previously they would have inflated n from 26 to 78).
- **LOSO fold non-independence** (folds share 24/25 training subjects) now
  acknowledged with the appropriate citations, and the primary inference moved
  to a subject-level permutation test.
- **Chance level, quantization, power** — all previously absent. Per-fold BA is
  quantized to 5.56 pp; BA ≡ accuracy under exact balance; smallest effect of
  interest pre-specified at 3 pp.
- **EEGNet was cited but never run as a baseline**; LMF/TFN, the closest
  structural relatives of LSRPF, were absent entirely. Both added, with an
  explicit tuning-parity statement.
- **No multiplicity control** across ~60–100 secondary tests → one confirmatory
  hypothesis designated, everything else declared exploratory.

### Claims and framing — CORRECTED

- **Priority claims withdrawn.** "No existing hybrid BCI method ... accounts for
  the hemodynamic response latency" and "the first learnable, task-optimized
  delay alignment module" are both false (see *Open items* below). Replaced by
  an explicitly scoped claim plus a statement that a full survey is required
  before any priority claim.
- **The Discussion's central inference was a non-sequitur.** An ablation gain
  cannot establish that "temporal misalignment is a practically significant
  source of error" because ablating DAA removes four things at once. Four
  controls now separate them, and the conditional-mood priority claim is gone.
- **The interpretability section was unfalsifiable** — it pre-assigned a
  favourable reading to *both* possible outcomes. Replaced with pre-registered
  confirming *and* disconfirming criteria.
- **The delay-profile validation was rigged by construction**: 2 of 5 candidates
  lie in 4–6 s, so uniform attention already puts 40% of mass there. Now tested
  against a binomial null of p₀ = 0.4.
- **Conclusion was in future tense**; abstract asserted completed experiments in
  present indicative while the Results section said they had not been run.
  Register unified: declarative about design, silent-or-numeric about outcome.
- Limitations expanded from 4 items to 6, leading with the ones that threaten
  the central claim rather than burying them.

### LaTeX and presentation — CORRECTED

- **Page-squeezing removed.** `\geometry{margin=1.8cm}` + `\linespread{0.98}`
  compressed an 11-page document to 7 (−36%) — a desk-reject at IEEE venues.
  Switched to `IEEEtran`, which was sitting unused in the directory the whole
  time.
- **61 hardcoded citation numbers → `\cite{}` keys.** Previously LaTeX's entire
  referential safety net was disabled; the duplicate at [25]/[33] and two
  semantically wrong numbers were direct consequences, and any future
  insertion would have silently corrupted the rest with no diagnostic.
- **Orphan-float trap defused.** Both tables were referenced *only* from inside
  the italicized placeholder paragraph that had to be deleted, and LaTeX gives
  no warning when floats become unreferenced (verified empirically).
- **Table would have overflowed by 5.55 pt** the moment `--.--` became a real
  number like `68.31 ± 10.24` (measured). Font and column separation adjusted.
- **Duplicate table row removed**: "Polynomial (no DAA)" and "DARP w/o DAA" are
  the same model by the paper's own definitions.
- `float` (unused, and the sole cause of both pdfTeX warnings), `times`
  (obsolete; produced Times text against Computer Modern math) removed.
- 17 acronyms never expanded (SVM, ICA, TCN, GRU, MNI, CP, fMRI, MLP, CV, SD,
  SNR, BA, ADHD, ODE …) — fixed. Terminology unified (EEG–NIRS/EEG–fNIRS,
  cross-subject/subject-independent/subject-wise, three caption conventions).
- §5.4 was a 50-word verbless semicolon chain → itemized list.
- ~240 words of near-verbatim redundancy cut (the 2–8 s premise appeared six
  times; the polynomial background twice).

**Build status:** 0 errors, 0 undefined references, 0 overfull boxes, 7
underfull (was 33), 11 pages at compliant IEEE margins.

---

## The one change that needs your ratification

**The fusion layer now operates per time step rather than on block-pooled
vectors.** This is a design change, not a typo fix, and you should decide
whether to keep it.

Three referees independently derived the same result. Because `MeanPool` is
linear and the attention weight `α_{i,k}` does not depend on `t`:

```
MeanPool( Σ_k α_k F^(k) )  =  Σ_k α_k · MeanPool( F^(k) )
```

exactly. The alignment therefore cancelled: LSRPF saw two static vectors, no
window-to-window correspondence ever entered the loss, and the five candidate
embeddings differed only by which ~4 edge windows were averaged. A positive DAA
ablation would have been indistinguishable from an edge-truncation artifact —
and since block HbO rises monotonically across the task, larger shifts
systematically drop low-amplitude early windows and raise the pooled mean,
giving the scoring network a reason to prefer long delays that has nothing to
do with neurovascular coupling. The paper's marquee result ("per-subject
profiles peak at 4–6 s") is exactly what that artifact produces.

I moved the bilinear product inside the temporal sum, so a candidate shift now
alters all `T_E` paired products. I also extended the fNIRS window to
`T_F = 25` (task + first 10 s of rest) so the shift reaches forward into where
the delayed responses actually live, instead of truncating EEG. And I reduced
the TCN dilations from `[1,2,4]` to `[1,1,2]`, because a 30 s receptive field
over a 0–8 s delay range meant `E[t]` and `E[t+4]` shared >70% of their support
— the module was being asked to discriminate between representations that were
near-identical by construction.

Since no experiments have been run, nothing is invalidated by this change. But
it is your call.

---

## Open items I did not fix

1. **Prior-art survey is required before submission.** Referees identified
   EEG–fNIRS work with learned temporal alignment, including at least one paper
   reported to evaluate on this same Shin 2018 dataset (STA-Net, *Information
   Fusion* 2025), plus BiSTF-Net (*Brain Sciences* 2026, with a *finer* delay
   grid than DARP's five candidates), Meng et al. 2021 (mutual-information
   crossing time windows), and Hong/Khan's optimal-window line. **I did not add
   these citations**, because after removing eight fabricated references the
   wrong response is to add more that I have not verified myself. I withdrew
   the priority claims instead. You must verify and cite this prior art, and
   position DARP-Fusion as differentiation, not priority.

2. **The second fNIRS device is entirely unspecified** — channel count,
   separation, wavelengths, sampling rate, coverage, cohort size, ethics
   approval. The cross-device contribution cannot be evaluated without it. I
   marked the gap in §3.5 and demoted the contribution's language. Note also
   that "zero-shot" is architecturally impossible as previously described: the
   main model's first layers are sized for native montages, so a *separate*
   ROI-space model must be trained — now stated.

3. **No results, no figures.** Five figures are needed (architecture,
   per-subject distribution, delay-attention profiles, retained components,
   fixed-vs-learned delay). ⚠️ `../SpatialPolyConv/figures/` contains 41 figures
   from an unrelated snow-coverage remote-sensing paper under a ten-fold
   protocol, several with generic names (`fig_architecture.pdf`,
   `Fig5_parameter_composition.pdf`). The shared "polynomial/trilinear"
   vocabulary makes accidental reuse plausible under deadline pressure. **Any
   such reuse would constitute fabricated evidence.**

4. **No code or data availability statement**, no seeds/hardware/software
   versions in the original. I added placeholder language; fill it in.

5. **Title naming.** One referee argued "Residual" is billed above "Sparse"
   despite corresponding to an unablated MLP side branch, and that DARP-Fusion
   vs LSRPF are near-homonymous. I left the name alone — that is an author
   decision — but added a `w/o residual branch` ablation row so the title term
   is at least earned.

---

## Referee coverage

| # | Dimension | Outcome |
|---|---|---|
| 1 | Title, abstract, index terms | Abstract rewritten (was 308 words, no results, broken anaphor) |
| 2 | Introduction, novelty claims | Priority claims withdrawn; miscitations found |
| 3 | Related work coverage | §2.4 rebuilt on real literature; LMF/TFN/MFB/MUTAN/Π-nets/FM added |
| 4 | Mathematics and notation | 6 major errors corrected |
| 5 | Method, reproducibility | Design flaw identified; ~20 reproducibility gaps closed |
| 6 | Dataset factual accuracy | 7 factual corrections against the primary source |
| 7 | Protocol and statistics | Protocol ladder, statistical plan, multiplicity control |
| 8 | Signal processing | Mayer-wave confound; 10 pipeline corrections |
| 9 | Results, tables, figures | Table redesign, overflow measured, orphan-ref trap |
| 10 | Discussion, claim discipline | Non-sequitur removed; pre-registered criteria added |
| 11 | LaTeX build | IEEEtran conversion verified; `\cite{}` migration |
| 12 | Bibliography integrity | 8 fabrications, 16 metadata errors, 1 duplicate |
| 13 | Language and consistency | Terminology, acronyms, redundancy, §5.4 |

Referees 8 and 9 were relaunched after mid-run API failures.
