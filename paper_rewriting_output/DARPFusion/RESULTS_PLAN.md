# RESULTS_PLAN — the fill-in map

Every number the manuscript will report has exactly one predetermined
destination. This file is that map: for each experiment in [`SPEC.md`](SPEC.md)
§3 it names the script that produces the number, the table or figure that
receives it, the sentence that cites it, and — fixed **before** the runs — what
counts as a confirming, null, or disconfirming outcome.

The paper is [`../final_paper/main.tex`](../final_paper/main.tex). Its Results
section (§VI) is scaffolding only: every numeric cell is `--.--` and every
sentence that will carry a number carries a `\textbf{[SLOT: ...]}` marker
instead. Markers are deliberately *visible* in a draft build, unlike a LaTeX
comment, so that an unfilled slot cannot be shipped by accident.

```bash
grep -n '\[SLOT' ../final_paper/main.tex | wc -l   # must reach 0 before submission
bash scripts/check_floats.sh                       # must exit 0 at every commit
```

## Rules that bind this plan

1. **No number enters the paper except through a slot named below.** If a run
   produces a quantity with no destination here, add the destination first.
2. **Interpretations are pre-registered.** The "confirms / null / disconfirms"
   column is fixed now. A result that lands in the null or disconfirming cell
   is written up as such; §VII-D of the paper already contains the paragraph
   for the case where delay alignment does not help.
3. **Register.** Declarative about design, silent-or-numeric about outcome. No
   future tense, no "as expected", no conditional that only fires when the
   result is favourable.
4. **Confirmatory vs exploratory is already fixed** (§V-E, *Multiplicity*).
   Exactly one confirmatory hypothesis (E1); one confirmatory family of three
   ablation contrasts (E4). Everything else is exploratory, reported with
   uncorrected *p* and labelled as such.
5. **Smallest effect of interest = 3 pp of balanced accuracy.** Differences
   below it are reported as inconclusive even when nominally significant.
   Per-fold BA is quantised to 1/18 = 5.56 pp, so fold-level differences below
   that granularity are not interpreted at all.

---

## E0 — Preprocessing yield and computational cost

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_preprocess.py` → `outputs/yield_report.json`; `src/darp/experiments/run_profile.py` → `outputs/cost_report.json` |
| **Receives** | No table. §VI-A prose slots only. |
| **Cited at** | §VI-A *Data Yield and Computational Cost*, lead sentence: "This subsection reports how much data survived preprocessing and what the model costs to run…" |
| **Slots** | interpolated EEG channels; ICA components rejected by ICLabel class; windows rejected at 150 µV; blocks dropped below 16 valid windows (of 468); fNIRS channels below SCI 0.75; ROI-unassigned fNIRS channels; forward MACs / latency / peak memory; wall-clock of the full matrix; software+hardware versions |
| **Pre-registered reading** | Descriptive. These numbers are promised by §III-C, §III-D, §III-E and §IV-E and have no hypothesis attached. |
| **Watch** | If block exclusions push any fold below 18 test blocks, the "exactly balanced, BA ≡ accuracy, chance 50.0 %" claim in §V-E and the 13/18 binomial threshold in §VI-B both need restating. Report the per-fold test size wherever it departs from 18. |

---

## E1 — Main comparison, 0-back vs 2-back, nested LOSO  *(confirmatory)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_main.py` → `outputs/main/{fold_metrics.csv, stats.json}` |
| **Receives** | `tab:main` (`table*`, 13 model rows × BA / 95 % CI / macro-F1 / AUC / *p*) and `fig:persubject` |
| **Cited at** | §VI-B, sentence 1 (Table + Figure both referenced there) |
| **Protocol** | SPEC §3: 26 outer folds; inner subject-grouped 5-fold over 25 subjects; grid R ∈ {8,16,32} × λ ∈ {1e-4,1e-3,1e-2}; seeds {0,1,2} averaged **within fold before any test** (n = 26, not 78) |
| **Statistics** | Friedman omnibus → Holm-corrected Wilcoxon vs DARP-Fusion as control classifier, Pratt ties; primary inference = subject-level permutation test, 10⁴ permutations; secondary = mixed-effects logistic regression on 468 block outcomes with random intercept per subject |

**Confirms** — DARP-Fusion exceeds the strongest fusion baseline by ≥ 3 pp BA,
the permutation test rejects at α = 0.05, and the rank-biserial interval
excludes 0.

**Null** — the margin is < 3 pp, or the permutation test does not reject.
Written as: the architecture is not distinguishable from the strongest fusion
baseline at this sample size. §VIII already commits to reporting this outcome.

**Disconfirms** — DARP-Fusion is below the strongest single-modality baseline,
or below chance on a non-trivial share of folds. That would indicate the fusion
stage is destroying rather than combining information, and the ablation of E4
is then read as a diagnostic rather than as evidence for a component.

**Trap** — a large mean with a bimodal per-subject distribution is not a working
model. `fig:persubject` exists specifically so the mean cannot hide it; report
min / median / max and the count of folds at or below chance regardless of
outcome.

---

## E2 — Secondary tasks: 3-class and 2-back vs 3-back  *(exploratory)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_secondary.py` → `outputs/secondary/fold_metrics.csv` |
| **Receives** | `tab:secondary` (`table*`; 3-class BA/macro-F1 and 2-vs-3 BA/macro-F1) |
| **Cited at** | §VI-C, sentence 1 |
| **Chance** | 33.3 % (3-class, 27 blocks/subject, 9 per condition) and 50.0 % (2-vs-3, 18 blocks/subject) |

**Confirms** — the model ordering on 2-back vs 3-back agrees with E1. §III-A
states that conclusions about the relative merit of fusion strategies are read
primarily from this contrast, so agreement is what licenses reading E1 as a
statement about fusion rather than about task difficulty.

**Null** — 2-vs-3 sits at chance for every model. Then the contrast is
uninformative about fusion strategy and E1 stands alone, with the §VII-E
*Task difficulty may be insufficient* limitation carrying more weight.

**Disconfirms** — the ordering on 2-vs-3 reverses E1. Report the reversal; do
not resolve it by preferring the task that agrees with the proposed model.

---

## E3 — Protocol ladder / leakage quantification  *(exploratory, but a headline contribution)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_ladder.py` → `outputs/ladder/protocol_metrics.csv` |
| **Receives** | `tab:leakage` (`table*`; rows (i), (ii), (ii-b), (iii), (iii-sm) plus two derived leakage rows) |
| **Cited at** | §VI-D, sentence 1 |
| **Design** | Identical features, identical model configurations, identical grids across all rows; only the partitioning rule differs. (i) window-level random 80/20 · (ii) within-subject block-wise 80/20, 20 repeats · (ii-b) as (ii) with block-wise fNIRS filtering · (iii) nested LOSO · (iii-sm) as (iii), training set subsampled to the size of (ii). |
| **Derived** | within-block temporal leakage = (i) − (ii); subject-identity leakage = (ii) − (iii-sm). Both go in the two rows below the second rule, in pp. |

**Confirms** — both differences are positive and large enough to matter
(≥ 3 pp), and (iii) − (iii-sm) is small, so the leakage estimate is not a
sample-size artifact. This is the contribution claimed in §I, bullet 3, and it
is independent of whether E1 succeeds.

**Null** — (i) ≈ (ii) ≈ (iii). Then permissive protocols are not inflating
accuracy on this dataset, and the calibration contribution is a negative
result: report it, and drop the framing in §I that data-partitioning choices
materially inflate reported accuracy *here* (the cited benchmarking claim about
the literature stands on its own).

**Disconfirms** — (ii) − (iii-sm) is largely explained by (iii) − (iii-sm),
i.e. the "subject-identity leakage" is really a training-set-size effect. The
size-matched row exists to catch exactly this; if it fires, the second leakage
component must be reported as confounded and not as leakage.

**Watch** — (ii) − (ii-b) is an upper bound on the artifact from continuous
0.01 Hz fNIRS filtering coupling adjacent blocks. If it is comparable to the
leakage estimates, the within-subject rows cannot support a leakage claim.

---

## E4 — Component ablation + four alignment controls  *(ablations confirmatory; controls exploratory)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_ablation.py` → `outputs/ablation/fold_metrics.csv` |
| **Receives** | `tab:ablation` (single column; w/o DAA · w/o LSRPF · w/o residual · w/o sparsity, then the four controls) |
| **Cited at** | §VI-E, sentence 1 |
| **Confirmatory family** | the three ablation contrasts, Holm-corrected within the family (§V-E). Controls are exploratory, uncorrected. |
| **Controls (SPEC §3)** | parameter-matched (scorer kept, applied to 5 unshifted copies) · reverse-delay k ∈ {0,−1,−2,−3,−4} · shift-permutation (candidate↔delay randomised per batch) · Mayer-band (extra 0.08–0.12 Hz band-stop on fNIRS) |

**Confirms the alignment reading** — and only then — if the full model exceeds
**all four** controls. §V-D and §VII-A both state this condition in advance.
Report the residual attributable to alignment = full model − strongest control.

**Null** — w/o DAA is within 3 pp of the full model. Then DAA does not
contribute measurably and §VII-D is the write-up: latency is not recoverable at
this granularity from these features, and the informative result is that
2-second window aggregation absorbs it.

**Disconfirms** — the reverse-delay control matches or exceeds the full model.
Reverse delay is physiologically impossible, so a comparable gain identifies the
DAA benefit as an artifact of capacity, mixture variance reduction, or
amplitude structure, not neurovascular alignment. Same conclusion if the
shift-permutation control matches the full model. Say so plainly; do not
reframe DAA as "an effective regulariser" without stating that the
physiological claim failed.

**Also disconfirming** — the Mayer-band control removes most of the gain. Then
the effect is residual systemic vasomotion, which is the failure mode §III-D
and the README both flag as the one that can manufacture this paper's result.

---

## E5 — Fixed vs learned delay  *(exploratory)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_delay.py` → `outputs/delay/fold_metrics.csv` |
| **Receives** | `tab:delay` (fixed 0/2/4/6/8 s, per-fold oracle, learned DAA) and `fig:fixedvslearned` |
| **Cited at** | §VI-F, sentence 1 (Table + Figure both referenced there) |
| **Note** | The oracle row selects the best fixed delay per fold *using that fold's test data*. It is an upper bound on non-adaptive delay compensation, not an achievable model; the caption says so. |

**Confirms** — learned DAA exceeds the best single fixed delay, and the best
fixed delay lies inside the canonical 4–6 s range. The first part is what
"sample-adaptive" buys; the second is a physiological consistency check.

**Null** — learned DAA ≈ best fixed delay. Then the benefit is delay
compensation per se, not adaptivity, and the honest recommendation is the
cheaper fixed-shift model. This directly weakens the DAA novelty claim in §I
and must be stated in §VII, not only in the table.

**Disconfirms** — the 0 s fixed delay is the strongest. That is the synchronous
pairing the paper argues against; report it as the paper's own premise failing
on this dataset.

**Reading limit** — the learned–oracle gap bounds what adaptivity can recover.
If the oracle itself is within 3 pp of the best fixed delay, per-fold delay
heterogeneity is too small to exploit and neither the learned nor the adaptive
framing is supported.

---

## E6 — Within-visit session generalization  *(exploratory)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_session.py` → `outputs/session/rotation_metrics.csv` |
| **Receives** | `tab:session` (three rotations + mean) |
| **Cited at** | §VI-G, sentence 1 |
| **Naming, non-negotiable** | The three sessions were recorded **consecutively inside one ~3.5 h visit** (SPEC §0). This is **within-visit drift**, never "cross-session" or "cross-day". The subsection title, the caption, and §V-F all say so; §VII-E repeats it as a limitation. |

**Confirms** — the drop relative to the all-session model is small and the three
rotations agree. Reported as: performance is stable over the drift interval of
a single visit — and no further.

**Null / disconfirms** — a large drop, or one rotation behaving differently
from the other two. Either indicates a time-varying nuisance (electrode drying,
optode drift, fatigue) that the pooled protocol absorbs. Report it; it bounds
every other result in the paper, since all of them pool sessions.

**Open decision — needs a human.** §V-F does not state whether the session
rotation is run *within* subject or nested inside the LOSO subject split. The
two answers measure different things (drift alone vs drift + subject transfer)
and the table caption currently commits to neither. **Decide before running
E6**, then fix §V-F, the `tab:session` caption, and the §VI-G lead together.

---

## E7 — Robustness to additive noise  *(exploratory)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_noise.py` → `outputs/noise/snr_metrics.csv` |
| **Receives** | `tab:noise` (clean / 20 / 10 / 5 dB × BA, ΔBA, per-subject min, per-subject max) |
| **Cited at** | §VI-H, sentence 1 |
| **Design** | Additive white Gaussian noise, per channel, into the **raw time series**, at **inference only**, no retraining, 20 realisations per fold. Identical realisations across models so the comparison is paired. |

**Confirms** — graceful degradation, and the degradation profile is no worse
than the strongest fusion baseline under identical realisations.

**Null** — all models degrade identically. Then the analysis characterises the
task, not the architecture, and is reported without a claim about DARP-Fusion.

**Disconfirms** — accuracy is unchanged at 5 dB. That is not robustness; it
indicates the model is not using the injected channels' signal at all, and the
noise injection or the SNR definition should be audited before the row is
reported. Also disconfirming: DARP-Fusion degrades faster than the baseline,
which would mean the polynomial branch amplifies noise (products of noisy
factors), a mechanism worth stating explicitly rather than burying.

---

## E8 — Interpretability: retained components and delay profiles  *(exploratory)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_interpret.py` → `outputs/interpret/{gates.csv, retention_matrix.csv, delay_profiles.csv, variance_shares.csv}` |
| **Receives** | `fig:components` (`figure*`) and `fig:delayprofiles` (26 × 5 heatmap) |
| **Cited at** | §VI-I, sentence 1 (both figures referenced there) |
| **Gate criteria** | §V-E: early stopping disabled until τ reaches its 0.1 floor, so all folds report retained components under an identical gate regime. A component counts as retained when its deterministic inference gate is nonzero. |
| **Precondition** | §IV-D: topographies are shown, and interpretability claims made, **only** when the branch-wise variance share ρ_poly is non-negligible. Report ρ_lin, ρ_poly, ρ_res first, then decide. |

The three criteria are already written into §VII-B and are not restated here in
weaker form:

- **Content** — dominant components put their largest EEG mass on θ at frontal
  midline sites and their largest fNIRS mass on PFC HbO, above the mass expected
  from a uniformly drawn projection vector.
- **Necessity** — zeroing the dominant components at test time costs more BA
  than the fold-to-fold SD.
- **Specificity** — the retention pattern is stable across folds and seeds and
  is *not* reproduced by a label-permuted refit.

**Confirms** — all three met. Report as met, with the numbers.

**Null** — ρ_poly is negligible, or the gates fail to concentrate. Then LSRPF
delivered parameter efficiency and component-level sparsity without supporting
a physiological reading. §VII-B already contains that sentence. Distributed
loading across bands and regions is **not** evidence for a distributed workload
signature — it is equally consistent with the gates failing to concentrate.

**Disconfirms** — dominant components load on low γ at temporal or peripheral
electrodes (residual myogenic artifact), or the label-permuted refit reproduces
a comparable structure, or component ablation leaves accuracy intact.

**Delay profiles** — per-subject modal delay is tested against a binomial null
of p₀ = 0.4, because two of the five candidates (4 s, 6 s) already lie inside
the physiologically expected range and uniform attention places 40 % of its mass
there by construction. Agreement with the canonical peak is claimed only if that
test rejects. Resolution is 2 s, so the test is *consistency with*, never
*recovery of*, the canonical latency. Report the count of flat or bimodal
profiles either way.

---

## E9 — Cross-device transfer probe  *(exploratory feasibility, not a generalization claim)*

| | |
|---|---|
| **Produces** | `src/darp/experiments/run_device.py` → `outputs/device/transfer_metrics.csv` |
| **Receives** | `tab:device` (within-Shin ROI reference · zero-shot · few-shot n = 1 · few-shot n = 3 · device-specific upper bound) |
| **Cited at** | §VI-J, sentence 1 |
| **Design** | Shared ROI vocabulary {prefrontal, central/motor, parietal, occipital} (§III-E); the transferred model is a **separate** DARP-Fusion instance trained on Shin 2018 in the ROI feature space, so the reference row measures the cost of the ROI reduction alone. Few-shot blocks: uniform at random per target subject, stratified by condition, excluded from that subject's test set, 20 draws. |

**Confirms** — zero-shot above chance, and few-shot closing a meaningful share
of the gap to the device-specific bound. Reported as a feasibility indication,
in those words.

**Null** — zero-shot at chance and few-shot n = 3 still far from the bound.
Report it. The ROI correspondence is approximate by construction and the
subsection is framed as a probe precisely so that this outcome is publishable
as-is.

**Disconfirms** — the within-Shin ROI-space reference is itself at chance. Then
the ROI representation destroys the signal and the transfer numbers carry no
information about device transfer at all; report the reference row and stop.

**BLOCKER — needs a human before this experiment can be written up.** §III-E
carries an explicit *Specification required* paragraph: the second device's
channel count, source–detector separation, wavelengths, sampling rate, cortical
coverage, cohort size, and ethics approval are **not stated anywhere in the
manuscript**. SPEC §5 records a partial recovery (Huichuang NirScan, 90-channel
fNIRS at 11 Hz, EEG at 256 Hz) from `../NexusNet/README.md`, flagged there as
unconfirmed — and that same README describes the **Shin 2017** dataset, so it is
not a trustworthy source for this project. The first `[SLOT:` in §VI-J is that
specification. Do not fill `tab:device` until it comes from the actual
recordings.

---

## Figures

| Figure | Producer | File to generate | Referenced from |
|---|---|---|---|
| `fig:arch` | hand-drawn from §IV-B…§IV-E | `figures/darpfusion_architecture.pdf` | §IV-A |
| `fig:persubject` | E1 | `figures/darpfusion_per_subject_ba.pdf` | §VI-B |
| `fig:fixedvslearned` | E5 | `figures/darpfusion_fixed_vs_learned.pdf` | §VI-F |
| `fig:components` | E8 | `figures/darpfusion_retained_components.pdf` | §VI-I |
| `fig:delayprofiles` | E8 | `figures/darpfusion_delay_profiles.pdf` | §VI-I |

Each is currently a framed `\figslot` box at the intended size, with the
`\includegraphics` line present but commented out directly above it. Replace the
`\figslot` line with the `\includegraphics` line; do not delete the comment
until the file exists.

> ⚠️ **Do not source artwork from `../SpatialPolyConv/figures/`.** That
> directory holds 45 files from an unrelated snow-coverage remote-sensing
> paper, several under generic names (`fig_architecture.pdf`,
> `Fig5_parameter_composition.pdf`) that would drop into an `\includegraphics`
> here without any error. `main.tex` deliberately sets **no** `\graphicspath`
> for this reason, and the preamble comment says so. Every figure in this paper
> is regenerated from Shin 2018 runs.

---

## Checklist

Tick only when the number is in the file, not when the run finished.

**Infrastructure**

- [ ] Shin 2018 downloaded and checksummed (`scripts/fetch_shin2018.sh`)
- [ ] `pytest tests/` green, including the pool-after-product regression test
- [ ] Parameter counts asserted against SPEC §1 (109,451 at R = 8 / 114,083 at R = 32)
- [ ] `bash scripts/check_floats.sh` exits 0
- [ ] `pdflatex` clean: 0 errors, 0 undefined references, 0 overfull boxes

**Experiments → destinations**

- [ ] E0 → §VI-A prose slots
- [ ] E1 → `tab:main` + `fig:persubject` + §VI-B slots
- [ ] E2 → `tab:secondary` + §VI-C slots
- [ ] E3 → `tab:leakage` + §VI-D slots
- [ ] E4 → `tab:ablation` + §VI-E slots
- [ ] E5 → `tab:delay` + `fig:fixedvslearned` + §VI-F slots
- [ ] E6 → `tab:session` + §VI-G slots *(subject-split convention decided first)*
- [ ] E7 → `tab:noise` + §VI-H slots
- [ ] E8 → `fig:components` + `fig:delayprofiles` + §VI-I slots
- [ ] E9 → `tab:device` + §VI-J slots *(second device specified first)*

**Per table, before it is considered filled**

- [ ] every `--.--` replaced
- [ ] width re-tested with the real values — natural width ≤ `\columnwidth`
      (252.0 pt) or ≤ `\textwidth` (516.0 pt) for a `table*`
- [ ] caption still describes what the table now contains
- [ ] best value bolded in `tab:main` only after the winner is known

**Per figure**

- [ ] generated from a Shin 2018 run, not copied from another project
- [ ] `\figslot` replaced by `\includegraphics`
- [ ] readable at print size in greyscale
- [ ] caption states what a reader should look at, not what the authors concluded

**Write-up**

- [ ] every pre-registered null/disconfirming outcome that occurred is reported
      as such, in the subsection where the experiment lives
- [ ] no claim in the Discussion rests on an exploratory analysis alone (§V-E)
- [ ] `grep -c '\[SLOT' ../final_paper/main.tex` returns 0
- [ ] `grep -n 'TODO' ../final_paper/main.tex` returns nothing
- [ ] no citation added that has not been personally verified to exist — the
      bibliography was rebuilt after eight fabricated references were removed
- [ ] page count and float placement checked in the final build
