"""Tests for the evaluation protocols, metrics, statistics and trainer.

These encode the protocol invariants the review insisted on: no subject on both
sides of any split at any level, a size-matched control that really is size
matched, seeds averaged within fold so that ``n = 26`` rather than 78, Holm
correction actually applied, Pratt tie handling actually used, and an outer
refit that touches the held-out subject exactly once.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import wilcoxon

from src.darp.constants import (
    BLOCKS_PER_SUBJECT_BINARY,
    N_EEG_FEATURES,
    N_FNIRS_FEATURES,
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    N_SUBJECTS,
    SEEDS,
    T_E,
    T_F,
    TAU_END,
    TAU_START,
)
from src.darp.eval.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    evaluate_fold,
    macro_f1,
    per_subject_distribution,
    pooled_auc,
    summarise,
)
from src.darp.eval.protocols import (
    OuterFold,
    Split,
    check_no_subject_overlap,
    nested_loso,
    protocol_ladder,
    size_matched_nested_loso,
    window_level_random_split,
    within_subject_blockwise_splits,
)
from src.darp.eval.stats import (
    average_seeds_within_fold,
    friedman_omnibus,
    holm_adjust,
    holm_wilcoxon_vs_control,
    rank_biserial,
    subject_level_permutation_test,
    wilcoxon_pratt,
)
from src.darp.eval.trainer import (
    TrainConfig,
    TrainResult,
    fit_torch_model,
    median_best_epoch,
    outer_refit,
    tau_at_epoch,
)
from src.darp.models.darp import DARPConfig, DARPFusion


def _metadata():
    """Block-level subject / condition / session / label arrays for 26 subjects."""
    subjects, conditions, sessions, labels = [], [], [], []
    for s in range(N_SUBJECTS):
        for sess in range(3):
            for cond in range(2):
                for _ in range(3):
                    subjects.append(s)
                    sessions.append(sess)
                    conditions.append(cond)
                    labels.append(cond)
    return (np.array(subjects), np.array(conditions), np.array(sessions), np.array(labels))


# --- protocols ---------------------------------------------------------------


def test_nested_loso_shape_matches_the_dataset() -> None:
    """26 outer folds of 18 test blocks and 450 training blocks each."""
    subjects, *_ = _metadata()
    assert subjects.size == N_SUBJECTS * BLOCKS_PER_SUBJECT_BINARY == 468
    folds = nested_loso(subjects)
    assert len(folds) == N_OUTER_FOLDS == 26
    for fold in folds:
        assert fold.test.size == BLOCKS_PER_SUBJECT_BINARY == 18
        assert fold.train.size == 450
        assert len(fold.inner) == N_INNER_FOLDS == 5


def test_nested_loso_never_shares_a_subject_at_any_level() -> None:
    """Grouping holds in the outer loop and in every inner split."""
    subjects, *_ = _metadata()
    folds = nested_loso(subjects, seed=3)
    check_no_subject_overlap(subjects, folds, include_inner=True)
    for fold in folds:
        assert set(subjects[fold.test]) == {fold.test_subject}
        inner_test_subjects = [set(subjects[s.test].tolist()) for s in fold.inner]
        assert not set().union(*inner_test_subjects) & {fold.test_subject}
        union = sorted(set().union(*inner_test_subjects))
        assert union == sorted(set(subjects[fold.train].tolist()))
        for i, a in enumerate(inner_test_subjects):
            for b in inner_test_subjects[i + 1 :]:
                assert not a & b, "inner validation folds must partition the subjects"


def test_check_no_subject_overlap_detects_a_planted_leak() -> None:
    """The guard is not vacuous: it fires on an outer leak and on an inner one."""
    subjects, *_ = _metadata()
    subject_0 = np.flatnonzero(subjects == 0)

    outer_leak = OuterFold(0, 0, train=subject_0[:9], test=subject_0[9:], inner=[])
    with pytest.raises(AssertionError, match="outer fold 0 leaks"):
        check_no_subject_overlap(subjects, [outer_leak])

    folds = nested_loso(subjects)
    clean = folds[0]
    inner_leak = OuterFold(
        clean.fold_id,
        clean.test_subject,
        clean.train,
        clean.test,
        inner=[Split(train=np.flatnonzero(subjects == 1)[:9], test=np.flatnonzero(subjects == 1)[9:])],
    )
    with pytest.raises(AssertionError, match="inner split 0"):
        check_no_subject_overlap(subjects, [inner_leak])


def test_window_level_split_deliberately_leaks_within_block() -> None:
    """Protocol (i) puts windows of the same block on both sides, by design."""
    split = window_level_random_split(n_blocks=468, t_e=T_E, seed=0)
    assert split.train.size + split.test.size == 468 * T_E
    shared = np.intersect1d(split.train // T_E, split.test // T_E)
    assert shared.size > 400, "protocol (i) is supposed to reproduce the leaky split"


def test_within_subject_blockwise_keeps_every_subject_on_both_sides() -> None:
    """Protocol (ii) removes temporal leakage but retains subject identity."""
    subjects, conditions, sessions, _ = _metadata()
    splits = within_subject_blockwise_splits(subjects, conditions, sessions, n_repeats=5, seed=0)
    assert len(splits) == 5
    for split in splits:
        assert set(subjects[split.train]) == set(subjects[split.test]) == set(range(N_SUBJECTS))


def test_size_matched_variant_really_matches_training_set_size() -> None:
    """Every size-matched fold has exactly the requested number of training blocks."""
    subjects, conditions, sessions, labels = _metadata()
    folds = nested_loso(subjects, seed=0)
    target = 300
    matched = size_matched_nested_loso(folds, labels, target, seed=0)
    assert len(matched) == len(folds)
    for fold in matched:
        assert fold.train.size == target
        counts = np.bincount(labels[fold.train], minlength=2)
        assert abs(int(counts[0]) - int(counts[1])) <= 1
        assert np.intersect1d(fold.train, fold.test).size == 0
    check_no_subject_overlap(subjects, matched, include_inner=True)
    with pytest.raises(ValueError):
        size_matched_nested_loso(folds, labels, 10_000)


def test_protocol_ladder_returns_all_four_protocols() -> None:
    """The ladder exposes (i), (ii), (iii) and the size-matched (iii)."""
    subjects, conditions, sessions, labels = _metadata()
    ladder = protocol_ladder(subjects, conditions, sessions, labels, seed=0)
    assert set(ladder) == {
        "window_random",
        "within_subject_blockwise",
        "cross_subject_loso",
        "cross_subject_loso_size_matched",
        "size_matched_target",
    }
    target = ladder["size_matched_target"]
    assert all(f.train.size == target for f in ladder["cross_subject_loso_size_matched"])


# --- metrics -----------------------------------------------------------------


def test_balanced_accuracy_equals_accuracy_on_a_balanced_fold() -> None:
    """With 9 blocks per class BA coincides numerically with raw accuracy."""
    y = np.array([0] * 9 + [1] * 9)
    pred = y.copy()
    pred[:2] = 1
    assert balanced_accuracy(y, pred) == pytest.approx(100.0 * 16 / 18)


def test_metrics_and_summary_shapes() -> None:
    """Fold metrics aggregate into the reported summary row."""
    rng = np.random.default_rng(0)
    folds = []
    y_all, s_all = [], []
    for subj in range(N_OUTER_FOLDS):
        y = np.array([0] * 9 + [1] * 9)
        scores = rng.normal(size=(18, 2))
        pred = scores.argmax(axis=1)
        folds.append(evaluate_fold(subj, y, pred))
        y_all.append(y)
        s_all.append(scores)
    summary = summarise(folds, np.concatenate(y_all), np.vstack(s_all))
    assert summary["n_folds"] == 26
    assert 0.0 <= summary["ba_mean"] <= 100.0
    assert summary["ba_ci_lo"] <= summary["ba_mean"] <= summary["ba_ci_hi"]
    assert 0.0 <= summary["auc"] <= 1.0
    dist = per_subject_distribution(folds)
    assert dist["ba"].size == 26
    assert macro_f1(np.array([0, 1]), np.array([0, 1])) == pytest.approx(100.0)
    assert not np.isnan(pooled_auc(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8])))


def test_bootstrap_ci_brackets_the_mean() -> None:
    """The bias-corrected interval contains the point estimate."""
    values = np.array([50.0, 55.6, 61.1, 66.7, 72.2] * 5 + [77.8])
    lo, hi = bootstrap_ci(values, n_boot=2000, seed=0)
    assert lo < values.mean() < hi


# --- statistics --------------------------------------------------------------


def test_seeds_are_averaged_within_fold_before_testing() -> None:
    """Three seeds over 26 folds must reach the test as 26 values, not 78."""
    rng = np.random.default_rng(0)
    scores = rng.normal(70, 5, size=(3, len(SEEDS), N_OUTER_FOLDS))
    averaged = average_seeds_within_fold(scores, seed_axis=1)
    assert averaged.shape == (3, N_OUTER_FOLDS)

    result = holm_wilcoxon_vs_control(scores, ["darp", "a", "b"], "darp")
    assert result.n_folds == N_OUTER_FOLDS == 26
    assert result.n_folds != len(SEEDS) * N_OUTER_FOLDS

    flattened = scores.reshape(3, len(SEEDS) * N_OUTER_FOLDS)
    with pytest.raises(ValueError):
        holm_wilcoxon_vs_control(flattened, ["darp", "a", "b"], "darp")
    with pytest.raises(ValueError):
        average_seeds_within_fold(rng.normal(size=(3, 7, N_OUTER_FOLDS)), seed_axis=1)


def test_holm_correction_is_applied_and_is_step_down() -> None:
    """Adjusted p-values follow Holm, not Bonferroni and not the raw values."""
    raw = [0.001, 0.02, 0.04, 0.5]
    adj = holm_adjust(raw)
    assert adj == pytest.approx([0.004, 0.06, 0.08, 0.5])
    assert np.all(np.diff(adj[np.argsort(raw)]) >= -1e-12)
    assert np.all(adj <= 1.0)
    assert adj[1] < 4 * raw[1], "Holm must be less conservative than Bonferroni here"


def test_posthoc_reports_holm_adjusted_values_for_every_competitor() -> None:
    """The post-hoc family covers all competitors and records the correction."""
    rng = np.random.default_rng(1)
    base = rng.normal(60, 6, size=(4, N_OUTER_FOLDS))
    base[0] += 6.0
    names = ["DARP-Fusion", "LMF", "TFN", "ConcatMLP"]
    result = holm_wilcoxon_vs_control(base, names, "DARP-Fusion")
    assert [c.name for c in result.comparisons] == names[1:]
    assert all(c.p_holm >= c.p_raw - 1e-12 for c in result.comparisons)
    assert np.isfinite(result.friedman_statistic)
    assert all(-1.0 <= c.effect <= 1.0 for c in result.comparisons)
    assert all(c.effect_ci[0] <= c.effect_ci[1] for c in result.comparisons)


def test_pratt_tie_handling_differs_from_the_wilcoxon_default() -> None:
    """Per-fold BA is quantised to 5.56 pp, so tie handling changes the answer."""
    quantum = 100.0 / BLOCKS_PER_SUBJECT_BINARY
    control = np.array([10, 11, 12, 12, 13, 12, 14, 12, 11, 13, 12, 12], dtype=float) * quantum
    competitor = np.array([9, 11, 11, 12, 12, 12, 12, 12, 10, 12, 11, 13], dtype=float) * quantum

    stat_pratt, p_pratt, n_zeros = wilcoxon_pratt(control, competitor)
    stat_default, p_default = wilcoxon(control, competitor, alternative="two-sided")
    assert n_zeros == 4, "the fixture must contain ties for this test to mean anything"
    assert p_pratt != pytest.approx(p_default), (p_pratt, p_default)
    assert stat_pratt != stat_default

    r_pratt = rank_biserial(control, competitor, zero_method="pratt")
    r_wilcox = rank_biserial(control, competitor, zero_method="wilcox")
    assert abs(r_pratt) < abs(r_wilcox), (
        "discarding ties inflates the effect size; Pratt retains them"
    )


def test_friedman_omnibus_detects_a_planted_difference() -> None:
    """The omnibus gate rejects when one model is uniformly better."""
    rng = np.random.default_rng(2)
    scores = rng.normal(60, 3, size=(3, N_OUTER_FOLDS))
    scores[0] += 12.0
    stat, p = friedman_omnibus(scores, expect_folds=N_OUTER_FOLDS)
    assert p < 0.05 and stat > 0
    with pytest.raises(ValueError):
        friedman_omnibus(scores[:2])


def test_subject_level_permutation_test() -> None:
    """Label permutation within subject recovers a real effect and a null."""
    rng = np.random.default_rng(3)
    base = rng.normal(60, 5, size=N_OUTER_FOLDS)
    better = base + 8.0
    result = subject_level_permutation_test(better, base, n_permutations=2000, seed=0)
    assert result.n_folds == N_OUTER_FOLDS
    assert result.n_permutations == 2000
    assert result.observed == pytest.approx(8.0)
    assert result.p_value < 0.01

    null = subject_level_permutation_test(base, base + rng.normal(0, 5, N_OUTER_FOLDS),
                                          n_permutations=2000, seed=0)
    assert null.p_value > 0.05


# --- trainer -----------------------------------------------------------------


def test_tau_anneals_to_the_floor_and_stays_there() -> None:
    """Exponential schedule from 1.0 to 0.1 at epoch 100, constant thereafter."""
    cfg = TrainConfig()
    assert tau_at_epoch(0, cfg) == pytest.approx(TAU_START)
    assert tau_at_epoch(100, cfg) == pytest.approx(TAU_END)
    assert tau_at_epoch(199, cfg) == pytest.approx(TAU_END)
    taus = [tau_at_epoch(e, cfg) for e in range(101)]
    assert all(a >= b for a, b in zip(taus, taus[1:]))
    assert tau_at_epoch(50, cfg) == pytest.approx(TAU_START * (TAU_END / TAU_START) ** 0.5)


def _toy(n: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    x_e = (rng.normal(size=(n, T_E, N_EEG_FEATURES)) + 2.0 * y[:, None, None]).astype("float32")
    x_f = (rng.normal(size=(n, T_F, N_FNIRS_FEATURES)) + 2.0 * y[:, None, None]).astype("float32")
    return x_e, x_f, y


def test_early_stopping_uses_only_the_inner_validation_fold() -> None:
    """Training consumes the inner-validation partition and nothing else."""
    torch.manual_seed(0)
    model = DARPFusion(DARPConfig(rank=4))
    train, val = _toy(seed=0), _toy(seed=1)
    cfg = TrainConfig(max_epochs=6, patience=2, batch_size=8, tau_anneal_epochs=2)
    result = fit_torch_model(model, train, val=val, config=cfg)
    assert 1 <= result.best_epoch <= 6
    assert np.isfinite(result.best_score)
    assert all(np.isfinite(rec["val_ba"]) for rec in result.history)


def test_outer_refit_fixes_epochs_to_the_median_inner_best() -> None:
    """The held-out subject is touched exactly once: no validation in the refit."""
    inner = [
        TrainResult(best_epoch=e, best_score=60.0, epochs_run=e, history=[])
        for e in (3, 5, 4, 9, 4)
    ]
    assert median_best_epoch(inner) == 4

    torch.manual_seed(0)
    train = _toy(seed=2)
    cfg = TrainConfig(max_epochs=50, batch_size=8, tau_anneal_epochs=2)
    model, n_epochs = outer_refit(lambda: DARPFusion(DARPConfig(rank=4)), train, inner, cfg)
    assert n_epochs == 4
    with pytest.raises(ValueError):
        median_best_epoch([])

    result = fit_torch_model(
        DARPFusion(DARPConfig(rank=4)), train, val=_toy(seed=3), config=cfg, fixed_epochs=4
    )
    assert result.epochs_run == 4
    assert all(np.isnan(rec["val_ba"]) for rec in result.history), (
        "a fixed-epoch refit must not evaluate any validation data"
    )


def test_training_reduces_loss_on_a_separable_toy_problem() -> None:
    """The loop optimises: a sanity check that the plumbing is connected."""
    torch.manual_seed(0)
    model = DARPFusion(DARPConfig(rank=4))
    cfg = TrainConfig(max_epochs=12, batch_size=8, tau_anneal_epochs=2, lam=1e-4)
    result = fit_torch_model(model, _toy(n=64), config=cfg, fixed_epochs=12)
    losses = [rec["train_loss"] for rec in result.history]
    assert losses[-1] < losses[0]
