"""Statistical analysis of fold-level results (paper Sec. V-E; SPEC Sec. 3).

Two rules are enforced structurally rather than by convention.

* The unit of analysis is the outer fold, ``n = 26``. The three seed runs are
  averaged **within each fold before any test**, so a model contributes 26
  values per metric and never 78. :func:`average_seeds_within_fold` is the only
  supported way to collapse the seed axis, and every test records the ``n`` it
  actually used.
* Ties are handled by Pratt's method rather than discarded, because per-fold BA
  is quantised in steps of 5.56 pp and discarding zeros both loses information
  and inflates the apparent effect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from src.darp.constants import N_OUTER_FOLDS, N_PERMUTATIONS, SEEDS

__all__ = [
    "average_seeds_within_fold",
    "friedman_omnibus",
    "wilcoxon_pratt",
    "holm_adjust",
    "holm_wilcoxon_vs_control",
    "rank_biserial",
    "rank_biserial_ci",
    "subject_level_permutation_test",
    "PairwiseResult",
    "PosthocResult",
    "PermutationResult",
]


def average_seeds_within_fold(scores: np.ndarray, seed_axis: int = -2) -> np.ndarray:
    """Collapse the seed axis by averaging, before any statistical test.

    Parameters
    ----------
    scores : numpy.ndarray
        Array with a seed axis and a fold axis, e.g. ``(n_models, n_seeds, n_folds)``
        or ``(n_seeds, n_folds)``.
    seed_axis : int, optional
        Position of the seed axis; defaults to the second-to-last.

    Returns
    -------
    numpy.ndarray
        ``scores`` with the seed axis removed.

    Raises
    ------
    ValueError
        If the seed axis does not have one entry per configured seed.
    """
    scores = np.asarray(scores, dtype=float)
    n_seeds = scores.shape[seed_axis]
    if n_seeds != len(SEEDS):
        raise ValueError(
            f"expected {len(SEEDS)} seeds on axis {seed_axis}, found {n_seeds}; "
            "seeds must be averaged within fold, not pooled as independent observations"
        )
    return scores.mean(axis=seed_axis)


def _as_fold_matrix(scores: np.ndarray, expect_folds: Optional[int]) -> np.ndarray:
    """Coerce ``(n_models, n_seeds, n_folds)`` or ``(n_models, n_folds)`` to 2-D."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 3:
        scores = average_seeds_within_fold(scores, seed_axis=1)
    if scores.ndim != 2:
        raise ValueError(f"expected a 2-D or 3-D score array, got shape {scores.shape}")
    if expect_folds is not None and scores.shape[1] != expect_folds:
        raise ValueError(
            f"expected {expect_folds} folds as the unit of analysis, got {scores.shape[1]}"
        )
    return scores


@dataclass(frozen=True)
class PairwiseResult:
    """One post-hoc comparison against the control classifier.

    Attributes
    ----------
    name : str
        Competitor name.
    statistic : float
        Wilcoxon signed-rank statistic.
    p_raw : float
        Uncorrected two-sided p-value.
    p_holm : float
        Holm-adjusted p-value.
    reject : bool
        Whether the Holm-adjusted p-value is below ``alpha``.
    n_zeros : int
        Number of tied fold pairs, retained under Pratt's method.
    effect : float
        Matched-pairs rank-biserial correlation.
    effect_ci : tuple of float
        Bootstrap 95 % interval on ``effect``.
    mean_difference : float
        Control minus competitor, in the metric's own units.
    """

    name: str
    statistic: float
    p_raw: float
    p_holm: float
    reject: bool
    n_zeros: int
    effect: float
    effect_ci: Tuple[float, float]
    mean_difference: float


@dataclass(frozen=True)
class PosthocResult:
    """Friedman omnibus plus Holm-corrected post-hoc comparisons.

    Attributes
    ----------
    control : str
        Name of the control classifier.
    n_folds : int
        Unit of analysis actually used. Must be 26, not 78.
    friedman_statistic, friedman_p : float
        Omnibus test.
    omnibus_rejected : bool
        Whether the omnibus rejected at ``alpha``.
    comparisons : list of PairwiseResult
        One entry per competitor.
    """

    control: str
    n_folds: int
    friedman_statistic: float
    friedman_p: float
    omnibus_rejected: bool
    comparisons: List[PairwiseResult] = field(default_factory=list)


@dataclass(frozen=True)
class PermutationResult:
    """Subject-level permutation test on paired per-fold scores.

    Attributes
    ----------
    observed : float
        Observed mean difference (control minus competitor).
    p_value : float
        Two-sided p-value, add-one corrected.
    n_permutations : int
        Number of label permutations drawn.
    n_folds : int
        Number of paired observations.
    """

    observed: float
    p_value: float
    n_permutations: int
    n_folds: int


def friedman_omnibus(scores: np.ndarray, expect_folds: Optional[int] = None) -> Tuple[float, float]:
    """Friedman test over models x folds.

    Parameters
    ----------
    scores : numpy.ndarray
        ``(n_models, n_folds)`` or ``(n_models, n_seeds, n_folds)``.
    expect_folds : int, optional
        Assert the number of folds.

    Returns
    -------
    tuple of float
        Statistic and p-value.
    """
    mat = _as_fold_matrix(scores, expect_folds)
    if mat.shape[0] < 3:
        raise ValueError("Friedman requires at least three models")
    stat, p = friedmanchisquare(*[row for row in mat])
    return float(stat), float(p)


def wilcoxon_pratt(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, int]:
    """Two-sided Wilcoxon signed-rank test with Pratt tie handling.

    Parameters
    ----------
    x, y : sequence of float
        Paired observations.

    Returns
    -------
    statistic : float
    p_value : float
    n_zeros : int
        Number of exact ties, which Pratt retains and the scipy default discards.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_zeros = int(np.sum(x == y))
    if np.all(x == y):
        return 0.0, 1.0, n_zeros
    stat, p = wilcoxon(x, y, zero_method="pratt", alternative="two-sided", method="approx")
    return float(stat), float(p), n_zeros


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down adjustment of a family of p-values.

    Parameters
    ----------
    p_values : sequence of float
        Raw p-values.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values in the original order, monotone and clipped to 1.
    """
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def rank_biserial(x: Sequence[float], y: Sequence[float], zero_method: str = "pratt") -> float:
    """Matched-pairs rank-biserial correlation.

    Parameters
    ----------
    x, y : sequence of float
        Paired observations; the effect is reported for ``x - y``.
    zero_method : {'pratt', 'wilcox'}, optional
        ``'pratt'`` ranks the zero differences and then drops them from the sums;
        ``'wilcox'`` discards them before ranking.

    Returns
    -------
    float
        Correlation in ``[-1, 1]``.
    """
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if zero_method == "wilcox":
        d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    r_plus = float(ranks[d > 0].sum())
    r_minus = float(ranks[d < 0].sum())
    total = d.size * (d.size + 1) / 2.0
    return (r_plus - r_minus) / total


def rank_biserial_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap interval for :func:`rank_biserial`.

    Parameters
    ----------
    x, y : sequence of float
        Paired observations.
    n_boot : int, optional
        Number of resamples over folds.
    alpha : float, optional
        Two-sided level.
    seed : int, optional
        Seed.

    Returns
    -------
    tuple of float
        Lower and upper bound.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, x.size, size=(n_boot, x.size))
    vals = np.array([rank_biserial(x[d], y[d]) for d in draws])
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def holm_wilcoxon_vs_control(
    scores: np.ndarray,
    names: Sequence[str],
    control: str,
    alpha: float = 0.05,
    expect_folds: Optional[int] = N_OUTER_FOLDS,
    run_omnibus: bool = True,
    seed: int = 0,
) -> PosthocResult:
    """Friedman omnibus followed by Holm-corrected Wilcoxon against a control.

    Parameters
    ----------
    scores : numpy.ndarray
        ``(n_models, n_folds)``, or ``(n_models, n_seeds, n_folds)`` in which case
        the seed axis is averaged first.
    names : sequence of str
        Model names, aligned with the first axis of ``scores``.
    control : str
        Name of the control classifier (DARP-Fusion).
    alpha : float, optional
        Family-wise significance level.
    expect_folds : int, optional
        Assert the unit of analysis; ``None`` disables the check.
    run_omnibus : bool, optional
        Run the Friedman gate. Post-hoc results are still computed when it fails,
        but ``omnibus_rejected`` records the gate.
    seed : int, optional
        Seed for the effect-size bootstrap.

    Returns
    -------
    PosthocResult
        Omnibus and per-competitor results.
    """
    mat = _as_fold_matrix(scores, expect_folds)
    names = list(names)
    if len(names) != mat.shape[0]:
        raise ValueError("names must align with the first axis of scores")
    if control not in names:
        raise ValueError(f"control {control!r} not among {names}")
    ctrl_idx = names.index(control)
    ctrl = mat[ctrl_idx]

    if run_omnibus and mat.shape[0] >= 3:
        stat, p_omni = friedman_omnibus(mat)
    else:
        stat, p_omni = float("nan"), float("nan")

    others = [i for i in range(mat.shape[0]) if i != ctrl_idx]
    raw: List[Tuple[float, float, int]] = [wilcoxon_pratt(ctrl, mat[i]) for i in others]
    p_holm = holm_adjust([r[1] for r in raw])

    comparisons = [
        PairwiseResult(
            name=names[i],
            statistic=raw[j][0],
            p_raw=raw[j][1],
            p_holm=float(p_holm[j]),
            reject=bool(p_holm[j] < alpha),
            n_zeros=raw[j][2],
            effect=rank_biserial(ctrl, mat[i]),
            effect_ci=rank_biserial_ci(ctrl, mat[i], seed=seed),
            mean_difference=float(ctrl.mean() - mat[i].mean()),
        )
        for j, i in enumerate(others)
    ]
    return PosthocResult(
        control=control,
        n_folds=int(mat.shape[1]),
        friedman_statistic=stat,
        friedman_p=p_omni,
        omnibus_rejected=bool(p_omni < alpha) if p_omni == p_omni else False,
        comparisons=comparisons,
    )


def subject_level_permutation_test(
    control: Sequence[float],
    competitor: Sequence[float],
    n_permutations: int = N_PERMUTATIONS,
    seed: int = 0,
) -> PermutationResult:
    """Permutation test on model labels within subject.

    LOSO folds share 24 of 25 training subjects, so signed-rank p-values on
    overlapping partitions have inflated Type I error. The primary inferential
    claim therefore rests on exchanging the two models' scores *within* each
    subject, which requires only that the two models are exchangeable under the
    null for that subject.

    Parameters
    ----------
    control, competitor : sequence of float
        Per-subject scores, paired by subject.
    n_permutations : int, optional
        Number of permutations.
    seed : int, optional
        Seed.

    Returns
    -------
    PermutationResult
        Observed difference and two-sided add-one-corrected p-value.
    """
    a = np.asarray(control, dtype=float)
    b = np.asarray(competitor, dtype=float)
    if a.shape != b.shape:
        raise ValueError("control and competitor must be paired by subject")
    d = a - b
    observed = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_permutations, d.size))
    null = (signs * d).mean(axis=1)
    p = (1.0 + float(np.sum(np.abs(null) >= abs(observed)))) / (n_permutations + 1.0)
    return PermutationResult(observed, p, n_permutations, int(d.size))


def summarise_posthoc(result: PosthocResult) -> Dict[str, object]:
    """Flatten a :class:`PosthocResult` into a table-ready dictionary.

    Parameters
    ----------
    result : PosthocResult
        Result to flatten.

    Returns
    -------
    dict
        Nested plain-Python values suitable for serialisation.
    """
    return {
        "control": result.control,
        "n_folds": result.n_folds,
        "friedman_statistic": result.friedman_statistic,
        "friedman_p": result.friedman_p,
        "omnibus_rejected": result.omnibus_rejected,
        "comparisons": [
            {
                "name": c.name,
                "statistic": c.statistic,
                "p_raw": c.p_raw,
                "p_holm": c.p_holm,
                "reject": c.reject,
                "n_zeros": c.n_zeros,
                "effect": c.effect,
                "effect_ci": list(c.effect_ci),
                "mean_difference": c.mean_difference,
            }
            for c in result.comparisons
        ],
    }
