"""Performance metrics (paper Sec. V-E).

The primary test set is exactly balanced (9 blocks per class per subject), so
balanced accuracy coincides numerically with raw accuracy and chance is 50.0 %.
Per-fold BA is quantised in steps of ``1 / 18 = 5.56`` percentage points, which
is why the statistical tests use Pratt tie handling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.darp.constants import CHANCE_LEVEL

__all__ = [
    "FoldMetrics",
    "balanced_accuracy",
    "macro_f1",
    "pooled_auc",
    "bootstrap_ci",
    "per_subject_distribution",
    "evaluate_fold",
    "summarise",
]


@dataclass(frozen=True)
class FoldMetrics:
    """Metrics for one held-out subject.

    Attributes
    ----------
    subject : int
        Held-out subject identifier.
    ba : float
        Balanced accuracy in percent.
    macro_f1 : float
        Macro-averaged F1 in percent.
    n_blocks : int
        Number of evaluated blocks.
    """

    subject: int
    ba: float
    macro_f1: float
    n_blocks: int


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Balanced accuracy in percent.

    Parameters
    ----------
    y_true, y_pred : sequence of int
        True and predicted labels.

    Returns
    -------
    float
        Balanced accuracy scaled to ``[0, 100]``.
    """
    return 100.0 * float(balanced_accuracy_score(np.asarray(y_true), np.asarray(y_pred)))


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Macro-averaged F1 in percent."""
    return 100.0 * float(
        f1_score(np.asarray(y_true), np.asarray(y_pred), average="macro", zero_division=0)
    )


def pooled_auc(y_true: Sequence[int], scores: np.ndarray) -> float:
    """AUC on pooled block-level decision scores.

    Parameters
    ----------
    y_true : sequence of int
        True labels of all pooled blocks.
    scores : numpy.ndarray
        Either ``(n,)`` positive-class scores or ``(n, C)`` class probabilities.

    Returns
    -------
    float
        Area under the ROC curve, or ``nan`` if only one class is present.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if np.unique(y_true).size < 2:
        return float("nan")
    if scores.ndim == 1:
        return float(roc_auc_score(y_true, scores))
    if scores.shape[1] == 2:
        return float(roc_auc_score(y_true, scores[:, 1]))
    return float(roc_auc_score(y_true, scores, multi_class="ovr", average="macro"))


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    bias_corrected: bool = True,
) -> Tuple[float, float]:
    """Bootstrap confidence interval for a mean over subjects.

    Parameters
    ----------
    values : sequence of float
        Per-subject values, length ``n``.
    n_boot : int, optional
        Number of bootstrap resamples.
    alpha : float, optional
        Two-sided significance level.
    seed : int, optional
        Seed.
    bias_corrected : bool, optional
        Apply the bias-correction (BC) adjustment of the percentile interval.

    Returns
    -------
    tuple of float
        Lower and upper bound.
    """
    from scipy.stats import norm

    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    stats = values[draws].mean(axis=1)
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    if bias_corrected:
        prop = float(np.mean(stats < values.mean()))
        prop = min(max(prop, 1.0 / n_boot), 1.0 - 1.0 / n_boot)
        z0 = norm.ppf(prop)
        lo_q = float(norm.cdf(2 * z0 + norm.ppf(alpha / 2.0)))
        hi_q = float(norm.cdf(2 * z0 + norm.ppf(1.0 - alpha / 2.0)))
    return (float(np.quantile(stats, lo_q)), float(np.quantile(stats, hi_q)))


def per_subject_distribution(fold_metrics: Sequence[FoldMetrics]) -> Dict[str, np.ndarray]:
    """Per-subject BA distribution and the count at or below chance.

    Cross-subject BCI performance is often bimodal, so a mean alone cannot
    distinguish a uniformly moderate model from one that succeeds on a subset of
    subjects and fails at chance on the rest.

    Parameters
    ----------
    fold_metrics : sequence of FoldMetrics
        One entry per outer fold.

    Returns
    -------
    dict
        ``'subjects'``, ``'ba'``, and ``'n_at_or_below_chance'``.
    """
    subjects = np.array([m.subject for m in fold_metrics])
    ba = np.array([m.ba for m in fold_metrics], dtype=float)
    return {
        "subjects": subjects,
        "ba": ba,
        "n_at_or_below_chance": np.array(int((ba <= CHANCE_LEVEL).sum())),
    }


def evaluate_fold(
    subject: int, y_true: Sequence[int], y_pred: Sequence[int]
) -> FoldMetrics:
    """Compute :class:`FoldMetrics` for one held-out subject."""
    y_true = np.asarray(y_true)
    return FoldMetrics(
        subject=int(subject),
        ba=balanced_accuracy(y_true, y_pred),
        macro_f1=macro_f1(y_true, y_pred),
        n_blocks=int(y_true.size),
    )


def summarise(
    fold_metrics: Sequence[FoldMetrics],
    pooled_y: Optional[Sequence[int]] = None,
    pooled_scores: Optional[np.ndarray] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """Aggregate fold metrics into the reported summary row.

    Parameters
    ----------
    fold_metrics : sequence of FoldMetrics
        One entry per outer fold.
    pooled_y : sequence of int, optional
        Pooled block labels, for AUC.
    pooled_scores : numpy.ndarray, optional
        Pooled block scores, for AUC.
    seed : int, optional
        Seed for the bootstrap.

    Returns
    -------
    dict of str to float
        Mean and between-subject SD of BA and macro-F1, the 95 % bootstrap
        interval on mean BA, and the pooled AUC when scores are supplied.
    """
    ba = np.array([m.ba for m in fold_metrics], dtype=float)
    f1 = np.array([m.macro_f1 for m in fold_metrics], dtype=float)
    lo, hi = bootstrap_ci(ba, seed=seed)
    out = {
        "n_folds": float(ba.size),
        "ba_mean": float(ba.mean()),
        "ba_sd": float(ba.std(ddof=1)) if ba.size > 1 else float("nan"),
        "ba_ci_lo": lo,
        "ba_ci_hi": hi,
        "macro_f1_mean": float(f1.mean()),
        "macro_f1_sd": float(f1.std(ddof=1)) if f1.size > 1 else float("nan"),
    }
    if pooled_y is not None and pooled_scores is not None:
        out["auc"] = pooled_auc(pooled_y, pooled_scores)
    return out
