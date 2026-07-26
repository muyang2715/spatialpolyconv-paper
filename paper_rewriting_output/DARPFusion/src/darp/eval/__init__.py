"""Evaluation protocols, metrics, statistics and the shared training loop.

Submodules
----------
protocols
    Nested LOSO and the three-level protocol ladder plus its size-matched variant.
metrics
    BA, macro-F1, pooled AUC, bootstrap CI, per-subject distribution.
stats
    Friedman omnibus, Holm-corrected Wilcoxon with Pratt ties, subject-level
    permutation test, rank-biserial effect size.
trainer
    Tau annealing, inner-fold early stopping, and the fixed-epoch outer refit.
"""

from src.darp.eval.metrics import (
    FoldMetrics,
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
    PairwiseResult,
    PermutationResult,
    PosthocResult,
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

__all__ = [
    "FoldMetrics",
    "OuterFold",
    "PairwiseResult",
    "PermutationResult",
    "PosthocResult",
    "Split",
    "TrainConfig",
    "TrainResult",
    "average_seeds_within_fold",
    "balanced_accuracy",
    "bootstrap_ci",
    "check_no_subject_overlap",
    "evaluate_fold",
    "fit_torch_model",
    "friedman_omnibus",
    "holm_adjust",
    "holm_wilcoxon_vs_control",
    "macro_f1",
    "median_best_epoch",
    "nested_loso",
    "outer_refit",
    "per_subject_distribution",
    "pooled_auc",
    "protocol_ladder",
    "rank_biserial",
    "size_matched_nested_loso",
    "subject_level_permutation_test",
    "summarise",
    "tau_at_epoch",
    "wilcoxon_pratt",
    "window_level_random_split",
    "within_subject_blockwise_splits",
]
