"""Cross-validation protocols (paper Sec. V-A, V-B; SPEC Sec. 3).

Everything here operates on integer index arrays over blocks, so the protocols
are independent of how blocks are loaded. The only invariant that matters is
that no subject ever contributes blocks to both sides of a split -- at the outer
level *and* at the inner level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.darp.constants import N_INNER_FOLDS, T_E

__all__ = [
    "Split",
    "OuterFold",
    "nested_loso",
    "window_level_random_split",
    "within_subject_blockwise_splits",
    "size_matched_nested_loso",
    "protocol_ladder",
    "check_no_subject_overlap",
]


@dataclass(frozen=True)
class Split:
    """A single train/test index pair over blocks.

    Attributes
    ----------
    train : numpy.ndarray
        Block indices used for fitting.
    test : numpy.ndarray
        Block indices used for evaluation.
    """

    train: np.ndarray
    test: np.ndarray

    def __post_init__(self) -> None:
        if np.intersect1d(self.train, self.test).size:
            raise ValueError("train and test index sets overlap")


@dataclass(frozen=True)
class OuterFold:
    """One outer LOSO fold together with its inner subject-grouped folds.

    Attributes
    ----------
    fold_id : int
        Position of the fold in the outer loop.
    test_subject : int
        Identifier of the held-out subject.
    train : numpy.ndarray
        Block indices of the 25 training subjects.
    test : numpy.ndarray
        All blocks of the held-out subject.
    inner : list of Split
        Subject-grouped inner folds, indexed into the same global block space.
    """

    fold_id: int
    test_subject: int
    train: np.ndarray
    test: np.ndarray
    inner: List[Split]


def _grouped_kfold(groups: np.ndarray, n_folds: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Partition unique group labels into ``n_folds`` balanced, shuffled buckets."""
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    return [np.asarray(part) for part in np.array_split(uniq, n_folds)]


def nested_loso(
    subjects: Sequence[int],
    n_inner: int = N_INNER_FOLDS,
    seed: int = 0,
) -> List[OuterFold]:
    """Nested leave-one-subject-out: 26 outer folds, subject-grouped 5-fold inner.

    Parameters
    ----------
    subjects : sequence of int
        Subject identifier of every block, length ``n_blocks``.
    n_inner : int, optional
        Number of inner folds over the 25 training subjects. An inner LOSO would
        need 5,850 selection fits at essentially the same selection variance.
    seed : int, optional
        Seed for the inner-fold subject shuffle.

    Returns
    -------
    list of OuterFold
        One entry per subject, in ascending subject order.
    """
    subjects = np.asarray(subjects)
    rng = np.random.default_rng(seed)
    folds: List[OuterFold] = []
    for fold_id, subj in enumerate(np.unique(subjects)):
        test = np.flatnonzero(subjects == subj)
        train = np.flatnonzero(subjects != subj)
        buckets = _grouped_kfold(subjects[train], n_inner, rng)
        inner = [
            Split(
                train=train[~np.isin(subjects[train], bucket)],
                test=train[np.isin(subjects[train], bucket)],
            )
            for bucket in buckets
        ]
        folds.append(OuterFold(fold_id, int(subj), train, test, inner))
    return folds


def window_level_random_split(
    n_blocks: int,
    t_e: int = T_E,
    test_frac: float = 0.2,
    seed: int = 0,
) -> Split:
    """Protocol (i): pool all 2 s windows across subjects and split at random.

    Windows from the same block land in both partitions. This reproduces the
    permissive protocol criticised in the introduction and exists only to
    quantify the leakage it creates.

    Parameters
    ----------
    n_blocks : int
        Number of blocks.
    t_e : int, optional
        Windows per block.
    test_frac : float, optional
        Fraction of windows held out.
    seed : int, optional
        Seed.

    Returns
    -------
    Split
        Indices into the flattened ``n_blocks * t_e`` window space; window ``i``
        belongs to block ``i // t_e``.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_blocks * t_e)
    n_test = int(round(test_frac * idx.size))
    return Split(train=np.sort(idx[n_test:]), test=np.sort(idx[:n_test]))


def within_subject_blockwise_splits(
    subjects: Sequence[int],
    conditions: Sequence[int],
    sessions: Sequence[int],
    n_repeats: int = 20,
    test_frac: float = 0.2,
    seed: int = 0,
) -> List[Split]:
    """Protocol (ii): whole-block 80/20 within each subject, stratified, repeated.

    Removes within-block temporal leakage but retains subject identity, so
    ``(i) - (ii)`` isolates temporal leakage and ``(ii) - (iii)`` isolates
    subject-identity leakage.

    Parameters
    ----------
    subjects, conditions, sessions : sequence of int
        Per-block subject, condition and session labels.
    n_repeats : int, optional
        Number of random partitions to average over.
    test_frac : float, optional
        Held-out fraction within each subject.
    seed : int, optional
        Seed.

    Returns
    -------
    list of Split
        One split per repeat, pooled over all subjects.
    """
    subjects = np.asarray(subjects)
    conditions = np.asarray(conditions)
    sessions = np.asarray(sessions)
    rng = np.random.default_rng(seed)
    splits: List[Split] = []
    for _ in range(n_repeats):
        test_parts: List[np.ndarray] = []
        for subj in np.unique(subjects):
            for cond in np.unique(conditions):
                for sess in np.unique(sessions):
                    cell = np.flatnonzero(
                        (subjects == subj) & (conditions == cond) & (sessions == sess)
                    )
                    if cell.size == 0:
                        continue
                    n_test = max(1, int(round(test_frac * cell.size)))
                    test_parts.append(rng.permutation(cell)[:n_test])
        test = np.sort(np.concatenate(test_parts))
        train = np.setdiff1d(np.arange(subjects.size), test)
        splits.append(Split(train=train, test=test))
    return splits


def size_matched_nested_loso(
    folds: Sequence[OuterFold],
    labels: Sequence[int],
    target_train_size: int,
    seed: int = 0,
) -> List[OuterFold]:
    """Size-matched variant of protocol (iii).

    Subsamples each outer training set to exactly ``target_train_size`` blocks,
    stratified by class, so that a leakage estimate is not confounded with
    training-set size. Inner folds are recomputed as the restriction of the
    original inner folds to the retained blocks, which preserves subject
    grouping by construction.

    Parameters
    ----------
    folds : sequence of OuterFold
        Folds produced by :func:`nested_loso`.
    labels : sequence of int
        Class label of every block.
    target_train_size : int
        Number of training blocks to retain per outer fold.
    seed : int, optional
        Seed.

    Returns
    -------
    list of OuterFold
        Folds whose training sets all have size ``target_train_size``.

    Raises
    ------
    ValueError
        If any fold has fewer training blocks than requested.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    out: List[OuterFold] = []
    for fold in folds:
        if fold.train.size < target_train_size:
            raise ValueError(
                f"fold {fold.fold_id} has {fold.train.size} training blocks, "
                f"cannot match a target of {target_train_size}"
            )
        classes = np.unique(labels[fold.train])
        quotas = _stratified_quotas(labels[fold.train], classes, target_train_size)
        keep_parts = [
            rng.permutation(fold.train[labels[fold.train] == c])[: quotas[int(c)]]
            for c in classes
        ]
        keep = np.sort(np.concatenate(keep_parts))
        inner = [
            Split(
                train=np.intersect1d(split.train, keep),
                test=np.intersect1d(split.test, keep),
            )
            for split in fold.inner
        ]
        out.append(OuterFold(fold.fold_id, fold.test_subject, keep, fold.test, inner))
    return out


def _stratified_quotas(
    labels: np.ndarray, classes: np.ndarray, total: int
) -> Dict[int, int]:
    """Largest-remainder allocation of ``total`` samples across ``classes``."""
    counts = np.array([(labels == c).sum() for c in classes], dtype=float)
    shares = counts / counts.sum() * total
    quotas = np.floor(shares).astype(int)
    remainder = total - int(quotas.sum())
    for i in np.argsort(-(shares - quotas))[:remainder]:
        quotas[i] += 1
    return {int(c): int(q) for c, q in zip(classes, quotas)}


def protocol_ladder(
    subjects: Sequence[int],
    conditions: Sequence[int],
    sessions: Sequence[int],
    labels: Sequence[int],
    seed: int = 0,
) -> Dict[str, object]:
    """Build all three protocols plus the size-matched variant.

    Parameters
    ----------
    subjects, conditions, sessions, labels : sequence of int
        Per-block metadata.
    seed : int, optional
        Seed.

    Returns
    -------
    dict
        Keys ``'window_random'``, ``'within_subject_blockwise'``,
        ``'cross_subject_loso'`` and ``'cross_subject_loso_size_matched'``. The
        size-matched variant matches the mean training-set size of protocol (ii).
    """
    subjects = np.asarray(subjects)
    loso = nested_loso(subjects, seed=seed)
    within = within_subject_blockwise_splits(subjects, conditions, sessions, seed=seed)
    target = int(round(float(np.mean([s.train.size for s in within]))))
    target = min(target, min(f.train.size for f in loso))
    return {
        "window_random": window_level_random_split(subjects.size, seed=seed),
        "within_subject_blockwise": within,
        "cross_subject_loso": loso,
        "cross_subject_loso_size_matched": size_matched_nested_loso(
            loso, labels, target, seed=seed
        ),
        "size_matched_target": target,
    }


def check_no_subject_overlap(
    subjects: Sequence[int], folds: Iterable[OuterFold], include_inner: bool = True
) -> None:
    """Raise if any split places a subject's blocks on both sides.

    Parameters
    ----------
    subjects : sequence of int
        Per-block subject labels.
    folds : iterable of OuterFold
        Folds to check.
    include_inner : bool, optional
        Also check every inner split.

    Raises
    ------
    AssertionError
        If a subject appears in both partitions of any split.
    """
    subjects = np.asarray(subjects)
    for fold in folds:
        shared = np.intersect1d(subjects[fold.train], subjects[fold.test])
        if shared.size:
            raise AssertionError(f"outer fold {fold.fold_id} leaks subjects {shared.tolist()}")
        if not include_inner:
            continue
        for j, split in enumerate(fold.inner):
            shared = np.intersect1d(subjects[split.train], subjects[split.test])
            if shared.size:
                raise AssertionError(
                    f"inner split {j} of fold {fold.fold_id} leaks subjects {shared.tolist()}"
                )
