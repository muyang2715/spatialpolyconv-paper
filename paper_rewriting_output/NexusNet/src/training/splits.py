"""评估协议 → 折索引生成器（唯一的划分入口，防止数据泄漏）。

每个协议返回 :class:`Fold` 的迭代器。**所有**预处理统计量（黎曼参考均值、
功能连接底图、标准化参数、特征选择）都只能用 ``fold.train`` 拟合。

协议一览：

* ``within_subject_cross_session``  被试内跨会话：session1 训练 → session2 测试（主结果）
* ``loso``                         跨被试留一：N-1 被试训练 → 1 个未见被试测试
* ``few_shot``                     LOSO + 目标被试少量标注试次（0/5/10/20）进入训练
* ``within_session_cv``            会话内 K 折（仅作参考/调试，**不得**作为主结果）

明确禁止：随机 7:3 划分作为主结果（见 ``PAPER_BRIEF.md`` §7 第 4 条）。
``within_session_cv`` 的结果不得进入论文任何表格。
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd


@dataclasses.dataclass
class Fold:
    """一次训练/测试划分。

    ``train`` / ``test`` 是 :class:`~src.datasets.base.EpochsBundle` 的行索引。
    ``calib`` 为少样本协议中来自目标被试的标注试次索引（已包含在 ``train`` 里，
    单独给出以便模型做自适应/微调）。
    """

    train: np.ndarray
    test: np.ndarray
    name: str
    protocol: str
    subject: Any = "all"
    session: Any = "all"
    fold_id: int = 0
    calib: Optional[np.ndarray] = None
    info: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.train = np.asarray(self.train, dtype=int)
        self.test = np.asarray(self.test, dtype=int)
        overlap = np.intersect1d(self.train, self.test)
        if overlap.size:
            raise ValueError("训练/测试索引重叠 %d 个（协议 %s，折 %s）"
                             % (overlap.size, self.protocol, self.name))
        if self.train.size == 0 or self.test.size == 0:
            raise ValueError("折 %s 的训练或测试集为空" % self.name)

    def __repr__(self) -> str:  # pragma: no cover - 仅日志
        return "Fold(%s, n_train=%d, n_test=%d)" % (self.name, len(self.train), len(self.test))


def _idx(meta: pd.DataFrame, **cond) -> np.ndarray:
    mask = np.ones(len(meta), dtype=bool)
    for k, v in cond.items():
        if isinstance(v, (list, tuple, set, np.ndarray)):
            mask &= meta[k].isin(list(v)).to_numpy()
        else:
            mask &= (meta[k] == v).to_numpy()
    return np.flatnonzero(mask)


# ------------------------------------------------------------------ 协议实现
def within_subject_cross_session(
    meta: pd.DataFrame,
    train_session: Any = 1,
    test_session: Any = 2,
) -> Iterator[Fold]:
    """被试内跨会话：每个被试一折，session1 训练、session2 测试。"""
    for i, s in enumerate(sorted(meta["subject"].unique())):
        tr = _idx(meta, subject=s, session=train_session)
        te = _idx(meta, subject=s, session=test_session)
        if tr.size == 0 or te.size == 0:
            continue
        yield Fold(train=tr, test=te, name="S%s" % s, protocol="within_subject_cross_session",
                   subject=s, fold_id=i,
                   info={"train_session": train_session, "test_session": test_session})


def loso(meta: pd.DataFrame) -> Iterator[Fold]:
    """跨被试留一（Leave-One-Subject-Out）。"""
    subjects = sorted(meta["subject"].unique())
    for i, s in enumerate(subjects):
        te = _idx(meta, subject=s)
        tr = np.setdiff1d(np.arange(len(meta)), te)
        yield Fold(train=tr, test=te, name="heldout_S%s" % s, protocol="loso",
                   subject=s, fold_id=i, info={"n_train_subjects": len(subjects) - 1})


def few_shot(
    meta: pd.DataFrame,
    y: np.ndarray,
    n_shots: int,
    seed: int = 0,
    stratified: bool = True,
) -> Iterator[Fold]:
    """LOSO + 目标被试 ``n_shots`` 个（每类）标注试次进入训练集。

    ``n_shots=0`` 退化为标准 LOSO（零样本）。校准试次从目标被试的**第一个会话**
    中抽取，测试集为目标被试其余试次；这样校准与测试不共享试次。
    """
    rng = np.random.default_rng(seed)
    subjects = sorted(meta["subject"].unique())
    y = np.asarray(y, dtype=int)
    for i, s in enumerate(subjects):
        tgt = _idx(meta, subject=s)
        others = np.setdiff1d(np.arange(len(meta)), tgt)
        if n_shots == 0:
            yield Fold(train=others, test=tgt, name="S%s_shot0" % s, protocol="few_shot",
                       subject=s, fold_id=i, calib=np.array([], dtype=int),
                       info={"n_shots": 0})
            continue
        sessions = sorted(meta.iloc[tgt]["session"].unique())
        pool = _idx(meta, subject=s, session=sessions[0])
        picks: List[int] = []
        if stratified:
            for c in np.unique(y[pool]):
                cand = pool[y[pool] == c]
                k = min(n_shots, len(cand))
                picks.extend(rng.choice(cand, size=k, replace=False).tolist())
        else:
            k = min(n_shots * len(np.unique(y[pool])), len(pool))
            picks.extend(rng.choice(pool, size=k, replace=False).tolist())
        calib = np.asarray(sorted(picks), dtype=int)
        test = np.setdiff1d(tgt, calib)
        train = np.union1d(others, calib)
        yield Fold(train=train, test=test, name="S%s_shot%d" % (s, n_shots),
                   protocol="few_shot", subject=s, fold_id=i, calib=calib,
                   info={"n_shots": n_shots, "calib_session": sessions[0], "seed": seed})


def within_session_cv(
    meta: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> Iterator[Fold]:
    """会话内分层 K 折。仅用于调试与超参搜索，**不得**作为论文主结果。"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    fold_id = 0
    for s in sorted(meta["subject"].unique()):
        for ses in sorted(meta[meta["subject"] == s]["session"].unique()):
            pool = _idx(meta, subject=s, session=ses)
            assign = np.empty(len(pool), dtype=int)
            for c in np.unique(y[pool]):
                loc = np.flatnonzero(y[pool] == c)
                loc = rng.permutation(loc)
                assign[loc] = np.arange(len(loc)) % n_splits
            for k in range(n_splits):
                te = pool[assign == k]
                tr = pool[assign != k]
                if te.size == 0 or tr.size == 0:
                    continue
                yield Fold(train=tr, test=te, name="S%s_ses%s_f%d" % (s, ses, k),
                           protocol="within_session_cv", subject=s, session=ses,
                           fold_id=fold_id, info={"k": k, "n_splits": n_splits})
                fold_id += 1


def inner_validation_split(
    train_idx: np.ndarray,
    meta: pd.DataFrame,
    y: np.ndarray,
    val_ratio: float = 0.2,
    seed: int = 0,
    group_by: str = "subject",
) -> Dict[str, np.ndarray]:
    """从训练集中再切出内层验证集（用于早停 / 时间窗与超参选择）。

    ``group_by="subject"`` 时按被试分组切分（跨被试协议下更保守）；组数不足时
    退化为分层试次切分。返回 ``{"train": ..., "val": ...}``。
    """
    rng = np.random.default_rng(seed)
    train_idx = np.asarray(train_idx, dtype=int)
    y = np.asarray(y, dtype=int)
    groups = meta.iloc[train_idx][group_by].to_numpy() if group_by in meta.columns else None
    if groups is not None:
        uniq = np.unique(groups)
        if len(uniq) >= 3:
            n_val = max(1, int(round(val_ratio * len(uniq))))
            val_groups = rng.choice(uniq, size=n_val, replace=False)
            val_mask = np.isin(groups, val_groups)
            return {"train": train_idx[~val_mask], "val": train_idx[val_mask]}
    val_mask = np.zeros(len(train_idx), dtype=bool)
    for c in np.unique(y[train_idx]):
        loc = np.flatnonzero(y[train_idx] == c)
        loc = rng.permutation(loc)
        n_val = max(1, int(round(val_ratio * len(loc))))
        val_mask[loc[:n_val]] = True
    return {"train": train_idx[~val_mask], "val": train_idx[val_mask]}


PROTOCOLS = {
    "within_subject_cross_session": within_subject_cross_session,
    "loso": loso,
    "few_shot": few_shot,
    "within_session_cv": within_session_cv,
}


def build_folds(protocol: str, meta: pd.DataFrame, y: Optional[np.ndarray] = None,
                **kwargs) -> List[Fold]:
    """按名字构建折列表。"""
    if protocol not in PROTOCOLS:
        raise KeyError("未知协议 %r，可选 %s" % (protocol, sorted(PROTOCOLS)))
    fn = PROTOCOLS[protocol]
    if protocol in ("few_shot", "within_session_cv"):
        if y is None:
            raise ValueError("协议 %s 需要 y" % protocol)
        return list(fn(meta, y, **kwargs))
    return list(fn(meta, **kwargs))
