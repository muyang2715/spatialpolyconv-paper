"""分类指标（纯 numpy 实现，不依赖 sklearn，便于最小环境运行）。

主指标：Accuracy / Balanced Accuracy / Macro-F1 / Cohen's kappa。
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

METRIC_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "kappa"]


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int],
                     n_classes: Optional[int] = None) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def balanced_accuracy(y_true, y_pred, n_classes: Optional[int] = None) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    support = cm.sum(axis=1)
    present = support > 0
    recall = np.zeros(cm.shape[0], dtype=float)
    recall[present] = np.diag(cm)[present] / support[present]
    return float(recall[present].mean()) if present.any() else 0.0


def per_class_f1(y_true, y_pred, n_classes: Optional[int] = None) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.zeros_like(tp)
    nz = denom > 0
    f1[nz] = 2 * tp[nz] / denom[nz]
    return f1


def macro_f1(y_true, y_pred, n_classes: Optional[int] = None) -> float:
    """只对训练/测试中出现过的类别取平均（避免缺席类别把 F1 拉低）。"""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    f1 = per_class_f1(y_true, y_pred, n_classes)
    present = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
    return float(f1[present].mean()) if present.any() else 0.0


def cohen_kappa(y_true, y_pred, n_classes: Optional[int] = None) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes).astype(float)
    n = cm.sum()
    if n == 0:
        return 0.0
    po = np.trace(cm) / n
    pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum()) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 0.0
    return float((po - pe) / (1.0 - pe))


def compute_metrics(y_true, y_pred, y_prob=None,
                    n_classes: Optional[int] = None) -> Dict[str, float]:
    """返回主指标 dict；``y_prob`` 给出时附加多类交叉熵 ``nll``。"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if n_classes is None:
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
    out = {
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred, n_classes),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "kappa": cohen_kappa(y_true, y_pred, n_classes),
    }
    if y_prob is not None:
        p = np.asarray(y_prob, dtype=float)
        p = np.clip(p, 1e-12, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        out["nll"] = float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))
    return out
