"""Shin hBCI（EEG + NIRS 同步开放数据集）读取器 —— **仅使用 EEG 部分**。

数据集事实（PAPER_BRIEF §3）
---------------------------
* **29 名健康被试**的同步 EEG + NIRS 记录（Shin et al., 2017）。
* 任务包含**左/右手运动想象**与**心算**（mental arithmetic）；本文第一篇
  **只用其 EEG 部分做左/右手二分类**（``left_hand`` / ``right_hand``）。
* 公开预处理版本为 **30 通道 EEG、200 Hz**。
* 每被试 3 个 session（每 session 20 trial/类，MI 与心算各自独立记录）。

本读取器只负责把公开 ``.mat`` 载入成 :class:`~src.datasets.base.EpochsBundle`；
心算条件（若出现在同一文件中）被丢弃，并在 meta 里不出现。

.. note::
   [实现选择] Shin 数据集的公开分发有多种打包方式（原始 BrainVision、
   MATLAB ``cnt/mrk/mnt`` 结构、以及若干二次整理版）。本读取器实现了
   **通用 MAT 嗅探**：在 ``root`` 下递归找 ``.mat``，尝试识别
   ``(n_trials, n_channels, n_times)`` 或 ``(n_channels, n_times, n_trials)``
   的 EEG 张量 + 一维标签向量。识别失败即回落合成数据并说明原因，
   **不会**猜测语义。真实数据接入后需按实际字段名补一个分支
   （见 ``_sniff_mat``）。
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .base import EpochsBundle, make_synthetic_mi
from .bci2a import warn_synthetic_fallback

__all__ = ["load_shin_hbci", "SHIN_CH_NAMES", "SHIN_CLASS_NAMES", "SHIN_SFREQ"]

#: Shin hBCI 公开预处理版的 30 通道 EEG 蒙太奇（10-10 命名）
SHIN_CH_NAMES: List[str] = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8",
    "TP9", "CP5", "CP1", "CP2", "CP6", "TP10",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]

#: 本文使用的两类（左/右手 MI）。心算条件不纳入第一篇。
SHIN_CLASS_NAMES: List[str] = ["left_hand", "right_hand"]

#: 公开预处理版采样率
SHIN_SFREQ: float = 200.0

_LABEL_KEYS = ("y", "label", "labels", "classlabel", "class_label", "mrk")
_DATA_KEYS = ("X", "x", "eeg", "EEG", "data", "cnt", "epochs")


def _sniff_mat(path: str, n_ch_hint: int) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """尝试从任意 ``.mat`` 中嗅探 ``(X (B,N,T), y (B,), sfreq)``。识别失败返回 ``None``。"""
    try:
        import scipy.io

        mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    except Exception:                                    # noqa: BLE001
        return None
    arrays = {k: v for k, v in mat.items() if not k.startswith("__")}
    Xc = None
    for key in _DATA_KEYS:
        v = arrays.get(key)
        if isinstance(v, np.ndarray) and v.ndim == 3:
            Xc = np.asarray(v, dtype=np.float64)
            break
    if Xc is None:
        cands = [v for v in arrays.values()
                 if isinstance(v, np.ndarray) and v.ndim == 3 and v.size > 1000]
        if len(cands) != 1:
            return None
        Xc = np.asarray(cands[0], dtype=np.float64)
    # 判断轴顺序：把最接近 n_ch_hint 的轴当作通道轴
    axes = list(Xc.shape)
    ch_axis = int(np.argmin([abs(a - n_ch_hint) for a in axes]))
    rest = [i for i in range(3) if i != ch_axis]
    t_axis = rest[int(np.argmax([axes[i] for i in rest]))]
    b_axis = [i for i in range(3) if i not in (ch_axis, t_axis)][0]
    X = np.transpose(Xc, (b_axis, ch_axis, t_axis))
    yv = None
    for key in _LABEL_KEYS:
        v = arrays.get(key)
        if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == X.shape[0]:
            yv = np.asarray(v).reshape(-1)
            break
    if yv is None:
        return None
    uniq = np.unique(yv)
    if uniq.size != 2:
        return None
    y = (yv == uniq.max()).astype(int)
    fs = float(np.asarray(arrays.get("fs", SHIN_SFREQ)).reshape(-1)[0]) \
        if "fs" in arrays else SHIN_SFREQ
    if not np.all(np.isfinite(X)):
        return None
    return X, y, fs


def load_shin_hbci(
    root: Optional[str] = None,
    subjects: Optional[Sequence[Any]] = None,
    sessions: Optional[Sequence[Any]] = None,
    tmin: float = 0.5,
    tmax: float = 3.5,
    allow_synthetic: bool = True,
    synthetic_kwargs: Optional[Dict[str, Any]] = None,
    **kw,
) -> EpochsBundle:
    """载入 Shin hBCI 的 **EEG** 左/右手 MI 二分类数据。

    签名与 :func:`~src.datasets.bci2a.load_bci2a` 一致。真实数据缺失且
    ``allow_synthetic=True`` 时打印醒目警告并返回合成数据
    （``name="synthetic_shin_hbci"``）。
    """
    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []
    sfreq: Optional[float] = None
    errors: List[str] = []
    n_ch: Optional[int] = None

    paths = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True)) \
        if root and os.path.isdir(root) else []
    for path in paths:
        got = _sniff_mat(path, n_ch_hint=len(SHIN_CH_NAMES))
        if got is None:
            errors.append("%s: 未识别出 (X, y) 布局" % os.path.basename(path))
            continue
        Xi, yi, fs = got
        stem = os.path.splitext(os.path.basename(path))[0]
        digits = "".join(ch for ch in stem if ch.isdigit())
        subj = int(digits[:2]) if len(digits) >= 2 else (int(digits) if digits else 1)
        ses = int(digits[2:3]) if len(digits) >= 3 else 1
        if subjects is not None and subj not in set(int(s) for s in subjects):
            continue
        if sessions is not None and ses not in set(int(s) for s in sessions):
            continue
        if n_ch is None:
            n_ch, sfreq = Xi.shape[1], fs
        elif Xi.shape[1] != n_ch:
            errors.append("%s: 通道数 %d 与首个文件 %d 不符" % (stem, Xi.shape[1], n_ch))
            continue
        Xs.append(Xi)
        ys.append(yi)
        for t, lab in enumerate(yi):
            rows.append({"subject": subj, "session": ses, "run": 1, "trial_idx": t,
                         "label": SHIN_CLASS_NAMES[int(lab)]})

    if Xs:
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        chn = (list(SHIN_CH_NAMES) if X.shape[1] == len(SHIN_CH_NAMES)
               else ["CH%02d" % i for i in range(X.shape[1])])
        return EpochsBundle(X=X, y=y, meta=pd.DataFrame(rows), ch_names=chn,
                           sfreq=float(sfreq or SHIN_SFREQ),
                           class_names=list(SHIN_CLASS_NAMES), name="shin_hbci")

    reason = ("root 不存在或无 .mat 文件" if not paths
              else "找到 %d 个 .mat 但均未识别: %s" % (len(paths), " | ".join(errors[:3])))
    if not allow_synthetic:
        raise FileNotFoundError(
            "未能载入 Shin hBCI（root=%r，%s）。数据见 Shin et al. 2017 开放数据集。"
            % (root, reason))
    warn_synthetic_fallback("Shin hBCI (EEG only)", root or "", reason)
    sk = dict(n_subjects=29, n_sessions=3, n_trials_per_class=20,
              ch_names=list(SHIN_CH_NAMES), class_names=list(SHIN_CLASS_NAMES),
              sfreq=SHIN_SFREQ, duration=float(tmax - tmin), seed=1)
    sk.update(synthetic_kwargs or {})
    bundle = make_synthetic_mi(**sk)
    if subjects is not None:
        keep = np.flatnonzero(bundle.meta["subject"].isin(
            [int(s) for s in subjects]).to_numpy())
        bundle = bundle.subset(keep)
    if sessions is not None:
        keep = np.flatnonzero(bundle.meta["session"].isin(
            [int(s) for s in sessions]).to_numpy())
        bundle = bundle.subset(keep)
    bundle.name = "synthetic_shin_hbci"
    return bundle
