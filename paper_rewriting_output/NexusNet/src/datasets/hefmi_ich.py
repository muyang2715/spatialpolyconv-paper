"""HEFMI-ICH（EEG–fNIRS 手部运动想象，含脑出血患者）读取器 —— **仅 EEG 部分**。

数据集事实（PAPER_BRIEF §3）
---------------------------
* **17 名健康被试 + 20 名脑出血（intracerebral hemorrhage, ICH）患者**。
* 任务：**左/右手运动想象**（二分类）。
* 模态：**32 通道 EEG**（256 Hz）+ **90 通道 fNIRS**（11 Hz）；
  fNIRS 设备为**慧创 NirScan**。
* 原始数据、预处理试次与代码均已公开（Scientific Data,
  https://www.nature.com/articles/s41597-025-06100-7 ）。
* 本文第一篇**只用其 EEG 部分**作**临床外部验证**（PAPER_BRIEF §7 第 9 条：
  第一篇不同时堆入 EEG–fNIRS 融合）。

meta 额外列
-----------
除 :data:`~src.datasets.base.META_COLUMNS` 外，本读取器额外提供
``group`` 列（``"healthy"`` / ``"patient"``），供论文按人群分层报告。
下游代码不得**依赖**该列存在（其他数据集没有它）。

.. note::
   [实现选择] 与 :mod:`src.datasets.shin_hbci` 同样采用**通用 MAT/NPZ 嗅探**：
   真实分发的字段命名未在本仓库中固定，因此识别失败即回落合成数据并说明
   原因，不做语义猜测。健康/患者由文件名中的 ``h``/``p`` 前缀或
   ``healthy``/``patient`` 子目录名区分。
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .base import EpochsBundle, make_synthetic_mi
from .bci2a import warn_synthetic_fallback

__all__ = ["load_hefmi_ich", "HEFMI_CH_NAMES", "HEFMI_CLASS_NAMES", "HEFMI_SFREQ",
           "HEFMI_GROUPS"]

#: HEFMI-ICH 的 32 通道 EEG 蒙太奇（10-10 命名，标准 32ch 布局）
HEFMI_CH_NAMES: List[str] = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8",
    "TP9", "CP5", "CP1", "CP2", "CP6", "TP10",
    "P7", "P3", "Pz", "P4", "P8",
    "PO9", "O1", "Oz", "O2", "PO10",
]

#: 左/右手 MI 二分类
HEFMI_CLASS_NAMES: List[str] = ["left_hand", "right_hand"]

#: EEG 采样率（fNIRS 为 11 Hz，本文不使用）
HEFMI_SFREQ: float = 256.0

#: 人群分组
HEFMI_GROUPS: List[str] = ["healthy", "patient"]


def _guess_group(path: str) -> str:
    low = path.lower()
    if "patient" in low or "ich" in os.path.basename(low) or "/p" in low:
        return "patient"
    if "healthy" in low or "control" in low:
        return "healthy"
    base = os.path.basename(low)
    if base.startswith("p"):
        return "patient"
    return "healthy"


def _load_npz_or_mat(path: str, n_ch_hint: int
                     ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """从 ``.npz`` / ``.mat`` 嗅探 ``(X (B,N,T), y (B,), sfreq)``；失败返回 ``None``。"""
    arrays: Dict[str, Any]
    if path.lower().endswith(".npz"):
        try:
            with np.load(path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        except Exception:                                # noqa: BLE001
            return None
    else:
        try:
            import scipy.io

            arrays = {k: v for k, v in scipy.io.loadmat(
                path, squeeze_me=True, struct_as_record=False).items()
                if not k.startswith("__")}
        except Exception:                                # noqa: BLE001
            return None
    Xc = None
    for key in ("X", "x", "eeg", "EEG", "data", "epochs", "trials"):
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
    axes = list(Xc.shape)
    ch_axis = int(np.argmin([abs(a - n_ch_hint) for a in axes]))
    rest = [i for i in range(3) if i != ch_axis]
    t_axis = rest[int(np.argmax([axes[i] for i in rest]))]
    b_axis = [i for i in range(3) if i not in (ch_axis, t_axis)][0]
    X = np.transpose(Xc, (b_axis, ch_axis, t_axis))
    yv = None
    for key in ("y", "label", "labels", "classlabel", "class_label"):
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
    fs = float(np.asarray(arrays["fs"]).reshape(-1)[0]) if "fs" in arrays else HEFMI_SFREQ
    if not np.all(np.isfinite(X)):
        return None
    return X, y, fs


def load_hefmi_ich(
    root: Optional[str] = None,
    subjects: Optional[Sequence[Any]] = None,
    sessions: Optional[Sequence[Any]] = None,
    tmin: float = 0.5,
    tmax: float = 3.5,
    allow_synthetic: bool = True,
    group: Optional[str] = None,
    synthetic_kwargs: Optional[Dict[str, Any]] = None,
    **kw,
) -> EpochsBundle:
    """载入 HEFMI-ICH 的 **EEG** 左/右手 MI 二分类数据。

    Parameters
    ----------
    group : ``"healthy"`` / ``"patient"`` / ``None``（全部）。用于分层报告。
    其余参数同 :func:`~src.datasets.bci2a.load_bci2a`。
    """
    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []
    sfreq: Optional[float] = None
    n_ch: Optional[int] = None
    errors: List[str] = []

    paths: List[str] = []
    if root and os.path.isdir(root):
        for pat in ("*.mat", "*.npz"):
            paths += glob.glob(os.path.join(root, "**", pat), recursive=True)
    paths = sorted(paths)

    for path in paths:
        got = _load_npz_or_mat(path, n_ch_hint=len(HEFMI_CH_NAMES))
        if got is None:
            errors.append("%s: 未识别出 (X, y) 布局" % os.path.basename(path))
            continue
        Xi, yi, fs = got
        grp = _guess_group(path)
        if group is not None and grp != group:
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        digits = "".join(ch for ch in stem if ch.isdigit())
        subj = "%s%02d" % ("P" if grp == "patient" else "H",
                           int(digits[:2]) if len(digits) >= 2 else
                           (int(digits) if digits else 1))
        if subjects is not None and subj not in set(str(s) for s in subjects):
            continue
        if n_ch is None:
            n_ch, sfreq = Xi.shape[1], fs
        elif Xi.shape[1] != n_ch:
            errors.append("%s: 通道数 %d 与首个文件 %d 不符" % (stem, Xi.shape[1], n_ch))
            continue
        Xs.append(Xi)
        ys.append(yi)
        for t, lab in enumerate(yi):
            rows.append({"subject": subj, "session": 1, "run": 1, "trial_idx": t,
                         "label": HEFMI_CLASS_NAMES[int(lab)], "group": grp})

    if Xs:
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        chn = (list(HEFMI_CH_NAMES) if X.shape[1] == len(HEFMI_CH_NAMES)
               else ["CH%02d" % i for i in range(X.shape[1])])
        return EpochsBundle(X=X, y=y, meta=pd.DataFrame(rows), ch_names=chn,
                           sfreq=float(sfreq or HEFMI_SFREQ),
                           class_names=list(HEFMI_CLASS_NAMES), name="hefmi_ich")

    reason = ("root 不存在或无 .mat/.npz 文件" if not paths
              else "找到 %d 个候选文件但均未识别: %s" % (len(paths), " | ".join(errors[:3])))
    if not allow_synthetic:
        raise FileNotFoundError(
            "未能载入 HEFMI-ICH（root=%r，%s）。数据见 "
            "https://www.nature.com/articles/s41597-025-06100-7" % (root, reason))
    warn_synthetic_fallback("HEFMI-ICH (EEG only)", root or "", reason)
    # 合成：17 健康 + 20 患者，单会话
    sk = dict(n_trials_per_class=20, ch_names=list(HEFMI_CH_NAMES),
              class_names=list(HEFMI_CLASS_NAMES), sfreq=HEFMI_SFREQ,
              duration=float(tmax - tmin), seed=2)
    sk.update(synthetic_kwargs or {})
    n_h = int(sk.pop("n_healthy", 17))
    n_p = int(sk.pop("n_patient", 20))
    sk.pop("n_subjects", None)
    sk.pop("n_sessions", None)
    parts: List[EpochsBundle] = []
    for grp, n_sub, seed_off in (("healthy", n_h, 0), ("patient", n_p, 100)):
        b = make_synthetic_mi(n_subjects=n_sub, n_sessions=1,
                              **dict(sk, seed=int(sk.get("seed", 2)) + seed_off))
        m = b.meta.copy()
        m["subject"] = ["%s%02d" % ("P" if grp == "patient" else "H", int(s))
                        for s in m["subject"]]
        m["group"] = grp
        parts.append(EpochsBundle(X=b.X, y=b.y, meta=m, ch_names=b.ch_names,
                                  sfreq=b.sfreq, class_names=b.class_names,
                                  name="synthetic_hefmi_ich"))
    X = np.concatenate([p.X for p in parts], axis=0)
    y = np.concatenate([p.y for p in parts], axis=0)
    meta = pd.concat([p.meta for p in parts], ignore_index=True)
    bundle = EpochsBundle(X=X, y=y, meta=meta, ch_names=list(HEFMI_CH_NAMES),
                          sfreq=HEFMI_SFREQ, class_names=list(HEFMI_CLASS_NAMES),
                          name="synthetic_hefmi_ich")
    if group is not None:
        keep = np.flatnonzero((bundle.meta["group"] == group).to_numpy())
        bundle = bundle.subset(keep)
        bundle.name = "synthetic_hefmi_ich"
    if subjects is not None:
        keep = np.flatnonzero(bundle.meta["subject"].isin(
            [str(s) for s in subjects]).to_numpy())
        bundle = bundle.subset(keep)
        bundle.name = "synthetic_hefmi_ich"
    return bundle
