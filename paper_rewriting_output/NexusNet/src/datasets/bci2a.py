"""BCI Competition IV Dataset 2a 读取器。

数据集事实（PAPER_BRIEF §3，**不得写错**）
------------------------------------------
* 9 名被试（A01–A09），**22 通道** EEG（另有 3 路 EOG，本文丢弃），
  采样率 **250 Hz**。
* 每名被试两次**不同日期**的会话：``T``（training, 官方带标签）与
  ``E``（evaluation, 标签在单独的 ``.mat`` 中发布）。本文把 ``T`` 记为
  ``session=1``、``E`` 记为 ``session=2``，主协议为 session1 训练 / session2 测试。
* 四类为 **左手 / 右手 / 双脚 / 舌部运动想象**
  （``left_hand`` / ``right_hand`` / ``feet`` / ``tongue``）。
  ⚠️ **绝对不是**握拳、张手、伸展、握物等具体手部动作。
* GDF 事件码：``276`` 睁眼基线、``277`` 闭眼基线、``768`` 试次开始、
  ``769/770/771/772`` = 左手/右手/双脚/舌部 cue、``783`` 未知 cue（E 会话）、
  ``1023`` 伪迹标记、``1072`` 眼动。试次 cue 出现在 $t=2$ s，
  运动想象区间约 $3\\sim6$ s（相对 trial 起点），即相对 cue 的 $0.5\\sim3.5$ s
  是本文默认分析窗（``tmin=0.5, tmax=3.5``，**相对 cue**）。

读取路径
--------
1. ``root`` 下存在 ``A0{s}T.gdf`` / ``A0{s}E.gdf`` → 用 **mne** 解析
   （``mne.io.read_raw_gdf``）；``E`` 会话的标签从 ``A0{s}E.mat`` 读取。
   mne 缺失时抛出 ``ImportError`` 并说明需要安装 mne。
2. ``root`` 下存在 ``A0{s}T.mat`` 形式（BCI-IV-2a 的 MATLAB 发行版，
   变量 ``data`` 为 cell/struct 数组，字段 ``X, trial, y, fs, classes``）
   → 用 ``scipy.io.loadmat`` 解析，无需 mne。
3. 以上都没有 → **打印醒目警告**并回落到
   :func:`~src.datasets.base.make_synthetic_mi`，``bundle.name`` 以
   ``"synthetic"`` 开头，供下游与论文标注区分。回落路径**只依赖 numpy/pandas**。
"""
from __future__ import annotations

import glob
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .base import (BCI2A_CH_NAMES, BCI2A_CLASS_NAMES, EpochsBundle,
                   make_synthetic_mi)

__all__ = [
    "load_bci2a",
    "BCI2A_EVENT_CODES",
    "BCI2A_SESSION_MAP",
    "warn_synthetic_fallback",
    "find_bci2a_files",
]

#: GDF cue 事件码 -> 类别下标（顺序与 :data:`BCI2A_CLASS_NAMES` 一致）
BCI2A_EVENT_CODES: Dict[int, int] = {769: 0, 770: 1, 771: 2, 772: 3}

#: 文件后缀 -> session 编号
BCI2A_SESSION_MAP: Dict[str, int] = {"T": 1, "E": 2}

_SYNTH_BANNER = "=" * 78


def warn_synthetic_fallback(dataset: str, root: str, reason: str,
                            searched: Optional[Sequence[str]] = None) -> None:
    """打印醒目的合成数据回落警告（同时走 stderr 与 warnings）。

    所有数据集读取器共用。之所以做得如此醒目，是因为**任何论文数值都不得
    来自合成数据**（SPEC §4 第 1 条）；下游脚本还会检查
    ``bundle.name.startswith("synthetic")`` 并给结果加 ``[SYNTHETIC]`` 前缀。
    """
    lines = [
        _SYNTH_BANNER,
        "!! 警告：未找到 %s 的真实数据，已回落到【合成数据】" % dataset,
        "!!   root   = %s" % os.path.abspath(root) if root else "!!   root   = <None>",
        "!!   原因   = %s" % reason,
    ]
    if searched:
        lines.append("!!   已尝试 = %s" % ", ".join(list(searched)[:12]))
    lines += [
        "!! 合成数据只用于验证代码通路。**任何论文数值都不得来自此路径。**",
        "!! 下游打印/落盘会带 [SYNTHETIC] 前缀，bundle.name 以 'synthetic' 开头。",
        _SYNTH_BANNER,
    ]
    msg = "\n".join(lines)
    print(msg, file=sys.stderr)
    warnings.warn("%s: 使用合成数据回落（%s）" % (dataset, reason), RuntimeWarning,
                  stacklevel=2)


# ----------------------------------------------------------------- 文件发现
def find_bci2a_files(root: Optional[str]) -> Dict[str, Dict[str, str]]:
    """扫描 ``root``，返回 ``{"gdf": {"A01T": path, ...}, "mat": {...},
    "label": {...}}``。找不到时对应 dict 为空。"""
    out: Dict[str, Dict[str, str]] = {"gdf": {}, "mat": {}, "label": {}}
    if not root or not os.path.isdir(root):
        return out
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        base = os.path.basename(path)
        stem, ext = os.path.splitext(base)
        ext = ext.lower()
        key = stem.upper()
        if len(key) < 4 or not key.startswith("A"):
            continue
        if ext == ".gdf":
            out["gdf"][key] = path
        elif ext == ".mat":
            # A01E.mat 既可能是标签文件（含 classlabel），也可能是完整数据
            out["mat"][key] = path
            out["label"][key] = path
    return out


# ------------------------------------------------------------------ GDF 解析
def _load_gdf_session(path: str, tmin: float, tmax: float,
                      label_path: Optional[str] = None
                      ) -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    """用 mne 解析单个 ``.gdf``，返回 ``(X, y, ch_names, sfreq)``。

    ``X`` 形状 ``(n_trials, 22, T)``，时间轴为 **相对 cue 的 [tmin, tmax)**。
    E 会话（cue 码为 783）必须提供 ``label_path`` 指向官方 ``A0xE.mat``。
    """
    try:
        import mne
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise ImportError(
            "解析 BCIC-IV-2a 的原始 .gdf 需要 mne（`pip install mne`）。"
            "若只想跑通流程，请用 allow_synthetic=True 走合成数据回落，"
            "或提供 MATLAB 发行版的 .mat 文件（无需 mne）。") from exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_gdf(path, preload=True, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    # 丢弃 EOG：官方 22 路 EEG 之后是 EOG-left / EOG-central / EOG-right
    drop = [c for c in raw.ch_names if "EOG" in c.upper()]
    if drop:
        raw.drop_channels(drop)
    if len(raw.ch_names) == len(BCI2A_CH_NAMES):
        ch_names = list(BCI2A_CH_NAMES)      # 官方 GDF 通道名为 EEG-Fz/EEG-0... 需重命名
    else:
        ch_names = [c.replace("EEG-", "") or c for c in raw.ch_names]

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    # event_id 的 key 是字符串形式的 GDF 码
    code_of: Dict[int, int] = {}
    for name, idx in event_id.items():
        try:
            code_of[int(idx)] = int(str(name).strip())
        except ValueError:
            continue
    cue_rows, labels = [], []
    unknown_rows = []
    for row in events:
        code = code_of.get(int(row[2]), None)
        if code in BCI2A_EVENT_CODES:
            cue_rows.append(int(row[0]))
            labels.append(BCI2A_EVENT_CODES[code])
        elif code == 783:
            unknown_rows.append(int(row[0]))
    if unknown_rows and not cue_rows:
        if label_path is None or not os.path.exists(label_path):
            raise FileNotFoundError(
                "%s 是 evaluation 会话（cue 码 783，标签未包含在 GDF 中），"
                "需要官方标签文件 %s。" % (path, label_path))
        import scipy.io

        mat = scipy.io.loadmat(label_path, squeeze_me=True)
        key = next((k for k in ("classlabel", "class_label", "label")
                    if k in mat), None)
        if key is None:
            raise KeyError("%s 中找不到 classlabel 变量（现有键: %s）"
                           % (label_path, sorted(k for k in mat if not k.startswith("__"))))
        lab = np.asarray(mat[key]).reshape(-1).astype(int) - 1   # 1..4 -> 0..3
        if lab.size != len(unknown_rows):
            raise ValueError("标签数 %d 与 cue 数 %d 不符（%s）"
                             % (lab.size, len(unknown_rows), path))
        cue_rows = unknown_rows
        labels = lab.tolist()

    if not cue_rows:
        raise ValueError("%s 中未找到任何 cue 事件（769-772 / 783）" % path)

    data = raw.get_data()                     # (n_ch, n_times), 单位 V
    data = data * 1e6                         # -> μV，与合成数据/伪迹阈值量级一致
    s0 = int(round(float(tmin) * sfreq))
    s1 = int(round(float(tmax) * sfreq))
    n_t = s1 - s0
    Xs, ys = [], []
    for onset, lab in zip(cue_rows, labels):
        a, b = onset + s0, onset + s1
        if a < 0 or b > data.shape[1]:
            continue
        seg = data[:, a:b]
        if seg.shape[1] != n_t or not np.all(np.isfinite(seg)):
            continue
        Xs.append(seg)
        ys.append(int(lab))
    if not Xs:
        raise ValueError("%s 未能提取任何完整试次（tmin=%.2f, tmax=%.2f）"
                         % (path, tmin, tmax))
    return np.stack(Xs).astype(np.float64), np.asarray(ys, dtype=int), ch_names, sfreq


# ------------------------------------------------------------------ MAT 解析
def _load_mat_session(path: str, tmin: float, tmax: float
                      ) -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    """解析 BCI-IV-2a MATLAB 发行版（``data`` cell，字段 X/trial/y/fs/classes）。"""
    import scipy.io

    mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "data" not in mat:
        raise KeyError("%s 中没有 'data' 变量（现有键: %s），不是 BCI-IV-2a MAT 布局"
                       % (path, sorted(k for k in mat if not k.startswith("__"))))
    runs = mat["data"]
    runs = [runs] if not isinstance(runs, (list, np.ndarray)) else list(np.atleast_1d(runs))
    Xs, ys = [], []
    sfreq = None
    for run in runs:
        try:
            Xr = np.asarray(run.X, dtype=np.float64)          # (n_times, n_ch)
            trial = np.asarray(run.trial).reshape(-1).astype(int)
            yr = np.asarray(run.y).reshape(-1).astype(int)
            fs = float(np.asarray(run.fs).reshape(-1)[0])
        except AttributeError:
            continue
        if trial.size == 0 or yr.size == 0 or yr.max() == 0:
            continue                                           # 基线 run，无试次
        sfreq = fs if sfreq is None else sfreq
        # MAT 版的 trial 索引指向 **trial 起点**，cue 在其后 2 s
        cue_offset = int(round(2.0 * fs))
        s0 = int(round(float(tmin) * fs))
        s1 = int(round(float(tmax) * fs))
        n_t = s1 - s0
        n_ch = min(Xr.shape[1], len(BCI2A_CH_NAMES))
        for t0, lab in zip(trial, yr):
            a = int(t0) - 1 + cue_offset + s0
            b = a + n_t
            if a < 0 or b > Xr.shape[0]:
                continue
            seg = Xr[a:b, :n_ch].T
            if not np.all(np.isfinite(seg)):
                continue
            Xs.append(seg)
            ys.append(int(lab) - 1)
    if not Xs:
        raise ValueError("%s 未能提取任何完整试次" % path)
    n_ch = Xs[0].shape[0]
    return (np.stack(Xs).astype(np.float64), np.asarray(ys, dtype=int),
            list(BCI2A_CH_NAMES[:n_ch]), float(sfreq or 250.0))


# -------------------------------------------------------------------- 主接口
def load_bci2a(
    root: Optional[str] = None,
    subjects: Optional[Sequence[Any]] = None,
    sessions: Optional[Sequence[Any]] = None,
    tmin: float = 0.5,
    tmax: float = 3.5,
    allow_synthetic: bool = True,
    synthetic_kwargs: Optional[Dict[str, Any]] = None,
    **kw,
) -> EpochsBundle:
    """载入 BCIC-IV-2a。

    Parameters
    ----------
    root : 原始数据目录（含 ``A01T.gdf`` … 或 MATLAB 版 ``.mat``）。
    subjects : 只载入这些被试（整数 1..9 或字符串 ``"A01"``），``None`` = 全部。
    sessions : 只载入这些会话（``1`` = ``T``，``2`` = ``E``），``None`` = 全部。
    tmin, tmax : 分析窗（秒，**相对 cue**），默认 0.5–3.5 s。
    allow_synthetic : 找不到真实数据时是否回落到合成数据。``False`` 时抛
        :class:`FileNotFoundError`。

    Returns
    -------
    :class:`~src.datasets.base.EpochsBundle`。真实数据时 ``name="bci2a"``；
    回落时 ``name`` 以 ``"synthetic"`` 开头。
    """
    files = find_bci2a_files(root)
    want_subj = None
    if subjects is not None:
        want_subj = set()
        for s in subjects:
            want_subj.add(int(str(s).upper().lstrip("A")) if not isinstance(s, int)
                          else int(s))
    want_ses = set(int(s) for s in sessions) if sessions is not None else None

    keys = sorted(set(list(files["gdf"]) + list(files["mat"])))
    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    rows: List[Dict[str, Any]] = []
    ch_names: Optional[List[str]] = None
    sfreq: Optional[float] = None
    errors: List[str] = []

    for key in keys:
        if len(key) < 4:
            continue
        suffix = key[3].upper()
        if suffix not in BCI2A_SESSION_MAP:
            continue
        try:
            subj = int(key[1:3])
        except ValueError:
            continue
        ses = BCI2A_SESSION_MAP[suffix]
        if want_subj is not None and subj not in want_subj:
            continue
        if want_ses is not None and ses not in want_ses:
            continue
        try:
            if key in files["gdf"]:
                lab_path = files["label"].get(key)
                Xi, yi, chn, fs = _load_gdf_session(files["gdf"][key], tmin, tmax,
                                                    label_path=lab_path)
            else:
                Xi, yi, chn, fs = _load_mat_session(files["mat"][key], tmin, tmax)
        except Exception as exc:                       # noqa: BLE001 - 逐文件容错
            errors.append("%s: %s" % (key, exc))
            continue
        if ch_names is None:
            ch_names, sfreq = chn, fs
        elif Xi.shape[1] != len(ch_names):
            errors.append("%s: 通道数 %d 与首个会话 %d 不符，跳过"
                          % (key, Xi.shape[1], len(ch_names)))
            continue
        Xs.append(Xi)
        ys.append(yi)
        for t, lab in enumerate(yi):
            rows.append({"subject": subj, "session": ses, "run": 1, "trial_idx": t,
                         "label": BCI2A_CLASS_NAMES[int(lab)]})

    if Xs:
        if errors:
            warnings.warn("BCIC-IV-2a 部分文件读取失败：\n  " + "\n  ".join(errors),
                          RuntimeWarning)
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        bundle = EpochsBundle(
            X=X, y=y, meta=pd.DataFrame(rows), ch_names=list(ch_names),
            sfreq=float(sfreq), class_names=list(BCI2A_CLASS_NAMES), name="bci2a")
        return bundle

    reason = ("root 不存在或无 A0xT/A0xE 文件" if not errors
              else "找到候选文件但全部解析失败: " + " | ".join(errors[:3]))
    if not allow_synthetic:
        raise FileNotFoundError(
            "未能载入 BCIC-IV-2a（root=%r，%s）。原始数据请从 "
            "https://www.bbci.de/competition/iv/ 获取。" % (root, reason))
    warn_synthetic_fallback("BCIC-IV-2a", root or "", reason,
                            searched=["A0%dT.gdf" % i for i in range(1, 4)] +
                                     ["A0%dE.gdf" % i for i in range(1, 4)])
    sk = dict(n_subjects=9, n_sessions=2, n_trials_per_class=18,
              ch_names=list(BCI2A_CH_NAMES), class_names=list(BCI2A_CLASS_NAMES),
              sfreq=250.0, duration=float(tmax - tmin), seed=0)
    sk.update(synthetic_kwargs or {})
    bundle = make_synthetic_mi(**sk)
    if want_subj is not None:
        keep = np.flatnonzero(bundle.meta["subject"].isin(sorted(want_subj)).to_numpy())
        bundle = bundle.subset(keep)
    if want_ses is not None:
        keep = np.flatnonzero(bundle.meta["session"].isin(sorted(want_ses)).to_numpy())
        bundle = bundle.subset(keep)
    bundle.name = "synthetic_bci2a"
    return bundle
