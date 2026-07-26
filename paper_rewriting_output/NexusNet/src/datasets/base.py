"""数据容器与合成数据发生器（集成底座，两个代码 agent 共用）。

核心数据结构 :class:`EpochsBundle`：

* ``X``    ``(n_trials, n_channels, n_times)``  float64，单位 μV，已带通/未带通由 pipeline 决定
* ``y``    ``(n_trials,)``                      int，0..n_classes-1
* ``meta`` ``pandas.DataFrame``，行数 == n_trials，必含列
           ``[subject, session, run, trial_idx, label]``
* ``ch_names``  长度 n_channels 的电极名（10-20/10-10 命名，大写，如 ``"C3"``）
* ``sfreq``     采样率 (Hz)
* ``class_names`` 长度 n_classes 的类别名

任何数据集读取器都必须返回 :class:`EpochsBundle`，这样下游几何/图/模型代码
与具体数据集解耦。**不要**在下游代码里假设通道数是 22。
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

META_COLUMNS = ["subject", "session", "run", "trial_idx", "label"]


@dataclasses.dataclass
class EpochsBundle:
    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    ch_names: List[str]
    sfreq: float
    class_names: List[str]
    name: str = "unnamed"

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ 校验
    def validate(self) -> "EpochsBundle":
        if self.X.ndim != 3:
            raise ValueError("X 应为 (n_trials, n_channels, n_times)，收到 %s" % (self.X.shape,))
        n_tr, n_ch, n_t = self.X.shape
        if self.y.shape != (n_tr,):
            raise ValueError("y 形状 %s 与 X 的试次数 %d 不符" % (self.y.shape, n_tr))
        if len(self.ch_names) != n_ch:
            raise ValueError("ch_names 长度 %d 与通道数 %d 不符" % (len(self.ch_names), n_ch))
        if len(self.meta) != n_tr:
            raise ValueError("meta 行数 %d 与试次数 %d 不符" % (len(self.meta), n_tr))
        missing = set(META_COLUMNS) - set(self.meta.columns)
        if missing:
            raise ValueError("meta 缺少列 %s" % sorted(missing))
        if not np.all(np.isfinite(self.X)):
            raise ValueError("X 含 NaN/Inf")
        if self.y.min() < 0 or self.y.max() >= len(self.class_names):
            raise ValueError("y 取值超出 class_names 范围")
        return self

    # ------------------------------------------------------------------ 属性
    @property
    def n_trials(self) -> int:
        return self.X.shape[0]

    @property
    def n_channels(self) -> int:
        return self.X.shape[1]

    @property
    def n_times(self) -> int:
        return self.X.shape[2]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def subjects(self) -> List:
        return sorted(self.meta["subject"].unique().tolist())

    @property
    def sessions(self) -> List:
        return sorted(self.meta["session"].unique().tolist())

    # ------------------------------------------------------------------ 切片
    def subset(self, idx: Sequence[int], name_suffix: str = "") -> "EpochsBundle":
        idx = np.asarray(idx, dtype=int)
        return EpochsBundle(
            X=self.X[idx].copy(),
            y=self.y[idx].copy(),
            meta=self.meta.iloc[idx].reset_index(drop=True),
            ch_names=list(self.ch_names),
            sfreq=self.sfreq,
            class_names=list(self.class_names),
            name=self.name + name_suffix,
        )

    def select_channels(self, keep: Sequence[str]) -> "EpochsBundle":
        """按电极名筛选/重排通道（用于跨数据集共同电极映射）。"""
        pos = {c: i for i, c in enumerate(self.ch_names)}
        missing = [c for c in keep if c not in pos]
        if missing:
            raise KeyError("以下电极不存在: %s" % missing)
        order = [pos[c] for c in keep]
        out = EpochsBundle(
            X=self.X[:, order, :].copy(),
            y=self.y.copy(),
            meta=self.meta.copy(),
            ch_names=list(keep),
            sfreq=self.sfreq,
            class_names=list(self.class_names),
            name=self.name,
        )
        return out

    def describe(self) -> pd.DataFrame:
        """每个 (subject, session) 的试次数与类别分布，供数据审计脚本使用。"""
        g = self.meta.groupby(["subject", "session", "label"]).size().rename("n").reset_index()
        return g.pivot_table(index=["subject", "session"], columns="label",
                             values="n", fill_value=0).reset_index()


# ====================================================================== 合成数据
#: BCIC-IV-2a 官方 22 通道蒙太奇顺序（用于合成数据与图构建的默认电极名）
BCI2A_CH_NAMES = [
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2",
    "POz",
]

#: BCIC-IV-2a 的四类：左手 / 右手 / 双脚 / 舌部运动想象。
#: 注意：**不是**握拳、张手、伸展、握物等具体手部动作。
BCI2A_CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]


def make_synthetic_mi(
    n_subjects: int = 3,
    n_sessions: int = 2,
    n_trials_per_class: int = 12,
    n_channels: Optional[int] = None,
    ch_names: Optional[List[str]] = None,
    class_names: Optional[List[str]] = None,
    sfreq: float = 250.0,
    duration: float = 4.0,
    seed: int = 0,
    session_shift: float = 0.35,
    subject_shift: float = 0.5,
    snr: float = 0.6,
) -> EpochsBundle:
    """生成结构可控的**合成**运动想象 EEG，用于冒烟测试与 CI。

    信号模型：每个类别在若干"源"电极上调制 mu/beta 频段振幅（模拟 ERD/ERS），
    并叠加空间相关的 1/f 背景噪声。``session_shift`` / ``subject_shift`` 通过
    随机空间混合矩阵引入会话级、被试级协方差漂移，使跨会话/跨被试评估协议
    在合成数据上也具有非平凡难度。

    仅用于验证代码通路，**任何论文数值都不得来自此函数**。
    """
    rng = np.random.default_rng(seed)
    if ch_names is None:
        if n_channels is None:
            ch_names = list(BCI2A_CH_NAMES)
        else:
            ch_names = list(BCI2A_CH_NAMES[:n_channels]) if n_channels <= len(BCI2A_CH_NAMES) \
                else ["CH%02d" % i for i in range(n_channels)]
    n_ch = len(ch_names)
    if class_names is None:
        class_names = list(BCI2A_CLASS_NAMES)
    n_cls = len(class_names)
    n_t = int(round(duration * sfreq))
    t = np.arange(n_t) / sfreq

    # 每类的"源"模式：在通道空间上的固定权重向量 + 特征频率
    class_patterns = rng.normal(size=(n_cls, n_ch))
    class_patterns /= np.linalg.norm(class_patterns, axis=1, keepdims=True)
    class_freqs = np.linspace(9.0, 26.0, n_cls)

    Xs, ys, rows = [], [], []
    for s in range(1, n_subjects + 1):
        A_subj = np.eye(n_ch) + subject_shift * rng.normal(size=(n_ch, n_ch)) / np.sqrt(n_ch)
        for ses in range(1, n_sessions + 1):
            A_ses = np.eye(n_ch) + session_shift * rng.normal(size=(n_ch, n_ch)) / np.sqrt(n_ch)
            mix = A_ses @ A_subj
            trial_idx = 0
            for c in range(n_cls):
                for _ in range(n_trials_per_class):
                    # 1/f 背景噪声
                    spec = rng.normal(size=(n_ch, n_t // 2 + 1)) + \
                        1j * rng.normal(size=(n_ch, n_t // 2 + 1))
                    freqs = np.fft.rfftfreq(n_t, d=1.0 / sfreq)
                    spec /= np.sqrt(np.maximum(freqs, 1.0))[None, :]
                    noise = np.fft.irfft(spec, n=n_t)
                    noise /= np.std(noise, axis=1, keepdims=True) + 1e-12
                    # 类别相关振荡（含随机相位与振幅抖动）
                    phase = rng.uniform(0, 2 * np.pi)
                    amp = 1.0 + 0.25 * rng.normal()
                    osc = amp * np.sin(2 * np.pi * class_freqs[c] * t + phase)
                    env = 1.0 / (1.0 + np.exp(-(t - 0.7) * 6.0))  # 刺激后逐渐增强
                    src = np.outer(class_patterns[c], osc * env)
                    x = mix @ (noise + snr * src)
                    Xs.append(x)
                    ys.append(c)
                    rows.append(
                        {
                            "subject": s,
                            "session": ses,
                            "run": 1 + trial_idx // max(n_cls * n_trials_per_class // 6, 1),
                            "trial_idx": trial_idx,
                            "label": class_names[c],
                        }
                    )
                    trial_idx += 1

    X = np.stack(Xs).astype(np.float64)
    y = np.asarray(ys, dtype=int)
    meta = pd.DataFrame(rows)
    # 打乱试次顺序，避免下游代码依赖类别有序
    perm = rng.permutation(len(y))
    return EpochsBundle(
        X=X[perm], y=y[perm], meta=meta.iloc[perm].reset_index(drop=True),
        ch_names=ch_names, sfreq=sfreq, class_names=class_names, name="synthetic_mi",
    )
