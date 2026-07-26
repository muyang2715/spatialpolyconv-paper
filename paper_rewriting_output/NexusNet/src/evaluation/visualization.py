r"""可视化工具（matplotlib，无 GUI 后端）。

所有函数

* 都接受一个 ``ax`` 参数（``None`` 时自建 figure），返回 ``matplotlib.axes.Axes``；
* 都不写文件——落盘统一由 :func:`save_figure` 完成（同时输出 PDF + PNG，
  PDF 供论文 ``\includegraphics`` 使用）；
* 合成数据来源的图，标题会由调用方加 ``[SYNTHETIC]`` 前缀（本模块提供
  :func:`synthetic_title` 帮助函数，避免忘记）。

⚠️ 本模块不含任何硬编码的"示例结果数值"。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

__all__ = [
    "save_figure",
    "synthetic_title",
    "plot_confusion_matrix",
    "plot_training_curves",
    "plot_relation_matrices",
    "plot_node_importance",
    "plot_fiber_trajectory",
    "plot_metric_bars",
    "plot_shot_curve",
]

_CMAP_SEQ = "viridis"
_CMAP_DIV = "RdBu_r"


def synthetic_title(title: str, is_synthetic: bool) -> str:
    """合成数据的图标题统一加 ``[SYNTHETIC]`` 前缀。"""
    return ("[SYNTHETIC] " + title) if is_synthetic else title


def save_figure(fig: "plt.Figure", path_noext: str, dpi: int = 200,
                formats: Sequence[str] = ("pdf", "png"), close: bool = True) -> List[str]:
    """保存图到 ``path_noext.{pdf,png}``，返回实际写出的路径列表。"""
    d = os.path.dirname(os.path.abspath(path_noext))
    if d:
        os.makedirs(d, exist_ok=True)
    out: List[str] = []
    for ext in formats:
        p = "%s.%s" % (path_noext, ext)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        out.append(p)
    if close:
        plt.close(fig)
    return out


def _ax(ax: Optional["plt.Axes"], figsize: Tuple[float, float]) -> "plt.Axes":
    if ax is not None:
        return ax
    _, a = plt.subplots(figsize=figsize)
    return a


# ====================================================================== 混淆矩阵
def plot_confusion_matrix(cm: np.ndarray, class_names: Optional[Sequence[str]] = None,
                          normalize: bool = True, ax: Optional["plt.Axes"] = None,
                          title: str = "Confusion matrix",
                          cmap: str = "Blues") -> "plt.Axes":
    r"""混淆矩阵热图。

    ``normalize=True`` 时按**真实类别**行归一化（即每行是召回率分布
    :math:`P(\hat y = j \mid y = i)`），这是 MI 论文的常规口径。
    """
    cm = np.asarray(cm, dtype=float)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("混淆矩阵应为方阵，收到 %s" % (cm.shape,))
    K = cm.shape[0]
    show = cm.copy()
    if normalize:
        row = show.sum(axis=1, keepdims=True)
        show = np.divide(show, np.where(row == 0, 1.0, row))
    a = _ax(ax, (1.1 * K + 1.6, 1.0 * K + 1.4))
    im = a.imshow(show, cmap=cmap, vmin=0.0, vmax=show.max() if show.max() > 0 else 1.0)
    names = list(class_names) if class_names is not None else [str(i) for i in range(K)]
    a.set_xticks(range(K), labels=names, rotation=45, ha="right")
    a.set_yticks(range(K), labels=names)
    a.set_xlabel("Predicted")
    a.set_ylabel("True")
    a.set_title(title)
    thr = show.max() / 2.0 if show.max() > 0 else 0.5
    fmt = "%.2f" if normalize else "%d"
    for i in range(K):
        for j in range(K):
            a.text(j, i, fmt % show[i, j], ha="center", va="center",
                   color="white" if show[i, j] > thr else "black", fontsize=8)
    a.figure.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    return a


# ====================================================================== 训练曲线
def plot_training_curves(history: Dict[str, Sequence[float]],
                         keys: Optional[Sequence[str]] = None,
                         ax: Optional["plt.Axes"] = None,
                         title: str = "Training curves") -> "plt.Axes":
    """画 :func:`src.training.engine.train_one_fold` 返回的 ``history``。

    默认画 ``train_loss / val_loss / train_acc / val_acc``（存在的才画）；
    损失与准确率共用左轴，因此建议只挑同量纲的键。
    """
    keys = list(keys) if keys is not None else \
        [k for k in ("train_loss", "val_loss", "train_acc", "val_acc") if k in history]
    a = _ax(ax, (5.5, 3.5))
    for k in keys:
        v = np.asarray(history[k], dtype=float)
        a.plot(np.arange(1, len(v) + 1), v, label=k, linewidth=1.4)
    a.set_xlabel("Epoch")
    a.set_ylabel("Value")
    a.set_title(title)
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    return a


# ====================================================================== Nexus 关系
def plot_relation_matrices(relations: Dict[str, np.ndarray],
                           ch_names: Optional[Sequence[str]] = None,
                           title: str = "Nexus relations",
                           max_ticks: int = 22) -> "plt.Figure":
    r"""并排画四种 Nexus 关系矩阵（``centrality`` 为向量时画成条形图）。

    返回 ``Figure``（不是 ``Axes``，因为是多子图）。
    """
    names = [k for k in ("spatial", "route", "neighbor", "centrality") if k in relations]
    if not names:
        raise ValueError("relations 里没有可画的关系（期望 spatial/route/neighbor/centrality）")
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.4))
    if len(names) == 1:
        axes = [axes]
    for a, name in zip(np.ravel(axes), names):
        M = np.asarray(relations[name], dtype=float)
        if M.ndim == 1:
            a.bar(np.arange(len(M)), M, color="#4C72B0")
            a.set_title("%s (vector)" % name)
            a.set_xlabel("Electrode index")
            continue
        im = a.imshow(M, cmap=_CMAP_SEQ)
        a.set_title(name)
        if ch_names is not None and len(ch_names) <= max_ticks:
            a.set_xticks(range(len(ch_names)), labels=list(ch_names), rotation=90, fontsize=5)
            a.set_yticks(range(len(ch_names)), labels=list(ch_names), fontsize=5)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ====================================================================== 节点重要性
def plot_node_importance(values: np.ndarray, ch_names: Sequence[str],
                         ax: Optional["plt.Axes"] = None,
                         title: str = "Node importance",
                         use_positions: bool = True,
                         cmap: str = _CMAP_DIV) -> "plt.Axes":
    r"""节点（电极）重要性图。

    ``use_positions=True`` 时**延迟导入** :func:`src.graph.physical_graph.electrode_positions`
    取 10-10 球面坐标，把节点按头皮位置散点画出（类 topomap 的散点版，
    不做球面插值——插值需要额外假设，论文图里会写清是散点）。
    该模块不可用时自动回落成按通道名排序的条形图，并在标题后加 ``(bar fallback)``。
    """
    v = np.asarray(values, dtype=float).reshape(-1)
    if len(v) != len(ch_names):
        raise ValueError("values 长度 %d 与 ch_names 长度 %d 不符" % (len(v), len(ch_names)))
    pos = None
    if use_positions:
        try:
            from src.graph.physical_graph import electrode_positions  # 延迟导入
            pos = np.asarray(electrode_positions(list(ch_names)), dtype=float)
            if pos.ndim != 2 or pos.shape[0] != len(ch_names) or pos.shape[1] < 2:
                pos = None
        except Exception:
            pos = None
    if pos is None:
        a = _ax(ax, (max(4.0, 0.28 * len(v)), 3.0))
        a.bar(np.arange(len(v)), v, color="#4C72B0")
        a.set_xticks(range(len(v)), labels=list(ch_names), rotation=90, fontsize=6)
        a.set_ylabel("Importance")
        a.set_title(title + " (bar fallback)")
        a.grid(alpha=0.3, axis="y")
        return a
    a = _ax(ax, (4.4, 4.0))
    lim = float(np.abs(v).max()) or 1.0
    sc = a.scatter(pos[:, 0], pos[:, 1], c=v, s=260, cmap=cmap, vmin=-lim, vmax=lim,
                   edgecolors="k", linewidths=0.5)
    for (x, yy), name in zip(pos[:, :2], ch_names):
        a.annotate(str(name), (x, yy), fontsize=5, ha="center", va="center")
    a.add_patch(plt.Circle((0, 0), 1.02 * np.abs(pos[:, :2]).max(), fill=False,
                           color="gray", linewidth=1.0))
    a.set_aspect("equal")
    a.set_axis_off()
    a.set_title(title)
    a.figure.colorbar(sc, ax=a, fraction=0.046, pad=0.04)
    return a


# ====================================================================== 纤维轨迹
def plot_fiber_trajectory(F: np.ndarray, node: int, n_bands: int, n_windows: int,
                          trial: int = 0, ax: Optional["plt.Axes"] = None,
                          title: Optional[str] = None,
                          reduce_dim: str = "norm") -> "plt.Axes":
    r"""画单个节点的纤维在子窗轴上的演化（"纤维沿底空间点的局部轨迹"示意）。

    ``F`` 形状 ``(B,N,S,N)``，``s = b*Nw + m``（SPEC §1）。对每个频带 :math:`b`
    画一条曲线，横轴是子窗索引 :math:`m`：

    * ``reduce_dim="norm"``  纵轴 = :math:`\lVert t^{b,m}_n\rVert_2`
    * ``reduce_dim="self"``  纵轴 = :math:`t^{b,m}_n[n]`（该节点的自方差项）
    """
    F = np.asarray(F, dtype=float)
    if F.ndim != 4:
        raise ValueError("F 应为 (B,N,S,N)，收到 %s" % (F.shape,))
    B, N, S, Nf = F.shape
    if S != n_bands * n_windows:
        raise ValueError("S=%d != n_bands*n_windows=%d" % (S, n_bands * n_windows))
    v = F[trial, node].reshape(n_bands, n_windows, Nf)
    if reduce_dim == "norm":
        curves = np.linalg.norm(v, axis=-1)
        ylab = r"$\|t^{b,m}_n\|_2$"
    elif reduce_dim == "self":
        curves = v[..., node]
        ylab = r"$t^{b,m}_n[n]$"
    else:
        raise ValueError("reduce_dim 只能是 'norm' 或 'self'")
    a = _ax(ax, (5.0, 3.2))
    for b in range(n_bands):
        a.plot(np.arange(n_windows), curves[b], marker="o", linewidth=1.3,
               label="band %d" % b)
    a.set_xlabel("Time sub-window index $m$")
    a.set_ylabel(ylab)
    a.set_xticks(range(n_windows))
    a.set_title(title or ("Fiber trajectory (node %d, trial %d)" % (node, trial)))
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    return a


# ====================================================================== 结果条形图
def plot_metric_bars(df_long: "Any", metric: str = "accuracy",
                     models: Optional[Sequence[str]] = None,
                     ax: Optional["plt.Axes"] = None,
                     title: Optional[str] = None) -> "plt.Axes":
    """按模型画 ``mean ± std``（跨被试）条形图。

    ``df_long`` 是 :data:`src.utils.io.RESULT_COLUMNS` 长表。缺数据的模型直接不画
    （不填补任何数值）。
    """
    import pandas as pd

    df = pd.DataFrame(df_long)
    sub = df[df["metric"] == metric]
    if sub.empty:
        raise ValueError("长表里没有 metric=%r 的行" % metric)
    g = sub.groupby("model")["value"].agg(["mean", "std", "count"])
    if models is not None:
        g = g.reindex([m for m in models if m in g.index])
    a = _ax(ax, (max(4.0, 0.7 * len(g)), 3.4))
    x = np.arange(len(g))
    a.bar(x, g["mean"].to_numpy(), yerr=np.nan_to_num(g["std"].to_numpy()),
          capsize=3, color="#4C72B0")
    a.set_xticks(x, labels=list(g.index), rotation=30, ha="right", fontsize=8)
    a.set_ylabel(metric)
    a.set_title(title or ("%s (mean ± std over %d folds)" % (metric, int(g["count"].max()))))
    a.grid(alpha=0.3, axis="y")
    return a


def plot_shot_curve(df_long: "Any", metric: str = "accuracy",
                    ax: Optional["plt.Axes"] = None,
                    title: Optional[str] = None) -> "plt.Axes":
    """少样本曲线：横轴 shot 数，纵轴指标 ``mean ± std``。

    要求 ``model`` 列形如 ``<name>@shot<K>``（见 :func:`src.training.few_shot.run_few_shot`）。
    """
    import pandas as pd

    df = pd.DataFrame(df_long)
    sub = df[(df["metric"] == metric) & df["model"].astype(str).str.contains("@shot")].copy()
    if sub.empty:
        raise ValueError("长表里没有 @shot 形式的模型名，无法画少样本曲线")
    sub["base"] = sub["model"].astype(str).str.split("@shot").str[0]
    sub["shot"] = sub["model"].astype(str).str.split("@shot").str[1].astype(int)
    a = _ax(ax, (5.0, 3.4))
    for base, grp in sub.groupby("base"):
        g = grp.groupby("shot")["value"].agg(["mean", "std"]).sort_index()
        a.errorbar(g.index.to_numpy(), g["mean"].to_numpy(),
                   yerr=np.nan_to_num(g["std"].to_numpy()), marker="o",
                   capsize=3, label=str(base), linewidth=1.4)
    a.set_xlabel("Calibration trials per class (shots)")
    a.set_ylabel(metric)
    a.set_title(title or ("Few-shot calibration (%s)" % metric))
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    return a
