"""共用样式与绘图基元（RibNex-MI 论文示意图）。

设计原则
--------
* 单个 ``axes`` 覆盖整张画布，数据坐标 **1 单位 = 1 mm**，手工布局。
* 全部字号按最终印刷尺寸给出，最小 6 pt。
* 色板固定为 5 色（见 ``FIGURE_SPECS.md``）；每种语义除颜色外**必须**再叠加
  线型或底纹，以保证灰度打印可区分（见 ``SEMANTIC`` 表）。
* 不依赖任何实验输出：图里出现的所有矩阵都由 10-10 电极几何常量解析导出。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

# --------------------------------------------------------------------------
# 字体 / 输出设置
# --------------------------------------------------------------------------
matplotlib.rcParams["font.sans-serif"] = ["STHeiti", "Songti SC", "Arial Unicode MS"]
matplotlib.rcParams["font.serif"] = ["Songti SC", "Times New Roman"]
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["pdf.fonttype"] = 42       # 嵌入 TrueType，投稿必需
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["hatch.linewidth"] = 0.30
matplotlib.rcParams["lines.solid_capstyle"] = "round"
matplotlib.rcParams["savefig.pad_inches"] = 0.0

MM = 1.0 / 25.4

# --------------------------------------------------------------------------
# 色板（FIGURE_SPECS.md）
# --------------------------------------------------------------------------
BLUE = "#2E5C8A"      # 几何前端（离线）
ORANGE = "#C46A1F"     # 可训练后端 / transductive 提示
GREEN = "#4A8B5C"      # 损失项
PURPLE = "#8A5C9E"     # 关系算子
GREY = "#9AA3AB"       # 消融 / 对照分支
INK = "#1B1B1B"
RED = "#A32020"

#: 语义 -> (颜色, 边框线型, 填充底纹)。颜色之外必带线型/底纹差异 => 灰度可区分。
SEMANTIC = {
    "frontend": (BLUE, "-", None),
    "backend": (ORANGE, "-", "///"),
    "loss": (GREEN, "-", "\\\\\\"),
    "relation": (PURPLE, (0, (1.2, 0.9)), "..."),
    "ablation": (GREY, (0, (2.4, 1.4)), None),
}

# 字号（pt，最终尺寸）
SZ_TINY = 6.0
SZ = 6.4
SZ_MID = 7.0
SZ_TITLE = 7.8
SZ_PANEL = 8.6


def tint(color: str, frac: float) -> Tuple[float, float, float]:
    """把 ``color`` 与白色按 ``frac`` (0=原色, 1=白) 混合。"""
    r, g, b = to_rgb(color)
    f = float(np.clip(frac, 0.0, 1.0))
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def ramp(color: str, light: float = 0.97) -> LinearSegmentedColormap:
    """从接近白到 ``color`` 的单色顺序 colormap（亮度单调 => 灰度可读）。"""
    return LinearSegmentedColormap.from_list("ramp", [tint(color, light), color])


NEUTRAL = LinearSegmentedColormap.from_list("neutral", ["#F4F5F6", "#3A424A"])


# --------------------------------------------------------------------------
# 画布
# --------------------------------------------------------------------------
def new_canvas(w_mm: float, h_mm: float):
    """返回 (fig, ax)，数据坐标即毫米。"""
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.set_autoscale_on(False)
    ax.axis("off")
    ax._canvas_mm = (w_mm, h_mm)  # type: ignore[attr-defined]
    return fig, ax


def finalize(ax) -> None:
    w, h = ax._canvas_mm  # type: ignore[attr-defined]
    ax.set_xlim(0.0, w)
    ax.set_ylim(0.0, h)
    ax.set_aspect("auto")
    ax.axis("off")


def save(fig, path: str, png: Optional[str] = None, dpi: int = 300) -> None:
    fig.savefig(path, format="pdf", transparent=False, facecolor="white")
    if png is not None:
        fig.savefig(png, format="png", dpi=dpi, facecolor="white")


# --------------------------------------------------------------------------
# 基元：文字 / 方框 / 箭头
# --------------------------------------------------------------------------
def T(
    ax,
    x: float,
    y: float,
    s: str,
    size: float = SZ,
    ha: str = "left",
    va: str = "center",
    color: str = INK,
    family: str = "serif",
    weight: str = "normal",
    rotation: float = 0.0,
    zorder: float = 8.0,
    mask: bool = False,
    linespacing: float = 1.25,
):
    """放一段文字。``mask=True`` 时加白色底衬（用于压住穿过的线）。"""
    bbox = None
    if mask:
        bbox = dict(facecolor="white", edgecolor="none", pad=0.6)
    return ax.text(
        x,
        y,
        s,
        fontsize=size,
        ha=ha,
        va=va,
        color=color,
        family=family,
        fontweight=weight,
        rotation=rotation,
        zorder=zorder,
        bbox=bbox,
        linespacing=linespacing,
    )


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    ec: str = INK,
    fc="white",
    lw: float = 0.65,
    ls="-",
    hatch: Optional[str] = None,
    rounding: float = 0.7,
    alpha: float = 1.0,
    zorder: float = 2.0,
):
    """圆角矩形。(x, y) 为左下角。"""
    p = FancyBboxPatch(
        (x + rounding, y + rounding),
        w - 2 * rounding,
        h - 2 * rounding,
        boxstyle="round,pad=%.3f" % rounding,
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle=ls,
        hatch=hatch,
        alpha=alpha,
        zorder=zorder,
        mutation_aspect=1.0,
    )
    ax.add_patch(p)
    return p


def sem_box(ax, x, y, w, h, sem: str, fill: float = 0.90, lw: float = 0.7, **kw):
    """按语义画方框：颜色 + 线型 + 底纹三重编码。"""
    color, ls, hatch = SEMANTIC[sem]
    return box(
        ax, x, y, w, h,
        ec=color, fc=tint(color, fill), ls=ls, hatch=hatch, lw=lw, **kw
    )


def arrow(
    ax,
    p0: Sequence[float],
    p1: Sequence[float],
    color: str = INK,
    lw: float = 0.7,
    ls="-",
    head: float = 2.2,
    zorder: float = 6.0,
    shrink: float = 0.0,
    双向: bool = False,
):
    style = "-|>" if not 双向 else "<|-|>"
    p = FancyArrowPatch(
        tuple(p0),
        tuple(p1),
        arrowstyle=style,
        mutation_scale=head,
        linewidth=lw,
        linestyle=ls,
        color=color,
        shrinkA=shrink,
        shrinkB=shrink,
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def poly_arrow(
    ax,
    pts: Sequence[Sequence[float]],
    color: str = INK,
    lw: float = 0.7,
    ls="-",
    head: float = 2.2,
    zorder: float = 6.0,
):
    """折线 + 末端箭头。"""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=zorder,
            solid_joinstyle="round")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, head=head, zorder=zorder)


def arc_residual(ax, x0, x1, y, depth=2.4, color=INK, lw=0.6, zorder=6.0):
    """残差弧线（下凸），末端带箭头。"""
    xm = 0.5 * (x0 + x1)
    n = 60
    t = np.linspace(0, 1, n)
    xs = x0 + (x1 - x0) * t
    ys = y - depth * np.sin(np.pi * t)
    ax.plot(xs[:-2], ys[:-2], color=color, lw=lw, zorder=zorder)
    arrow(ax, (xs[-3], ys[-3]), (xs[-1], ys[-1]), color=color, lw=lw, head=2.0,
          zorder=zorder)
    return xm


# --------------------------------------------------------------------------
# 基元：矩阵 / 向量条 / 立方体
# --------------------------------------------------------------------------
def matrix_grid(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    M: np.ndarray,
    cmap=None,
    grid: bool = True,
    grid_lw: float = 0.15,
    ec: str = INK,
    lw: float = 0.6,
    zorder: float = 3.0,
    vmin=None,
    vmax=None,
):
    """用 pcolormesh 在 (x, y) 左下角画一个矩阵（第 0 行在上）。"""
    M = np.asarray(M, dtype=float)
    nr, nc = M.shape
    xs = x + np.linspace(0, w, nc + 1)
    ys = y + np.linspace(0, h, nr + 1)
    cmap = NEUTRAL if cmap is None else cmap
    ax.pcolormesh(
        xs,
        ys,
        M[::-1, :],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors=(INK if grid else "none"),
        linewidth=(grid_lw if grid else 0.0),
        zorder=zorder,
        rasterized=False,
    )
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ec, lw=lw,
                           zorder=zorder + 0.4))


def row_highlight(
    ax, x, y, w, h, nr, row, color, hatch=None, ls="-", lw=1.0, zorder=5.0
):
    """高亮矩阵的第 ``row`` 行（0 在上）。"""
    dy = h / nr
    y0 = y + h - (row + 1) * dy
    ax.add_patch(
        Rectangle(
            (x, y0), w, dy,
            facecolor=(tint(color, 0.55) if hatch is None else (1, 1, 1, 0.0)),
            edgecolor=color, lw=lw, ls=ls, hatch=hatch, alpha=0.95, zorder=zorder,
        )
    )
    return (x, y0 + 0.5 * dy)


def vec_bar(
    ax, x, y, w, h, vals, cmap=None, ec=INK, lw=0.6, grid=True, zorder=3.0,
    vmin=None, vmax=None,
):
    """水平长条向量（1 x n 的色条）。"""
    vals = np.asarray(vals, dtype=float).reshape(1, -1)
    matrix_grid(ax, x, y, w, h, vals, cmap=cmap, grid=grid, grid_lw=0.12,
                ec=ec, lw=lw, zorder=zorder, vmin=vmin, vmax=vmax)


def stacked_cube(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    dx: float,
    dy: float,
    face=None,
    top=None,
    side=None,
    ec: str = INK,
    lw: float = 0.6,
    zorder: float = 3.0,
):
    """轴测立方体：正面 (x,y,w,h)，向右上偏移 (dx,dy) 得到顶面/侧面。"""
    face = tint(BLUE, 0.90) if face is None else face
    top = tint(BLUE, 0.72) if top is None else top
    side = tint(BLUE, 0.55) if side is None else side
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy),
                          (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=top, edgecolor=ec, lw=lw,
                         zorder=zorder))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy),
                          (x + w + dx, y + h + dy), (x + w, y + h)],
                         closed=True, facecolor=side, edgecolor=ec, lw=lw,
                         zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=ec, lw=lw,
                           zorder=zorder + 0.3))


# --------------------------------------------------------------------------
# 10-10 电极二维投影坐标（几何常量）
# --------------------------------------------------------------------------
#: BCIC-IV-2a 的 22 通道在 10-10 系统中的等距二维投影。
#: 归一化到头顶单位圆：+x 为右，+y 为前额方向（Cz 在原点）。
#: 与 ``src/graph/physical_graph.electrode_positions`` 的球面坐标投影一致；
#: 在该模块不可用时作为回落表（纯几何常量，不含任何实验信息）。
FALLBACK_POS_2D: Dict[str, Tuple[float, float]] = {
    "Fz": (0.00, 0.40),
    "FC3": (-0.36, 0.21), "FC1": (-0.18, 0.20), "FCz": (0.00, 0.20),
    "FC2": (0.18, 0.20), "FC4": (0.36, 0.21),
    "C5": (-0.60, 0.00), "C3": (-0.40, 0.00), "C1": (-0.20, 0.00),
    "Cz": (0.00, 0.00), "C2": (0.20, 0.00), "C4": (0.40, 0.00),
    "C6": (0.60, 0.00),
    "CP3": (-0.36, -0.21), "CP1": (-0.18, -0.20), "CPz": (0.00, -0.20),
    "CP2": (0.18, -0.20), "CP4": (0.36, -0.21),
    "P1": (-0.19, -0.40), "Pz": (0.00, -0.40), "P2": (0.19, -0.40),
    "POz": (0.00, -0.58),
}

BCI2A_CH_FALLBACK: List[str] = list(FALLBACK_POS_2D.keys())


def electrode_layout_2d(ch_names: Optional[Sequence[str]] = None):
    """返回 (names, pos2d(N,2), used_fallback)。

    优先使用 ``src.graph.physical_graph.electrode_positions`` 的 10-10 球面
    坐标并做方位角等距投影；该模块由另一位 agent 编写，若不存在/签名有变/
    抛异常，则回落到 ``FALLBACK_POS_2D``。
    """
    names: List[str]
    if ch_names is None:
        try:  # pragma: no cover - 取决于并行开发进度
            from src.datasets.base import BCI2A_CH_NAMES  # type: ignore

            names = list(BCI2A_CH_NAMES)
        except Exception:
            names = list(BCI2A_CH_FALLBACK)
    else:
        names = list(ch_names)

    try:  # pragma: no cover
        from src.graph.physical_graph import electrode_positions  # type: ignore

        pos3 = np.asarray(electrode_positions(names), dtype=float)
        if pos3.shape != (len(names), 3):
            raise ValueError("unexpected shape %r" % (pos3.shape,))
        # 方位角等距投影（保持 10-10 的等距行列结构）
        r = np.linalg.norm(pos3, axis=1, keepdims=True)
        r[r == 0] = 1.0
        u = pos3 / r
        theta = np.arccos(np.clip(u[:, 2], -1.0, 1.0))       # 与 +z 夹角
        phi = np.arctan2(u[:, 1], u[:, 0])
        rho = theta / (np.pi / 2.0) * 0.5                     # 赤道 -> 0.5
        pos2 = np.stack([rho * np.cos(phi), rho * np.sin(phi)], axis=1)
        if not np.all(np.isfinite(pos2)):
            raise ValueError("non-finite projection")
        return names, pos2, False
    except Exception:
        pos2 = np.array([FALLBACK_POS_2D[n] for n in names], dtype=float)
        return names, pos2, True


# --------------------------------------------------------------------------
# 纯物理近邻图与 Nexus 四种关系（解析导出，不涉及任何数据）
# --------------------------------------------------------------------------
def phys_knn_graph(pos2: np.ndarray, k: int = 6, sigma: Optional[float] = None):
    """物理 kNN 高斯核图（对称、无自环、归一化到 [0,1]）。即 A0 在 alpha=1 时。"""
    p = np.asarray(pos2, dtype=float)
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    n = d.shape[0]
    if sigma is None:
        srt = np.sort(d, axis=1)
        kk = min(k, n - 1)
        sigma = float(np.median(srt[:, 1:kk + 1]))
    W = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(W, 0.0)
    mask = np.zeros_like(W, dtype=bool)
    kk = min(k, n - 1)
    for i in range(n):
        idx = np.argsort(-W[i])[:kk]
        mask[i, idx] = True
    W = W * (mask | mask.T)
    m = W.max()
    if m > 0:
        W = W / m
    return W


def nexus_relations(A0: np.ndarray, eps: float = 1e-8):
    """由 A0 解析导出 (S, R, N_hat, c)，全部无可学习参数。"""
    A = np.asarray(A0, dtype=float)
    n = A.shape[0]

    S = A / (A.sum(axis=1, keepdims=True) + eps)

    cost = np.where(A > 0, 1.0 / (A + eps), np.inf)
    np.fill_diagonal(cost, 0.0)
    rho = cost.copy()
    for kk in range(n):  # Floyd-Warshall
        rho = np.minimum(rho, rho[:, kk][:, None] + rho[kk, :][None, :])
    nz = rho[(rho > 0) & np.isfinite(rho)]
    sig = float(np.median(nz)) if nz.size else 1.0
    R = np.exp(-(np.minimum(rho, 1e6) ** 2) / (2.0 * sig ** 2))
    R = R / (R.sum(axis=1, keepdims=True) + eps)

    AI = A + np.eye(n)
    dtil = AI.sum(axis=1)
    Dm = np.diag(1.0 / np.sqrt(dtil))
    N_hat = Dm @ AI @ Dm

    w, v = np.linalg.eigh(A)
    c = np.abs(v[:, int(np.argmax(w))])
    c = n * c / (np.abs(c).sum() + eps)
    return S, R, N_hat, c


# --------------------------------------------------------------------------
# 小插图基元
# --------------------------------------------------------------------------
def inset_eeg(ax, x, y, w, h, n=4, color=BLUE, lw=0.45, seed=3, zorder=4.0):
    """n 条叠放的 EEG 波形。"""
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, 220)
    for i in range(n):
        f = 6 + 3 * i
        s = (np.sin(2 * np.pi * f * t + rng.rand() * 6)
             * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t + i))
             + 0.35 * rng.randn(t.size))
        s = s / (np.abs(s).max() + 1e-9)
        yy = y + h * (n - i - 0.5) / n + s * (h / n) * 0.38
        ax.plot(x + w * t, yy, color=color, lw=lw, zorder=zorder)


def inset_bands(ax, x, y, w, h, bands, colors, lw=0.55, zorder=4.0):
    """Nb 条窄带频响曲线（示意）。"""
    f = np.linspace(6, 33, 300)
    for (lo, hi), c in zip(bands, colors):
        mu, sd = 0.5 * (lo + hi), 0.30 * (hi - lo)
        g = np.exp(-0.5 * ((f - mu) / sd) ** 4)
        ax.plot(x + w * (f - 6) / 27.0, y + h * 0.12 + g * h * 0.80,
                color=c, lw=lw, zorder=zorder)
    ax.plot([x, x + w], [y + h * 0.12] * 2, color=GREY, lw=0.35, zorder=zorder - 1)


def inset_windows(ax, x, y, w, h, nw=3, color=BLUE, zorder=4.0, labels=True):
    """时间轴上并列 nw 个矩形窗。"""
    ax.plot([x, x + w], [y, y], color=INK, lw=0.4, zorder=zorder)
    pad = 0.06 * w
    seg = (w - 2 * pad) / nw
    for m in range(nw):
        x0 = x + pad + m * seg
        ax.add_patch(Rectangle((x0 + 0.06 * seg, y), seg * 0.88, h * 0.78,
                               facecolor=tint(color, 0.78 - 0.14 * m),
                               edgecolor=color, lw=0.4, zorder=zorder))
        if labels:
            T(ax, x0 + 0.5 * seg, y - 1.05, r"$m{=}%d$" % (m + 1),
              size=SZ_TINY, ha="center", va="center")


def cross_mark(ax, x, y, s=1.5, color=RED, lw=1.3, zorder=9.0):
    """手绘的红色 ✗（Songti SC 无 U+2717 字形，避免缺字）。"""
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=lw, zorder=zorder,
            solid_capstyle="round")
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=lw, zorder=zorder,
            solid_capstyle="round")


# --------------------------------------------------------------------------
# 自动排版体检：文字出框 / 文字互相重叠
# --------------------------------------------------------------------------
def audit(fig, ax, tag: str = "", max_pairs: int = 40, tol: float = 0.35) -> int:
    """检查所有 Text 的实际包围盒：出框与两两重叠。返回问题数。"""
    w, h = ax._canvas_mm  # type: ignore[attr-defined]
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    items = []
    for t in ax.texts:
        s = t.get_text()
        if not s.strip():
            continue
        bb = t.get_window_extent(renderer=rd)
        (x0, y0) = inv.transform((bb.x0, bb.y0))
        (x1, y1) = inv.transform((bb.x1, bb.y1))
        items.append((s.replace("\n", "|")[:34], x0, y0, x1, y1))

    problems = 0
    print("[audit %s] %d text artists" % (tag, len(items)))
    for (s, x0, y0, x1, y1) in items:
        if x0 < -0.2 or y0 < -0.2 or x1 > w + 0.2 or y1 > h + 0.2:
            print("  OUT   %-36s x[%.1f,%.1f] y[%.1f,%.1f]" % (s, x0, x1, y0, y1))
            problems += 1
    shown = 0
    for i in range(len(items)):
        si, ax0, ay0, ax1, ay1 = items[i]
        for j in range(i + 1, len(items)):
            sj, bx0, by0, bx1, by1 = items[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox > tol and oy > tol:
                problems += 1
                shown += 1
                if shown <= max_pairs:
                    print("  OVER  %-30s <> %-30s  (%.1f x %.1f mm)"
                          % (si, sj, ox, oy))
    if shown > max_pairs:
        print("  ... %d more overlapping pairs" % (shown - max_pairs))
    print("[audit %s] problems = %d" % (tag, problems))
    return problems


def scalp_mini(ax, cx, cy, r, names, pos2, weights, cmap=None, lw=0.4,
               zorder=4.0, dot=0.62, label_ch=()):
    """头皮俯视小图：色深表示权重（示意，不标数值）。"""
    cmap = ramp(ORANGE, 0.94) if cmap is None else cmap
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=GREY, lw=lw,
                        zorder=zorder))
    ax.add_patch(Polygon([(cx - 0.13 * r, cy + r), (cx, cy + 1.20 * r),
                          (cx + 0.13 * r, cy + r)], closed=True,
                         facecolor="white", edgecolor=GREY, lw=lw, zorder=zorder))
    wmin, wmax = float(np.min(weights)), float(np.max(weights))
    span = (wmax - wmin) or 1.0
    for nm, (ex, ey), wv in zip(names, pos2, weights):
        px = cx + ex * r / 0.62
        py = cy + ey * r / 0.62
        ax.add_patch(Circle((px, py), dot, facecolor=cmap((wv - wmin) / span),
                            edgecolor=INK, lw=0.22, zorder=zorder + 1))
        if nm in label_ch:
            T(ax, px, py - 1.55, nm, size=SZ_TINY, ha="center", va="center")
