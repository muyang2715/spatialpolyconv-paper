#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 ``figures/Fig1_architecture.pdf``（RibNex-MI 总体架构，跨栏）。

纯示意图：**不读取任何实验输出**。图中出现的所有矩阵都由 10-10 电极几何常量
解析导出（物理近邻图 A0 及其四种 Nexus 关系、几何核的对数映射），因此不含任何
被试数据，也不含任何实验数值。

用法::

    ./.venv/bin/python figures/make_fig1_architecture.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _style import (  # noqa: E402
    BLUE, GREEN, GREY, INK, NEUTRAL, ORANGE, PURPLE, RED,
    SZ, SZ_MID, SZ_TINY, SZ_TITLE,
    T, arc_residual, arrow, audit, box, cross_mark, electrode_layout_2d,
    finalize, inset_bands, inset_eeg, inset_windows, matrix_grid, new_canvas,
    nexus_relations, phys_knn_graph, poly_arrow, ramp, row_highlight, save,
    scalp_mini, sem_box, stacked_cube, tint, vec_bar,
)

W, H = 180.0, 85.0
SUB12 = ["Fz", "FC3", "FCz", "FC4", "C3", "Cz", "C4",
         "CP3", "CPz", "CP4", "Pz", "POz"]
BANDS = [(8.0, 12.0), (12.0, 16.0), (16.0, 24.0), (24.0, 30.0)]

AX0, AX1 = 2.0, 43.0
AROWS = (62.8, 44.6, 26.4)
ABW, ABH = 25.0, 14.4


def demo_matrices():
    """全部由电极几何常量解析导出，不涉及任何数据。"""
    names, pos2, fell_back = electrode_layout_2d()
    idx = [names.index(n) for n in SUB12]
    A12 = phys_knn_graph(pos2[idx], k=4)
    S, R, N_hat, c = nexus_relations(A12)

    p = pos2[idx]
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    K = np.exp(-(d ** 2) / (2 * (0.32 ** 2))) + 0.35 * np.eye(len(idx))
    w, v = np.linalg.eigh(K)
    Tan = (v * np.log(np.maximum(w, 1e-6))) @ v.T           # Logm(K)，对称

    A22 = phys_knn_graph(pos2, k=6)
    _, _, _, c22 = nexus_relations(A22)
    return names, pos2, fell_back, S, R, N_hat, c, K, Tan, c22


# --------------------------------------------------------------------------
def header(ax):
    box(ax, 1.0, 81.4, 114.4, 3.4, ec=BLUE, fc=tint(BLUE, 0.90), lw=0.5,
        rounding=0.5, zorder=1.0)
    T(ax, 2.8, 83.1, "离线：逐折拟合，无标签（所有 fit 只用训练折）",
      size=SZ_MID, family="sans-serif", color=BLUE, va="center")
    box(ax, 117.0, 81.4, 62.0, 3.4, ec=ORANGE, fc=tint(ORANGE, 0.90), lw=0.5,
        rounding=0.5, zorder=1.0)
    T(ax, 118.8, 83.1, "在线：可训练", size=SZ_MID, family="sans-serif",
      color=ORANGE, va="center")

    ax.plot([116.2, 116.2], [46.0, 81.0], color=INK, lw=0.6,
            ls=(0, (2.0, 1.4)), zorder=5)
    T(ax, 116.2, 79.4, "训练折", size=SZ_TINY, ha="center", va="center",
      color=INK, mask=True, zorder=9)

    T(ax, 1.5, 79.4, "A  几何前端（离线，SPD 流形）", size=SZ_TITLE,
      family="sans-serif", color=BLUE, va="center")
    T(ax, 70.8, 79.4, "B  节点保持的纤维构造（核心）", size=SZ_TITLE,
      family="sans-serif", color=BLUE, va="center")
    T(ax, 124.0, 79.4, "C  可训练后端", size=SZ_TITLE, family="sans-serif",
      color=ORANGE, va="center")


# --------------------------------------------------------------------------
def panel_A(ax, K):
    for bx in (AX0, AX1):
        for by in AROWS:
            sem_box(ax, bx, by, ABW, ABH, "frontend", fill=0.945, lw=0.7)

    def head(bx, by, s):
        T(ax, bx + 1.5, by + ABH - 2.2, s, size=SZ, family="sans-serif",
          color=BLUE, va="center")

    bx, by = AX0, AROWS[0]
    head(bx, by, "① 原始试次 $X$")
    T(ax, bx + 1.5, by + ABH - 4.9, r"$(B,N,T)$", size=SZ, va="center")
    inset_eeg(ax, bx + 1.5, by + 1.2, 21.5, 7.0, n=4, color=BLUE, seed=5)

    bx, by = AX1, AROWS[0]
    head(bx, by, "② 多频带零相位滤波")
    T(ax, bx + 1.5, by + ABH - 4.9, r"$N_b{=}4$：8-12 / 12-16 /", size=SZ_TINY,
      va="center")
    T(ax, bx + 1.5, by + ABH - 7.0, r"16-24 / 24-30 Hz", size=SZ_TINY,
      va="center")
    inset_bands(ax, bx + 1.5, by + 1.0, 21.5, 5.2, BANDS,
                [tint(BLUE, f) for f in (0.55, 0.35, 0.15, 0.0)])

    bx, by = AX0, AROWS[1]
    head(bx, by, "③ 时间子窗切分")
    T(ax, bx + 1.5, by + ABH - 4.9, r"$N_w{=}3$ 个 $1$ s 窗", size=SZ_TINY,
      va="center")
    T(ax, bx + 1.5, by + ABH - 7.0, r"起点 $0.5$ / $1.5$ / $2.5$ s",
      size=SZ_TINY, va="center")
    inset_windows(ax, bx + 3.0, by + 2.8, 18.5, 3.0, nw=3, color=BLUE)

    bx, by = AX1, AROWS[1]
    head(bx, by, "④ 协方差估计 OAS")
    T(ax, bx + 1.5, by + ABH - 5.4,
      r"$C=\dfrac{XX^{\top}}{T_w-1}+\epsilon I$", size=SZ_TINY, va="center")
    T(ax, bx + 1.5, by + ABH - 8.8, r"$\in\mathcal{S}_{++}^{N}$",
      size=SZ_TINY, va="center")
    matrix_grid(ax, bx + 16.6, by + 1.3, 6.6, 6.6, K, cmap=ramp(BLUE, 0.96),
                grid=True, grid_lw=0.10, lw=0.4)
    T(ax, bx + 1.5, by + 2.1, "对称、对角强", size=SZ_TINY, va="center",
      color=GREY)

    bx, by = AX0, AROWS[2]
    head(bx, by, "⑤ 会话重心化")
    T(ax, bx + 1.5, by + ABH - 5.2, r"$\tilde{C}=M^{-1/2}\,C\,M^{-1/2}$",
      size=SZ_TINY, va="center")
    box(ax, bx + 1.0, by + 0.9, 22.8, 6.6, ec=ORANGE, fc=tint(ORANGE, 0.78),
        lw=0.6, rounding=0.5, zorder=4)
    T(ax, bx + 1.9, by + 6.0, "transductive：", size=SZ_TINY,
      color="#7A3F0C", va="center", zorder=9)
    T(ax, bx + 1.9, by + 4.0, r"测试会话的 $M$ 由其", size=SZ_TINY,
      color="#7A3F0C", va="center", zorder=9)
    T(ax, bx + 1.9, by + 2.0, "无标注 SPD 估计", size=SZ_TINY,
      color="#7A3F0C", va="center", zorder=9)

    bx, by = AX1, AROWS[2]
    head(bx, by, "⑥ 切空间映射")
    T(ax, bx + 1.5, by + ABH - 5.2, r"$T=\mathrm{Logm}[(G^{b})^{-1/2}$",
      size=SZ_TINY, va="center")
    T(ax, bx + 3.0, by + ABH - 7.6, r"$\tilde{C}\,(G^{b})^{-1/2}]$",
      size=SZ_TINY, va="center")
    T(ax, bx + 1.5, by + 3.4, r"$G^{b}$ 逐频带估计，", size=SZ_TINY,
      va="center", color=GREY)
    T(ax, bx + 1.5, by + 1.6, "仅用训练折拟合", size=SZ_TINY, va="center",
      color=GREY)

    shp = [r"$(B,N_b,N,T)$", r"$(B,N_b,N_w,N,T_w)$",
           r"$(B,N_b,N_w,N,N)$", r"$(B,N_b,N_w,N,N)$",
           r"$(B,N_b,N_w,N,N)$"]
    for k, row in enumerate(AROWS):
        ymid = row + ABH / 2.0
        arrow(ax, (27.2, ymid), (42.8, ymid), color=BLUE, lw=0.8, head=3.0)
        T(ax, 35.0, ymid + 2.1, shp[2 * k], size=SZ_TINY, ha="center",
          va="center", mask=True, zorder=9)
    for k, (r0, r1) in enumerate([(AROWS[0], AROWS[1]),
                                  (AROWS[1], AROWS[2])]):
        ygap = r0 - 1.9
        poly_arrow(ax, [(55.5, r0), (55.5, ygap), (14.5, ygap),
                        (14.5, r1 + ABH)], color=BLUE, lw=0.8, head=3.0)
        T(ax, 35.0, ygap, shp[2 * k + 1], size=SZ_TINY, ha="center",
          va="center", mask=True, zorder=9)

    poly_arrow(ax, [(35.0, AROWS[2] + ABH / 2.0 - 0.7), (35.0, 21.3)],
               color=GREY, lw=0.7, head=2.6)
    box(ax, 20.0, 13.0, 48.0, 8.0, ec=GREY, fc="#F2F4F5", lw=0.7, rounding=1.2)
    T(ax, 21.4, 19.1, "底图构建（共享底空间，一折之内固定）", size=SZ_TINY,
      family="sans-serif", va="center")
    T(ax, 21.4, 15.6,
      r"$A_0=\alpha A_{\mathrm{phys}}+(1-\alpha)A_{\mathrm{func}}$",
      size=SZ, va="center")


# --------------------------------------------------------------------------
def panel_B(ax, Tan):
    box(ax, 70.8, 19.8, 43.9, 57.6, ec=BLUE, fc=tint(BLUE, 0.972), lw=1.1,
        rounding=1.2, zorder=0.6)

    mx, my, ms = 72.6, 57.5, 15.0
    T(ax, mx, 75.6, r"切空间矩阵 $T_i^{b,m}$", size=SZ_TINY, va="center")
    vmax = float(np.abs(Tan).max())
    matrix_grid(ax, mx, my, ms, ms, Tan, cmap=NEUTRAL, grid=True,
                grid_lw=0.10, lw=0.6, vmin=-vmax, vmax=vmax)

    T(ax, 90.0, 75.6, r"$t_{i,n}^{b,m}=T_i^{b,m}[n,:]\in\mathbb{R}^{N}$",
      size=SZ_TINY, va="center")
    T(ax, 90.0, 73.7, r"第 $n$ 行 $\rightarrow$ 节点 $n$", size=SZ_TINY,
      va="center", color=ORANGE)

    rows = [(1, ORANGE, None), (5, PURPLE, "///"), (9, GREEN, "xxx")]
    bar_y = [69.0, 63.7, 58.4]
    bar_x, bar_w, bar_h = 90.0, 23.0, 3.0
    for (rw, col, ht), by in zip(rows, bar_y):
        _, yc = row_highlight(ax, mx, my, ms, ms, Tan.shape[0], rw, col,
                              hatch=ht, lw=0.9, zorder=5.5)
        arrow(ax, (mx + ms + 0.3, yc), (bar_x - 0.4, by + bar_h / 2.0),
              color=col, lw=0.8, head=2.8, zorder=7)
        vec_bar(ax, bar_x, by, bar_w, bar_h, Tan[rw], cmap=NEUTRAL,
                ec=col, lw=0.9, vmin=-vmax, vmax=vmax)
        ax.add_patch(Rectangle((bar_x, by), bar_w, bar_h, fill=False,
                               edgecolor=col, lw=0.9, zorder=6))
    T(ax, 88.4, 56.6, r"不同电极 $\rightarrow$ 不同初始特征", size=SZ_TINY,
      va="center")

    poly_arrow(ax, [(73.6, 56.2), (73.6, 51.6)], color=ORANGE, lw=0.8,
               head=2.8)
    T(ax, 75.4, 54.3, r"按 $s=b\cdot N_w+m$ 堆叠为", size=SZ_TINY, va="center")
    T(ax, 75.4, 52.4, r"节点纤维张量 $(B,N,S,N)$", size=SZ_TINY, va="center")

    cx, cy, cw, ch, dx, dy = 76.5, 40.0, 24.0, 8.0, 4.2, 2.8
    stacked_cube(ax, cx, cy, cw, ch, dx, dy, ec=INK, lw=0.6)
    T(ax, cx - 1.5, cy + ch / 2.0, r"$N$（节点）", size=SZ_TINY, ha="center",
      va="center", rotation=90)
    T(ax, cx + cw + dx * 0.5 + 0.6, cy + ch + dy * 0.5 + 1.0,
      r"$N$（耦合剖面）", size=SZ_TINY, ha="left", va="center", rotation=33)
    tick_y = cy - 0.3
    for b in range(4):
        x0 = cx + b * cw / 4.0
        for m in range(3):
            xt = x0 + (m + 0.5) * cw / 12.0
            ax.plot([xt, xt], [tick_y, tick_y - 0.7], color=INK, lw=0.35,
                    zorder=6)
        ax.plot([x0 + 0.3, x0 + cw / 4.0 - 0.3], [tick_y - 1.2] * 2,
                color=BLUE, lw=0.8, zorder=6)
        T(ax, x0 + cw / 8.0, tick_y - 2.3, "%d" % (b + 1), size=SZ_TINY,
          ha="center", va="center")
    T(ax, cx + cw + 0.8, tick_y - 2.3, r"$b$", size=SZ_TINY, va="center")
    T(ax, 72.4, 35.0,
      r"$S=N_b\cdot N_w$，行主序：频带 $b$ 在外，子窗 $m$ 在内", size=SZ_TINY,
      va="center")

    ay0, ay1 = 24.4, 33.4
    box(ax, 72.0, ay0, 41.9, ay1 - ay0, ec=GREY, fc="#F4F5F6", lw=0.7,
        ls=(0, (2.4, 1.4)), rounding=1.0, zorder=2)
    T(ax, 73.0, 31.6, "全局向量化（对照分支）", size=SZ_TINY, va="center",
      color="#5F676D", zorder=8)
    T(ax, 73.0, 29.4, r"$\mathrm{vec}(T)\in\mathbb{R}^{S\cdot N(N+1)/2}$",
      size=SZ_TINY, va="center", color="#5F676D", zorder=8)
    T(ax, 73.0, 26.6, r"$\rightarrow$ 复制 $N$ 份", size=SZ_TINY, va="center",
      color="#5F676D", zorder=8)
    for i in range(5):
        vec_bar(ax, 96.4, ay0 + 1.1 + i * 1.35, 11.5, 1.0,
                np.linspace(0.18, 0.86, 14), cmap=NEUTRAL, ec=GREY, lw=0.3,
                grid=False, zorder=6)
    cross_mark(ax, 111.2, ay0 + 4.5, s=1.5, color=RED, lw=1.4)
    T(ax, 72.4, 22.6, "消融对照：所有节点特征相同，", size=SZ_TINY,
      va="center", color=RED)
    T(ax, 72.4, 20.8, "节点身份被抹除；仅用于消融，不接入主流程",
      size=SZ_TINY, va="center", color=RED)


# --------------------------------------------------------------------------
def panel_C(ax, S, R, N_hat, c, names, pos2, c22):
    CX0, CX1 = 118.0, 179.0

    # ---- ① 纤维编码器 ----------------------------------------------------
    y0, y1 = 63.6, 77.2
    sem_box(ax, CX0, y0, CX1 - CX0, y1 - y0, "backend", fill=0.955, lw=0.8)
    T(ax, CX0 + 1.4, y1 - 2.0, r"① 纤维编码器 $\mathcal{T}_\theta$", size=SZ,
      family="sans-serif", color=ORANGE, va="center")
    T(ax, CX0 + 26.0, y1 - 2.0, r"$(B,N,S,N)\rightarrow(B,N,d)$",
      size=SZ_TINY, va="center")
    T(ax, CX0 + 1.4, y1 - 4.6,
      r"reshape $(N,S,N)\rightarrow(N,N_b,N_w,N)$；时间算子只作用于 $N_w$ 轴",
      size=SZ_TINY, va="center", color=ORANGE)
    sw = 17.6
    steps = [
        "逐点线性\n$N\\rightarrow d_1$",
        "在 $N_w$ 轴上\n深度可分离 1D\n卷积（核长 $k_t$）",
        "$N_w$ 池化 $+$ 跨频带\n拼接 $\\rightarrow$ 线性 $\\rightarrow d$",
    ]
    sx = [CX0 + 1.4, CX0 + 21.2, CX0 + 41.0]
    for x, s in zip(sx, steps):
        box(ax, x, y0 + 1.2, sw, 7.0, ec=ORANGE, fc="white", lw=0.55,
            rounding=0.6, zorder=3)
        T(ax, x + sw / 2.0, y0 + 4.7, s, size=SZ_TINY, ha="center",
          va="center", zorder=8)
    for i in (0, 1):
        arrow(ax, (sx[i] + sw, y0 + 4.7), (sx[i + 1] - 0.3, y0 + 4.7),
              color=ORANGE, lw=0.7, head=2.6)

    box(ax, 125.0, 59.4, 54.0, 3.4, ec=GREY, fc="#F4F5F6", lw=0.55,
        ls=(0, (2.4, 1.4)), rounding=0.6, zorder=2)
    T(ax, 126.0, 61.7, "可切换的手工统计变体：均值 / 标准差 / 相邻窗形变 /",
      size=SZ_TINY, va="center", color="#5F676D", zorder=8)
    T(ax, 126.0, 60.2, "相邻窗相关 / 趋势斜率 / 分位数", size=SZ_TINY,
      va="center", color="#5F676D", zorder=8)
    arrow(ax, (121.0, y0 - 0.2), (121.0, 58.4), color=ORANGE, lw=0.9,
          head=3.0)
    T(ax, 121.6, 61.3, r"$H^{(0)}$", size=SZ_TINY, va="center", color=ORANGE,
      mask=True, zorder=9)

    # ---- ② Nexus Fusion --------------------------------------------------
    ny0, ny1 = 38.2, 58.2
    sem_box(ax, CX0, ny0, CX1 - CX0, ny1 - ny0, "backend", fill=0.955, lw=0.8)
    T(ax, CX0 + 1.4, ny1 - 2.0, r"② Nexus Fusion $\times\,L$", size=SZ,
      family="sans-serif", color=ORANGE, va="center")
    T(ax, CX0 + 26.0, ny1 - 2.0, r"$(B,N,d)\rightarrow(B,N,d)$", size=SZ_TINY,
      va="center")

    pmap = ramp(PURPLE, 0.95)
    badges = [
        (r"$\mathbf{S}$ 空间", "行随机归一化", S, False),
        (r"$\mathbf{R}$ 路由", "最短路核（全对）", R, False),
        (r"$\hat{\mathbf{N}}$ 邻域",
         r"$\tilde{D}^{-1/2}(A_0{+}I)\tilde{D}^{-1/2}$", N_hat, False),
        (r"$\mathbf{c}$ 中心性", "节点级中心性向量", c, True),
    ]
    tsz = 4.2
    for i, (lab, sub, M, is_vec) in enumerate(badges):
        yc = 54.4 - i * 4.6
        if is_vec:
            matrix_grid(ax, CX0 + 2.8, yc - tsz / 2.0, 1.4, tsz,
                        np.asarray(M).reshape(-1, 1), cmap=pmap, grid=True,
                        grid_lw=0.10, ec=PURPLE, lw=0.7)
        else:
            matrix_grid(ax, CX0 + 1.4, yc - tsz / 2.0, tsz, tsz, M, cmap=pmap,
                        grid=True, grid_lw=0.07, ec=PURPLE, lw=0.7)
        T(ax, CX0 + 6.8, yc, lab, size=SZ_TINY, va="center", color=PURPLE)
        T(ax, CX0 + 14.2, yc, sub, size=SZ_TINY, va="center", color="#6B4F79")

    rx = 150.0
    T(ax, rx, 54.6, r"$H'=\mathrm{Broadcast}(\mathbf{c})\odot$", size=SZ_TINY,
      va="center")
    T(ax, rx + 2.0, 52.2,
      r"$[(\mathbf{S}+\mathbf{R}+\hat{\mathbf{N}})\,H]$", size=SZ_TINY,
      va="center")
    box(ax, rx, 47.0, 26.0, 3.4, ec=ORANGE, fc="white", lw=0.55, rounding=0.5,
        zorder=3)
    T(ax, rx + 13.0, 48.7, r"Linear $W^{(\ell)}$", size=SZ_TINY, ha="center",
      va="center", zorder=8)
    box(ax, rx, 42.6, 26.0, 3.4, ec=ORANGE, fc="white", lw=0.55, rounding=0.5,
        zorder=3)
    T(ax, rx + 13.0, 44.3, r"LayerNorm $\rightarrow$ ReLU", size=SZ_TINY,
      ha="center", va="center", zorder=8)
    arrow(ax, (rx + 13.0, 51.2), (rx + 13.0, 50.5), color=ORANGE, lw=0.6,
          head=2.2)
    arrow(ax, (rx + 13.0, 47.0), (rx + 13.0, 46.1), color=ORANGE, lw=0.6,
          head=2.2)
    arc_residual(ax, CX0 + 1.4, rx + 26.0, 42.0, depth=1.3, color=ORANGE,
                 lw=0.6)
    T(ax, 138.0, 41.6, "残差", size=SZ_TINY, ha="center", va="center",
      color=ORANGE, mask=True, zorder=9)

    T(ax, CX0 + 0.6, 39.2,
      r"四种关系由 $A_0$ 解析导出，无可学习参数；不是四个 Linear 层",
      size=SZ_TINY, va="center", color=PURPLE, zorder=9)

    # ---- ③ 注意力读出 ----------------------------------------------------
    rx0, rx1, ry0, ry1 = 118.0, 144.0, 17.6, 35.2
    sem_box(ax, rx0, ry0, rx1 - rx0, ry1 - ry0, "backend", fill=0.955, lw=0.8)
    T(ax, rx0 + 1.4, ry1 - 2.0, "③ 注意力读出", size=SZ, family="sans-serif",
      color=ORANGE, va="center")
    T(ax, rx0 + 1.4, ry1 - 4.4, r"$(B,N,d)\rightarrow(B,d)$", size=SZ_TINY,
      va="center")
    T(ax, rx0 + 1.4, ry1 - 6.8, r"$z=\sum_n \omega_n h_n$", size=SZ_TINY,
      va="center")
    scalp_mini(ax, rx0 + 18.0, ry0 + 5.6, 4.6, names, pos2, c22,
               cmap=ramp(ORANGE, 0.92), dot=0.55)
    T(ax, rx0 + 1.4, ry0 + 4.2, r"色深示意 $\omega_n$", size=SZ_TINY,
      va="center", color=GREY)
    T(ax, rx0 + 1.4, ry0 + 2.4, "（不标数值）", size=SZ_TINY, va="center",
      color=GREY)
    poly_arrow(ax, [(130.0, ny0 - 0.2), (130.0, ry1 + 0.2)], color=ORANGE,
               lw=0.9, head=3.0)
    T(ax, 131.0, 36.6, r"$H^{(L)}$", size=SZ_TINY, va="center", color=ORANGE)

    # ---- ④ 命令截面原型头 ------------------------------------------------
    px0, px1 = 148.5, 179.0
    sem_box(ax, px0, ry0, px1 - px0, ry1 - ry0, "backend", fill=0.955, lw=0.8)
    T(ax, px0 + 1.4, ry1 - 2.0, "④ 命令截面原型头", size=SZ,
      family="sans-serif", color=ORANGE, va="center")
    T(ax, px0 + 1.4, ry1 - 4.4, r"$(B,d)\rightarrow(B,K)$", size=SZ_TINY,
      va="center")
    arrow(ax, (rx1 + 0.2, 27.0), (px0 - 0.2, 27.0), color=ORANGE, lw=0.9,
          head=3.0)

    box(ax, px0 + 1.0, 22.6, 28.0, 7.4, ec=GREY, fc="white", lw=0.45,
        rounding=0.4, zorder=3)
    T(ax, px0 + 1.8, 28.9, r"$\mathbb{R}^{d}$", size=SZ_TINY, va="center",
      color=GREY, zorder=8)
    zc = (px0 + 13.0, 25.4)
    protos = [(px0 + 5.0, 27.6), (px0 + 19.6, 28.0),
              (px0 + 24.0, 24.0), (px0 + 7.0, 23.4)]
    for (pxx, pyy), col in zip(protos, [BLUE, ORANGE, GREEN, PURPLE]):
        ax.plot([zc[0], pxx], [zc[1], pyy], color=GREY, lw=0.4,
                ls=(0, (1.2, 0.9)), zorder=6)
        ax.plot([pxx], [pyy], marker="*", ms=3.4, color=col, mec=INK,
                mew=0.2, zorder=8)
    ax.plot([zc[0]], [zc[1]], marker="o", ms=2.2, color="#6B7278", mec=INK,
            mew=0.2, zorder=8)
    T(ax, zc[0] + 0.6, zc[1] - 1.4, r"$z_i$", size=SZ_TINY, va="center",
      zorder=9)
    T(ax, px0 + 21.4, 26.0, r"$p_1..p_K$", size=SZ_TINY, va="center",
      zorder=9)
    T(ax, px0 + 1.0, 20.8,
      r"$P(y{=}c\,|\,z)=\exp[-d(z,p_c)/\tau]\ /$", size=SZ_TINY, va="center")
    T(ax, px0 + 4.0, 18.7, r"$\sum_k \exp[-d(z,p_k)/\tau]$", size=SZ_TINY,
      va="center")


# --------------------------------------------------------------------------
def panel_D(ax):
    T(ax, 2.0, 12.4, "D  损失项", size=SZ_TITLE, family="sans-serif",
      color=GREEN, va="center")
    specs = [
        (118.0, 19.0, r"$\mathcal{L}_{\mathrm{base}}$",
         "跨命令类条件均值\n偏差，尺度归一化"),
        (139.0, 19.0, r"$\mathcal{L}_{\mathrm{proto}}$",
         "同类吸引 $+$\n异类间隔 $\\gamma$"),
        (160.0, 19.0, r"$\mathcal{L}_{\mathrm{CE}}$",
         "原型后验上的\n类别加权交叉熵"),
    ]
    for x, w, lab, sub in specs:
        sem_box(ax, x, 1.6, w, 9.2, "loss", fill=0.90, lw=0.7)
        T(ax, x + 1.2, 8.6, lab, size=SZ, va="center", color="#2E5A3A",
          zorder=8)
        T(ax, x + 1.2, 4.2, sub, size=SZ_TINY, va="center", color="#2E5A3A",
          zorder=8)

    poly_arrow(ax, [(128.0, 11.0), (128.0, 14.4), (146.2, 14.4),
                    (146.2, 37.9)], color=GREEN, lw=0.8, ls=(0, (2.6, 1.5)),
               head=2.8)
    T(ax, 130.0, 15.9, r"$\rightarrow$ Nexus 输出 $H^{(L)}$", size=SZ_TINY,
      va="center", color=GREEN)
    arrow(ax, (154.0, 11.0), (154.0, 17.3), color=GREEN, lw=0.8, head=2.8)
    T(ax, 155.0, 13.0, r"$\rightarrow$ 原型头", size=SZ_TINY, va="center",
      color=GREEN)
    arrow(ax, (172.0, 11.0), (172.0, 17.3), color=GREEN, lw=0.8, head=2.8)
    T(ax, 162.6, 15.9, r"$\rightarrow$ 原型头输出", size=SZ_TINY, va="center",
      color=GREEN, mask=True, zorder=9)

    box(ax, 2.0, 3.2, 60.0, 7.6, ec=GREEN, fc=tint(GREEN, 0.92), lw=0.7,
        rounding=1.0)
    T(ax, 3.4, 8.4,
      r"$\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+\lambda_1"
      r"\mathcal{L}_{\mathrm{proto}}+\lambda_2\mathcal{L}_{\mathrm{base}}$",
      size=SZ_MID, va="center", color="#2E5A3A")
    T(ax, 3.4, 4.8,
      r"$\mathcal{L}_{\mathrm{base}}$ 为小权重正则项；$\lambda_2$ 过大会压制"
      r"判别性，$\lambda$ 在内层验证集选取", size=SZ_TINY, va="center",
      color="#2E5A3A")
    arrow(ax, (117.2, 6.2), (63.0, 6.2), color=GREEN, lw=0.6,
          ls=(0, (2.2, 1.4)), head=2.6)
    T(ax, 90.0, 7.4, "三项合并", size=SZ_TINY, ha="center", va="center",
      color=GREEN, mask=True, zorder=9)


# --------------------------------------------------------------------------
def main():
    names, pos2, fell_back, S, R, N_hat, c, K, Tan, c22 = demo_matrices()
    fig, ax = new_canvas(W, H)
    header(ax)
    panel_A(ax, K)
    panel_B(ax, Tan)
    panel_C(ax, S, R, N_hat, c, names, pos2, c22)
    panel_D(ax)

    poly_arrow(ax, [(68.2, 17.0), (116.0, 17.0), (116.0, 44.0),
                    (117.7, 44.0)], color=GREY, lw=0.7, ls=(0, (2.4, 1.4)),
               head=2.8)
    T(ax, 91.0, 18.2, "仅训练折，类别平衡", size=SZ_TINY, ha="center",
      va="center", color="#5F676D", mask=True, zorder=9)

    finalize(ax)
    n_prob = audit(fig, ax, tag="Fig1")
    out = os.path.join(HERE, "Fig1_architecture.pdf")
    png = os.path.join(HERE, "_preview_fig1.png")
    save(fig, out, png=png, dpi=300)
    print("electrode_positions fallback:", fell_back)
    print("wrote", out, "|", png, "| text problems:", n_prob)


if __name__ == "__main__":
    main()
