"""电极物理位置与几何邻接图。

电极坐标模型
------------
使用**理想化 10-10 球面模型**（不依赖 mne / EEGLAB 的模板文件，保证最小
环境可用）。10-10 系统把鼻根–枕外隆凸弧与左–右耳前点弧各等分为 10%，
因此可以给每个电极名解析出两个角度：

* **行角** $\\theta$：沿正中矢状弧、从顶点 $C_z$ 起算的极角（后为正，前为负），
  每 10% 弧长 = 18°。故 $F_z=-36^\\circ$、$FC_z=-18^\\circ$、$C_z=0^\\circ$、
  $CP_z=+18^\\circ$、$P_z=+36^\\circ$、$O_z=+72^\\circ$ 等。
* **侧角** $\\alpha$：沿冠状弧、从正中线起算的极角（右为正，左为负），
  编号 1,3,5,7,9 → $k=1..5$（左），2,4,6,8,10 → $k=1..5$（右），
  $\\alpha = \\pm 18k$ 度。故 $C_3=-36^\\circ$、$T_7=-72^\\circ$、$TP_9=-90^\\circ$。

把 $(\\theta_{\\text{row}}, \\alpha_{\\text{lat}})$ 视为球面上一对**正交弧长坐标**
（单位：度），再用**方位等距投影**（azimuthal equidistant，即 EEG 拓扑图的
标准极坐标映射）还原到单位球：

.. math::
   \\Theta = \\sqrt{\\theta^2+\\alpha^2},\\qquad
   \\Phi = \\operatorname{atan2}(\\alpha,\\ -\\theta),

.. math::
   x = \\sin\\Theta\\,\\sin\\Phi,\\quad
   y = \\sin\\Theta\\,\\cos\\Phi,\\quad
   z = \\cos\\Theta ,

其中 $\\Theta$ 是离顶点 $C_z$ 的极角、$\\Phi$ 是方位角（$0^\\circ$ 指向前方）。

校验（与标准头模对比）：
$C_z\\to(0,0,1)$、$T_7\\to(-0.951,0,0.309)$、$F_z\\to(0,0.588,0.809)$、
$F_3\\to(-0.549,0.549,0.630)$（真实约 $(-0.55,0.55,0.63)$）、
$F_7\\to(-0.882,0.442,0.165)$（真实约 $(-0.81,0.59,0.00)$）。

.. note::
   [实现选择] 为什么不用更简单的"两次旋转"复合
   $\\big(x{=}\\sin\\alpha,\\ y{=}{-}\\sin\\theta\\cos\\alpha,\\ z{=}\\cos\\theta\\cos\\alpha\\big)$：
   该式在 $|\\alpha|=90^\\circ$（即编号 9/10 的电极 T9/T10、FT9/FT10、TP9/TP10、
   PO9/PO10）处**退化**，会把不同行的 9/10 电极压到同一点 $(\\pm1,0,0)$，
   使 kNN 图出现零距离重复节点（HEFMI-ICH 的 32 通道蒙太奇同时含
   TP9/TP10/PO9/PO10，会直接触发）。方位等距投影不存在此退化。

.. note::
   [实现选择] 这仍是**理想化**球面模型，不是个体化数字化坐标。真实 10-10
   模板（如 ``standard_1005.elc``）在前额与枕部会略偏离等弧假设。由于图
   构建只用到电极间距离的**相对**关系，且 $A_0$ 还要与功能连接混合，此
   近似对结论无实质影响；论文实现细节处应如实说明。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "electrode_positions",
    "knn_graph",
    "distance_graph",
    "available_electrodes",
    "ELECTRODE_ALIASES",
    "ROW_THETA_DEG",
]

#: 行前缀 -> 行角 $\theta$（度，后为正）
ROW_THETA_DEG: Dict[str, float] = {
    "N": -90.0,            # 正中名为 Nz（鼻根）
    "FP": -72.0,
    "AF": -54.0,
    "F": -36.0,
    "FT": -18.0, "FC": -18.0,
    "T": 0.0, "C": 0.0,
    "TP": 18.0, "CP": 18.0,
    "P": 36.0,
    "PO": 54.0,
    "O": 72.0,
    "I": 90.0,
}

#: 每行允许的最大侧向编号 k（k=侧角/18°）。10-10 系统各行的横向范围不同。
_ROW_MAX_K: Dict[str, int] = {
    "N": 0, "FP": 1, "AF": 4, "F": 4, "FT": 5, "FC": 3,
    "T": 5, "C": 3, "TP": 5, "CP": 3, "P": 5, "PO": 5, "O": 1, "I": 1,
}

#: 旧 10-20 命名 / 参考电极别名 -> 10-10 名。
ELECTRODE_ALIASES: Dict[str, str] = {
    "T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8",
    "A1": "TP9", "A2": "TP10",      # 耳垂参考，几何上贴近 TP9/TP10
    "M1": "TP9", "M2": "TP10",      # 乳突
}

# 行前缀按长度降序匹配，避免 "F" 抢掉 "FC"/"FT"/"FP"
_ROW_PREFIXES = sorted(ROW_THETA_DEG, key=len, reverse=True)


def _sph_to_xyz(theta_deg: float, alpha_deg: float) -> Tuple[float, float, float]:
    """行角 / 侧角（度）-> 单位球面 ``(x, y, z)``，方位等距投影（见模块 docstring）。"""
    big_theta = math.radians(math.hypot(float(theta_deg), float(alpha_deg)))
    if big_theta == 0.0:
        return (0.0, 0.0, 1.0)
    phi = math.atan2(float(alpha_deg), -float(theta_deg))
    s = math.sin(big_theta)
    return (s * math.sin(phi), s * math.cos(phi), math.cos(big_theta))


def _build_table() -> Dict[str, np.ndarray]:
    table: Dict[str, np.ndarray] = {}
    for row, theta in ROW_THETA_DEG.items():
        kmax = _ROW_MAX_K[row]
        table[row + "Z"] = np.array(_sph_to_xyz(theta, 0.0))
        for k in range(1, kmax + 1):
            left = 2 * k - 1
            right = 2 * k
            table["%s%d" % (row, left)] = np.array(_sph_to_xyz(theta, -18.0 * k))
            table["%s%d" % (row, right)] = np.array(_sph_to_xyz(theta, 18.0 * k))
    for al, tgt in ELECTRODE_ALIASES.items():
        if tgt in table:
            table[al] = table[tgt]
    return table


#: 内置查找表：名字（**大写**）-> 单位球面坐标 (3,)
_POS_TABLE: Dict[str, np.ndarray] = _build_table()


def available_electrodes() -> List[str]:
    """内置查找表支持的全部电极名（排序后）。"""
    return sorted(_POS_TABLE)


def _normalize(name: str) -> str:
    s = str(name).strip().upper().replace(" ", "")
    # 去掉常见后缀标注，如 "C3-A1" / "EEG C3"
    if s.startswith("EEG"):
        s = s[3:].lstrip("-_. ")
    if "-" in s:
        s = s.split("-")[0]
    return s


def electrode_positions(ch_names: Sequence[str]) -> np.ndarray:
    """电极名列表 -> ``(N,3)`` 单位球面坐标（$x$ 右 / $y$ 前 / $z$ 上）。

    Raises
    ------
    KeyError
        任一电极名无法解析时抛出，错误信息中列出**全部可用名**。
    """
    if ch_names is None or len(ch_names) == 0:
        raise ValueError("ch_names 不能为空")
    pos = np.empty((len(ch_names), 3), dtype=np.float64)
    missing: List[str] = []
    for i, raw in enumerate(ch_names):
        key = _normalize(raw)
        if key in _POS_TABLE:
            pos[i] = _POS_TABLE[key]
            continue
        # 兜底：解析 "行前缀 + 编号"（覆盖表中未枚举的合法 10-10 名）
        parsed = None
        for pre in _ROW_PREFIXES:
            if key.startswith(pre):
                rest = key[len(pre):]
                theta = ROW_THETA_DEG[pre]
                if rest in ("Z", ""):
                    parsed = _sph_to_xyz(theta, 0.0)
                elif rest.isdigit():
                    num = int(rest)
                    k = (num + 1) // 2
                    sign = -1.0 if num % 2 == 1 else 1.0
                    if 1 <= k <= 5:
                        parsed = _sph_to_xyz(theta, sign * 18.0 * k)
                if parsed is not None:
                    break
        if parsed is None:
            missing.append(str(raw))
        else:
            pos[i] = parsed
    if missing:
        raise KeyError(
            "无法解析以下电极名: %s\n"
            "electrode_positions 使用内置理想化 10-10 球面查找表；可用名共 %d 个:\n%s\n"
            "（旧式命名可用别名: %s）"
            % (missing, len(_POS_TABLE), ", ".join(available_electrodes()),
               ", ".join("%s->%s" % kv for kv in sorted(ELECTRODE_ALIASES.items())))
        )
    return pos


# --------------------------------------------------------------------- 图构建
def _pairwise_dist(pos: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("pos 期望 (N,3)，收到 %s" % (pos.shape,))
    diff = pos[:, None, :] - pos[None, :, :]
    d = np.sqrt(np.maximum(np.sum(diff ** 2, axis=-1), 0.0))
    np.fill_diagonal(d, 0.0)
    return d


def _default_sigma(d: np.ndarray, k: int) -> float:
    """默认带宽 = 所有节点第 k 近邻距离的均值（自适应尺度）。"""
    n = d.shape[0]
    kk = int(min(max(1, k), n - 1))
    ds = np.sort(d, axis=1)[:, 1:kk + 1]
    s = float(ds.mean())
    return s if s > 0 else 1.0


def knn_graph(pos: np.ndarray, k: int = 6, sigma: Optional[float] = None) -> np.ndarray:
    """``(N,3)`` -> ``(N,N)`` 对称 kNN 高斯核邻接（无自环，行未归一化）。

    .. math::
       A_{ij} = \\begin{cases}
       \\exp\\!\\big(-d_{ij}^2/(2\\sigma^2)\\big) & j\\in\\mathcal{N}_k(i)
       \\ \\text{或}\\ i\\in\\mathcal{N}_k(j)\\\\ 0 & \\text{otherwise}\\end{cases}

    对称化用"或"（并集），即 ``A = max(A, A^T)``，保证无向图。
    ``sigma=None`` 时取所有节点第 $k$ 近邻距离的均值。
    """
    d = _pairwise_dist(pos)
    n = d.shape[0]
    if n < 2:
        raise ValueError("至少需要 2 个电极")
    k = int(min(max(1, k), n - 1))
    if sigma is None:
        sigma = _default_sigma(d, k)
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma 必须为正，收到 %r" % (sigma,))
    W = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(W, 0.0)
    mask = np.zeros((n, n), dtype=bool)
    order = np.argsort(d, axis=1)
    for i in range(n):
        nn = [j for j in order[i] if j != i][:k]
        mask[i, nn] = True
    mask = mask | mask.T
    A = np.where(mask, W, 0.0)
    return 0.5 * (A + A.T)


def distance_graph(pos: np.ndarray, sigma: Optional[float] = None) -> np.ndarray:
    """``(N,3)`` -> ``(N,N)`` 全连接高斯距离核（无自环）。

    .. math:: A_{ij} = \\exp\\!\\big(-d_{ij}^2/(2\\sigma^2)\\big),\\ A_{ii}=0 .

    ``sigma=None`` 时取所有非零成对距离的中位数（Gaussian kernel 的
    median heuristic）。用于「固定物理图」消融与 $A_{\\mathrm{physical}}$ 的
    稠密变体。
    """
    d = _pairwise_dist(pos)
    if sigma is None:
        off = d[~np.eye(d.shape[0], dtype=bool)]
        sigma = float(np.median(off)) if off.size else 1.0
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma 必须为正，收到 %r" % (sigma,))
    A = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(A, 0.0)
    return 0.5 * (A + A.T)
