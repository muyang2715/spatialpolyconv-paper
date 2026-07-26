"""统计显著性检验（纯 numpy/scipy，**不依赖 statsmodels**）。

多方法比较的标准流程（Demšar, JMLR 2006）：

1. **Friedman 检验**（多方法、配对、非参数）判断"所有方法性能相同"的原假设。
   对 $n$ 个被试（区组）、$k$ 个方法，把每个被试内的分数排名 $r_{ij}$
   （分数越高排名值越小或越大均可，本实现用**越好排名值越大**），令
   $\\bar R_j = \\frac{1}{n}\\sum_i r_{ij}$，检验统计量

   .. math::
      \\chi^2_F = \\frac{12n}{k(k+1)}\\Big[\\sum_j \\bar R_j^2
      - \\frac{k(k+1)^2}{4}\\Big] \\ \\sim\\ \\chi^2_{k-1},

   并给出 **Iman–Davenport** 的 $F$ 修正（小样本更准）：

   .. math::
      F_F = \\frac{(n-1)\\chi^2_F}{n(k-1)-\\chi^2_F}\\ \\sim\\ F_{k-1,(k-1)(n-1)} .

   平局用**平均秩**处理，并对 $\\chi^2_F$ 做 Conover 平局校正。

2. **Wilcoxon 符号秩检验**做事后成对比较。$n\\le 25$ 时用**精确零分布**
   （对秩和做动态规划枚举），否则用带连续性校正的正态近似。效应量用
   *matched-pairs rank-biserial correlation* $r = (W^+-W^-)/(W^++W^-)$。

3. **Holm–Bonferroni 校正**（Holm, 1979）控制族错误率：把 $p$ 值升序排列，
   第 $i$ 个乘以 $(m-i)$，再做累积最大值以保证单调，最后截断到 1。
   比 Bonferroni 更有效且同样严格控制 FWER。

4. **Bootstrap 百分位法置信区间**：对被试级分数重采样 ``n_boot`` 次，
   取 $[\\alpha/2, 1-\\alpha/2]$ 分位数。

.. warning::
   本模块只做统计计算。**所有输入必须是真实实验产生的分数**；任何
   docstring 示例都不给出看起来像真实结果的数值（SPEC §4 第 1 条）。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats

__all__ = [
    "friedman_test",
    "wilcoxon_signed_rank",
    "holm_correction",
    "bootstrap_ci",
    "paired_comparison_table",
    "average_ranks",
]


# ------------------------------------------------------------------- 秩工具
def average_ranks(scores: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
    """``(n_subjects, n_models)`` -> 同形状的**行内**平均秩（1 = 最差）。

    ``higher_is_better=True`` 时分数越高秩值越大。平局取平均秩。
    """
    S = np.asarray(scores, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("scores 期望 (n_subjects, n_models)，收到 %s" % (S.shape,))
    sign = 1.0 if higher_is_better else -1.0
    return np.apply_along_axis(lambda row: scipy.stats.rankdata(sign * row), 1, S)


def friedman_test(scores: np.ndarray, higher_is_better: bool = True) -> Dict[str, Any]:
    """Friedman 检验。``scores``: ``(n_subjects, n_models)``。

    Returns
    -------
    dict with keys
        ``statistic``（$\\chi^2_F$，含 Conover 平局校正）、``p_value``（卡方近似）、
        ``df``、``n_subjects``、``n_models``、``mean_ranks``（``(k,)``）、
        ``f_statistic`` / ``f_p_value``（Iman–Davenport 修正）。
    """
    S = np.asarray(scores, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError("scores 期望 (n_subjects, n_models)，收到 %s" % (S.shape,))
    if np.any(~np.isfinite(S)):
        raise ValueError("scores 含 NaN/Inf，请先剔除缺失的被试/方法")
    n, k = S.shape
    if k < 2:
        raise ValueError("Friedman 检验至少需要 2 个方法，收到 %d" % k)
    if n < 2:
        raise ValueError("Friedman 检验至少需要 2 个被试，收到 %d" % n)
    R = average_ranks(S, higher_is_better=higher_is_better)
    mean_ranks = R.mean(axis=0)
    chi2 = (12.0 * n / (k * (k + 1.0))) * (
        float(np.sum(mean_ranks ** 2)) - k * (k + 1.0) ** 2 / 4.0)
    # Conover 平局校正：C = 1 - sum(t^3 - t) / (n*(k^3-k))
    tie_sum = 0.0
    for i in range(n):
        _, counts = np.unique(R[i], return_counts=True)
        tie_sum += float(np.sum(counts ** 3 - counts))
    denom = n * (k ** 3 - k)
    corr = 1.0 - tie_sum / denom if denom > 0 else 1.0
    if corr > 1e-12:
        chi2 = chi2 / corr
    df = k - 1
    p = float(scipy.stats.chi2.sf(chi2, df))
    # Iman-Davenport F 修正
    den = n * (k - 1) - chi2
    if den > 1e-12:
        f_stat = (n - 1.0) * chi2 / den
        f_p = float(scipy.stats.f.sf(f_stat, k - 1, (k - 1) * (n - 1)))
    else:
        f_stat, f_p = float("inf"), 0.0
    return {
        "statistic": float(chi2),
        "p_value": p,
        "df": int(df),
        "n_subjects": int(n),
        "n_models": int(k),
        "mean_ranks": mean_ranks,
        "tie_correction": float(corr),
        "f_statistic": float(f_stat),
        "f_p_value": float(f_p),
    }


# ----------------------------------------------------------- Wilcoxon 符号秩
def _wilcoxon_exact_sf(w: float, ranks: np.ndarray) -> float:
    """精确双侧 p 值：枚举 $2^n$ 种符号组合的秩和分布（用 DP，非显式枚举）。

    DP 状态为"可达秩和 -> 组合数"。秩可能是半整数（平局平均秩），故先把秩
    乘 2 化为整数再 DP。
    """
    r2 = np.rint(np.asarray(ranks, dtype=np.float64) * 2).astype(np.int64)
    total = int(r2.sum())
    # counts[s] = 取某个子集使秩和(×2) == s 的组合数
    counts = np.zeros(total + 1, dtype=np.float64)
    counts[0] = 1.0
    for v in r2:
        if v == 0:
            counts = counts * 2.0
            continue
        counts[v:] += counts[:total + 1 - v]
    n_total = float(2 ** len(r2))
    w2 = int(np.rint(w * 2))
    # 双侧：P(W+ <= min(w, total-w)) * 2
    lo = min(w2, total - w2)
    p = float(counts[:lo + 1].sum()) / n_total * 2.0
    return float(min(1.0, p))


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float],
                         zero_method: str = "wilcox",
                         exact_max_n: int = 25) -> Dict[str, Any]:
    """配对 Wilcoxon 符号秩检验（双侧）。

    Parameters
    ----------
    a, b : 等长配对样本（通常是同一批被试在两个方法下的分数）。
    zero_method : ``"wilcox"``（默认，丢弃差为 0 的对，与 R/scipy 一致）
        或 ``"zsplit"``（保留并把秩平分给正负）。
    exact_max_n : 非零对数 $\\le$ 该值时用精确零分布，否则正态近似。

    Returns
    -------
    dict: ``statistic``（$W=\\min(W^+,W^-)$）、``p``、``n``（非零对数）、
    ``effect_size``（rank-biserial $r$）、``method``、``w_plus``、``w_minus``、
    ``median_diff``。
    """
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("a, b 长度必须相同，收到 %d / %d" % (a.size, b.size))
    if a.size == 0:
        raise ValueError("空样本")
    d = a - b
    median_diff = float(np.median(d))
    if zero_method == "wilcox":
        d_nz = d[d != 0]
    elif zero_method == "zsplit":
        d_nz = d
    else:
        raise ValueError("zero_method 必须是 'wilcox' 或 'zsplit'")
    n = int(d_nz.size)
    if n == 0:
        return {"statistic": 0.0, "p": 1.0, "n": 0, "effect_size": 0.0,
                "method": "degenerate(all-zero differences)", "w_plus": 0.0,
                "w_minus": 0.0, "median_diff": median_diff}
    ranks = scipy.stats.rankdata(np.abs(d_nz))
    w_plus = float(np.sum(ranks[d_nz > 0]))
    w_minus = float(np.sum(ranks[d_nz < 0]))
    if zero_method == "zsplit":
        half = float(np.sum(ranks[d_nz == 0])) / 2.0
        w_plus += half
        w_minus += half
    w = min(w_plus, w_minus)
    total = w_plus + w_minus
    effect = (w_plus - w_minus) / total if total > 0 else 0.0

    has_ties = len(np.unique(np.abs(d_nz))) != n
    if n <= int(exact_max_n) and not has_ties:
        p = _wilcoxon_exact_sf(w, ranks)
        method = "exact (n=%d)" % n
    else:
        mu = n * (n + 1.0) / 4.0
        # 带平局校正的方差
        _, counts = np.unique(np.abs(d_nz), return_counts=True)
        tie_term = float(np.sum(counts ** 3 - counts))
        var = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_term / 48.0
        if var <= 0:
            p = 1.0
        else:
            z = (w - mu + 0.5) / np.sqrt(var)      # 连续性校正
            p = float(min(1.0, 2.0 * scipy.stats.norm.cdf(z)))
        method = "normal approx (n=%d%s)" % (n, ", ties" if has_ties else "")
    return {"statistic": float(w), "p": float(p), "n": n,
            "effect_size": float(effect), "method": method,
            "w_plus": w_plus, "w_minus": w_minus, "median_diff": median_diff}


# --------------------------------------------------------------- 多重比较校正
def holm_correction(pvals: Sequence[float]) -> np.ndarray:
    """Holm–Bonferroni 校正后的 p 值，形状与输入相同。

    步骤：升序排列 $p_{(1)}\\le\\dots\\le p_{(m)}$，令
    $\\tilde p_{(i)} = \\max_{j\\le i}\\big[(m-j+1)\\,p_{(j)}\\big]$，
    再截断到 1 并还原原顺序。
    """
    p = np.asarray(pvals, dtype=np.float64).reshape(-1)
    m = p.size
    if m == 0:
        return p.copy()
    if np.any((p < -1e-12) | (p > 1 + 1e-12)):
        raise ValueError("p 值必须落在 [0,1]")
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj_sorted = np.minimum(adj_sorted, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


# ------------------------------------------------------------------ bootstrap
def bootstrap_ci(values: Sequence[float], n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 0, statistic: str = "mean") -> Tuple[float, float]:
    """百分位法 bootstrap 置信区间 ``(lo, hi)``。

    ``statistic`` ∈ ``{"mean", "median"}``。样本量 < 2 时返回 ``(v, v)``。
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"), float("nan"))
    if v.size == 1:
        return (float(v[0]), float(v[0]))
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha 必须落在 (0,1)")
    fn = np.mean if statistic == "mean" else np.median
    if statistic not in ("mean", "median"):
        raise ValueError("statistic 必须是 'mean' 或 'median'")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, v.size, size=(int(n_boot), v.size))
    stats = fn(v[idx], axis=1)
    lo = float(np.quantile(stats, alpha / 2.0))
    hi = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return (lo, hi)


# ------------------------------------------------------------------ 汇总表
def paired_comparison_table(df_long: pd.DataFrame, baseline_model: str,
                            metric: str = "accuracy",
                            protocol: Optional[str] = None,
                            dataset: Optional[str] = None,
                            n_boot: int = 10000,
                            seed: int = 0,
                            higher_is_better: bool = True) -> pd.DataFrame:
    """长表 -> 「各方法 vs 基线」的配对检验表。

    Parameters
    ----------
    df_long : 含 ``src.utils.io.RESULT_COLUMNS`` 列的长表。
    baseline_model : 作为比较基准的 ``model`` 名。
    metric : 要比较的指标名（长表 ``metric`` 列的取值）。
    protocol, dataset : 可选筛选条件。

    Returns
    -------
    DataFrame，每行一个方法，列包括 ``model, n, mean, std, ci_lo, ci_hi,
    mean_diff, wilcoxon_W, p_raw, p_holm, effect_size, method``。
    基线自身那一行的 ``p_raw``/``p_holm`` 为 ``NaN``。

    配对单位是 ``subject``（同一被试在不同方法下的同一折汇总值），先按
    ``(model, subject)`` 取均值（跨 fold/session），再做配对检验。
    """
    df = df_long.copy()
    for col, val in (("protocol", protocol), ("dataset", dataset)):
        if val is not None:
            df = df[df[col] == val]
    df = df[df["metric"] == metric]
    if df.empty:
        raise ValueError("筛选后长表为空（metric=%r, protocol=%r, dataset=%r）"
                         % (metric, protocol, dataset))
    wide = df.groupby(["model", "subject"])["value"].mean().unstack("subject")
    if baseline_model not in wide.index:
        raise KeyError("基线 %r 不在 model 列中，可选 %s"
                       % (baseline_model, sorted(wide.index)))
    base = wide.loc[baseline_model]
    rows: List[Dict[str, Any]] = []
    pvals: List[float] = []
    p_index: List[int] = []
    for model in wide.index:
        s = wide.loc[model]
        common = s.notna() & base.notna()
        vals = s[common].to_numpy(dtype=float)
        bvals = base[common].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
        row: Dict[str, Any] = {
            "model": model,
            "n": int(vals.size),
            "mean": float(np.mean(vals)) if vals.size else float("nan"),
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan"),
            "ci_lo": lo,
            "ci_hi": hi,
            "mean_diff": float(np.mean(vals - bvals)) if vals.size else float("nan"),
        }
        if model == baseline_model or vals.size < 2:
            row.update({"wilcoxon_W": float("nan"), "p_raw": float("nan"),
                        "effect_size": float("nan"),
                        "method": "baseline" if model == baseline_model else "n<2"})
        else:
            res = wilcoxon_signed_rank(vals, bvals)
            row.update({"wilcoxon_W": res["statistic"], "p_raw": res["p"],
                        "effect_size": res["effect_size"], "method": res["method"]})
            pvals.append(res["p"])
            p_index.append(len(rows))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    if pvals:
        out.loc[p_index, "p_holm"] = holm_correction(pvals)
    out = out.sort_values("mean", ascending=not higher_is_better).reset_index(drop=True)
    return out
