#!/usr/bin/env python
"""数据审计脚本：试次数 / 类别分布 / 采样率 / 通道名 / 会话数 / NaN / 伪迹比例。

输出 ``outputs/audit_bci2a/{audit.csv, audit.md}``（``--exp-name`` 可改目录名）。

真实数据缺失时明确报告"**未找到原始数据，以下为合成数据审计**"，并在所有
打印与 Markdown 报告中加 ``[SYNTHETIC]`` 前缀。

用法::

    python scripts/00_verify_bci2a.py --config configs/bci2a_ribnex.yaml
    python scripts/00_verify_bci2a.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.datasets import bci2a as ds_bci2a                      # noqa: E402
from src.datasets import hefmi_ich as ds_hefmi                  # noqa: E402
from src.datasets import shin_hbci as ds_shin                   # noqa: E402
from src.preprocessing.artifact import artifact_report          # noqa: E402
from src.utils.config import apply_overrides, get, load_config  # noqa: E402
from src.utils.io import exp_dir, write_config_snapshot, write_run_meta  # noqa: E402
from src.utils.seed import set_seed                             # noqa: E402

LOADERS = {
    "load_bci2a": ds_bci2a.load_bci2a,
    "load_shin_hbci": ds_shin.load_shin_hbci,
    "load_hefmi_ich": ds_hefmi.load_hefmi_ich,
}

DEFAULT_CONFIG = os.path.join(_REPO, "configs", "bci2a_ribnex.yaml")


# ------------------------------------------------------------------ 通用 CLI
def build_parser(desc: str) -> argparse.ArgumentParser:
    """所有 Agent C 脚本共用的参数集（SPEC §4 第 5 条）。"""
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=DEFAULT_CONFIG, help="YAML 配置路径")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="k.k2=v", help="覆盖配置字段，可重复")
    p.add_argument("--exp-name", default=None, help="输出目录名（覆盖 config.exp_name）")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="用极小规模合成数据跑通全流程（打印带 [SYNTHETIC] 前缀）")
    return p


def load_cfg(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.overrides)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.device is not None:
        cfg["device"] = args.device
    if args.exp_name is not None:
        cfg["exp_name"] = args.exp_name
    set_seed(int(cfg.get("seed", 42)))
    return cfg


def load_bundle(cfg: Dict[str, Any], dry_run: bool, tiny: Optional[Dict[str, Any]] = None):
    """按 config.dataset 载入数据；``dry_run`` 时强制走小规模合成数据。"""
    name = get(cfg, "dataset.loader", "load_bci2a")
    if name not in LOADERS:
        raise KeyError("未知 loader %r，可选 %s" % (name, sorted(LOADERS)))
    kw: Dict[str, Any] = dict(
        root=None if dry_run else get(cfg, "dataset.root"),
        tmin=float(get(cfg, "dataset.tmin", 0.5)),
        tmax=float(get(cfg, "dataset.tmax", 3.5)),
        allow_synthetic=True if dry_run else bool(get(cfg, "dataset.allow_synthetic", True)),
    )
    if get(cfg, "dataset.group", None) is not None and name == "load_hefmi_ich":
        kw["group"] = get(cfg, "dataset.group")
    if dry_run:
        kw["synthetic_kwargs"] = dict(tiny or {})
    return LOADERS[name](**kw)


def tag(bundle) -> str:
    """合成数据前缀。"""
    return "[SYNTHETIC] " if str(bundle.name).startswith("synthetic") else ""


# ------------------------------------------------------------------- 审计逻辑
def audit_bundle(bundle, artifact_kw: Dict[str, Any]) -> pd.DataFrame:
    """逐 (subject, session) 审计，返回长格式审计表。"""
    rows: List[Dict[str, Any]] = []
    meta = bundle.meta
    for subj in bundle.subjects:
        for ses in sorted(meta[meta["subject"] == subj]["session"].unique()):
            sel = np.flatnonzero(((meta["subject"] == subj) &
                                  (meta["session"] == ses)).to_numpy())
            Xs = bundle.X[sel]
            ys = bundle.y[sel]
            rep = artifact_report(Xs, ch_names=bundle.ch_names, **artifact_kw)
            counts = {c: int(np.sum(ys == i))
                      for i, c in enumerate(bundle.class_names)}
            n = len(sel)
            row: Dict[str, Any] = {
                "subject": subj,
                "session": ses,
                "n_trials": n,
                "n_runs": int(meta.iloc[sel]["run"].nunique()),
                "n_channels": bundle.n_channels,
                "n_times": bundle.n_times,
                "sfreq": bundle.sfreq,
                "n_nan": int(np.sum(~np.isfinite(Xs))),
                "class_balance_min": (min(counts.values()) / n) if n else 0.0,
                "artifact_trial_ratio": rep["artifact_trial_ratio"],
                "mean_bad_channels": rep["mean_bad_channels_per_trial"],
                "worst_channel": rep["worst_channel"],
                "max_abs_amplitude": rep["max_abs_amplitude"],
                "median_ptp": rep["median_ptp"],
            }
            for c, v in counts.items():
                row["n_" + c] = v
            rows.append(row)
    return pd.DataFrame(rows)


def write_markdown(path: str, bundle, df: pd.DataFrame, synthetic: bool,
                   cfg: Dict[str, Any]) -> None:
    pre = "[SYNTHETIC] " if synthetic else ""
    lines: List[str] = ["# %s数据审计报告：%s" % (pre, bundle.name), ""]
    if synthetic:
        lines += [
            "> **未找到原始数据，以下为合成数据审计。**",
            "> 合成数据仅用于验证代码通路，**任何论文数值都不得来自此路径**。",
            "> 期望的原始数据目录：`%s`" % get(cfg, "dataset.root", "<未配置>"),
            "",
        ]
    lines += [
        "## 全局摘要",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        "| bundle.name | `%s` |" % bundle.name,
        "| 被试数 | %d |" % len(bundle.subjects),
        "| 会话数（唯一值） | %s |" % bundle.sessions,
        "| 总试次数 | %d |" % bundle.n_trials,
        "| 通道数 | %d |" % bundle.n_channels,
        "| 采样率 (Hz) | %.1f |" % bundle.sfreq,
        "| 每试次样本点 | %d |" % bundle.n_times,
        "| 试次时长 (s) | %.3f |" % (bundle.n_times / bundle.sfreq),
        "| 类别 | %s |" % ", ".join(bundle.class_names),
        "| NaN/Inf 计数 | %d |" % int(np.sum(~np.isfinite(bundle.X))),
        "| 伪迹试次比例（全局） | %.4f |" % float(df["artifact_trial_ratio"].mean()),
        "",
        "## 通道名（按顺序）",
        "",
        "```",
        ", ".join(bundle.ch_names),
        "```",
        "",
        "## 类别分布（全局）",
        "",
        "| 类别 | 试次数 | 占比 |",
        "|---|---|---|",
    ]
    for i, c in enumerate(bundle.class_names):
        k = int(np.sum(bundle.y == i))
        lines.append("| %s | %d | %.4f |" % (c, k, k / max(1, bundle.n_trials)))
    lines += [
        "",
        "## 逐 (被试, 会话) 审计",
        "",
        df.to_markdown(index=False) if hasattr(df, "to_markdown")
        else df.to_string(index=False),
        "",
        "## 说明",
        "",
        "* 伪迹判据为规则式（峰峰值 / 鲁棒 z / 平坦通道），见 "
        "`src/preprocessing/artifact.py`；默认**只报告不剔除**。",
        "* BCIC-IV-2a 四类为**左手 / 右手 / 双脚 / 舌部运动想象**，"
        "不是任何具体手部动作。",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser(__doc__.splitlines()[0]).parse_args(argv)
    cfg = load_cfg(args)
    exp = args.exp_name or ("audit_" + str(get(cfg, "dataset.name", "bci2a")))
    tiny = dict(n_subjects=3, n_sessions=2, n_trials_per_class=4, duration=3.0)
    bundle = load_bundle(cfg, args.dry_run, tiny=tiny)
    synthetic = str(bundle.name).startswith("synthetic")
    pre = "[SYNTHETIC] " if synthetic else ""

    art_kw = dict(
        ptp_thresh=float(get(cfg, "preprocess.artifact.ptp_thresh", 150.0)),
        z_thresh=float(get(cfg, "preprocess.artifact.z_thresh", 6.0)),
        z_frac=float(get(cfg, "preprocess.artifact.z_frac", 0.02)),
        max_bad_channels=int(get(cfg, "preprocess.artifact.max_bad_channels", 1)),
    )
    df = audit_bundle(bundle, art_kw)

    d = exp_dir(exp, root=str(get(cfg, "paths.outputs", "outputs")))
    csv_path = os.path.join(d, "audit.csv")
    md_path = os.path.join(d, "audit.md")
    df.to_csv(csv_path, index=False)
    write_markdown(md_path, bundle, df, synthetic, cfg)
    write_config_snapshot(exp, cfg, root=str(get(cfg, "paths.outputs", "outputs")))
    write_run_meta(exp, {"synthetic": synthetic, "bundle_name": bundle.name,
                         "dry_run": bool(args.dry_run)},
                   root=str(get(cfg, "paths.outputs", "outputs")))

    if synthetic:
        print("%s未找到原始数据，以下为合成数据审计。" % pre)
    print("%sbundle=%s  被试=%d  会话=%s  试次=%d  通道=%d  fs=%.1f Hz  T=%d"
          % (pre, bundle.name, len(bundle.subjects), bundle.sessions,
             bundle.n_trials, bundle.n_channels, bundle.sfreq, bundle.n_times))
    print("%s类别: %s" % (pre, ", ".join(
        "%s=%d" % (c, int(np.sum(bundle.y == i)))
        for i, c in enumerate(bundle.class_names))))
    print("%sNaN/Inf=%d  平均伪迹试次比例=%.4f"
          % (pre, int(np.sum(~np.isfinite(bundle.X))),
             float(df["artifact_trial_ratio"].mean())))
    print("%s写出: %s, %s" % (pre, csv_path, md_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
