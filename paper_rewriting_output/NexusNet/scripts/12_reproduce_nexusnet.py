#!/usr/bin/env python
"""原版 NexusNet 复现脚本：报告复杂度并在同一协议下评估。

两部分输出（``outputs/<exp_name>/``）：

1. ``complexity.json`` + ``complexity.md`` —— 实测参数量 / MACs / 单试次延迟，
   与**原文报告值**并排列出。原文报告（PAPER_BRIEF §3）：
   BCIC-IV-2a 上约 **78.78% 准确率、约 3.44K 参数、约 0.88M FLOPs**。
   ⚠️ 这三个数字是"原文报告"，脚本不会把它们当成本仓库的复现结果；
   ``complexity.md`` 里会明确分栏标注 ``reported_in_paper`` 与 ``measured_here``。
2. ``results.csv`` —— 在指定协议（默认被试内跨会话）下的实测指标长表。

用法::

    ./.venv/bin/python scripts/12_reproduce_nexusnet.py --dry-run
    ./.venv/bin/python scripts/12_reproduce_nexusnet.py --complexity-only
    ./.venv/bin/python scripts/12_reproduce_nexusnet.py --config configs/bci2a_xsession.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.engine import add_common_args, resolve_cli_config  # noqa: E402
from src.utils.io import (exp_dir, write_config_snapshot, write_results,  # noqa: E402
                          write_run_meta)

#: 原文报告值（**不是**本仓库的复现结果）。来源：PAPER_BRIEF §3 / ResearchGate 392346150。
REPORTED = {
    "dataset": "BCIC-IV-2a",
    "accuracy": "≈78.78%",
    "params": "≈3.44K",
    "flops": "≈0.88M",
    "input": "22 通道 × 1000 采样点",
    "source": "原文报告（NexusNet, ResearchGate 392346150），非本仓库实测",
}

DEFAULTS: Dict[str, Any] = {
    "dataset": {"name": "bci2a", "root": "data/raw/bci2a", "tmin": 0.5, "tmax": 3.5,
                "allow_synthetic": True},
    "features": {"standardize": True},
    "protocol": {"name": "within_subject_cross_session", "train_session": 1,
                 "test_session": 2, "val_ratio": 0.2},
    "model": {"name": "nexusnet_original", "kwargs": {}},
    "train": {"epochs": 100, "lr": 1e-3, "batch_size": 32, "patience": 20,
              "device": "cpu", "class_weight": True},
    "exp_name": "nexusnet_repro",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--complexity-only", action="store_true",
                   help="只测参数量/MACs/延迟，不跑训练（不需要数据）")
    p.add_argument("--n-channels", type=int, default=22)
    p.add_argument("--n-times", type=int, default=1000)
    p.add_argument("--n-classes", type=int, default=4)
    p.add_argument("--learn-adjacency", dest="learn_adj", action="store_true", default=True)
    p.add_argument("--fixed-relations", dest="learn_adj", action="store_false",
                   help="用回退的固定关系矩阵而不是可学习邻接（对比参数量）")
    return p


def _complexity_report(args: argparse.Namespace, device: str) -> Dict[str, Any]:
    from src.models import default_relations
    from src.models.nexusnet_original import NexusNetOriginal
    from src.training.engine import count_params, estimate_flops, measure_latency

    N, T, K = args.n_channels, args.n_times, args.n_classes
    rel = None if args.learn_adj else default_relations(N)
    model = NexusNetOriginal(N, K, T, relations=rel, learn_adjacency=args.learn_adj)
    shape = (N, T)
    macs, breakdown = estimate_flops(model, shape, return_breakdown=True, device=device)
    top = sorted(breakdown.items(), key=lambda kv: -kv[1])[:12]
    return {
        "measured_here": {
            "input_shape": list(shape),
            "n_classes": K,
            "adjacency": "learnable" if args.learn_adj else "fixed(fallback relations)",
            "params": count_params(model),
            "macs": int(macs),
            "macs_note": "自实现按层解析式估算；1 MAC = 1 乘 + 1 加；不含 BN/激活/池化",
            "macs_top_layers": {k: int(v) for k, v in top},
            "latency": measure_latency(model, shape, n_rep=100, device=device),
            "relation_names": list(model.nexus.relation_names),
        },
        "reported_in_paper": dict(REPORTED),
    }


def _write_md(path: str, rep: Dict[str, Any]) -> None:
    m, r = rep["measured_here"], rep["reported_in_paper"]
    lines = [
        "# NexusNet 复现：复杂度对照",
        "",
        "## 原文报告值（**不是**本仓库实测）",
        "",
        "| 项 | 值 |", "|---|---|",
    ]
    for k, v in r.items():
        lines.append("| %s | %s |" % (k, v))
    lines += [
        "",
        "## 本仓库实测",
        "",
        "| 项 | 值 |", "|---|---|",
        "| 输入形状 | %s |" % (m["input_shape"],),
        "| 邻接参数化 | %s |" % m["adjacency"],
        "| 启用关系 | %s |" % ", ".join(m["relation_names"]),
        "| 参数量 | %d |" % m["params"],
        "| MACs | %d (%.3fM) |" % (m["macs"], m["macs"] / 1e6),
        "| 单试次延迟 median | %.3f ms |" % m["latency"]["median_ms"],
        "| 单试次延迟 p95 | %.3f ms |" % m["latency"]["p95_ms"],
        "",
        "口径说明：%s" % m["macs_note"],
        "",
        "## MACs 分项（前 12）",
        "",
        "| 层 | MACs |", "|---|---|",
    ]
    for k, v in m["macs_top_layers"].items():
        lines.append("| `%s` | %d |" % (k, v))
    lines += [
        "",
        "## 差异说明",
        "",
        "参数量与 FLOPs 与原文报告的差异原因见 "
        "`src/models/nexusnet_original.py` 的类 docstring（逐条列出了因原文描述不全"
        "而做的 `[实现选择]`）。**本仓库没有为了对上这些数字而修改结构。**",
        "",
        "准确率不在本文件对照——原文准确率是在其自己的划分协议下报告的；"
        "本仓库的实测准确率见同目录 `results.csv`（被试内跨会话协议）。",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_cli_config(args, DEFAULTS)
    cfg.setdefault("model", {})["name"] = "nexusnet_original"
    exp = cfg["exp_name"]
    outd = exp_dir(exp)
    device = str(cfg.get("train", {}).get("device", "cpu"))

    print("=" * 72)
    print("NexusNet 复现：复杂度测量")
    rep = _complexity_report(args, device)
    with open(os.path.join(outd, "complexity.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    _write_md(os.path.join(outd, "complexity.md"), rep)
    m = rep["measured_here"]
    print("  实测参数量 = %d   实测 MACs = %.3fM   延迟 median = %.3f ms"
          % (m["params"], m["macs"] / 1e6, m["latency"]["median_ms"]))
    print("  原文报告  = %s 参数 / %s FLOPs / %s 准确率（**原文报告，非本仓库实测**）"
          % (REPORTED["params"], REPORTED["flops"], REPORTED["accuracy"]))
    print("  已写出 %s 与 complexity.md" % os.path.join(outd, "complexity.json"))

    if args.complexity_only:
        write_config_snapshot(exp, cfg)
        write_run_meta(exp, {"mode": "complexity_only", "report": rep})
        return 0

    print("=" * 72)
    print("NexusNet 复现：协议评估")
    try:
        from src.training.cross_session import run_protocol
        df = run_protocol(cfg, protocol=str(cfg["protocol"]["name"]))
    except ImportError as exc:
        print("[待集成] 依赖模块尚不可用：%s" % exc)
        print("        复杂度报告已写出；协议评估待 Agent C 的 geometry/graph 模块就绪后重跑。")
        write_config_snapshot(exp, cfg)
        write_run_meta(exp, {"mode": "complexity_only", "report": rep,
                             "protocol_status": "pending: %s" % exc})
        return 0
    write_results(exp, df.to_dict("records"))
    write_config_snapshot(exp, cfg)
    write_run_meta(exp, {"mode": "full", "report": rep, "n_rows": int(len(df))})
    acc = df[df["metric"] == "accuracy"]["value"]
    print("实测 accuracy: mean=%.4f std=%.4f（%d 折）" % (acc.mean(), acc.std(), len(acc)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
