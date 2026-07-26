#!/usr/bin/env python
"""少样本校准协议，对应论文 `tab:fewshot`。

LOSO + 目标被试每类 0/5/10/20 个标注试次进入训练。每个 shot 数用多个抽样种子
重复（``TABLE_INDEX`` 要求 3 个）。

字符串约定（SPEC §3b / TABLE_INDEX §11）：``protocol=few_shot``、
``fold=S<k>_shot<K>``（填表用正则 ``_shot(\\d+)$`` 提取 shot 数）、
``session=<抽样种子>``、``model`` 用 §3b 词表（不加 shot 后缀）。

用法::

    ./.venv/bin/python scripts/23_run_few_shot.py --dry-run
    ./.venv/bin/python scripts/23_run_few_shot.py --exp-name few_shot_bci2a \\
        --shots 0 5 10 20 --seeds 0 1 2 --models ribnex_mi eegnet dyn_conn_stats
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.engine import add_common_args, resolve_cli_config  # noqa: E402
from src.utils.io import (RESULT_COLUMNS, write_config_snapshot,  # noqa: E402
                          write_results, write_run_meta)

DEFAULTS: Dict[str, Any] = {
    "dataset": {"name": "bci2a", "root": "data/raw/bci2a", "tmin": 0.5, "tmax": 3.5,
                "allow_synthetic": True},
    "features": {"cov_estimator": "oas", "session_alignment_level": "session",
                 "graph_alpha": 0.5, "graph_method": "coh", "standardize": True,
                 "graph_mode": "mixed"},
    "protocol": {"name": "few_shot", "val_ratio": 0.2},
    "few_shot": {"stratified": True},
    "model": {"name": "ribnex_mi", "kwargs": {}},
    "train": {"epochs": 100, "lr": 1e-3, "batch_size": 64, "patience": 20,
              "device": "cpu", "class_weight": True},
    "exp_name": "few_shot_bci2a",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--shots", nargs="+", type=int, default=[0, 5, 10, 20],
                   help="每类校准试次数（0 = 零样本 LOSO）")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                   help="校准抽样种子（TABLE_INDEX 要求 3 个）")
    return p


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_cli_config(args, DEFAULTS)
    models = args.models or [cfg["model"]["name"]]
    shots, seeds = list(args.shots), list(args.seeds)
    if args.dry_run:
        shots, seeds = shots[:2] or [0], seeds[:1]
        print("[SYNTHETIC] --dry-run：只跑 shots=%s seeds=%s" % (shots, seeds))

    from src.models import MODEL_REGISTRY
    from src.training.cross_session import PSEUDO_MODELS
    unknown = [m for m in models if m not in MODEL_REGISTRY and m not in PSEUDO_MODELS]
    if unknown:
        raise SystemExit("未知 model 字符串 %s" % unknown)

    from src.training.few_shot import run_few_shot

    frames: List[pd.DataFrame] = []
    pending: List[str] = []
    failed: List[str] = []
    for name in models:
        print("=" * 72)
        print("模型 %s | 协议 few_shot | shots=%s seeds=%s" % (name, shots, seeds))
        try:
            frames.append(run_few_shot(cfg, shots=shots, seeds=seeds, model_name=name))
        except ImportError as exc:
            print("[待集成] %s: %s" % (name, exc))
            pending.append("%s: %s" % (name, exc))
        except Exception as exc:
            print("[失败] %s: %r" % (name, exc))
            failed.append("%s: %r" % (name, exc))

    if not frames:
        print("没有模型成功产出结果，**不写** results.csv。")
        for x in pending + failed:
            print("  -", x)
        return 1
    df = pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
    exp = cfg["exp_name"]
    path = write_results(exp, df.to_dict("records"))
    write_config_snapshot(exp, cfg)
    write_run_meta(exp, {"models_requested": models,
                         "models_done": sorted(df["model"].unique().tolist()),
                         "shots": shots, "seeds": seeds,
                         "pending": pending, "failed": failed,
                         "protocol": "few_shot", "n_rows": int(len(df))})
    print("已写出 %s（%d 行）" % (path, len(df)))
    for x in pending:
        print("  [待集成]", x)
    for x in failed:
        print("  [失败]", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
