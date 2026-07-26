#!/usr/bin/env python
"""跨被试留一（LOSO）协议，对应论文 `tab:loso`（20 行 × 11 列）。

N-1 个被试训练，1 个未见被试测试。留出被试**完全不参与**黎曼均值、功能底图、
标准化与早停（内层验证集按被试分组从训练被试里切出）。见 ``src/training/loso.py``。

字符串约定（SPEC §3b）：``protocol=loso``、``fold=heldout_S<k>``、
``subject=<被留出的被试>``、``model`` 用 §3b 词表（含伪模型 ``dyn_conn_stats``）。

用法::

    ./.venv/bin/python scripts/22_run_loso.py --dry-run
    ./.venv/bin/python scripts/22_run_loso.py --config configs/bci2a_loso.yaml \
        --exp-name loso_bci2a --all --seeds 0 1 2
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

PROTOCOL = "loso"

DEFAULT_MODELS = [
    "eegnet", "shallow_convnet", "fbcnet", "atcnet", "eeg_conformer",
    "gcn", "dgcnn", "braingnn", "nexusnet_original",
    "riemann_mlp", "riemann_gcn", "riemann_nexusnet",
    "dyn_conn_stats", "ribnex_mi",
]

DEFAULTS: Dict[str, Any] = {
    "dataset": {"name": "bci2a", "root": "data/raw/bci2a", "tmin": 0.5, "tmax": 3.5,
                "allow_synthetic": True},
    "features": {"cov_estimator": "oas", "session_alignment_level": "session",
                 "graph_alpha": 0.5, "graph_method": "coh", "standardize": True,
                 "graph_mode": "mixed"},
    "protocol": {"name": PROTOCOL, "val_ratio": 0.2},
    "model": {"name": "ribnex_mi", "kwargs": {}},
    "train": {"epochs": 100, "lr": 1e-3, "batch_size": 64, "patience": 20,
              "device": "cpu", "class_weight": True},
    "exp_name": "loso_bci2a",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--all", action="store_true", help="跑 Agent D 名下全部 14 个模型")
    return p


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_cli_config(args, DEFAULTS)
    models = args.models or (DEFAULT_MODELS if args.all else [cfg["model"]["name"]])
    seeds = args.seeds or [int(cfg["seed"])]

    from src.models import MODEL_REGISTRY
    from src.training.cross_session import PSEUDO_MODELS, run_named_model
    unknown = [m for m in models if m not in MODEL_REGISTRY and m not in PSEUDO_MODELS]
    if unknown:
        raise SystemExit("未知 model 字符串 %s" % unknown)
    if args.dry_run and len(models) > 3:
        models, seeds = models[:3], seeds[:1]
        print("[SYNTHETIC] --dry-run：只跑 %s，单种子 %s" % (models, seeds))

    frames: List[pd.DataFrame] = []
    pending: List[str] = []
    failed: List[str] = []
    for name in models:
        for seed in seeds:
            print("=" * 72)
            print("模型 %s | 协议 %s | 种子 %d" % (name, PROTOCOL, seed))
            run_cfg = dict(cfg)
            run_cfg["seed"] = int(seed)
            try:
                frames.append(run_named_model(run_cfg, name, PROTOCOL,
                                              session_override=int(seed)))
            except ImportError as exc:
                print("[待集成] %s/seed%d: %s" % (name, seed, exc))
                pending.append("%s/seed%d: %s" % (name, seed, exc))
            except Exception as exc:
                print("[失败] %s/seed%d: %r" % (name, seed, exc))
                failed.append("%s/seed%d: %r" % (name, seed, exc))

    if not frames:
        print("没有 (模型, 种子) 成功产出结果，**不写** results.csv。")
        for x in pending + failed:
            print("  -", x)
        return 1
    df = pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
    exp = cfg["exp_name"]
    path = write_results(exp, df.to_dict("records"))
    write_config_snapshot(exp, cfg)
    write_run_meta(exp, {"models_requested": models,
                         "models_done": sorted(df["model"].unique().tolist()),
                         "seeds": seeds, "pending": pending, "failed": failed,
                         "protocol": PROTOCOL, "n_rows": int(len(df))})
    print("已写出 %s（%d 行）" % (path, len(df)))
    for x in pending:
        print("  [待集成]", x)
    for x in failed:
        print("  [失败]", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
