#!/usr/bin/env python
"""被试内跨会话协议（**论文主结果**，`tab:main` / `tab:main_metrics` / `tab:efficiency`）。

session1 训练 → session2 测试，每被试一折。对 ``--models`` 里的每个模型 × 每个
``--seeds`` 种子跑一遍，把长表结果合并写到 ``outputs/<exp_name>/results.csv``。

⚠️ 这**不是**随机 7:3 划分（PAPER_BRIEF §7 第 4 条）。所有标准化、黎曼均值、
功能底图都只用训练会话拟合，见 ``src/training/cross_session.fit_features``
的防泄漏契约。

字符串约定（SPEC §3b）
=====================

* ``model`` 列写 SPEC §3b 词表里的字符串。``--models`` 可以直接给
  ``dyn_conn_stats``（不在 ``MODEL_REGISTRY`` 里的**伪模型名**，由
  ``src/training/cross_session.PSEUDO_MODELS`` 映射到"同一后端 + 动态连接统计输入"）。
* ``protocol`` 列 = ``within_subject_cross_session``。
* ``fold`` 列 = ``Fold.name``（``S1``…``S9``）；``session`` 列 = 该次运行的**种子**
  （多种子重复时用于区分，见 ``TABLE_INDEX`` §3"对 5 个种子取均值"）。
* 效率指标（``params`` / ``flops`` / ``latency_ms`` / ``preproc_ms`` / ``peak_mem_mb``）
  写进同一张长表，只在每个 (模型, 种子) 的第一折记一次。

用法::

    ./.venv/bin/python scripts/21_run_cross_session.py --dry-run
    ./.venv/bin/python scripts/21_run_cross_session.py \
        --config configs/bci2a_xsession.yaml --exp-name cross_session_bci2a \
        --seeds 0 1 2 3 4 \
        --models ribnex_mi eegnet shallow_convnet fbcnet atcnet eeg_conformer \
                 gcn dgcnn braingnn nexusnet_original \
                 riemann_mlp riemann_gcn riemann_nexusnet dyn_conn_stats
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

PROTOCOL = "within_subject_cross_session"

#: 论文 `tab:main` 里归 Agent D 的 14 行（另外 6 个传统/几何基线由 Agent C 的
#: 10/11_run_*_baselines.py 写进同一张长表）。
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
                 "tangent_per_band": True, "graph_alpha": 0.5, "graph_method": "coh",
                 "standardize": True, "graph_mode": "mixed"},
    "protocol": {"name": PROTOCOL, "train_session": 1, "test_session": 2,
                 "val_ratio": 0.2},
    "model": {"name": "ribnex_mi", "kwargs": {}},
    "train": {"epochs": 100, "lr": 1e-3, "batch_size": 32, "patience": 20,
              "device": "cpu", "class_weight": True},
    "exp_name": "cross_session_bci2a",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--models", nargs="+", default=None,
                   help="SPEC §3b 的 model 字符串列表（默认 Agent D 名下的 14 行）")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="重复种子（默认只用 --seed / 配置里的单个种子）")
    p.add_argument("--all", action="store_true",
                   help="跑 DEFAULT_MODELS 全部 14 个模型")
    return p


def _known(name: str) -> bool:
    from src.models import MODEL_REGISTRY
    from src.training.cross_session import PSEUDO_MODELS
    return name in MODEL_REGISTRY or name in PSEUDO_MODELS


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = resolve_cli_config(args, DEFAULTS)
    models = args.models or (DEFAULT_MODELS if args.all else [cfg["model"]["name"]])
    seeds = args.seeds or [int(cfg["seed"])]

    from src.models import MODEL_REGISTRY
    from src.training.cross_session import PSEUDO_MODELS
    unknown = [m for m in models if not _known(m)]
    if unknown:
        raise SystemExit("未知 model 字符串 %s\n可选（注册表）%s\n可选（伪模型）%s"
                         % (unknown, sorted(MODEL_REGISTRY), sorted(PSEUDO_MODELS)))
    if args.dry_run and len(models) > 3:
        models = models[:3]
        seeds = seeds[:1]
        print("[SYNTHETIC] --dry-run：只跑 %s，单种子 %s" % (models, seeds))

    from src.training.cross_session import run_named_model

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
                # Agent C 的几何/图模块尚未就绪时**不要**伪造成功
                print("[待集成] %s/seed%d 依赖的模块尚不可用：%s" % (name, seed, exc))
                pending.append("%s/seed%d: %s" % (name, seed, exc))
            except Exception as exc:
                print("[失败] %s/seed%d: %r" % (name, seed, exc))
                failed.append("%s/seed%d: %r" % (name, seed, exc))

    if not frames:
        print("没有任何 (模型, 种子) 成功产出结果，**不写** results.csv"
              "（避免留下误导性空文件）。")
        for x in pending:
            print("  [待集成]", x)
        for x in failed:
            print("  [失败]", x)
        return 1

    df = pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
    exp = cfg["exp_name"]
    path = write_results(exp, df.to_dict("records"))
    write_config_snapshot(exp, {k: v for k, v in cfg.items() if not k.startswith("_")})
    write_run_meta(exp, {"models_requested": models, "models_done":
                         sorted(df["model"].unique().tolist()),
                         "seeds": seeds, "pending": pending, "failed": failed,
                         "protocol": PROTOCOL, "n_rows": int(len(df)),
                         "note": "缺失的模型不会被填补数值；汇总表里显示 --/TBD"})
    print("已写出 %s（%d 行，%d 个模型，%d 个种子）"
          % (path, len(df), df["model"].nunique(), len(seeds)))
    for x in pending:
        print("  [待集成]", x)
    for x in failed:
        print("  [失败]", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
