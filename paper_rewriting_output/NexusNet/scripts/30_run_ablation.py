#!/usr/bin/env python
"""消融实验：PAPER_BRIEF §6 的 11 项消融 + 「普通动态连接统计」关键对照。

每个消融是一次完整的协议运行（默认被试内跨会话），``model`` 列写成
``ribnex_mi[abl=<名字>]``——``60_summarize_results.py`` 按这个约定识别消融行。

消融清单（``--list`` 可打印）
============================

===========================  ==============  ===========================================
名字                          作用层           实现方式
===========================  ==============  ===========================================
``full``                     —               完整 RibNex-MI（消融表的参照行）
``nexusnet_original``        模型             换成原版 NexusNet（吃原始波形）
``no_riemann``               特征             不做切空间映射，节点特征取频带对数功率
``global_tangent``           特征             用全局切空间向量 + MLP（riemann_mlp 的展平版）
``no_fiber_encoder``         模型             ``fiber_encoder="none"``
``fixed_physical_graph``     特征             ``features.graph_mode="physical"``（α=1）
``functional_only``          特征             ``features.graph_mode="functional"``（α=0）
``gcn_instead_of_nexus``     模型             ``use_nexus=False, nexus_substitute="gcn"``
``no_section_head``          模型             ``use_section_head=False`` 且两个 λ 置 0
``no_session_align``         特征             ``features.session_alignment_level="none"``
``single_band``              特征             只保留 8–30 Hz 单频带
``no_time_windows``          特征             只保留 1 个覆盖全段的时间子窗
``dynamic_conn_stats``       **关键对照**     ``src.geometry.fiber.dynamic_connectivity_stats``
                                             的普通动态连接统计 + 同一分类器
===========================  ==============  ===========================================

「关键对照」的意义（PAPER_BRIEF §11 / §6）：若"普通动态连接统计 + 同一分类器"
就能达到同样效果，那"纤维丛结构"只是对普通动态特征的重命名。这一行**必须**出现在
消融表里。

特征侧改造的实现位置：``src/training/cross_session.fit_features``
（``features.riemann=False`` 走频带对数功率、``features.feature_kind=
"dynamic_conn_stats"`` 走 ``src.geometry.fiber.dynamic_connectivity_stats``）。

⚠️ 所有消融都需要 Agent C 的 ``src/geometry/*``、``src/graph/*``、
``src/preprocessing/*``；模块缺失时脚本会**明确报告"待集成"并跳过**该行，
绝不伪造通过状态，也绝不给缺失的行填数值。

用法::

    ./.venv/bin/python scripts/30_run_ablation.py --list
    ./.venv/bin/python scripts/30_run_ablation.py --dry-run
    ./.venv/bin/python scripts/30_run_ablation.py --only full no_nexus --protocol loso
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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
    "protocol": {"name": "within_subject_cross_session", "train_session": 1,
                 "test_session": 2, "val_ratio": 0.2},
    "model": {"name": "ribnex_mi", "kwargs": {}},
    "train": {"epochs": 100, "lr": 1e-3, "batch_size": 32, "patience": 20,
              "device": "cpu", "class_weight": True},
    "exp_name": "ablation",
}

#: ``名字 -> (说明, cfg 补丁, model.kwargs 覆盖, 模型名覆盖)``
#: ``cfg 补丁`` 是嵌套 dict，会 merge 进 cfg。
ABLATIONS: "Dict[str, Tuple[str, Dict[str, Any], Dict[str, Any], Optional[str]]]" = {
    "full": ("完整 RibNex-MI（参照行）", {}, {}, None),
    "nexusnet_original": ("原版 NexusNet（吃原始波形）", {}, {}, "nexusnet_original"),
    "no_riemann": (
        "去掉黎曼表示：不做切空间映射，节点特征退化为频带对数功率",
        {"features": {"riemann": False}}, {}, None),
    "global_tangent": (
        "全局切空间向量 + MLP（把整个切空间矩阵向量化，丢掉节点结构）",
        {}, {}, "riemann_mlp"),
    "no_fiber_encoder": ("去掉纤维编码（S 轴直接平均）", {},
                         {"fiber_encoder": "none"}, None),
    "fixed_physical_graph": ("固定物理图（α=1，只用电极空间距离）",
                             {"features": {"graph_mode": "physical"}}, {}, None),
    "functional_only": ("仅功能图（α=0，只用训练折功能连接）",
                        {"features": {"graph_mode": "functional"}}, {}, None),
    "gcn_instead_of_nexus": ("GCN 替换 Nexus（去掉四种高阶关系）", {},
                             {"use_nexus": False, "nexus_substitute": "gcn"}, None),
    "no_section_head": ("去掉截面原型（换普通线性头，λ1=λ2=0）", {},
                        {"use_section_head": False, "lambda_proto": 0.0,
                         "lambda_base": 0.0}, None),
    "no_session_align": ("去掉会话对齐（不做黎曼重心化）",
                         {"features": {"session_alignment_level": "none"}}, {}, None),
    "single_band": ("单频带（8–30 Hz 一个宽带）",
                    {"features": {"bands": [[8.0, 30.0]]}}, {}, None),
    "no_time_windows": ("去掉时间子窗口（1 个覆盖全段的窗）",
                        {"features": {"windows": [[0.5, 3.5]]}}, {}, None),
    "dynamic_conn_stats": (
        "关键对照：普通动态连接统计 + 同一分类器（证明纤维丛不是重命名）",
        {"features": {"feature_kind": "dynamic_conn_stats"}}, {}, None),
    # 关系子集消融（H2 的细分，不在 §6 的 11 项里，但对论文讨论有用）
    "relations_spatial_only": ("只保留 spatial 关系", {},
                               {"relation_subset": ["spatial"]}, None),
    "relations_no_centrality": ("去掉 centrality 关系", {},
                                {"relation_subset": ["spatial", "route", "neighbor"]}, None),
    "no_proto_loss": ("只去原型损失 λ1=0", {}, {"lambda_proto": 0.0}, None),
    "no_base_loss": ("只去底空间稳定性损失 λ2=0", {}, {"lambda_base": 0.0}, None),
}

#: 依赖 Agent C 额外函数（超出通用流水线）的消融，用于 ``--list`` 时提示
NEEDS_FEATURE_SIDE = {"dynamic_conn_stats"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--list", action="store_true", help="打印消融清单后退出")
    p.add_argument("--only", nargs="+", default=None, help="只跑指定的消融名")
    p.add_argument("--skip", nargs="+", default=[], help="跳过指定的消融名")
    p.add_argument("--protocol", default=None, help="覆盖 protocol.name")
    return p


def _merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    from src.utils.config import merge_config
    return merge_config(base, patch)


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        print("消融清单（%d 项）：" % len(ABLATIONS))
        for name, (desc, _, _, mname) in ABLATIONS.items():
            flag = "  [需 geometry.fiber.dynamic_connectivity_stats]" \
                if name in NEEDS_FEATURE_SIDE else ""
            print("  %-24s %s%s%s" % (name, desc,
                                      "  -> model=%s" % mname if mname else "", flag))
        return 0

    cfg = resolve_cli_config(args, DEFAULTS)
    if args.protocol:
        cfg.setdefault("protocol", {})["name"] = args.protocol
    proto = str(cfg["protocol"]["name"])

    names = args.only or list(ABLATIONS)
    names = [n for n in names if n not in set(args.skip)]
    unknown = [n for n in names if n not in ABLATIONS]
    if unknown:
        raise SystemExit("未知消融 %s（用 --list 查看）" % unknown)
    if args.dry_run:
        # dry-run 只跑几项代表性消融，控制时间
        keep = [n for n in ("full", "no_fiber_encoder", "gcn_instead_of_nexus",
                            "no_section_head") if n in names]
        names = keep or names[:2]
        print("[SYNTHETIC] --dry-run：只跑 %s" % names)

    from src.training.cross_session import run_protocol

    frames: List[pd.DataFrame] = []
    pending: List[str] = []
    failed: List[str] = []
    for name in names:
        desc, patch, mkw, mname = ABLATIONS[name]
        print("=" * 72)
        print("消融 [%s] %s" % (name, desc))
        run_cfg = _merge(copy.deepcopy(cfg), patch)
        if mname:
            run_cfg.setdefault("model", {})["name"] = mname
        try:
            df = run_protocol(run_cfg, protocol=proto, model_overrides=mkw,
                              model_tag="%s[abl=%s]" % (run_cfg["model"]["name"], name))
            frames.append(df)
        except ImportError as exc:
            print("[待集成] 消融 %s 依赖尚不可用：%s" % (name, exc))
            pending.append("%s: %s" % (name, exc))
        except NotImplementedError as exc:
            print("[待集成] 消融 %s 的特征侧改造尚未实现：%s" % (name, exc))
            pending.append("%s: %s" % (name, exc))
        except Exception as exc:
            print("[失败] 消融 %s: %r" % (name, exc))
            failed.append("%s: %r" % (name, exc))

    if not frames:
        print("没有任何消融成功，**不写** results.csv。")
        if pending:
            print("待集成：")
            for x in pending:
                print("  -", x)
        if failed:
            print("失败：")
            for x in failed:
                print("  -", x)
        return 1

    df = pd.concat(frames, ignore_index=True)[RESULT_COLUMNS]
    exp = cfg["exp_name"]
    path = write_results(exp, df.to_dict("records"))
    write_config_snapshot(exp, cfg)
    write_run_meta(exp, {"ablations_run": names, "pending": pending, "failed": failed,
                         "protocol": proto, "n_rows": int(len(df)),
                         "note": "缺失的消融不会被填补数值，汇总表里会显示 --/TBD"})
    print("已写出 %s（%d 行，%d 个消融配置）" % (path, len(df), df["model"].nunique()))
    if pending:
        print("待集成的消融（结果里没有它们的行，汇总表会写 --/TBD）：")
        for x in pending:
            print("  -", x)
    if failed:
        print("失败的消融：")
        for x in failed:
            print("  -", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
