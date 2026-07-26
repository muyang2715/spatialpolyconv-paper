#!/usr/bin/env python
"""训练单个 RibNex-MI（或任意注册模型）配置，并落盘权重 + 训练曲线 + 复杂度。

这是"单配置调试 / 超参试跑"入口；正式的多模型对比走 ``21/22/23_*`` 脚本。
落盘内容（``outputs/<exp_name>/``）：

* ``results.csv``      —— 每折测试指标长表
* ``history_<fold>.json`` —— 训练曲线（loss/acc/lr，每折一份）
* ``ckpt_<fold>.pt``   —— 该折的最优权重（``--save-ckpt``）
* ``complexity.json``  —— 参数量 / MACs / 单试次延迟
* ``curves.pdf``       —— 第一折的训练曲线图
* ``config.yaml`` / ``run_meta.json``

用法::

    ./.venv/bin/python scripts/20_train_ribnex.py --dry-run
    ./.venv/bin/python scripts/20_train_ribnex.py --config configs/bci2a_xsession.yaml \
        --set model.kwargs.d_model=48 --exp-name ribnex_d48
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.engine import add_common_args, resolve_cli_config  # noqa: E402
from src.utils.io import (RESULT_COLUMNS, exp_dir, records_to_long,  # noqa: E402
                          write_config_snapshot, write_results, write_run_meta)

DEFAULTS: Dict[str, Any] = {
    "dataset": {"name": "bci2a", "root": "data/raw/bci2a", "tmin": 0.5, "tmax": 3.5,
                "allow_synthetic": True},
    "features": {"cov_estimator": "oas", "session_alignment_level": "session",
                 "graph_alpha": 0.5, "graph_method": "coh", "standardize": True},
    "protocol": {"name": "within_subject_cross_session", "train_session": 1,
                 "test_session": 2, "val_ratio": 0.2},
    "model": {"name": "ribnex_mi", "kwargs": {}},
    "train": {"epochs": 100, "lr": 1e-3, "batch_size": 32, "patience": 20,
              "device": "cpu", "class_weight": True, "verbose": 1},
    "exp_name": "ribnex_train",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--model", default=None, help="覆盖 model.name")
    p.add_argument("--protocol", default=None, help="覆盖 protocol.name")
    p.add_argument("--save-ckpt", action="store_true", help="保存每折最优权重")
    return p


def main(argv: List[str] = None) -> int:
    import torch

    args = build_parser().parse_args(argv)
    cfg = resolve_cli_config(args, DEFAULTS)
    if args.model:
        cfg.setdefault("model", {})["name"] = args.model
    if args.protocol:
        cfg.setdefault("protocol", {})["name"] = args.protocol

    from src.evaluation.visualization import (plot_training_curves, save_figure,
                                              synthetic_title)
    from src.models import build_model, get_input_kind
    from src.training.cross_session import fit_features, load_bundle, precompute_common
    from src.training.engine import (TrainConfig, class_weights_from_labels,
                                     count_params, estimate_flops, evaluate,
                                     measure_latency, train_one_fold)
    from src.training.splits import build_folds, inner_validation_split
    from src.utils.config import get as cfg_get
    from src.utils.seed import set_seed

    set_seed(int(cfg["seed"]))
    exp = cfg["exp_name"]
    outd = exp_dir(exp)

    bundle = load_bundle(cfg)
    is_syn = str(bundle.name).startswith("synthetic")
    tag = "[SYNTHETIC] " if is_syn else ""
    y = np.asarray(bundle.y, dtype=int)
    n_classes = int(bundle.n_classes)

    model_name = str(cfg_get(cfg, "model.name", "ribnex_mi"))
    input_kind = get_input_kind(model_name)
    common = precompute_common(bundle, cfg) if input_kind in ("bands", "fiber") else {}
    n_bands = int(common.get("n_bands", 4))
    n_windows = int(common.get("n_windows", 3))

    proto = str(cfg_get(cfg, "protocol.name", "within_subject_cross_session"))
    fk: Dict[str, Any] = {}
    if proto == "within_subject_cross_session":
        fk = {"train_session": cfg_get(cfg, "protocol.train_session", 1),
              "test_session": cfg_get(cfg, "protocol.test_session", 2)}
    folds = build_folds(proto, bundle.meta, y, **fk)

    tcfg = TrainConfig.from_dict(cfg.get("train"))
    tcfg.seed = int(cfg["seed"])
    records: List[Dict[str, Any]] = []
    complexity: Dict[str, Any] = {}

    for fi, fold in enumerate(folds):
        t0 = time.perf_counter()
        fb = fit_features(fold, bundle, common, cfg, need={input_kind})
        X = fb.get(input_kind)
        mkw: Dict[str, Any] = {
            "n_channels": bundle.n_channels, "n_classes": n_classes,
            "n_times": bundle.n_times, "n_bands": n_bands, "n_windows": n_windows,
            "base_graph": fb.base_graph, "relations": fb.relations,
        }
        mkw.update(dict(cfg_get(cfg, "model.kwargs", {}) or {}))
        model = build_model(model_name, **mkw)

        inner = inner_validation_split(fold.train, bundle.meta, y,
                                       val_ratio=float(cfg_get(cfg, "protocol.val_ratio", 0.2)),
                                       seed=int(cfg["seed"]))
        tr, va = inner["train"], inner["val"]
        if va.size < 2:
            tr, va = fold.train, np.array([], dtype=int)
        train_data = {"x": X[tr], "y": y[tr], "n_classes": n_classes}
        val_data = {"x": X[va], "y": y[va], "n_classes": n_classes} if va.size >= 2 else None
        cw = class_weights_from_labels(y[tr], n_classes) \
            if bool(cfg_get(cfg, "train.class_weight", True)) else None

        print("=" * 72)
        print("%s折 %s：n_train=%d n_val=%d n_test=%d"
              % (tag, fold.name, len(tr), len(va), len(fold.test)))
        hist = train_one_fold(model, train_data, tcfg, val_data=val_data, class_weights=cw)
        ev = evaluate(model, {"x": X[fold.test], "y": y[fold.test], "n_classes": n_classes},
                      device=tcfg.device)

        with open(os.path.join(outd, "history_%s.json" % fold.name), "w",
                  encoding="utf-8") as f:
            json.dump({"history": hist["history"], "best_epoch": hist["best_epoch"],
                       "monitor": hist["monitor"], "device": hist["device"]}, f, indent=2)
        if args.save_ckpt:
            torch.save({"state_dict": hist["best_state"], "model": model_name,
                        "model_kwargs": {k: v for k, v in mkw.items()
                                         if not isinstance(v, np.ndarray) and not isinstance(v, dict)},
                        "fold": fold.name},
                       os.path.join(outd, "ckpt_%s.pt" % fold.name))

        if fi == 0:
            shape = model.expected_input_shape(
                n_channels=bundle.n_channels, n_times=bundle.n_times,
                n_bands=n_bands, n_windows=n_windows)
            macs, breakdown = estimate_flops(model, shape, return_breakdown=True)
            complexity = {
                "model": model_name, "input_shape": list(shape),
                "params": count_params(model), "macs": int(macs),
                "macs_note": "MACs（1 MAC = 1 乘 + 1 加）；不含 BN/激活/池化",
                "macs_breakdown": {k: int(v) for k, v in
                                   sorted(breakdown.items(), key=lambda kv: -kv[1])[:20]},
                "latency": measure_latency(model, shape, n_rep=50, device=tcfg.device),
            }
            with open(os.path.join(outd, "complexity.json"), "w", encoding="utf-8") as f:
                json.dump(complexity, f, indent=2, ensure_ascii=False)
            fig_ax = plot_training_curves(
                hist["history"],
                title=synthetic_title("Training curves (%s, %s)" % (model_name, fold.name),
                                      is_syn))
            save_figure(fig_ax.figure, os.path.join(outd, "curves"))

        metrics = dict(ev["metrics"])
        metrics.update({"n_train": float(len(tr)), "n_test": float(len(fold.test)),
                        "best_epoch": float(hist["best_epoch"]),
                        "train_time_s": float(hist["train_time_s"]),
                        "fold_time_s": float(time.perf_counter() - t0),
                        "params": float(count_params(model))})
        records.extend(records_to_long(bundle.name, proto, model_name, metrics,
                                       subject=fold.subject, session=fold.session,
                                       fold=fold.fold_id))
        print("%s  -> acc=%.4f kappa=%.4f" % (tag, ev["metrics"]["accuracy"],
                                              ev["metrics"]["kappa"]))

    if not records:
        print("没有产生任何折结果，**不写** results.csv。")
        return 1
    df = pd.DataFrame(records)[RESULT_COLUMNS]
    path = write_results(exp, df.to_dict("records"))
    write_config_snapshot(exp, cfg)
    write_run_meta(exp, {"model": model_name, "protocol": proto,
                         "complexity": complexity, "synthetic": is_syn,
                         "n_rows": int(len(df))})
    acc = df[df["metric"] == "accuracy"]["value"]
    print("已写出 %s（%d 行）。%s跨折 accuracy: mean=%.4f std=%.4f"
          % (path, len(df), tag, acc.mean(), acc.std()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
