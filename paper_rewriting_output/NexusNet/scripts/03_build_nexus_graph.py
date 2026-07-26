#!/usr/bin/env python
"""由**训练折**构建共享底空间 $A_0$ 与四种 Nexus 关系，落盘 + 可视化数据。

对每一折独立构建（因为 $A_{\\mathrm{functional}}$ 只能用该折的训练数据）：

    Xb[fold.train], y[fold.train]  ->  build_base_graph  ->  A0
    A0                             ->  nexus_relations   ->  {spatial, route,
                                                              neighbor, centrality}

输出：

* ``data/processed/<dataset>_graph_<protocol>.npz``
  ``A0_fold{k}``/``A_phys``/``A_func_fold{k}``/``spatial_fold{k}``/``route_fold{k}``/
  ``neighbor_fold{k}``/``centrality_fold{k}``/``pos``/``ch_names``/``fold_names``
* ``outputs/<exp>/graph_summary.csv`` —— 逐折的图统计量（密度、平均度、
  最强边、最高中心性电极），供论文 5.10 可解释性小节引用
* ``outputs/<exp>/nexus_viz.npz`` —— 可视化数据（电极 3D 坐标 + 各关系矩阵，
  由 Agent D 的 ``src/evaluation/visualization.py`` 绘图）

用法::

    python scripts/03_build_nexus_graph.py --config configs/bci2a_ribnex.yaml
    python scripts/03_build_nexus_graph.py --dry-run
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module                                # noqa: E402

_v = import_module("00_verify_bci2a")
_p = import_module("01_preprocess_bci2a")
_s = import_module("02_build_spd_features")
build_parser, load_cfg, load_bundle = _v.build_parser, _v.load_cfg, _v.load_bundle
preprocess_bundle, make_folds = _p.preprocess_bundle, _s.make_folds

from src.graph.functional_graph import build_base_graph            # noqa: E402
from src.graph.nexus_relations import (NEXUS_RELATION_KEYS,        # noqa: E402
                                       nexus_relations)
from src.graph.physical_graph import electrode_positions           # noqa: E402
from src.utils.config import get                                   # noqa: E402
from src.utils.io import (ensure_dir, exp_dir, write_config_snapshot,  # noqa: E402
                          write_run_meta)

__all__ = ["build_fold_graph", "graph_stats", "main"]


def build_fold_graph(Xb: np.ndarray, y: np.ndarray, ch_names: List[str],
                     train_idx: np.ndarray, cfg: Dict[str, Any]):
    """单折：$A_0$ + 四种关系。**只传 train_idx 对应的数据进 build_base_graph。**"""
    A0, A_phys, A_func = build_base_graph(
        Xb[train_idx], y[train_idx], ch_names,
        alpha=float(get(cfg, "graph.alpha", 0.5)),
        method=str(get(cfg, "graph.fc_method", "coh")),
        sfreq=None,
        sparsify=get(cfg, "graph.sparsify", None),
        class_balanced=bool(get(cfg, "graph.class_balanced", True)),
        k_physical=int(get(cfg, "graph.k_physical", 6)),
        physical=str(get(cfg, "graph.physical", "knn")),
        return_parts=True,
    )
    rel = nexus_relations(
        A0, ch_names=ch_names,
        eps=float(get(cfg, "graph.route_eps", 1e-3)),
        route_gamma=float(get(cfg, "graph.route_gamma", 1.0)),
        centrality=str(get(cfg, "graph.centrality", "eigenvector")),
    )
    return A0, A_phys, A_func, rel


def graph_stats(A0: np.ndarray, rel: Dict[str, np.ndarray],
                ch_names: List[str]) -> Dict[str, Any]:
    """图的描述统计（不含任何性能数值，纯结构量）。"""
    n = A0.shape[0]
    off = ~np.eye(n, dtype=bool)
    w = A0[off]
    iu = np.triu_indices(n, k=1)
    top = int(np.argmax(A0[iu]))
    c = rel["centrality"]
    return {
        "n_nodes": n,
        "n_edges_nonzero": int(np.count_nonzero(A0[iu])),
        "density_nonzero": float(np.count_nonzero(A0[iu]) / max(1, iu[0].size)),
        "mean_weight": float(w.mean()),
        "std_weight": float(w.std()),
        "mean_degree": float(A0.sum(axis=1).mean()),
        "strongest_edge": "%s-%s" % (ch_names[iu[0][top]], ch_names[iu[1][top]]),
        "strongest_edge_weight": float(A0[iu][top]),
        "top_centrality_ch": ch_names[int(np.argmax(c))],
        "top_centrality_value": float(np.max(c)),
        "route_mean_offdiag": float(rel["route"][off].mean()),
        "neighbor_spectral_radius": float(np.max(np.abs(np.linalg.eigvalsh(
            rel["neighbor"])))),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("--protocol", default=None, help="覆盖 config.protocol.name")
    parser.add_argument("--max-folds", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_cfg(args)
    if args.protocol:
        cfg.setdefault("protocol", {})["name"] = args.protocol

    tiny = dict(n_subjects=3, n_sessions=2, n_trials_per_class=4, duration=3.0)
    bundle = load_bundle(cfg, args.dry_run, tiny=tiny)
    synthetic = str(bundle.name).startswith("synthetic")
    pre = "[SYNTHETIC] " if synthetic else ""

    t0 = time.time()
    prep = preprocess_bundle(bundle, cfg)
    Xb = prep["Xb"].astype(np.float64)
    y = bundle.y
    ch_names = list(bundle.ch_names)
    pos = electrode_positions(ch_names)

    folds = make_folds(cfg, bundle)
    if args.max_folds:
        folds = folds[: int(args.max_folds)]
    proto = folds[0].protocol

    store: Dict[str, Any] = {
        "pos": pos,
        "ch_names": np.asarray(ch_names, dtype=object),
        "fold_names": np.asarray([f.name for f in folds], dtype=object),
        "alpha": np.float64(get(cfg, "graph.alpha", 0.5)),
        "fc_method": str(get(cfg, "graph.fc_method", "coh")),
        "name": str(bundle.name),
    }
    rows: List[Dict[str, Any]] = []
    for k, fold in enumerate(folds):
        A0, A_phys, A_func, rel = build_fold_graph(Xb, y, ch_names, fold.train, cfg)
        if k == 0:
            store["A_phys"] = A_phys
        store["A0_fold%d" % k] = A0
        store["A_func_fold%d" % k] = A_func
        for key in NEXUS_RELATION_KEYS:
            store["%s_fold%d" % (key, k)] = rel[key]
        st = graph_stats(A0, rel, ch_names)
        st.update({"fold": fold.name, "subject": str(fold.subject),
                   "n_train": int(fold.train.size),
                   "graph_fit_on": "fold.train only (n=%d)" % int(fold.train.size)})
        rows.append(st)
        print("%s折 %-14s A0=%s 密度=%.3f 最强边=%s(%.3f) 最高中心性=%s(%.3f)"
              % (pre, fold.name, A0.shape, st["density_nonzero"],
                 st["strongest_edge"], st["strongest_edge_weight"],
                 st["top_centrality_ch"], st["top_centrality_value"]))

    df = pd.DataFrame(rows)
    ds_name = str(get(cfg, "dataset.name", "bci2a"))
    if synthetic:
        ds_name = "synthetic_" + ds_name
    proc_dir = ensure_dir(os.path.join(_REPO, str(get(cfg, "paths.processed",
                                                      "data/processed"))))
    npz_path = os.path.join(proc_dir, "%s_graph_%s.npz" % (ds_name, proto))
    np.savez_compressed(npz_path, **store)

    exp = args.exp_name or ("graph_%s_%s" % (ds_name, proto))
    root = str(get(cfg, "paths.outputs", "outputs"))
    d = exp_dir(exp, root=root)
    df.to_csv(os.path.join(d, "graph_summary.csv"), index=False)
    viz = {"pos": pos, "ch_names": np.asarray(ch_names, dtype=object),
           "A0": store["A0_fold0"], "A_phys": store["A_phys"],
           "A_func": store["A_func_fold0"]}
    for key in NEXUS_RELATION_KEYS:
        viz[key] = store["%s_fold0" % key]
    np.savez_compressed(os.path.join(d, "nexus_viz.npz"), **viz)
    write_config_snapshot(exp, cfg, root=root)
    write_run_meta(exp, {"synthetic": synthetic, "npz": npz_path,
                         "n_folds": len(folds), "protocol": proto,
                         "elapsed_s": round(time.time() - t0, 2),
                         "dry_run": bool(args.dry_run)}, root=root)

    print("%s关系 key = %s" % (pre, NEXUS_RELATION_KEYS))
    print("%s协议=%s  折数=%d  N=%d  耗时=%.1fs"
          % (pre, proto, len(folds), len(ch_names), time.time() - t0))
    print("%s写出: %s" % (pre, npz_path))
    print("%s写出: %s" % (pre, os.path.join(d, "graph_summary.csv")))
    print("%s写出: %s" % (pre, os.path.join(d, "nexus_viz.npz")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
