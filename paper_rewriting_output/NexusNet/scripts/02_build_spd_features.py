#!/usr/bin/env python
"""SPD → 会话对齐 → 切空间 → 节点纤维，**按折分别拟合**并落盘。

流程（每折独立重建全部有状态组件）::

    Xbm (B,Nb,Nw,N,Tw)
      -> trial_covariance            (B,Nb,Nw,N,N)   逐试次，无状态
      -> RiemannianSessionRecentering.fit(train_idx).transform(all)
      -> TangentSpaceMapper.fit(C_aligned[train]).transform(C_aligned[all])
      -> build_node_fibers            (B,N,S,N)      s = b*Nw + m

输出 ``data/processed/<dataset>_fibers_<protocol>.npz``：

* ``C``            ``(B,Nb,Nw,N,N)`` 未对齐 SPD（与折无关，共享存一份）
* ``F_fold{k}``    ``(B,N,S,N)`` 第 k 折参数下的**全部**试次纤维
                   （训练/测试索引另存，模型只按索引取用）
* ``train_fold{k}`` / ``test_fold{k}``  该折的索引
* ``references_fold{k}`` ``(Nb,N,N)`` 该折切空间参考均值 $G^b$
* ``y``、``fold_names``、``n_bands``、``n_windows``、``ch_names``、``class_names``
* ``provenance``   JSON 字符串，逐折记录"每个 fit 用了哪些试次"（防泄漏审计）

同时写 ``outputs/<exp>/spd_provenance.json`` 便于人工检查。

.. warning::
   ``F_fold{k}`` 含全部试次是为了让下游按索引取用方便；**每一折的
   ``TangentSpaceMapper`` 只在该折 ``train`` 索引上 fit**，测试试次只经过
   ``transform``。``provenance`` 里记录了 fit 用到的确切试次数与索引哈希，
   可用于复核。

用法::

    python scripts/02_build_spd_features.py --config configs/bci2a_ribnex.yaml
    python scripts/02_build_spd_features.py --dry-run
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module                                # noqa: E402

_v = import_module("00_verify_bci2a")
_p = import_module("01_preprocess_bci2a")
build_parser, load_cfg, load_bundle = _v.build_parser, _v.load_cfg, _v.load_bundle
preprocess_bundle = _p.preprocess_bundle

from src.geometry.covariance import is_spd, trial_covariance       # noqa: E402
from src.geometry.fiber import build_node_fibers                   # noqa: E402
from src.geometry.session_alignment import RiemannianSessionRecentering  # noqa: E402
from src.geometry.tangent_space import TangentSpaceMapper          # noqa: E402
from src.training.splits import build_folds                        # noqa: E402
from src.utils.config import get                                   # noqa: E402
from src.utils.io import (ensure_dir, exp_dir, write_config_snapshot,  # noqa: E402
                          write_run_meta)

__all__ = ["build_fold_fibers", "make_folds", "main"]


def _idx_hash(idx: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.sort(np.asarray(idx, dtype=np.int64))
                                             ).tobytes()).hexdigest()[:12]


def make_folds(cfg: Dict[str, Any], bundle) -> List[Any]:
    """按 ``config.protocol`` 构建折列表。"""
    proto = str(get(cfg, "protocol.name", "within_subject_cross_session"))
    kw: Dict[str, Any] = {}
    if proto == "within_subject_cross_session":
        kw = dict(train_session=get(cfg, "protocol.train_session", 1),
                  test_session=get(cfg, "protocol.test_session", 2))
    elif proto == "few_shot":
        shots = get(cfg, "protocol.shots", [0])
        kw = dict(n_shots=int(shots[-1] if isinstance(shots, list) else shots),
                  seed=int(cfg.get("seed", 42)))
    elif proto == "within_session_cv":
        kw = dict(n_splits=int(get(cfg, "protocol.n_splits", 5)),
                  seed=int(cfg.get("seed", 42)))
    folds = build_folds(proto, bundle.meta, bundle.y, **kw)
    if not folds:
        raise RuntimeError("协议 %r 未产生任何折（检查 meta 的 subject/session 列）" % proto)
    return folds


def build_fold_fibers(C: np.ndarray, meta, fold, cfg: Dict[str, Any]):
    """单折：会话对齐 -> 切空间 -> 节点纤维。返回 ``(F, references, provenance)``。"""
    align = RiemannianSessionRecentering(
        level=str(get(cfg, "geometry.align_level", "session")),
        metric=str(get(cfg, "geometry.metric", "riemann")),
        per_band=bool(get(cfg, "geometry.per_band", True)),
        fallback=str(get(cfg, "geometry.align_fallback", "transductive")),
        tol=float(get(cfg, "geometry.tol", 1e-8)),
        max_iter=int(get(cfg, "geometry.max_iter", 100)),
    )
    align.fit(C, meta, fold.train)
    C_al = align.transform(C, meta)

    mapper = TangentSpaceMapper(
        metric=str(get(cfg, "geometry.metric", "riemann")),
        per_band=bool(get(cfg, "geometry.per_band", True)),
        tol=float(get(cfg, "geometry.tol", 1e-8)),
        max_iter=int(get(cfg, "geometry.max_iter", 100)),
    )
    mapper.fit(C_al[fold.train])                 # <<< 只喂训练折
    Tan = mapper.transform(C_al)
    F = build_node_fibers(Tan)

    prov = {
        "fold": fold.name,
        "protocol": fold.protocol,
        "subject": str(fold.subject),
        "n_train": int(fold.train.size),
        "n_test": int(fold.test.size),
        "train_idx_sha1": _idx_hash(fold.train),
        "test_idx_sha1": _idx_hash(fold.test),
        "tangent_fit_on": "fold.train only (n=%d)" % int(fold.train.size),
        "tangent_fit_idx_sha1": _idx_hash(fold.train),
        "session_alignment": align.describe(),
        "unseen_groups_in_transform": [str(g) for g in
                                       getattr(align, "unseen_groups_", [])],
    }
    return F, mapper.references_, prov


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser(__doc__.splitlines()[0])
    parser.add_argument("--protocol", default=None,
                        help="覆盖 config.protocol.name")
    parser.add_argument("--max-folds", type=int, default=None,
                        help="只处理前 N 折（调试/加速用，会写进 run_meta）")
    args = parser.parse_args(argv)
    cfg = load_cfg(args)
    if args.protocol:
        cfg.setdefault("protocol", {})["name"] = args.protocol
    if args.dry_run:
        cfg.setdefault("protocol", {}).setdefault(
            "name", "within_subject_cross_session")

    tiny = dict(n_subjects=3, n_sessions=2, n_trials_per_class=4, duration=3.0)
    bundle = load_bundle(cfg, args.dry_run, tiny=tiny)
    synthetic = str(bundle.name).startswith("synthetic")
    pre = "[SYNTHETIC] " if synthetic else ""

    t0 = time.time()
    prep = preprocess_bundle(bundle, cfg)
    Xbm = prep["Xbm"].astype(np.float64)
    nb, nw = Xbm.shape[1], Xbm.shape[2]
    C = trial_covariance(
        Xbm,
        estimator=str(get(cfg, "geometry.estimator", "oas")),
        shrinkage=float(get(cfg, "geometry.shrinkage", 0.0)),
        eps=float(get(cfg, "geometry.eps", 1e-6)),
    )
    spd_ok = is_spd(C[: min(8, C.shape[0])])     # 抽样检查（全量检查在测试里做）
    print("%sC (B,Nb,Nw,N,N) = %s  estimator=%s  SPD抽样检查=%s"
          % (pre, C.shape, get(cfg, "geometry.estimator", "oas"), spd_ok))
    if not spd_ok:
        raise RuntimeError("协方差抽样检查未通过 SPD 判据，请检查 geometry.eps")

    folds = make_folds(cfg, bundle)
    if args.max_folds:
        folds = folds[: int(args.max_folds)]
    proto = folds[0].protocol

    store: Dict[str, Any] = {
        "C": C.astype(np.float32),
        "y": bundle.y.astype(np.int64),
        "n_bands": np.int64(nb),
        "n_windows": np.int64(nw),
        "ch_names": np.asarray(bundle.ch_names, dtype=object),
        "class_names": np.asarray(bundle.class_names, dtype=object),
        "sfreq": np.float64(bundle.sfreq),
        "fold_names": np.asarray([f.name for f in folds], dtype=object),
        "name": str(bundle.name),
    }
    provenance: List[Dict[str, Any]] = []
    for k, fold in enumerate(folds):
        F, refs, prov = build_fold_fibers(C, bundle.meta, fold, cfg)
        store["F_fold%d" % k] = F
        store["references_fold%d" % k] = refs.astype(np.float32)
        store["train_fold%d" % k] = fold.train.astype(np.int64)
        store["test_fold%d" % k] = fold.test.astype(np.int64)
        provenance.append(prov)
        print("%s折 %-14s F=%s  参考均值=%s  n_train=%d n_test=%d"
              % (pre, fold.name, F.shape, refs.shape, fold.train.size, fold.test.size))

    ds_name = str(get(cfg, "dataset.name", "bci2a"))
    if synthetic:
        ds_name = "synthetic_" + ds_name
    proc_dir = ensure_dir(os.path.join(_REPO, str(get(cfg, "paths.processed",
                                                      "data/processed"))))
    npz_path = os.path.join(proc_dir, "%s_fibers_%s.npz" % (ds_name, proto))
    store["provenance"] = json.dumps(provenance, ensure_ascii=False, indent=2)
    np.savez_compressed(npz_path, **store)

    exp = args.exp_name or ("spd_%s_%s" % (ds_name, proto))
    root = str(get(cfg, "paths.outputs", "outputs"))
    d = exp_dir(exp, root=root)
    with open(os.path.join(d, "spd_provenance.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": ds_name, "protocol": proto, "synthetic": synthetic,
                   "folds": provenance}, f, ensure_ascii=False, indent=2)
    write_config_snapshot(exp, cfg, root=root)
    write_run_meta(exp, {"synthetic": synthetic, "npz": npz_path,
                         "n_folds": len(folds), "protocol": proto,
                         "elapsed_s": round(time.time() - t0, 2),
                         "dry_run": bool(args.dry_run),
                         "max_folds": args.max_folds}, root=root)
    print("%s协议=%s  折数=%d  S=Nb*Nw=%d*%d=%d  耗时=%.1fs"
          % (pre, proto, len(folds), nb, nw, nb * nw, time.time() - t0))
    print("%s写出: %s" % (pre, npz_path))
    print("%s写出: %s" % (pre, os.path.join(d, "spd_provenance.json")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
