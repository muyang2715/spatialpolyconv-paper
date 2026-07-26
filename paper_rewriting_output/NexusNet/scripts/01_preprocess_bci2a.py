#!/usr/bin/env python
"""预处理脚本：（可选工频陷波）→ 多频带滤波 → 时间子窗切分 → 落盘。

输出 ``data/processed/<dataset>_epochs.npz``，包含

* ``X``     ``(B,N,T)``     原始（仅陷波后）epoch，float32 存盘以省空间
* ``Xb``    ``(B,Nb,N,T)``  多频带滤波结果
* ``Xbm``   ``(B,Nb,Nw,N,Tw)`` 频带×子窗切分（下游 SPD 直接用这个）
* ``y``     ``(B,)``
* ``bands`` ``(Nb,2)``、``windows`` ``(Nw,2)``、``ch_names``、``sfreq``、
  ``class_names``、``name``、``tmin``
* meta 另存为同名 ``_meta.csv``（DataFrame 不适合放进 npz）

**本脚本的所有操作都是逐试次确定性变换，不估计任何跨试次统计量**，因此
可以在划分折之前统一执行，不构成数据泄漏。

用法::

    python scripts/01_preprocess_bci2a.py --config configs/bci2a_ribnex.yaml
    python scripts/01_preprocess_bci2a.py --dry-run
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module                                # noqa: E402

_v = import_module("00_verify_bci2a")
build_parser, load_cfg, load_bundle = _v.build_parser, _v.load_cfg, _v.load_bundle

from src.preprocessing.artifact import artifact_ratio, drop_bad_trials  # noqa: E402
from src.preprocessing.epoching import DEFAULT_WINDOWS, split_time_windows  # noqa: E402
from src.preprocessing.filtering import (DEFAULT_BANDS, bandpass_filter_bank,  # noqa: E402
                                         notch_filter)
from src.utils.config import get                                   # noqa: E402
from src.utils.io import ensure_dir, write_config_snapshot, write_run_meta  # noqa: E402

__all__ = ["preprocess_bundle", "main"]


def preprocess_bundle(bundle, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """执行陷波 + 滤波器组 + 子窗切分，返回落盘用的 dict。"""
    bands = [tuple(map(float, b)) for b in get(cfg, "preprocess.bands", DEFAULT_BANDS)]
    windows = [tuple(map(float, w)) for w in get(cfg, "preprocess.windows",
                                                 DEFAULT_WINDOWS)]
    order = int(get(cfg, "preprocess.filter_order", 4))
    tmin = float(get(cfg, "dataset.tmin", 0.5))
    sfreq = float(bundle.sfreq)

    X = bundle.X
    notch = get(cfg, "preprocess.notch", None)
    if notch:
        X = notch_filter(X, sfreq, freq=float(notch),
                         q=float(get(cfg, "preprocess.notch_q", 30.0)))
    Xb = bandpass_filter_bank(X, sfreq, bands=bands, order=order)
    Xbm = split_time_windows(Xb, sfreq, tmin=tmin, windows=windows)
    return {
        "X": X.astype(np.float32),
        "Xb": Xb.astype(np.float32),
        "Xbm": Xbm.astype(np.float32),
        "y": bundle.y.astype(np.int64),
        "bands": np.asarray(bands, dtype=np.float64),
        "windows": np.asarray(windows, dtype=np.float64),
        "ch_names": np.asarray(bundle.ch_names, dtype=object),
        "class_names": np.asarray(bundle.class_names, dtype=object),
        "sfreq": np.float64(sfreq),
        "tmin": np.float64(tmin),
        "name": str(bundle.name),
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser(__doc__.splitlines()[0]).parse_args(argv)
    cfg = load_cfg(args)
    tiny = dict(n_subjects=3, n_sessions=2, n_trials_per_class=4, duration=3.0)
    bundle = load_bundle(cfg, args.dry_run, tiny=tiny)
    synthetic = str(bundle.name).startswith("synthetic")
    pre = "[SYNTHETIC] " if synthetic else ""

    if bool(get(cfg, "preprocess.drop_artifacts", False)):
        art = dict(
            ptp_thresh=float(get(cfg, "preprocess.artifact.ptp_thresh", 150.0)),
            z_thresh=float(get(cfg, "preprocess.artifact.z_thresh", 6.0)),
            z_frac=float(get(cfg, "preprocess.artifact.z_frac", 0.02)),
            max_bad_channels=int(get(cfg, "preprocess.artifact.max_bad_channels", 1)),
        )
        n0 = bundle.n_trials
        Xk, yk, mk, keep = drop_bad_trials(bundle.X, bundle.y, bundle.meta, **art)
        bundle = bundle.subset(keep)
        print("%s剔除伪迹试次: %d -> %d" % (pre, n0, bundle.n_trials))

    ratio = artifact_ratio(bundle.X)
    out = preprocess_bundle(bundle, cfg)

    ds_name = str(get(cfg, "dataset.name", "bci2a"))
    if synthetic:
        ds_name = "synthetic_" + ds_name
    proc_dir = ensure_dir(os.path.join(_REPO, str(get(cfg, "paths.processed",
                                                      "data/processed"))))
    npz_path = os.path.join(proc_dir, "%s_epochs.npz" % ds_name)
    meta_path = os.path.join(proc_dir, "%s_epochs_meta.csv" % ds_name)
    np.savez_compressed(npz_path, **out)
    bundle.meta.to_csv(meta_path, index=False)

    exp = args.exp_name or ("preprocess_" + ds_name)
    root = str(get(cfg, "paths.outputs", "outputs"))
    write_config_snapshot(exp, cfg, root=root)
    write_run_meta(exp, {"synthetic": synthetic, "bundle_name": bundle.name,
                         "npz": npz_path, "artifact_ratio": float(ratio),
                         "dry_run": bool(args.dry_run),
                         "shapes": {k: list(np.shape(v)) for k, v in out.items()
                                    if isinstance(v, np.ndarray)}},
                   root=root)

    print("%s数据集=%s  fs=%.1f Hz  伪迹比例=%.4f" % (pre, bundle.name, bundle.sfreq, ratio))
    print("%sX   (B,N,T)          = %s" % (pre, out["X"].shape))
    print("%sXb  (B,Nb,N,T)       = %s  bands=%s"
          % (pre, out["Xb"].shape, out["bands"].tolist()))
    print("%sXbm (B,Nb,Nw,N,Tw)   = %s  windows=%s"
          % (pre, out["Xbm"].shape, out["windows"].tolist()))
    print("%s写出: %s" % (pre, npz_path))
    print("%s写出: %s" % (pre, meta_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
