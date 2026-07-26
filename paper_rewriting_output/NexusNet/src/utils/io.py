"""结果落盘约定。

所有实验脚本统一把结果写成 **长表**：

``outputs/<exp_name>/results.csv``  列 =
``[dataset, protocol, model, subject, session, fold, metric, value]``

同时写 ``config.yaml``（配置快照）与 ``run_meta.json``（环境、git commit、耗时）。
``scripts/60_summarize_results.py`` 只依赖这一约定，不关心是谁写的。
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import yaml

RESULT_COLUMNS = [
    "dataset",
    "protocol",
    "model",
    "subject",
    "session",
    "fold",
    "metric",
    "value",
]


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def exp_dir(exp_name: str, root: str = "outputs") -> str:
    return ensure_dir(os.path.join(root, exp_name))


def records_to_long(
    dataset: str,
    protocol: str,
    model: str,
    metrics: Dict[str, float],
    subject: Any = "all",
    session: Any = "all",
    fold: Any = 0,
) -> List[Dict[str, Any]]:
    """把一次评估的 metric dict 展开成若干长表行。"""
    return [
        {
            "dataset": dataset,
            "protocol": protocol,
            "model": model,
            "subject": subject,
            "session": session,
            "fold": fold,
            "metric": k,
            "value": float(v),
        }
        for k, v in metrics.items()
    ]


def write_results(exp_name: str, records: Iterable[Dict[str, Any]], root: str = "outputs",
                  append: bool = False) -> str:
    """写 ``results.csv``；``append=True`` 时追加（列顺序对齐）。"""
    d = exp_dir(exp_name, root)
    path = os.path.join(d, "results.csv")
    df = pd.DataFrame(list(records))
    if df.empty:
        raise ValueError("records 为空，拒绝写出空结果文件: %s" % path)
    missing = set(RESULT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError("结果缺少列 %s（约定见 src/utils/io.py）" % sorted(missing))
    df = df[RESULT_COLUMNS]
    if append and os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
    return path


def write_config_snapshot(exp_name: str, cfg: Dict[str, Any], root: str = "outputs") -> str:
    d = exp_dir(exp_name, root)
    path = os.path.join(d, "config.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return path


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def write_run_meta(exp_name: str, extra: Optional[Dict[str, Any]] = None,
                   root: str = "outputs") -> str:
    d = exp_dir(exp_name, root)
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
        "argv": sys.argv,
    }
    try:
        import numpy

        meta["numpy"] = numpy.__version__
    except ImportError:
        pass
    try:
        import torch

        meta["torch"] = torch.__version__
    except ImportError:
        meta["torch"] = None
    meta.update(extra or {})
    path = os.path.join(d, "run_meta.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return path


def read_results(exp_name: str, root: str = "outputs") -> pd.DataFrame:
    return pd.read_csv(os.path.join(root, exp_name, "results.csv"))
