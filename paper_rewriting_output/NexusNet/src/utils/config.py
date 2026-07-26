"""YAML 配置加载与合并。

约定：所有脚本通过 ``--config path/to.yaml`` 读取配置，可用 ``--set k.k2=v``
覆盖单个字段，便于消融实验批量派生配置。
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List, Optional

import yaml


def load_config(path: str) -> Dict[str, Any]:
    """读取 YAML 配置；支持 ``_base_`` 字段继承（相对当前文件路径解析）。"""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        base_path = base if os.path.isabs(base) else os.path.join(os.path.dirname(path), base)
        cfg = merge_config(load_config(base_path), cfg)
    cfg["_config_path_"] = os.path.abspath(path)
    return cfg


def merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并，``override`` 覆盖 ``base``（原地不修改输入）。"""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return text


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[List[str]]) -> Dict[str, Any]:
    """把 ``["train.lr=1e-3", "model.name=ribnex_mi"]`` 形式的覆盖写入 cfg。"""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError("--set 需要 key=value 形式，收到: %r" % item)
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(value)
    return cfg


def get(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """``get(cfg, "train.lr", 1e-3)``。"""
    node: Any = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node
