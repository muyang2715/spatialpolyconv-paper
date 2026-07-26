r"""少样本校准协议运行器（LOSO + 目标被试每类 ``n_shots`` 个标注试次）。

协议语义（见 :func:`src.training.splits.few_shot`）：

* ``n_shots = 0`` 退化为标准 LOSO（零样本迁移）；
* ``n_shots > 0`` 时从目标被试的**第一个会话**分层抽 ``n_shots`` 个/类作为校准集
  ``fold.calib``，并并入训练集；测试集是目标被试的**其余**试次，
  因此校准与测试**不共享试次**（``Fold.__post_init__`` 会再次检查不重叠）。

落盘字符串约定（SPEC §3b + ``paper/TABLE_INDEX.md`` §11）
--------------------------------------------------------

* ``protocol = "few_shot"``
* ``model``  = SPEC §3b 词表里的模型名（**不加** shot 后缀）
* ``fold``   = ``Fold.name``，形如 ``S3_shot10`` —— 填表脚本用正则
  ``_shot(\d+)$`` 提取 shot 数，所以这个后缀必须落在末尾
* ``session`` = 抽样**种子**（每个 :math:`k` 用多个种子重复以降低抽样方差；
  种子放在 ``session`` 列而不是 ``fold`` 列，正是为了不破坏上面那个锚定正则）
* 额外 metric 行 ``n_shots`` 也会写出，便于不依赖正则的查询方式

防泄漏要点
----------

校准试次是**有标注**的、明确划入 ``fold.train``，因此
:func:`src.training.cross_session.fit_features` 用 ``fold.train`` 拟合时看到它们是
**协议允许的**——这正是"少样本校准"的定义。测试试次仍然只经过 ``transform``。

关于类别不平衡：``n_shots`` 很小时（如 5），校准集只占训练集极小比例，模型几乎不会
"注意到"目标被试。可选的 ``few_shot.calib_upsample`` 把校准试次在训练集中重复
若干次以放大其影响——这是常见的少样本适配技巧，**默认关闭**（``1``），
开启时必须在论文实现细节里写明倍数。
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from src.training.cross_session import run_named_model
from src.utils.config import get as cfg_get
from src.utils.io import RESULT_COLUMNS

__all__ = ["run_few_shot"]


def run_few_shot(cfg: Dict[str, Any], shots: Sequence[int] = (0, 5, 10, 20),
                 seeds: Sequence[int] = (0,), model_name: str = None) -> pd.DataFrame:
    """对每个 ``n_shots`` × 每个抽样种子跑一遍 few-shot 协议并纵向拼接。

    Parameters
    ----------
    cfg : dict
        见 :mod:`src.training.cross_session` 的模块 docstring。
    shots : sequence of int
        每类校准试次数。``0`` 即零样本 LOSO。
    seeds : sequence of int
        校准抽样种子。``TABLE_INDEX`` §5.2 要求每个 :math:`k` 用 **3 个种子**重复，
        因此正式实验传 ``seeds=(0, 1, 2)``。
    model_name : str, optional
        SPEC §3b 的模型字符串（支持伪模型 ``dyn_conn_stats``）。
        缺省时取 ``cfg["model"]["name"]``。

    Returns
    -------
    DataFrame
        :data:`src.utils.io.RESULT_COLUMNS` 长表。
    """
    name = model_name or str(cfg_get(cfg, "model.name", "ribnex_mi"))
    stratified = bool(cfg_get(cfg, "few_shot.stratified", True))

    frames: List[pd.DataFrame] = []
    for k in shots:
        k = int(k)
        for seed in seeds:
            seed = int(seed)
            print("-" * 60)
            print("few_shot: model=%s n_shots=%d 抽样种子=%d" % (name, k, seed))
            run_cfg = dict(cfg)
            run_cfg["seed"] = seed
            frames.append(run_named_model(
                run_cfg, name, "few_shot",
                fold_kwargs={"n_shots": k, "seed": seed, "stratified": stratified},
                extra_records={"n_shots": float(k)},
                session_override=seed,
            ))
    out = pd.concat(frames, ignore_index=True)
    return out[RESULT_COLUMNS]
