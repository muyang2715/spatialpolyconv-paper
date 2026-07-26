r"""跨被试留一（Leave-One-Subject-Out）协议运行器。

每折：:math:`N-1` 个被试的全部会话训练，1 个**完全未见**的被试测试。

防泄漏要点（与 :mod:`src.training.cross_session` 共用同一份 :func:`fit_features`）：

* 黎曼参考均值 :math:`G^b`、共享底空间 :math:`A_0`、标准化统计量**都只用训练被试**；
* 留出被试的试次只经过 ``transform``；
* 会话重心化对留出被试用其**自身无标注** SPD 的均值（transductive 假设，
  由 ``features.session_alignment_level`` 控制，并写进结果元数据）——
  这是 MI-BCI 文献里常见且被接受的做法，但必须在论文 §5.2 显式声明。

内层早停验证集由 :func:`src.training.splits.inner_validation_split` 按**被试分组**
从训练被试里再切出来（``group_by="subject"``），因此早停也不会看到留出被试。
"""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.training.cross_session import run_protocol

__all__ = ["run_loso"]


def run_loso(cfg: Dict[str, Any]) -> pd.DataFrame:
    """跑 LOSO 协议，返回 ``src.utils.io.RESULT_COLUMNS`` 长表（不落盘）。

    ``cfg`` 结构见 :mod:`src.training.cross_session` 的模块 docstring；
    ``protocol.name`` 会被强制为 ``"loso"``。
    """
    return run_protocol(cfg, protocol="loso")
