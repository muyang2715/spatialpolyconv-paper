"""Deterministic seeding.

The evaluation protocol reports three seeds per outer fold and averages them
*within* each fold before any statistical test. Averaging afterwards would
inflate the effective sample size from 26 to 78 and every p-value with it.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch, optionally forcing deterministic kernels.

    Parameters
    ----------
    seed
        Value applied to all three generators.
    deterministic
        If True, request deterministic algorithms from torch and disable the
        cuDNN autotuner. Slower, but required for the reproducibility claim.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # CUBLAS needs this set before the first CUDA context is created.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
