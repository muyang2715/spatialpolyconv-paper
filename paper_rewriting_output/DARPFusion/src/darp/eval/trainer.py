"""Training loop shared by DARP-Fusion and every deep baseline (paper Sec. V-A, V-E).

Three protocol rules are implemented here rather than left to the caller.

* **Tau annealing.** The hard-concrete temperature follows an exponential
  schedule from 1.0 to 0.1, reaching the floor at epoch 100 and held constant
  thereafter.
* **Early stopping on the inner validation fold only.** It is additionally
  disabled until tau reaches its floor, so all folds report retained components
  under an identical gate regime.
* **The outer refit fixes the epoch count** to the median best epoch across that
  iteration's inner folds. No validation data are needed, and the held-out
  subject is touched exactly once, at test time.

Factor renormalisation runs after every optimizer step, because the model is
only identifiable with ``u_r``, ``v_r``, ``w_r`` on the unit sphere.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from src.darp.constants import (
    BATCH_SIZE,
    LR,
    MAX_EPOCHS,
    PATIENCE,
    TAU_ANNEAL_EPOCHS,
    TAU_END,
    TAU_START,
    WEIGHT_DECAY,
)
from src.darp.eval.metrics import balanced_accuracy

__all__ = [
    "TrainConfig",
    "TrainResult",
    "tau_at_epoch",
    "set_seed",
    "fit_torch_model",
    "median_best_epoch",
    "outer_refit",
]

Arrays = Tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass
class TrainConfig:
    """Optimisation and regularisation settings.

    Parameters
    ----------
    max_epochs : int
        Epoch ceiling.
    patience : int
        Early-stopping patience, counted only after tau reaches its floor.
    lr, weight_decay : float
        AdamW settings.
    batch_size : int
        Mini-batch size.
    lam : float
        Weight of the expected-L0 sparsity penalty.
    mu : float
        Weight of the L2 penalty on the residual branch, which biases the
        decomposition toward the structured branches.
    tau_start, tau_end : float
        Endpoints of the temperature schedule.
    tau_anneal_epochs : int
        Epoch at which tau reaches ``tau_end``.
    seed : int
        Seed for Python, NumPy and torch.
    device : str
        Torch device.
    deterministic : bool
        Enable deterministic algorithms.
    """

    max_epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    batch_size: int = BATCH_SIZE
    lam: float = 1e-3
    mu: float = 1e-4
    tau_start: float = TAU_START
    tau_end: float = TAU_END
    tau_anneal_epochs: int = TAU_ANNEAL_EPOCHS
    seed: int = 0
    device: str = "cpu"
    deterministic: bool = True


@dataclass
class TrainResult:
    """Outcome of one training run.

    Attributes
    ----------
    best_epoch : int
        One-based epoch achieving the best validation score, or the number of
        epochs run when no validation set was supplied.
    best_score : float
        Best validation balanced accuracy, or ``nan``.
    epochs_run : int
        Number of epochs actually executed.
    history : list of dict
        Per-epoch ``{'epoch', 'tau', 'train_loss', 'val_ba'}``.
    """

    best_epoch: int
    best_score: float
    epochs_run: int
    history: List[Dict[str, float]]


def tau_at_epoch(epoch: int, config: Optional[TrainConfig] = None) -> float:
    """Hard-concrete temperature at a given zero-based epoch.

    Parameters
    ----------
    epoch : int
        Zero-based epoch index.
    config : TrainConfig, optional
        Schedule endpoints; defaults to the configured 1.0 -> 0.1 over 100 epochs.

    Returns
    -------
    float
        Temperature, exponentially interpolated and clamped at ``tau_end``.
    """
    cfg = config or TrainConfig()
    if epoch >= cfg.tau_anneal_epochs:
        return cfg.tau_end
    frac = epoch / max(cfg.tau_anneal_epochs, 1)
    return float(cfg.tau_start * (cfg.tau_end / cfg.tau_start) ** frac)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch.

    Parameters
    ----------
    seed : int
        Seed value.
    deterministic : bool, optional
        Request deterministic algorithms where available.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _to_loader(data: Arrays, batch_size: int, shuffle: bool, generator: torch.Generator) -> DataLoader:
    x_e, x_f, y = data
    ds = TensorDataset(
        torch.as_tensor(np.asarray(x_e), dtype=torch.float32),
        torch.as_tensor(np.asarray(x_f), dtype=torch.float32),
        torch.as_tensor(np.asarray(y), dtype=torch.long),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None)


@torch.no_grad()
def _validation_ba(model: nn.Module, data: Arrays, tau: float, device: str) -> float:
    model.eval()
    x_e = torch.as_tensor(np.asarray(data[0]), dtype=torch.float32, device=device)
    x_f = torch.as_tensor(np.asarray(data[1]), dtype=torch.float32, device=device)
    logits, _ = model(x_e, x_f, tau)
    return balanced_accuracy(np.asarray(data[2]), logits.argmax(dim=-1).cpu().numpy())


def fit_torch_model(
    model: nn.Module,
    train: Arrays,
    val: Optional[Arrays] = None,
    config: Optional[TrainConfig] = None,
    fixed_epochs: Optional[int] = None,
) -> TrainResult:
    """Train a model with tau annealing and inner-fold early stopping.

    Parameters
    ----------
    model : torch.nn.Module
        Module whose ``forward(x_e, x_f, tau)`` returns ``(logits, aux)``.
    train : tuple of numpy.ndarray
        ``(X_E, X_F, y)`` for the training partition.
    val : tuple of numpy.ndarray, optional
        Inner-validation partition. Early stopping is applied only when this is
        given; it must never be the outer held-out subject.
    config : TrainConfig, optional
        Optimisation settings.
    fixed_epochs : int, optional
        Run exactly this many epochs and ignore ``val`` for stopping. This is the
        outer-refit path.

    Returns
    -------
    TrainResult
        Best epoch, best validation score and the per-epoch history.
    """
    cfg = config or TrainConfig()
    set_seed(cfg.seed, cfg.deterministic)
    generator = torch.Generator().manual_seed(cfg.seed)
    model.to(cfg.device)

    loader = _to_loader(train, cfg.batch_size, True, generator)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    n_epochs = fixed_epochs if fixed_epochs is not None else cfg.max_epochs
    history: List[Dict[str, float]] = []
    best_score, best_epoch, since_improved = -np.inf, n_epochs, 0

    for epoch in range(n_epochs):
        tau = tau_at_epoch(epoch, cfg)
        model.train()
        running = 0.0
        for xb_e, xb_f, yb in loader:
            xb_e, xb_f, yb = xb_e.to(cfg.device), xb_f.to(cfg.device), yb.to(cfg.device)
            optim.zero_grad(set_to_none=True)
            logits, aux = model(xb_e, xb_f, tau)
            loss = loss_fn(logits, yb)
            loss = loss + cfg.lam * model.sparsity_penalty(tau).to(loss.device)
            if "res_sq" in aux:
                loss = loss + cfg.mu * aux["res_sq"].to(loss.device)
            loss.backward()
            optim.step()
            model.renormalize_factors()
            running += float(loss.detach()) * yb.shape[0]

        record: Dict[str, float] = {
            "epoch": float(epoch + 1),
            "tau": tau,
            "train_loss": running / max(len(loader.dataset), 1),
            "val_ba": float("nan"),
        }

        if val is not None and fixed_epochs is None:
            score = _validation_ba(model, val, tau, cfg.device)
            record["val_ba"] = score
            if score > best_score:
                best_score, best_epoch, since_improved = score, epoch + 1, 0
            else:
                since_improved += 1
            # Stopping is suppressed until tau reaches its floor so that every
            # fold reports retained components under an identical gate regime.
            if tau <= cfg.tau_end and since_improved >= cfg.patience:
                history.append(record)
                break
        history.append(record)

    return TrainResult(
        best_epoch=best_epoch,
        best_score=float(best_score) if np.isfinite(best_score) else float("nan"),
        epochs_run=len(history),
        history=history,
    )


def median_best_epoch(results: Sequence[TrainResult]) -> int:
    """Median best epoch across an iteration's inner folds.

    Parameters
    ----------
    results : sequence of TrainResult
        One result per inner fold.

    Returns
    -------
    int
        Epoch budget for the outer refit, at least one.

    Raises
    ------
    ValueError
        If no inner results are supplied.
    """
    if not results:
        raise ValueError("no inner-fold results to take a median over")
    return max(1, int(round(float(np.median([r.best_epoch for r in results])))))


def outer_refit(
    model_factory: Callable[[], nn.Module],
    train: Arrays,
    inner_results: Sequence[TrainResult],
    config: Optional[TrainConfig] = None,
) -> Tuple[nn.Module, int]:
    """Refit on all 25 training subjects for a fixed number of epochs.

    Parameters
    ----------
    model_factory : callable
        Zero-argument factory returning a freshly initialised model.
    train : tuple of numpy.ndarray
        ``(X_E, X_F, y)`` for the full outer training partition.
    inner_results : sequence of TrainResult
        Inner-fold results supplying the epoch budget.
    config : TrainConfig, optional
        Optimisation settings.

    Returns
    -------
    model : torch.nn.Module
        The refitted model.
    n_epochs : int
        The fixed epoch budget that was used.
    """
    n_epochs = median_best_epoch(inner_results)
    model = model_factory()
    fit_torch_model(model, train, val=None, config=config, fixed_epochs=n_epochs)
    return model, n_epochs
