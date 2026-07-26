"""Baselines for the DARP-Fusion comparison (paper Sec. V-C).

All baselines expose the same ``fit`` / ``predict`` / ``predict_proba``
interface so that the evaluation loop treats them uniformly and every model is
tuned inside the same inner cross-validation loop. Shallow baselines wrap
scikit-learn; deep baselines are ``torch`` modules whose ``forward`` returns
``(logits, aux)``, exactly like :class:`darp.models.darp.DARPFusion`, so the
shared trainer needs no special cases.

Inputs are always the contracted arrays ``X_E : (B, 20, 112)`` and
``X_F : (B, 25, 144)``; nothing here reads from disk.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from torch import Tensor

from src.darp.constants import (
    D_MODEL,
    DROPOUT,
    GRU_HIDDEN,
    N_EEG_FEATURES,
    N_FNIRS_FEATURES,
    T_E,
    T_F,
)
from src.darp.models.encoders import BiGRUEncoder, TCNEncoder

__all__ = [
    "BaselineModel",
    "SklearnBaseline",
    "TorchBaseline",
    "EEGsLDA",
    "FNIRSsLDA",
    "EarlyFusionSVM",
    "LateFusion",
    "EEGNet",
    "ConcatMLP",
    "CrossModalAttentionFusion",
    "LMF",
    "TFN",
    "FixedShiftConcat",
    "solve_hidden_width",
    "BASELINE_REGISTRY",
    "build_baseline",
]

FIXED_SHIFT_WINDOWS = 2
"""A single global 4 s offset -- the cheapest possible competitor to a learned delay."""


def _pool_time(x: np.ndarray) -> np.ndarray:
    """Mean over the time axis of a ``(B, T, D)`` array."""
    return np.asarray(x, dtype=np.float64).mean(axis=1)


class BaselineModel(ABC):
    """Common interface for every competitor model.

    Attributes
    ----------
    name : str
        Identifier used in result tables.
    """

    name: str = "baseline"

    @abstractmethod
    def fit(
        self,
        x_e: np.ndarray,
        x_f: np.ndarray,
        y: np.ndarray,
        *,
        val: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        seed: int = 0,
        n_epochs: Optional[int] = None,
    ) -> "BaselineModel":
        """Fit the model.

        Parameters
        ----------
        x_e : numpy.ndarray
            Shape ``(B, T_E, 112)``.
        x_f : numpy.ndarray
            Shape ``(B, T_F, 144)``.
        y : numpy.ndarray
            Integer labels, shape ``(B,)``.
        val : tuple, optional
            ``(x_e, x_f, y)`` used for early stopping by deep baselines only.
        seed : int, optional
            Random seed.
        n_epochs : int, optional
            Fixed epoch budget for the outer refit; overrides early stopping.

        Returns
        -------
        BaselineModel
            ``self``.
        """

    @abstractmethod
    def predict_proba(self, x_e: np.ndarray, x_f: np.ndarray) -> np.ndarray:
        """Class probabilities, shape ``(B, C)``."""

    def predict(self, x_e: np.ndarray, x_f: np.ndarray) -> np.ndarray:
        """Hard class predictions, shape ``(B,)``."""
        return self.predict_proba(x_e, x_f).argmax(axis=1)

    @property
    def n_parameters(self) -> int:
        """Number of free parameters, for parameter-matching checks."""
        return 0


# --- shallow -----------------------------------------------------------------


class SklearnBaseline(BaselineModel):
    """Adapter turning a scikit-learn estimator into a :class:`BaselineModel`.

    Parameters
    ----------
    estimator : object
        Any estimator with ``fit`` and ``predict_proba``.
    modality : {'eeg', 'fnirs', 'both'}
        Which input tensors to feed, after mean-pooling over time.
    name : str
        Identifier.
    """

    def __init__(self, estimator: Any, modality: str, name: str) -> None:
        if modality not in {"eeg", "fnirs", "both"}:
            raise ValueError(f"unknown modality {modality!r}")
        self.estimator = estimator
        self.modality = modality
        self.name = name

    def _features(self, x_e: np.ndarray, x_f: np.ndarray) -> np.ndarray:
        if self.modality == "eeg":
            return _pool_time(x_e)
        if self.modality == "fnirs":
            return _pool_time(x_f)
        return np.concatenate([_pool_time(x_e), _pool_time(x_f)], axis=1)

    def fit(
        self,
        x_e: np.ndarray,
        x_f: np.ndarray,
        y: np.ndarray,
        *,
        val: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        seed: int = 0,
        n_epochs: Optional[int] = None,
    ) -> "SklearnBaseline":
        """Fit the wrapped estimator on time-pooled features."""
        self.estimator.fit(self._features(x_e, x_f), np.asarray(y))
        return self

    def predict_proba(self, x_e: np.ndarray, x_f: np.ndarray) -> np.ndarray:
        """Class probabilities from the wrapped estimator."""
        return np.asarray(self.estimator.predict_proba(self._features(x_e, x_f)))


def EEGsLDA() -> SklearnBaseline:
    """EEG + shrinkage LDA on time-pooled log band power."""
    return SklearnBaseline(
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), "eeg", "EEG+sLDA"
    )


def FNIRSsLDA() -> SklearnBaseline:
    """fNIRS + shrinkage LDA on time-pooled mean/slope features."""
    return SklearnBaseline(
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), "fnirs", "fNIRS+sLDA"
    )


def EarlyFusionSVM(c: float = 1.0) -> SklearnBaseline:
    """Early fusion: feature-level concatenation into an RBF SVM.

    Parameters
    ----------
    c : float, optional
        Regularisation strength.
    """
    return SklearnBaseline(
        SVC(C=c, kernel="rbf", probability=True, random_state=0), "both", "EarlyFusion+SVM"
    )


class LateFusion(BaselineModel):
    """Late fusion of two unimodal sLDAs with learned decision weights.

    Parameters
    ----------
    name : str, optional
        Identifier.

    Notes
    -----
    The combiner is fitted on the inner-validation partition when one is
    supplied, and otherwise on the training partition; the latter is a known
    optimistic bias of stacked generalisation and is reported as such.
    """

    def __init__(self, name: str = "LateFusion") -> None:
        self.name = name
        self.eeg = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.fnirs = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.combiner = LogisticRegression(max_iter=1000)

    def _meta(self, x_e: np.ndarray, x_f: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [self.eeg.predict_proba(_pool_time(x_e)), self.fnirs.predict_proba(_pool_time(x_f))],
            axis=1,
        )

    def fit(
        self,
        x_e: np.ndarray,
        x_f: np.ndarray,
        y: np.ndarray,
        *,
        val: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        seed: int = 0,
        n_epochs: Optional[int] = None,
    ) -> "LateFusion":
        """Fit both unimodal experts and then the decision-weight combiner."""
        y = np.asarray(y)
        self.eeg.fit(_pool_time(x_e), y)
        self.fnirs.fit(_pool_time(x_f), y)
        if val is not None:
            self.combiner.fit(self._meta(val[0], val[1]), np.asarray(val[2]))
        else:
            self.combiner.fit(self._meta(x_e, x_f), y)
        return self

    def predict_proba(self, x_e: np.ndarray, x_f: np.ndarray) -> np.ndarray:
        """Combined class probabilities."""
        return np.asarray(self.combiner.predict_proba(self._meta(x_e, x_f)))


# --- deep --------------------------------------------------------------------


def solve_hidden_width(
    in_dim: int, n_classes: int, target_params: int, n_hidden_layers: int = 2
) -> int:
    """Hidden width whose MLP parameter count is closest to ``target_params``.

    Parameters
    ----------
    in_dim : int
        Input width.
    n_classes : int
        Output width.
    target_params : int
        Parameter budget to match (DARP-Fusion's own count).
    n_hidden_layers : int, optional
        Number of equal-width hidden layers.

    Returns
    -------
    int
        The best hidden width.
    """

    def count(h: int) -> int:
        n = in_dim * h + h
        n += (n_hidden_layers - 1) * (h * h + h)
        return n + h * n_classes + n_classes

    best, best_err = 1, abs(count(1) - target_params)
    h = 1
    while count(h) <= 4 * target_params + 1:
        err = abs(count(h) - target_params)
        if err < best_err:
            best, best_err = h, err
        h += 1
    return best


class TorchBaseline(BaselineModel):
    """Adapter wrapping a ``torch`` module in the common baseline interface.

    Parameters
    ----------
    module : torch.nn.Module
        Module whose ``forward(x_e, x_f, tau)`` returns ``(logits, aux)``.
    name : str
        Identifier.
    train_kwargs : dict, optional
        Overrides forwarded to the shared trainer.
    """

    def __init__(self, module: nn.Module, name: str, train_kwargs: Optional[Dict[str, Any]] = None) -> None:
        self.module = module
        self.name = name
        self.train_kwargs = dict(train_kwargs or {})

    @property
    def n_parameters(self) -> int:
        """Number of trainable parameters."""
        return sum(p.numel() for p in self.module.parameters() if p.requires_grad)

    def fit(
        self,
        x_e: np.ndarray,
        x_f: np.ndarray,
        y: np.ndarray,
        *,
        val: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        seed: int = 0,
        n_epochs: Optional[int] = None,
    ) -> "TorchBaseline":
        """Train the wrapped module with the shared trainer."""
        from src.darp.eval.trainer import TrainConfig, fit_torch_model

        cfg = TrainConfig(seed=seed, **self.train_kwargs)
        fit_torch_model(
            self.module,
            (x_e, x_f, y),
            val=val,
            config=cfg,
            fixed_epochs=n_epochs,
        )
        return self

    def predict_proba(self, x_e: np.ndarray, x_f: np.ndarray) -> np.ndarray:
        """Softmax class probabilities."""
        self.module.eval()
        with torch.no_grad():
            logits, _ = self.module(
                torch.as_tensor(np.asarray(x_e), dtype=torch.float32),
                torch.as_tensor(np.asarray(x_f), dtype=torch.float32),
            )
            return torch.softmax(logits, dim=-1).cpu().numpy()


class _AuxModule(nn.Module):
    """Base class fixing the ``(logits, aux)`` return convention."""

    def sparsity_penalty(self, tau: float) -> Tensor:
        """Zero; baselines carry no gates."""
        return torch.zeros(())

    def renormalize_factors(self) -> None:
        """No-op."""


class EEGNet(_AuxModule):
    """EEGNet (Lawhern et al., 2018) adapted to window-level band-power inputs.

    Parameters
    ----------
    n_features : int, optional
        Treated as the spatial axis (28 channels x 4 bands).
    t_e : int, optional
        Treated as the temporal axis (20 windows).
    n_classes : int, optional
        Number of classes.
    f1, depth, f2 : int, optional
        Temporal filters, depth multiplier, separable filters.
    kernel : int, optional
        Temporal kernel length; must be short because there are only 20 windows.
    dropout : float, optional
        Dropout probability.

    Notes
    -----
    The original operates on raw sampled EEG. Here the 112 band-power features
    play the role of channels and the 20 windows the role of time, so that every
    model in the comparison consumes identical features.
    """

    def __init__(
        self,
        n_features: int = N_EEG_FEATURES,
        t_e: int = T_E,
        n_classes: int = 2,
        f1: int = 8,
        depth: int = 2,
        f2: int = 16,
        kernel: int = 8,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel), padding=(0, kernel // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * depth, (n_features, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * depth),
            nn.ELU(),
            nn.AvgPool2d((1, 2)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * depth, f1 * depth, (1, 4), padding=(0, 2), groups=f1 * depth, bias=False),
            nn.Conv2d(f1 * depth, f2, (1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 2)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_flat = self.block2(self.block1(torch.zeros(1, 1, n_features, t_e))).numel()
        self.head = nn.Linear(n_flat, n_classes)

    def forward(self, x_e: Tensor, x_f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Classify from EEG only.

        Parameters
        ----------
        x_e : torch.Tensor
            Shape ``(B, T_E, n_features)``.
        x_f : torch.Tensor
            Ignored.
        tau : float, optional
            Ignored.

        Returns
        -------
        logits : torch.Tensor
        aux : dict
        """
        z = x_e.transpose(1, 2).unsqueeze(1)
        z = self.block2(self.block1(z)).flatten(1)
        return self.head(z), {"res_sq": torch.zeros((), device=z.device)}


class ConcatMLP(_AuxModule):
    """Concatenation + MLP at a matched parameter budget.

    Parameters
    ----------
    eeg_dim, fnirs_dim : int, optional
        Input feature widths; both are mean-pooled over time before concatenation.
    n_classes : int, optional
        Number of classes.
    target_params : int, optional
        Parameter budget to match. The hidden width is solved for, so that any
        gain of DARP-Fusion over this baseline cannot be attributed to capacity.
    dropout : float, optional
        Dropout probability.
    """

    def __init__(
        self,
        eeg_dim: int = N_EEG_FEATURES,
        fnirs_dim: int = N_FNIRS_FEATURES,
        n_classes: int = 2,
        target_params: int = 109_451,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        in_dim = eeg_dim + fnirs_dim
        h = solve_hidden_width(in_dim, n_classes, target_params, n_hidden_layers=2)
        self.hidden_width = h
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, n_classes),
        )

    def forward(self, x_e: Tensor, x_f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Classify from the concatenation of the two time-pooled inputs."""
        z = torch.cat([x_e.mean(dim=1), x_f.mean(dim=1)], dim=-1)
        return self.net(z), {"res_sq": torch.zeros((), device=z.device)}


class _DualEncoderBaseline(_AuxModule):
    """Shared two-branch encoder stack for the modern-fusion baselines."""

    def __init__(
        self,
        eeg_dim: int = N_EEG_FEATURES,
        fnirs_dim: int = N_FNIRS_FEATURES,
        d_model: int = D_MODEL,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.eeg_encoder = TCNEncoder(eeg_dim, d_model, dropout=dropout)
        self.fnirs_encoder = BiGRUEncoder(fnirs_dim, GRU_HIDDEN, dropout)
        self.d_model = d_model

    def encode(self, x_e: Tensor, x_f: Tensor) -> Tuple[Tensor, Tensor]:
        """Encode both modalities."""
        return self.eeg_encoder(x_e), self.fnirs_encoder(x_f)


class CrossModalAttentionFusion(_DualEncoderBaseline):
    """Bidirectional cross-modal attention followed by pooling and a linear head.

    Parameters
    ----------
    n_classes : int, optional
        Number of classes.
    n_heads : int, optional
        Number of attention heads.
    **kwargs
        Forwarded to :class:`_DualEncoderBaseline`.
    """

    def __init__(self, n_classes: int = 2, n_heads: int = 4, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.e2f = nn.MultiheadAttention(self.d_model, n_heads, batch_first=True)
        self.f2e = nn.MultiheadAttention(self.d_model, n_heads, batch_first=True)
        self.head = nn.Linear(2 * self.d_model, n_classes)

    def forward(self, x_e: Tensor, x_f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Classify from cross-attended representations."""
        e, f = self.encode(x_e, x_f)
        e_att, _ = self.e2f(e, f, f)
        f_att, _ = self.f2e(f, e, e)
        z = torch.cat([e_att.mean(dim=1), f_att.mean(dim=1)], dim=-1)
        return self.head(z), {"res_sq": torch.zeros((), device=z.device)}


class LMF(_DualEncoderBaseline):
    """Low-rank multimodal fusion (Liu et al., 2018).

    Parameters
    ----------
    n_classes : int, optional
        Number of classes.
    rank : int, optional
        Decomposition rank.
    out_dim : int, optional
        Fused representation width.
    **kwargs
        Forwarded to :class:`_DualEncoderBaseline`.

    Notes
    -----
    Closest structural relative of LSRPF, but the product is formed on
    block-pooled vectors, which is precisely the ordering DARP-Fusion avoids.
    """

    def __init__(self, n_classes: int = 2, rank: int = 8, out_dim: int = D_MODEL, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        d = self.d_model
        self.factor_e = nn.Parameter(torch.randn(rank, d + 1, out_dim) * 0.05)
        self.factor_f = nn.Parameter(torch.randn(rank, d + 1, out_dim) * 0.05)
        self.fusion_weights = nn.Parameter(torch.ones(1, rank) / rank)
        self.fusion_bias = nn.Parameter(torch.zeros(1, out_dim))
        self.head = nn.Linear(out_dim, n_classes)

    def forward(self, x_e: Tensor, x_f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Classify from the low-rank fused representation."""
        e, f = self.encode(x_e, x_f)
        e_bar = torch.cat([e.mean(dim=1), e.new_ones(e.shape[0], 1)], dim=-1)
        f_bar = torch.cat([f.mean(dim=1), f.new_ones(f.shape[0], 1)], dim=-1)
        ze = torch.einsum("bi,rio->bro", e_bar, self.factor_e)
        zf = torch.einsum("bi,rio->bro", f_bar, self.factor_f)
        fused = torch.einsum("br,bro->bo", self.fusion_weights.expand(e.shape[0], -1), ze * zf)
        fused = fused + self.fusion_bias
        return self.head(fused), {"res_sq": torch.zeros((), device=fused.device)}


class TFN(_DualEncoderBaseline):
    """Tensor fusion network (Zadeh et al., 2017) with a bimodal outer product.

    Parameters
    ----------
    n_classes : int, optional
        Number of classes.
    hidden : int, optional
        Width of the post-fusion projection.
    **kwargs
        Forwarded to :class:`_DualEncoderBaseline`.
    """

    def __init__(self, n_classes: int = 2, hidden: int = 64, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        d = self.d_model
        self.proj = nn.Linear((d + 1) * (d + 1), hidden)
        self.act = nn.GELU()
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x_e: Tensor, x_f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Classify from the flattened bimodal outer product."""
        e, f = self.encode(x_e, x_f)
        e_bar = torch.cat([e.mean(dim=1), e.new_ones(e.shape[0], 1)], dim=-1)
        f_bar = torch.cat([f.mean(dim=1), f.new_ones(f.shape[0], 1)], dim=-1)
        z = torch.einsum("bi,bj->bij", e_bar, f_bar).flatten(1)
        return self.head(self.act(self.proj(z))), {"res_sq": torch.zeros((), device=z.device)}


class FixedShiftConcat(_DualEncoderBaseline):
    """Fixed 4 s fNIRS shift plus per-timestep concatenation.

    Parameters
    ----------
    n_classes : int, optional
        Number of classes.
    shift : int, optional
        Shift in windows; the default 2 windows is 4 s.
    t_e : int, optional
        EEG length.
    **kwargs
        Forwarded to :class:`_DualEncoderBaseline`.

    Notes
    -----
    The cheapest competitor to a learned delay: one global offset for all
    subjects and all blocks.
    """

    def __init__(
        self,
        n_classes: int = 2,
        shift: int = FIXED_SHIFT_WINDOWS,
        t_e: int = T_E,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.shift = shift
        self.t_e = t_e
        self.proj = nn.Linear(2 * self.d_model, self.d_model)
        self.act = nn.GELU()
        self.head = nn.Linear(self.d_model, n_classes)

    def forward(self, x_e: Tensor, x_f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Classify from the fixed-shift concatenation."""
        e, f = self.encode(x_e, x_f)
        f_shift = f[:, self.shift : self.shift + self.t_e, :]
        z = self.act(self.proj(torch.cat([e, f_shift], dim=-1))).mean(dim=1)
        return self.head(z), {"res_sq": torch.zeros((), device=z.device)}


BASELINE_REGISTRY: Dict[str, str] = {
    "eeg_slda": "shallow",
    "fnirs_slda": "shallow",
    "early_fusion_svm": "shallow",
    "late_fusion": "shallow",
    "eegnet": "deep",
    "concat_mlp": "deep",
    "cross_modal_attention": "deep",
    "lmf": "deep",
    "tfn": "deep",
    "fixed_shift_concat": "deep",
}
"""Baseline name to family. Keys are the only accepted arguments of :func:`build_baseline`."""


def build_baseline(name: str, n_classes: int = 2, **kwargs: Any) -> BaselineModel:
    """Instantiate a baseline by name behind the common interface.

    Parameters
    ----------
    name : str
        A key of :data:`BASELINE_REGISTRY`.
    n_classes : int, optional
        Number of classes.
    **kwargs
        Forwarded to the underlying constructor.

    Returns
    -------
    BaselineModel
        A model exposing ``fit`` / ``predict`` / ``predict_proba``.
    """
    if name not in BASELINE_REGISTRY:
        raise ValueError(f"unknown baseline {name!r}; expected one of {sorted(BASELINE_REGISTRY)}")
    if name == "eeg_slda":
        return EEGsLDA()
    if name == "fnirs_slda":
        return FNIRSsLDA()
    if name == "early_fusion_svm":
        return EarlyFusionSVM(**kwargs)
    if name == "late_fusion":
        return LateFusion()
    modules: Dict[str, Any] = {
        "eegnet": EEGNet,
        "concat_mlp": ConcatMLP,
        "cross_modal_attention": CrossModalAttentionFusion,
        "lmf": LMF,
        "tfn": TFN,
        "fixed_shift_concat": FixedShiftConcat,
    }
    return TorchBaseline(modules[name](n_classes=n_classes, **kwargs), name)
