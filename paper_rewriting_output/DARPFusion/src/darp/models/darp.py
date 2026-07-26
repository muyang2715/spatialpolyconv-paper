"""The DARP-Fusion model and its ablation / alignment-control variants.

Pipeline (SPEC Sec. 1)::

    X_E (B, 20, 112) -> TCN   -> E (B, 20, 64)
    X_F (B, 25, 144) -> BiGRU -> F (B, 25, 64)
    (E, F)           -> DAA   -> F_tilde (B, 20, 64),  E_tilde = E
    (E, F_tilde)     -> LSRPF -> h (B, 64)      per timestep, then mean over t
    h                -> linear -> logits (B, C)

Every ablation of SPEC Sec. 3 and every alignment control is reachable through
:class:`DARPConfig` so that no variant is a separate code path that could drift
from the model under test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.darp.constants import (
    D_MODEL,
    DELAY_SHIFTS,
    DROPOUT,
    GRU_HIDDEN,
    N_EEG_FEATURES,
    N_FNIRS_FEATURES,
    T_E,
    T_F,
    TCN_DILATIONS,
    TCN_KERNEL,
)
from src.darp.models.daa import DAA_MODES, DelayAwareAlignment, NoAlignment
from src.darp.models.encoders import BiGRUEncoder, TCNEncoder
from src.darp.models.lsrpf import LSRPF, LinearConcatFusion, PoolFirstLSRPF

__all__ = ["DARPConfig", "DARPFusion", "count_parameters", "module_parameter_report"]


@dataclass
class DARPConfig:
    """Configuration for :class:`DARPFusion`.

    Parameters
    ----------
    n_classes : int
        Number of output classes.
    rank : int
        Number of rank-1 polynomial components ``R``.
    d_model : int
        Hidden width shared by both branches.
    eeg_dim, fnirs_dim : int
        Input feature widths.
    t_e, t_f : int
        EEG and fNIRS sequence lengths. ``t_f > t_e`` so the delay shift reaches
        forward into the rest period instead of truncating EEG.
    dilations : tuple of int
        TCN dilation schedule.
    kernel : int
        TCN kernel size.
    gru_hidden : int
        BiGRU hidden size per direction.
    dropout : float
        Dropout probability in both encoders.
    use_daa : bool
        ``False`` is the ``w/o DAA`` ablation.
    use_lsrpf : bool
        ``False`` is the ``w/o LSRPF`` ablation: the fusion layer becomes a
        per-timestep linear map of the concatenation.
    use_residual : bool
        ``False`` is the ``w/o residual branch`` ablation.
    use_sparsity : bool
        ``False`` is the ``w/o sparsity`` ablation (all gates fixed to one).
    daa_mode : str
        One of :data:`darp.models.daa.DAA_MODES`; the alignment controls.
    pool_first : bool
        Diagnostic only. ``True`` reinstates the defective ordering in which the
        two sequences are pooled before fusion, which makes the alignment cancel.
    shifts : tuple of int
        Candidate delay shifts in windows.
    """

    n_classes: int = 2
    rank: int = 8
    d_model: int = D_MODEL
    eeg_dim: int = N_EEG_FEATURES
    fnirs_dim: int = N_FNIRS_FEATURES
    t_e: int = T_E
    t_f: int = T_F
    dilations: Tuple[int, ...] = TCN_DILATIONS
    kernel: int = TCN_KERNEL
    gru_hidden: int = GRU_HIDDEN
    dropout: float = DROPOUT
    use_daa: bool = True
    use_lsrpf: bool = True
    use_residual: bool = True
    use_sparsity: bool = True
    daa_mode: str = "standard"
    pool_first: bool = False
    shifts: Tuple[int, ...] = field(default_factory=lambda: tuple(DELAY_SHIFTS))

    def __post_init__(self) -> None:
        if self.daa_mode not in DAA_MODES:
            raise ValueError(f"daa_mode must be one of {DAA_MODES}, got {self.daa_mode!r}")
        if self.t_f < self.t_e + max(self.shifts):
            raise ValueError(
                "t_f must be at least t_e + max(shifts); otherwise the shift truncates EEG."
            )


class DARPFusion(nn.Module):
    """Delay-Aware Residual Polynomial fusion network.

    Parameters
    ----------
    config : DARPConfig, optional
        Model configuration. Defaults to the full model at ``R = 8``.
    """

    def __init__(self, config: Optional[DARPConfig] = None) -> None:
        super().__init__()
        cfg = config or DARPConfig()
        self.config = cfg

        self.eeg_encoder = TCNEncoder(
            cfg.eeg_dim, cfg.d_model, cfg.dilations, cfg.kernel, cfg.dropout
        )
        self.fnirs_encoder = BiGRUEncoder(cfg.fnirs_dim, cfg.gru_hidden, cfg.dropout)

        if cfg.use_daa:
            self.align: nn.Module = DelayAwareAlignment(
                cfg.d_model, cfg.shifts, cfg.t_e, cfg.daa_mode
            )
        else:
            self.align = NoAlignment(cfg.t_e)

        if not cfg.use_lsrpf:
            self.fusion: nn.Module = LinearConcatFusion(cfg.d_model)
        else:
            cls = PoolFirstLSRPF if cfg.pool_first else LSRPF
            self.fusion = cls(
                cfg.d_model,
                rank=cfg.rank,
                use_residual=cfg.use_residual,
                use_sparsity=cfg.use_sparsity,
            )

        self.classifier = nn.Linear(cfg.d_model, cfg.n_classes)

    def encode(self, x_e: Tensor, x_f: Tensor) -> Tuple[Tensor, Tensor]:
        """Run both encoders.

        Parameters
        ----------
        x_e : torch.Tensor
            Shape ``(B, t_e, eeg_dim)``.
        x_f : torch.Tensor
            Shape ``(B, t_f, fnirs_dim)``.

        Returns
        -------
        e : torch.Tensor
            Shape ``(B, t_e, d)``.
        f : torch.Tensor
            Shape ``(B, t_f, d)``.
        """
        return self.eeg_encoder(x_e), self.fnirs_encoder(x_f)

    def forward_from_hidden(
        self, e: Tensor, f: Tensor, tau: float = 1.0
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Run alignment, fusion and classification on pre-encoded sequences.

        Exposed so that the alignment-cancellation regression test can inject
        hidden sequences it controls exactly, rather than relying on an encoder
        to preserve a temporal shift.

        Parameters
        ----------
        e : torch.Tensor
            Shape ``(B, t_e, d)``.
        f : torch.Tensor
            Shape ``(B, t_f, d)``.
        tau : float, optional
            Gate temperature.

        Returns
        -------
        logits : torch.Tensor
            Shape ``(B, n_classes)``.
        aux : dict
            ``'alpha'`` (delay weights), the per-branch pooled embeddings, and
            ``'res_sq'``.
        """
        f_tilde, alpha = self.align(e, f)
        h, aux = self.fusion(e, f_tilde, tau)
        aux = dict(aux)
        aux["alpha"] = alpha
        aux["h"] = h
        return self.classifier(h), aux

    def forward(
        self, x_e: Tensor, x_f: Tensor, tau: float = 1.0
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Classify a batch of EEG/fNIRS window-sequence pairs.

        Parameters
        ----------
        x_e : torch.Tensor
            Shape ``(B, t_e, eeg_dim)``.
        x_f : torch.Tensor
            Shape ``(B, t_f, fnirs_dim)``.
        tau : float, optional
            Gate temperature.

        Returns
        -------
        logits : torch.Tensor
            Shape ``(B, n_classes)``.
        aux : dict
            As in :meth:`forward_from_hidden`.
        """
        e, f = self.encode(x_e, x_f)
        return self.forward_from_hidden(e, f, tau)

    def sparsity_penalty(self, tau: float) -> Tensor:
        """Expected-L0 penalty of the fusion layer."""
        return self.fusion.sparsity_penalty(tau)

    def renormalize_factors(self) -> None:
        """Project the polynomial factors back onto the unit sphere."""
        self.fusion.renormalize_factors()

    def n_retained(self, tau: float) -> int:
        """Number of polynomial components with a nonzero deterministic gate."""
        return self.fusion.n_retained(tau)


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count parameters of a module.

    Parameters
    ----------
    module : torch.nn.Module
        Module to count.
    trainable_only : bool, optional
        Count only parameters with ``requires_grad``.

    Returns
    -------
    int
        Parameter count.
    """
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def module_parameter_report(model: DARPFusion) -> Dict[str, int]:
    """Per-module parameter counts, matching the SPEC Sec. 1 budget table.

    Parameters
    ----------
    model : DARPFusion
        Model to inspect.

    Returns
    -------
    dict of str to int
        Keys ``'eeg_branch'``, ``'fnirs_branch'``, ``'daa_scorer'``,
        ``'lsrpf_and_classifier'``, ``'total'``.
    """
    daa = (
        count_parameters(model.align.scorer)
        if isinstance(model.align, DelayAwareAlignment)
        else 0
    )
    return {
        "eeg_branch": count_parameters(model.eeg_encoder),
        "fnirs_branch": count_parameters(model.fnirs_encoder),
        "daa_scorer": daa,
        "lsrpf_and_classifier": count_parameters(model.fusion)
        + count_parameters(model.classifier),
        "total": count_parameters(model),
    }


def build_variant(name: str, rank: int = 8, n_classes: int = 2) -> DARPFusion:
    """Instantiate a named ablation or alignment control.

    Parameters
    ----------
    name : str
        One of ``'full'``, ``'wo_daa'``, ``'wo_lsrpf'``, ``'wo_residual'``,
        ``'wo_sparsity'``, ``'parameter_matched'``, ``'reverse_delay'``,
        ``'shift_permutation'``, ``'pool_first'``.
    rank : int, optional
        Polynomial rank.
    n_classes : int, optional
        Number of classes.

    Returns
    -------
    DARPFusion
        The configured model.
    """
    base = dict(rank=rank, n_classes=n_classes)
    table: Dict[str, Dict[str, object]] = {
        "full": {},
        "wo_daa": {"use_daa": False},
        "wo_lsrpf": {"use_lsrpf": False},
        "wo_residual": {"use_residual": False},
        "wo_sparsity": {"use_sparsity": False},
        "parameter_matched": {"daa_mode": "parameter_matched"},
        "reverse_delay": {"daa_mode": "reverse_delay"},
        "shift_permutation": {"daa_mode": "shift_permutation"},
        "pool_first": {"pool_first": True},
    }
    if name not in table:
        raise ValueError(f"unknown variant {name!r}; expected one of {sorted(table)}")
    base.update(table[name])
    return DARPFusion(DARPConfig(**base))  # type: ignore[arg-type]
