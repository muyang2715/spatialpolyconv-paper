"""Delay-aware alignment (DAA), paper Sec. IV-C / SPEC Sec. 1.

Candidate ``k`` extracts ``F[:, k : k + T_E, :]``. Row ``t`` of that slice is the
fNIRS window observed ``2k`` seconds *after* EEG window ``t``: fNIRS lags EEG.
``T_F = 25 > T_E = 20`` is load-bearing -- the shift reaches forward into the
rest period where the delayed haemodynamic response lives, and no EEG window is
ever discarded.

The alignment controls of SPEC Sec. 3 are implemented as modes of the same
module so that they share the scoring network verbatim.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.darp.constants import D_MODEL, DELAY_SHIFTS, T_E

__all__ = [
    "DAA_MODES",
    "extract_candidate",
    "DelayAwareAlignment",
    "NoAlignment",
]

DAA_MODES: Tuple[str, ...] = (
    "standard",
    "parameter_matched",
    "reverse_delay",
    "shift_permutation",
)


def extract_candidate(f: Tensor, k: int, t_e: int = T_E) -> Tensor:
    """Extract delay candidate ``k`` from an fNIRS hidden sequence.

    Parameters
    ----------
    f : torch.Tensor
        Tensor of shape ``(B, T_F, d)`` with ``T_F >= t_e + max(k, 0)``.
    k : int
        Shift in windows. Positive ``k`` means the fNIRS window is observed
        ``k`` windows after the paired EEG window. Negative ``k`` (the
        reverse-delay control) is zero-padded on the left.
    t_e : int, optional
        Output length.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(B, t_e, d)``.
    """
    if k >= 0:
        if f.shape[1] < k + t_e:
            raise ValueError(
                f"fNIRS sequence of length {f.shape[1]} cannot supply candidate k={k} "
                f"of length {t_e}; T_F must be at least {k + t_e}."
            )
        return f[:, k : k + t_e, :]
    pad = f.new_zeros(f.shape[0], -k, f.shape[2])
    return torch.cat([pad, f[:, : t_e + k, :]], dim=1)


class DelayAwareAlignment(nn.Module):
    """Sample-adaptive convex mixture over delayed fNIRS candidates.

    Parameters
    ----------
    d_model : int, optional
        Hidden width of both branches.
    shifts : sequence of int, optional
        Candidate shifts in windows.
    t_e : int, optional
        EEG sequence length, i.e. the common candidate length.
    mode : {'standard', 'parameter_matched', 'reverse_delay', 'shift_permutation'}, optional
        ``'standard'`` implements SPEC Sec. 1. The other three are the alignment
        controls of SPEC Sec. 3: ``'parameter_matched'`` keeps the scorer and the
        five-way mixture but applies them to five *unshifted* copies, isolating
        capacity from registration; ``'reverse_delay'`` uses
        ``k in {0, -1, -2, -3, -4}``, which is physiologically impossible;
        ``'shift_permutation'`` randomises which candidate sequence each
        attention weight multiplies, once per forward pass.

    Attributes
    ----------
    scorer : torch.nn.Sequential
        The shared network ``g_theta`` mapping ``2d -> d -> 1``. One instance is
        applied to every candidate, so the five scores are commensurable.
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        shifts: Sequence[int] = DELAY_SHIFTS,
        t_e: int = T_E,
        mode: str = "standard",
    ) -> None:
        super().__init__()
        if mode not in DAA_MODES:
            raise ValueError(f"mode must be one of {DAA_MODES}, got {mode!r}")
        self.d_model = d_model
        self.t_e = t_e
        self.mode = mode
        self.shifts: Tuple[int, ...] = (
            tuple(-k for k in shifts) if mode == "reverse_delay" else tuple(shifts)
        )
        self.scorer = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    @property
    def n_candidates(self) -> int:
        """Number of delay candidates."""
        return len(self.shifts)

    def candidates(self, f: Tensor) -> List[Tensor]:
        """Build the candidate list for the configured mode.

        Parameters
        ----------
        f : torch.Tensor
            Tensor of shape ``(B, T_F, d)``.

        Returns
        -------
        list of torch.Tensor
            ``n_candidates`` tensors of shape ``(B, t_e, d)``.
        """
        if self.mode == "parameter_matched":
            return [extract_candidate(f, 0, self.t_e) for _ in self.shifts]
        return [extract_candidate(f, k, self.t_e) for k in self.shifts]

    def forward(self, e: Tensor, f: Tensor) -> Tuple[Tensor, Tensor]:
        """Align fNIRS to EEG.

        Parameters
        ----------
        e : torch.Tensor
            EEG hidden sequence, shape ``(B, t_e, d)``.
        f : torch.Tensor
            fNIRS hidden sequence, shape ``(B, T_F, d)``.

        Returns
        -------
        f_tilde : torch.Tensor
            Aligned fNIRS sequence, shape ``(B, t_e, d)``.
        alpha : torch.Tensor
            Attention weights, shape ``(B, n_candidates)``, summing to one.
        """
        cands = self.candidates(f)
        e_bar = e.mean(dim=1)
        f_bars = torch.stack([c.mean(dim=1) for c in cands], dim=1)
        e_rep = e_bar.unsqueeze(1).expand(-1, f_bars.shape[1], -1)
        scores = self.scorer(torch.cat([e_rep, f_bars], dim=-1)).squeeze(-1)
        alpha = torch.softmax(scores, dim=1)

        stacked = torch.stack(cands, dim=1)
        if self.mode == "shift_permutation":
            # Decoupling score from sequence is the only non-trivial permutation:
            # a softmax over a set is permutation-equivariant, so relabelling the
            # candidates alone would leave the standard module's output unchanged.
            perm = torch.randperm(stacked.shape[1], device=stacked.device)
            stacked = stacked[:, perm]
        f_tilde = (alpha[:, :, None, None] * stacked).sum(dim=1)
        return f_tilde, alpha

    def pooled_candidate_means(self, f: Tensor) -> Tensor:
        """Mean over time of every candidate, shape ``(B, n_candidates, d)``.

        Exposed so that tests can check the algebraic identity
        ``MeanPool(sum_k a_k F^(k)) == sum_k a_k MeanPool(F^(k))`` that motivated
        moving the fusion product inside the temporal loop.
        """
        return torch.stack([c.mean(dim=1) for c in self.candidates(f)], dim=1)


class NoAlignment(nn.Module):
    """Ablation ``w/o DAA``: take the first ``t_e`` fNIRS windows unshifted.

    Parameters
    ----------
    t_e : int, optional
        Output length.
    """

    def __init__(self, t_e: int = T_E) -> None:
        super().__init__()
        self.t_e = t_e
        self.mode = "none"
        self.shifts: Tuple[int, ...] = (0,)

    @property
    def n_candidates(self) -> int:
        """Number of delay candidates (one, the trivial one)."""
        return 1

    def forward(self, e: Tensor, f: Tensor) -> Tuple[Tensor, Tensor]:
        """Return the unshifted fNIRS prefix and a degenerate weight vector.

        Parameters
        ----------
        e : torch.Tensor
            Unused; present for interface parity.
        f : torch.Tensor
            Tensor of shape ``(B, T_F, d)``.

        Returns
        -------
        f_tilde : torch.Tensor
            Tensor of shape ``(B, t_e, d)``.
        alpha : torch.Tensor
            Tensor of shape ``(B, 1)`` of ones.
        """
        alpha = f.new_ones(f.shape[0], 1)
        return f[:, : self.t_e, :], alpha


def delay_seconds(shifts: Sequence[int], window_s: float) -> Dict[int, float]:
    """Map candidate shifts to delays in seconds.

    Parameters
    ----------
    shifts : sequence of int
        Candidate shifts in windows.
    window_s : float
        Window length in seconds.

    Returns
    -------
    dict
        ``{shift: delay_seconds}``.
    """
    return {k: k * window_s for k in shifts}
