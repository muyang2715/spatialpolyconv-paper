"""Low-rank sparse residual polynomial fusion (LSRPF), paper Sec. IV-D.

Three points here were forced by the review and must not be undone.

1. The bilinear product is formed **per time step** and pooled afterwards. Mean
   pooling is linear and the DAA weights are time-invariant, so
   ``MeanPool(sum_k a_k F^(k)) == sum_k a_k MeanPool(F^(k))`` exactly; a fusion
   layer consuming block-pooled vectors therefore sees the alignment cancel and
   reduces DAA to edge re-weighting. ``PoolFirstLSRPF`` reproduces that defect on
   purpose so a regression test can lock the ordering in.
2. ``W_1`` maps ``2d -> d``, i.e. it has shape ``(d, 2d)``. The original ``(2d, d)``
   was not conformable with a ``2d``-dimensional input.
3. The gate is a hard-concrete (stretch-and-clip) relaxation with the closed-form
   expected-L0 penalty, not a plain Gumbel-Sigmoid: a strictly-interior gate can
   never reach exact zero, which would make the retained-component analysis
   vacuous.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.darp.constants import D_MODEL, HARD_CONCRETE_GAMMA, HARD_CONCRETE_ZETA

__all__ = [
    "hard_concrete_gate",
    "plain_sigmoid_gate",
    "expected_l0",
    "LSRPF",
    "PoolFirstLSRPF",
    "LinearConcatFusion",
]

_EPS = 1e-6


def hard_concrete_gate(
    logits: Tensor,
    tau: float,
    *,
    stochastic: bool,
    batch: Optional[int] = None,
    gamma: float = HARD_CONCRETE_GAMMA,
    zeta: float = HARD_CONCRETE_ZETA,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Hard-concrete relaxation of a binary gate.

    ``s = sigmoid((logit + log u - log(1 - u)) / tau)`` then
    ``g = clip(s * (zeta - gamma) + gamma, 0, 1)``.

    Parameters
    ----------
    logits : torch.Tensor
        Gate logits, shape ``(R,)``.
    tau : float
        Temperature; annealed from 1.0 to 0.1 during training.
    stochastic : bool
        Whether to inject logistic noise. ``False`` gives the deterministic
        inference gate.
    batch : int, optional
        If given, draw independent noise per sample and return shape ``(batch, R)``.
    gamma, zeta : float, optional
        Stretch interval. ``gamma < 0 < 1 < zeta`` is what permits exact 0 and 1.
    generator : torch.Generator, optional
        Source of randomness.

    Returns
    -------
    torch.Tensor
        Gate values in ``[0, 1]``, shape ``(R,)`` or ``(batch, R)``.
    """
    shape = (logits.shape[0],) if batch is None else (batch, logits.shape[0])
    if stochastic:
        u = torch.rand(shape, device=logits.device, dtype=logits.dtype, generator=generator)
        u = u.clamp(_EPS, 1.0 - _EPS)
        noise = torch.log(u) - torch.log1p(-u)
        s = torch.sigmoid((logits + noise) / tau)
    else:
        s = torch.sigmoid(logits / tau).expand(shape)
    return torch.clamp(s * (zeta - gamma) + gamma, min=0.0, max=1.0)


def plain_sigmoid_gate(
    logits: Tensor,
    tau: float,
    *,
    stochastic: bool,
    batch: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Plain Gumbel-Sigmoid gate, provided only as the negative control.

    Its range is the open interval ``(0, 1)``, so an L1 penalty can shrink but
    never prune, and the penalty gradient ``g (1 - g) / tau`` vanishes exactly
    where sparsity is wanted.

    Parameters
    ----------
    logits : torch.Tensor
        Gate logits, shape ``(R,)``.
    tau : float
        Temperature.
    stochastic : bool
        Whether to inject logistic noise.
    batch : int, optional
        Per-sample noise batch size.
    generator : torch.Generator, optional
        Source of randomness.

    Returns
    -------
    torch.Tensor
        Gate values strictly inside ``(0, 1)``.
    """
    shape = (logits.shape[0],) if batch is None else (batch, logits.shape[0])
    if stochastic:
        u = torch.rand(shape, device=logits.device, dtype=logits.dtype, generator=generator)
        u = u.clamp(_EPS, 1.0 - _EPS)
        noise = torch.log(u) - torch.log1p(-u)
        return torch.sigmoid((logits + noise) / tau)
    return torch.sigmoid(logits / tau).expand(shape)


def expected_l0(
    logits: Tensor,
    tau: float,
    gamma: float = HARD_CONCRETE_GAMMA,
    zeta: float = HARD_CONCRETE_ZETA,
) -> Tensor:
    """Closed-form expected number of active hard-concrete gates.

    ``E[||g||_0] = sum_r sigmoid(logit_r - tau * log(-gamma / zeta))``.

    Parameters
    ----------
    logits : torch.Tensor
        Gate logits, shape ``(R,)``.
    tau : float
        Temperature.
    gamma, zeta : float, optional
        Stretch interval; requires ``gamma < 0 < zeta``.

    Returns
    -------
    torch.Tensor
        Scalar penalty, differentiable in ``logits``.
    """
    if not (gamma < 0.0 < zeta):
        raise ValueError("hard-concrete requires gamma < 0 < zeta")
    return torch.sigmoid(logits - tau * math.log(-gamma / zeta)).sum()


class LSRPF(nn.Module):
    """Per-timestep low-rank sparse residual polynomial fusion.

    Parameters
    ----------
    d_model : int, optional
        Width of both aligned sequences and of the output embedding.
    rank : int, optional
        Number of gated rank-1 bilinear components ``R``.
    use_residual : bool, optional
        Include the nonlinear residual branch. ``False`` is the
        ``w/o residual branch`` ablation.
    use_sparsity : bool, optional
        Use hard-concrete gates and the expected-L0 penalty. ``False`` fixes all
        gates to one and is the ``w/o sparsity`` ablation.
    use_poly : bool, optional
        Include the bilinear branch at all.
    gamma, zeta : float, optional
        Hard-concrete stretch interval.

    Notes
    -----
    ``u_r``, ``v_r`` and ``w_r`` are constrained to the unit sphere by
    :meth:`renormalize_factors`, which the training loop calls after every
    optimizer step. Without it the reparameterisation
    ``(g_r, w_r) -> (g_r / c, c w_r)`` leaves the function unchanged while
    shrinking the penalty, so the set of "retained" components would be
    arbitrary.
    """

    def __init__(
        self,
        d_model: int = D_MODEL,
        rank: int = 8,
        use_residual: bool = True,
        use_sparsity: bool = True,
        use_poly: bool = True,
        gamma: float = HARD_CONCRETE_GAMMA,
        zeta: float = HARD_CONCRETE_ZETA,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.use_residual = use_residual
        self.use_sparsity = use_sparsity
        self.use_poly = use_poly
        self.gamma = gamma
        self.zeta = zeta

        self.w_e = nn.Linear(d_model, d_model, bias=False)
        self.w_f = nn.Linear(d_model, d_model, bias=False)

        if use_poly:
            self.u = nn.Parameter(torch.randn(rank, d_model) / math.sqrt(d_model))
            self.v = nn.Parameter(torch.randn(rank, d_model) / math.sqrt(d_model))
            self.w = nn.Parameter(torch.randn(rank, d_model) / math.sqrt(d_model))
            if use_sparsity:
                self.gate_logits = nn.Parameter(torch.full((rank,), 2.0))
            else:
                self.register_buffer("gate_logits", torch.full((rank,), 10.0))
            self.renormalize_factors()

        if use_residual:
            # W_1 is (d, 2d): it consumes the concatenation [e_t ; f_t].
            self.w1 = nn.Linear(2 * d_model, d_model, bias=True)
            self.w2 = nn.Linear(d_model, d_model, bias=True)
            self.act = nn.GELU()

    @torch.no_grad()
    def renormalize_factors(self) -> None:
        """Project ``u``, ``v``, ``w`` back onto the unit sphere in place."""
        if not self.use_poly:
            return
        for p in (self.u, self.v, self.w):
            p.div_(p.norm(dim=1, keepdim=True).clamp_min(_EPS))

    def gates(self, tau: float, batch: Optional[int] = None) -> Tensor:
        """Current gate values.

        Parameters
        ----------
        tau : float
            Temperature.
        batch : int, optional
            Per-sample noise batch size; used only while training.

        Returns
        -------
        torch.Tensor
            Shape ``(R,)`` or ``(batch, R)``.
        """
        if not self.use_poly:
            raise RuntimeError("polynomial branch is disabled")
        if not self.use_sparsity:
            shape = (self.rank,) if batch is None else (batch, self.rank)
            return torch.ones(shape, device=self.w_e.weight.device)
        return hard_concrete_gate(
            self.gate_logits,
            tau,
            stochastic=self.training,
            batch=batch,
            gamma=self.gamma,
            zeta=self.zeta,
        )

    def sparsity_penalty(self, tau: float) -> Tensor:
        """Expected-L0 penalty, or zero when sparsity is disabled."""
        if not (self.use_poly and self.use_sparsity):
            return torch.zeros((), device=self.w_e.weight.device)
        return expected_l0(self.gate_logits, tau, self.gamma, self.zeta)

    def n_retained(self, tau: float) -> int:
        """Number of components whose deterministic inference gate is nonzero."""
        if not (self.use_poly and self.use_sparsity):
            return self.rank if self.use_poly else 0
        g = hard_concrete_gate(
            self.gate_logits, tau, stochastic=False, gamma=self.gamma, zeta=self.zeta
        )
        return int((g > 0).sum().item())

    def _branches(self, e: Tensor, f: Tensor, tau: float) -> Dict[str, Tensor]:
        out: Dict[str, Tensor] = {}
        out["lin"] = self.w_e(e) + self.w_f(f)
        if self.use_poly:
            g = self.gates(tau, batch=e.shape[0])
            score = (e @ self.u.t()) * (f @ self.v.t())
            out["poly"] = (score * g.unsqueeze(-2)) @ self.w
        if self.use_residual:
            out["res"] = self.w2(self.act(self.w1(torch.cat([e, f], dim=-1))))
        return out

    def forward(self, e: Tensor, f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Fuse per timestep, then pool over time.

        Parameters
        ----------
        e : torch.Tensor
            Aligned EEG sequence, shape ``(B, T, d)``.
        f : torch.Tensor
            Aligned fNIRS sequence, shape ``(B, T, d)``.
        tau : float, optional
            Gate temperature.

        Returns
        -------
        h : torch.Tensor
            Fusion embedding, shape ``(B, d)``.
        aux : dict of str to torch.Tensor
            Per-branch pooled embeddings under keys ``'lin'``, ``'poly'``,
            ``'res'`` (those that exist), plus ``'res_sq'``, the squared norm of
            the residual branch used by the ``mu`` penalty.
        """
        if e.shape != f.shape:
            raise ValueError(f"e and f must be aligned to the same shape, got {e.shape} vs {f.shape}")
        branches = self._branches(e, f, tau)
        total = sum(branches.values())
        h = total.mean(dim=1)
        aux: Dict[str, Tensor] = {k: v.mean(dim=1) for k, v in branches.items()}
        aux["res_sq"] = (
            branches["res"].pow(2).sum(dim=-1).mean()
            if self.use_residual
            else torch.zeros((), device=h.device)
        )
        return h, aux


class PoolFirstLSRPF(LSRPF):
    """The defective ordering: pool over time first, then fuse once.

    Kept only so a regression test can demonstrate that a temporal re-pairing of
    ``e`` and ``f`` leaves this variant's output exactly unchanged while it
    changes :class:`LSRPF`'s output. Never use it for experiments.
    """

    def forward(self, e: Tensor, f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Fuse block-pooled vectors.

        Parameters
        ----------
        e, f : torch.Tensor
            Shape ``(B, T, d)``.
        tau : float, optional
            Gate temperature.

        Returns
        -------
        h : torch.Tensor
            Shape ``(B, d)``.
        aux : dict of str to torch.Tensor
            As in :meth:`LSRPF.forward`.
        """
        e_bar = e.mean(dim=1, keepdim=True)
        f_bar = f.mean(dim=1, keepdim=True)
        branches = self._branches(e_bar, f_bar, tau)
        h = sum(branches.values()).squeeze(1)
        aux: Dict[str, Tensor] = {k: v.squeeze(1) for k, v in branches.items()}
        aux["res_sq"] = (
            branches["res"].pow(2).sum(dim=-1).mean()
            if self.use_residual
            else torch.zeros((), device=h.device)
        )
        return h, aux


class LinearConcatFusion(nn.Module):
    """Ablation ``w/o LSRPF``: per-timestep linear map of ``[e_t ; f_t]``, then pool.

    Parameters
    ----------
    d_model : int, optional
        Width of the inputs and of the output embedding.
    """

    def __init__(self, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj = nn.Linear(2 * d_model, d_model, bias=True)

    def forward(self, e: Tensor, f: Tensor, tau: float = 1.0) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Project the concatenation at each timestep and average.

        Parameters
        ----------
        e, f : torch.Tensor
            Shape ``(B, T, d)``.
        tau : float, optional
            Unused; present for interface parity.

        Returns
        -------
        h : torch.Tensor
            Shape ``(B, d)``.
        aux : dict of str to torch.Tensor
            Contains only ``'lin'`` and a zero ``'res_sq'``.
        """
        z = self.proj(torch.cat([e, f], dim=-1))
        h = z.mean(dim=1)
        return h, {"lin": h, "res_sq": torch.zeros((), device=h.device)}

    def sparsity_penalty(self, tau: float) -> Tensor:
        """Zero; this ablation has no gates."""
        return torch.zeros((), device=self.proj.weight.device)

    def renormalize_factors(self) -> None:
        """No-op; this ablation has no sphere-constrained factors."""

    def n_retained(self, tau: float) -> int:
        """Zero; this ablation has no polynomial components."""
        return 0
