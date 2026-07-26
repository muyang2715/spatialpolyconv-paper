"""Dual-branch temporal encoders for DARP-Fusion (paper Sec. IV-B).

The EEG branch is a dilated causal residual temporal convolutional network; the
fNIRS branch is a single-layer bidirectional GRU whose two directions
concatenate to exactly ``D_MODEL`` so that no extra projection is needed.

Neither encoder performs I/O and neither depends on ``darp.data``.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.darp.constants import (
    D_MODEL,
    DROPOUT,
    GRU_HIDDEN,
    N_EEG_FEATURES,
    N_FNIRS_FEATURES,
    TCN_DILATIONS,
    TCN_KERNEL,
)

__all__ = [
    "CausalDilatedResidualBlock",
    "TCNEncoder",
    "BiGRUEncoder",
    "receptive_field",
]


def receptive_field(dilations: Sequence[int], kernel: int) -> int:
    """Receptive field of a stack of dilated convolutions, in windows.

    Parameters
    ----------
    dilations : sequence of int
        Dilation factor of each layer, in order.
    kernel : int
        Kernel size, shared by all layers.

    Returns
    -------
    int
        Number of input windows that influence one output window.
    """
    return 1 + sum(d * (kernel - 1) for d in dilations)


class CausalDilatedResidualBlock(nn.Module):
    """One causal dilated residual block: ``z + Dropout(GELU(LayerNorm(Conv(z))))``.

    Parameters
    ----------
    channels : int
        Number of input and output channels (the block is width-preserving).
    dilation : int
        Dilation factor of the convolution.
    kernel : int, optional
        Kernel size.
    dropout : float, optional
        Dropout probability applied after the activation.

    Notes
    -----
    Padding is applied on the left only, so output step ``t`` never depends on
    input steps after ``t`` and the sequence length is preserved exactly.
    """

    def __init__(
        self,
        channels: int = D_MODEL,
        dilation: int = 1,
        kernel: int = TCN_KERNEL,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.left_pad = dilation * (kernel - 1)
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, z: Tensor) -> Tensor:
        """Apply the block.

        Parameters
        ----------
        z : torch.Tensor
            Tensor of shape ``(B, T, channels)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(B, T, channels)``.
        """
        h = z.transpose(1, 2)
        h = nn.functional.pad(h, (self.left_pad, 0))
        h = self.conv(h).transpose(1, 2)
        h = self.drop(self.act(self.norm(h)))
        return z + h


class TCNEncoder(nn.Module):
    """EEG branch: time-distributed projection plus dilated causal residual blocks.

    Parameters
    ----------
    in_dim : int, optional
        Input feature width per window (28 channels x 4 bands = 112).
    d_model : int, optional
        Hidden width.
    dilations : sequence of int, optional
        Dilation schedule. The default ``(1, 1, 2)`` gives a 9-window (18 s)
        receptive field.
    kernel : int, optional
        Kernel size.
    dropout : float, optional
        Dropout probability, applied inside each block and to the output.

    Notes
    -----
    ``(1, 2, 4)`` would give a 15-window (30 s) receptive field, so that
    representations four windows apart would share more than 70 % of their
    support and the delay candidates would be near-identical by construction.
    """

    def __init__(
        self,
        in_dim: int = N_EEG_FEATURES,
        d_model: int = D_MODEL,
        dilations: Sequence[int] = TCN_DILATIONS,
        kernel: int = TCN_KERNEL,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.dilations = tuple(dilations)
        self.kernel = kernel
        self.proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList(
            CausalDilatedResidualBlock(d_model, d, kernel, dropout) for d in dilations
        )
        self.out_drop = nn.Dropout(dropout)

    @property
    def receptive_field(self) -> int:
        """Receptive field in windows."""
        return receptive_field(self.dilations, self.kernel)

    def forward(self, x: Tensor) -> Tensor:
        """Encode an EEG window sequence.

        Parameters
        ----------
        x : torch.Tensor
            Tensor of shape ``(B, T_E, in_dim)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(B, T_E, d_model)``.
        """
        z = self.proj(x)
        for block in self.blocks:
            z = block(z)
        return self.out_drop(z)


class BiGRUEncoder(nn.Module):
    """fNIRS branch: one bidirectional GRU layer, ``2 x hidden == d_model``.

    Parameters
    ----------
    in_dim : int, optional
        Input feature width per window (36 channels x 2 chromophores x 2 features).
    hidden : int, optional
        Hidden size per direction.
    dropout : float, optional
        Dropout probability applied to the output.
    """

    def __init__(
        self,
        in_dim: int = N_FNIRS_FEATURES,
        hidden: int = GRU_HIDDEN,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.d_model = 2 * hidden
        self.gru = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Encode an fNIRS window sequence.

        Parameters
        ----------
        x : torch.Tensor
            Tensor of shape ``(B, T_F, in_dim)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(B, T_F, 2 * hidden)``.
        """
        out, _ = self.gru(x)
        return self.out_drop(out)


def encoder_output_shapes(batch: int, t_e: int, t_f: int, d: int) -> Tuple[Tuple[int, int, int], ...]:
    """Expected encoder output shapes, for use in shape assertions.

    Parameters
    ----------
    batch, t_e, t_f, d : int
        Batch size, EEG length, fNIRS length, hidden width.

    Returns
    -------
    tuple of tuple of int
        ``((B, T_E, d), (B, T_F, d))``.
    """
    return ((batch, t_e, d), (batch, t_f, d))
