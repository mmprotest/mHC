from __future__ import annotations

import torch
from torch import nn

from .norm import RMSNorm
from .sinkhorn import sinkhorn_knopp


class MHC(nn.Module):
    """Manifold-Constrained Hyper-Connections (mHC) module."""

    def __init__(
        self,
        dim: int,
        n_streams: int = 4,
        residual: nn.Module | None = None,
        tmax: int = 20,
        rms_eps: float = 1e-5,
        alpha_init: float = 0.01,
    ) -> None:
        super().__init__()
        if n_streams < 1:
            raise ValueError("n_streams must be >= 1")

        self.dim = dim
        self.n_streams = n_streams
        self.tmax = tmax
        self.residual = residual if residual is not None else nn.Identity()

        self.norm = RMSNorm(n_streams * dim, eps=rms_eps)

        self.phi_pre = nn.Linear(n_streams * dim, n_streams, bias=False)
        self.phi_post = nn.Linear(n_streams * dim, n_streams, bias=False)
        self.phi_res = nn.Linear(n_streams * dim, n_streams * n_streams, bias=False)

        self.alpha_pre = nn.Parameter(torch.tensor(alpha_init))
        self.alpha_post = nn.Parameter(torch.tensor(alpha_init))
        self.alpha_res = nn.Parameter(torch.tensor(alpha_init))

        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        self.b_res = nn.Parameter(torch.zeros(n_streams * n_streams))

    def init_streams(self, x: torch.Tensor) -> torch.Tensor:
        """Lift [B, T, C] input to [B, T, n, C] streams by replication."""
        if x.dim() != 3:
            raise ValueError("x must have shape [B, T, C]")
        return x.unsqueeze(-2).expand(-1, -1, self.n_streams, -1).contiguous()

    def collapse_streams(self, x_streams: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        """Collapse [B, T, n, C] streams to [B, T, C]."""
        if x_streams.dim() != 4:
            raise ValueError("x_streams must have shape [B, T, n, C]")
        if mode == "mean":
            return x_streams.mean(dim=-2)
        if mode == "sum":
            return x_streams.sum(dim=-2)
        raise ValueError(f"Unknown collapse mode: {mode}")

    def _compute_hyper_connections(
        self, x_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, n, dim = x_streams.shape
        if n != self.n_streams or dim != self.dim:
            raise ValueError("x_streams must have shape [B, T, n_streams, dim]")

        x_flat = x_streams.reshape(bsz, seq_len, n * dim)
        x_norm = self.norm(x_flat)

        h_pre = self.alpha_pre * self.phi_pre(x_norm) + self.b_pre
        h_post = self.alpha_post * self.phi_post(x_norm) + self.b_post
        h_res = self.alpha_res * self.phi_res(x_norm) + self.b_res

        h_pre = torch.sigmoid(h_pre)
        h_post = 2.0 * torch.sigmoid(h_post)
        h_res = h_res.view(bsz, seq_len, n, n)
        h_res = sinkhorn_knopp(h_res, tmax=self.tmax, return_dtype=h_res.dtype)

        return h_pre, h_post, h_res

    def forward(self, x_streams: torch.Tensor) -> torch.Tensor:
        h_pre, h_post, h_res = self._compute_hyper_connections(x_streams)

        x_in = torch.einsum("btn,btnc->btc", h_pre, x_streams)
        y = self.residual(x_in)

        resmix = torch.einsum("btij,btjc->btic", h_res, x_streams)
        addy = h_post.unsqueeze(-1) * y.unsqueeze(-2)

        return resmix + addy
