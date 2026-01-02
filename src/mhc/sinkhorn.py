from __future__ import annotations

import torch


def sinkhorn_knopp(
    logits: torch.Tensor,
    tmax: int = 20,
    eps: float = 1e-8,
    return_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Sinkhorn-Knopp normalization for doubly-stochastic matrices.

    Args:
        logits: Tensor with shape [..., n, n].
        tmax: number of normalization iterations.
        eps: stability epsilon to avoid division by zero.
        return_dtype: optional dtype to cast output to.

    Returns:
        Doubly-stochastic matrices with same shape as logits.
    """

    orig_dtype = logits.dtype
    x = logits.float()
    x = x - x.amax(dim=(-2, -1), keepdim=True)
    x = torch.exp(x)

    for _ in range(tmax):
        col_sum = x.sum(dim=-2, keepdim=True)
        x = x / (col_sum + eps)
        row_sum = x.sum(dim=-1, keepdim=True)
        x = x / (row_sum + eps)

    if return_dtype is None:
        return_dtype = orig_dtype
    return x.to(return_dtype)
