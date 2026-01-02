import torch

from mhc.sinkhorn import sinkhorn_knopp


def test_sinkhorn_doubly_stochastic():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 4, 4)
    out = sinkhorn_knopp(logits, tmax=20)
    row_sums = out.sum(dim=-1)
    col_sums = out.sum(dim=-2)

    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3)
    assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-3)
