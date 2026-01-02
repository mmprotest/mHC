import torch

from mhc.blocks import MLPResidual
from mhc.mhc import MHC


def test_mhc_shapes_and_constraints():
    torch.manual_seed(0)
    bsz, seq_len, dim, n = 2, 5, 8, 3
    x = torch.randn(bsz, seq_len, dim)

    mhc = MHC(dim=dim, n_streams=n, residual=MLPResidual(dim))
    x_streams = mhc.init_streams(x)
    out = mhc(x_streams)

    assert out.shape == (bsz, seq_len, n, dim)

    h_pre, h_post, h_res = mhc._compute_hyper_connections(x_streams)
    assert torch.all(h_pre >= 0)
    assert torch.all(h_post >= 0)

    row_sums = h_res.sum(dim=-1)
    col_sums = h_res.sum(dim=-2)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3)
    assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-3)


def test_collapse_streams():
    torch.manual_seed(0)
    bsz, seq_len, dim, n = 2, 4, 6, 2
    mhc = MHC(dim=dim, n_streams=n, residual=MLPResidual(dim))
    x = torch.randn(bsz, seq_len, n, dim)
    collapsed = mhc.collapse_streams(x)
    assert collapsed.shape == (bsz, seq_len, dim)
