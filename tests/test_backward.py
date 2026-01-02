import torch
from torch import nn

from mhc.blocks import MLPResidual
from mhc.mhc import MHC


def test_backward_grads_flow():
    torch.manual_seed(0)
    bsz, seq_len, dim, n = 2, 3, 8, 2
    x = torch.randn(bsz, seq_len, dim, requires_grad=True)

    mhc = MHC(dim=dim, n_streams=n, residual=MLPResidual(dim))
    x_streams = mhc.init_streams(x)
    out = mhc(x_streams)
    loss = out.mean()
    loss.backward()

    assert mhc.phi_pre.weight.grad is not None
    assert mhc.phi_post.weight.grad is not None
    assert mhc.phi_res.weight.grad is not None
    assert mhc.alpha_pre.grad is not None
    assert mhc.alpha_post.grad is not None
    assert mhc.alpha_res.grad is not None
    assert mhc.b_pre.grad is not None
    assert mhc.b_post.grad is not None
    assert mhc.b_res.grad is not None
    assert x.grad is not None


def test_micro_train_step():
    torch.manual_seed(0)
    bsz, seq_len, dim, n = 2, 6, 16, 3
    x = torch.randn(bsz, seq_len, dim)
    target = torch.randn(bsz, seq_len, dim)

    layers = nn.ModuleList(
        [MHC(dim=dim, n_streams=n, residual=MLPResidual(dim)) for _ in range(2)]
    )
    head = nn.Linear(dim, dim)
    optimizer = torch.optim.AdamW(list(layers.parameters()) + list(head.parameters()), lr=1e-3)

    for _ in range(3):
        optimizer.zero_grad()
        streams = layers[0].init_streams(x)
        for layer in layers:
            streams = layer(streams)
        collapsed = layers[-1].collapse_streams(streams)
        pred = head(collapsed)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        optimizer.step()

    assert loss.item() >= 0
