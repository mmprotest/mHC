import random

import numpy as np
import torch
from torch import nn

from mhc.blocks import MLPResidual
from mhc.mhc import MHC


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    set_seed(0)
    bsz, seq_len, dim, n = 4, 8, 32, 4
    x = torch.randn(bsz, seq_len, dim)
    targets = torch.randn(bsz, seq_len, dim)

    layers = nn.ModuleList(
        [MHC(dim=dim, n_streams=n, residual=MLPResidual(dim)) for _ in range(3)]
    )
    head = nn.Linear(dim, dim)

    optimizer = torch.optim.AdamW(list(layers.parameters()) + list(head.parameters()), lr=1e-3)

    for step in range(5):
        optimizer.zero_grad()
        streams = layers[0].init_streams(x)
        for layer in layers:
            streams = layer(streams)
        collapsed = layers[-1].collapse_streams(streams)
        logits = head(collapsed)
        loss = torch.nn.functional.mse_loss(logits, targets)
        loss.backward()
        optimizer.step()
        print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
