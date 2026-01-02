# mHC: Manifold-Constrained Hyper-Connections

This repository provides a compact, production-quality PyTorch implementation of **mHC** ("Manifold-Constrained Hyper-Connections", DeepSeek-AI, arXiv:2512.24880). mHC maintains **n residual streams per layer** and uses learned, constrained hyper-connections to mix them.

## Key idea
Each layer keeps a residual state per token as:

- **n-stream state**: \(x_l \in \mathbb{R}^{n \times C}\) (per token)
- In code, this is a tensor of shape **[B, T, n, C]**

The update equation (Eq. 3 with manifold constraints) is:

\[
\;x_{l+1} = H_{res} x_l + H_{post}^\top \cdot F(H_{pre} x_l, W_l)
\]

Where:
- \(H_{pre} \in \mathbb{R}^{n}\) gates the input aggregation into the residual function.
- \(H_{post} \in \mathbb{R}^{n}\) gates how the residual function is added back to each stream.
- \(H_{res} \in \mathbb{R}^{n \times n}\) mixes streams and is **doubly-stochastic**.

## Constrained hyper-connections
We compute dynamic mappings from the current residual state (per token):

1. Flatten \(x_l\) to \(\bar{x}_l \in \mathbb{R}^{nC}\) and RMSNorm it.
2. Linear projections:
   - \(\phi_{pre}: \mathbb{R}^{nC} \rightarrow \mathbb{R}^{n}\)
   - \(\phi_{post}: \mathbb{R}^{nC} \rightarrow \mathbb{R}^{n}\)
   - \(\phi_{res}: \mathbb{R}^{nC} \rightarrow \mathbb{R}^{n^2}\)
3. Learnable scalars \(\alpha_{pre}, \alpha_{post}, \alpha_{res}\) (init **0.01**), biases \(b_{pre}, b_{post}, b_{res}\).
4. Constraints:
   - \(H_{pre} = \sigma(\tilde{H}_{pre})\)
   - \(H_{post} = 2 \cdot \sigma(\tilde{H}_{post})\)
   - \(H_{res} = \text{Sinkhorn-Knopp}(\tilde{H}_{res})\)

The **Sinkhorn projection** makes \(H_{res}\) doubly-stochastic by alternating column and row normalizations on \(\exp(\tilde{H}_{res})\), which keeps all entries positive and the matrix on the Birkhoff polytope.

**Recommended defaults**: `n=4`, `tmax=20`, `alpha_init=0.01`.

## Usage
```python
import torch
from mhc import MHC, MLPResidual

B, T, C = 2, 8, 32
x = torch.randn(B, T, C)

mhc = MHC(dim=C, n_streams=4, residual=MLPResidual(C))
# lift to n-streams internally
x_streams = mhc.init_streams(x)

x_out = mhc(x_streams)  # [B, T, n, C]
collapsed = mhc.collapse_streams(x_out)  # [B, T, C]
```

See `examples/demo_train.py` for a minimal training demo.
