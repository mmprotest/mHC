"""Manifold-Constrained Hyper-Connections (mHC)."""

from .norm import RMSNorm
from .sinkhorn import sinkhorn_knopp
from .mhc import MHC
from .blocks import MLPResidual, AttentionMLPBlock

__all__ = [
    "RMSNorm",
    "sinkhorn_knopp",
    "MHC",
    "MLPResidual",
    "AttentionMLPBlock",
]
