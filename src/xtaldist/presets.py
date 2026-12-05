"""Recommended configurations for the AAMD R descriptor.

R_CANONICAL is the configuration validated against the generative-model
benchmark (Section N of the paper): k=50, λ=0.5, lc normalisation, 832-d
MatterVial global-mean embeddings, 5-σ Pettifor Gaussian block.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RConfig:
    """Parameters for the AAMD R descriptor."""
    k: int
    w_chem: float
    scale: str
    n_gauss: int = 5


R_CANONICAL = RConfig(k=50, w_chem=0.5, scale="lc")
