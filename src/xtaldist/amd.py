"""
Average Minimum Distance in augmented space.

AMD_k(S)[j] = (1/m) Σ_i d_{i,j+1}   for j = 0, ..., k-1

where d_{i,1} ≤ ... ≤ d_{i,k} are the k nearest augmented-space
neighbor distances for site i, and m is the number of sites.

The distance between two structures is the L∞ norm of their AMD vectors,
which is a continuous isometry invariant: d=0 iff the two periodic point
sets are congruent in the augmented space.
"""

import numpy as np
from pymatgen.core import Structure

from .augmented import build_augmented, knearest_augmented


def compute_amd(
    structure: Structure,
    aug: np.ndarray,
    k: int = 100,
    w_chem: float = 0.5,
) -> np.ndarray:
    """
    Compute the k-dimensional AMD vector in augmented space.

    Parameters
    ----------
    structure : pymatgen Structure
    aug       : (m, 3+d) augmented coordinates from build_augmented()
    k         : number of nearest neighbors
    w_chem    : chemical weight (must match the value used in build_augmented)

    Returns
    -------
    amd : (k,) vector
    """
    dists = knearest_augmented(structure, aug, k, w_chem=w_chem)  # (m, k)
    return dists.mean(axis=0)


def amd_distance(amd1: np.ndarray, amd2: np.ndarray) -> float:
    """L∞ norm between two AMD vectors."""
    return float(np.max(np.abs(amd1 - amd2)))
