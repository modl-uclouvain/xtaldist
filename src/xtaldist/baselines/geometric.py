"""Geometric AMD baseline (pure crystal AMD, Widdowson et al.).

The raw sorted neighbour distance vector with no chemical information, no
scale/shape decomposition, and no lattice blocks.  This is the direct
ancestor of Augmented AMD.

No extra dependencies (uses xtaldist core only).
"""

from __future__ import annotations

import numpy as np

from ._base import BaseBaselineRep


class GeometricAmdRep(BaseBaselineRep):
    """Pure crystal AMD — sorted neighbour distances, no chemistry.

    On chemistry paths delta will be 0 (blind to species substitution).
    On strain and displacement paths it measures the inherent geometric
    smoothness of the AMD framework without chemical augmentation.

    Blocks returned:
        amd   : the k-dimensional AMD vector
        total : same vector
    """

    name = "geometric_amd"

    def __init__(self, k: int = 40, **_unused):
        self.k = k

    def blocks(self, structure) -> dict[str, np.ndarray]:
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd

        cart = np.asarray(structure.cart_coords, dtype=np.float64)
        aug = build_augmented(cart, np.zeros((len(cart), 1)), w_chem=0.0)
        amd = compute_amd(structure, aug, k=self.k, w_chem=0.0)
        amd = np.asarray(amd, dtype=np.float64)
        return {"amd": amd, "total": amd}
