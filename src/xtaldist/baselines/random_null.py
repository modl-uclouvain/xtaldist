"""Random null baseline (deterministic random embedding).

Seeded by structure content so the same structure always maps to the same
vector.  Block dims mirror late fusion: (1, k, k, 1, k, composition_dim).

No extra dependencies (uses numpy only).
"""

from __future__ import annotations

import hashlib

import numpy as np

from ._base import BaseBaselineRep

COMPOSITION_DIM = 832


class RandomNullRep(BaseBaselineRep):
    """Deterministic random embedding, seeded by structure content.

    Same structure -> same vector (endpoints are consistent between their
    role as path point at x=0/1 and as interpolation reference).  Block
    dims mirror late fusion: (1, k, k, 1, k, COMPOSITION_DIM).
    """

    name = "random"

    def __init__(self, k: int = 40, composition_dim: int = COMPOSITION_DIM):
        self.k = k
        self.composition_dim = composition_dim

    def _seed(self, structure) -> int:
        h = hashlib.sha256()
        species = ";".join(
            f"{el.symbol}:{occ:.6f}"
            for site in structure
            for el, occ in sorted(
                site.species.items(), key=lambda kv: kv[0].symbol
            )
        )
        h.update(species.encode())
        h.update(np.round(np.mod(structure.frac_coords, 1.0), 6).tobytes())
        h.update(np.round(structure.lattice.matrix, 6).tobytes())
        return int.from_bytes(h.digest()[:8], "little") % (2**32)

    def blocks(self, structure) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self._seed(structure))
        parts = {
            "lc_geo": rng.standard_normal(1),
            "geo_shape": rng.standard_normal(self.k),
            "chem": rng.standard_normal(self.k),
            "lc_lat": rng.standard_normal(1),
            "lat_shape": rng.standard_normal(self.k),
            "lc_ratio": rng.standard_normal(1),
            "composition": rng.standard_normal(self.composition_dim),
        }
        parts["total"] = np.concatenate(list(parts.values()))
        return parts
