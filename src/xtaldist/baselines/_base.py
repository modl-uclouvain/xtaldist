"""Base class and shared utilities for baseline descriptor representations.

Every baseline maps a pymatgen Structure to a dict of blocks
``{block_name: 1-D np.ndarray}``.  Single-block baselines (SOAP, Coulomb,
XRD) return ``{"<name>": vec, "total": vec}``; multi-block baselines may
return additional blocks for per-component analysis.
"""

from __future__ import annotations

import hashlib

import numpy as np


class BaseBaselineRep:
    """Interface for baseline descriptor representations.

    Subclasses must implement :meth:`blocks`.  The default
    :meth:`compute_features` stacks the ``"total"`` block across a list
    of structures, which is sufficient for single-block baselines.
    """

    name: str = "base"
    supports_batch: bool = False

    def blocks(self, structure) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def blocks_batch(self, structures) -> list[dict[str, np.ndarray]]:
        return [self.blocks(s) for s in structures]

    def compute_features(self, structures) -> np.ndarray:
        """Batch feature matrix: stack the ``'total'`` block from each structure."""
        return np.vstack([self.blocks(s)["total"] for s in structures])

    def prepare_path(self, s_end0, s_end1) -> None:
        """Hook called before processing a path's endpoints.

        Override in subclasses that need consistent state across all
        x-values in a path (e.g. fixing the SOAP species set).
        """
        pass


# ---------------------------------------------------------------------------
# Shared utilities for fractional-occupancy handling
# ---------------------------------------------------------------------------

def has_fractional_occupancy(structure) -> bool:
    """Check if any site has fractional (mixed) species."""
    for site in structure:
        if len(site.species) > 1:
            return True
    return False


def stochastic_discretize(structure, seed=None):
    """Discretize a fractional-occupancy structure deterministically.

    For each site with fractional occupancy {A: 1-x, B: x}, assigns A or B
    using a proportional rule: site j out of M fractional sites gets B if
    (j+1)/M <= x, else A.  This gives exactly round(x*M) sites as B,
    distributed evenly, capturing descriptor nonlinearity from arrangement
    effects and rounding without stochastic noise.
    """
    from pymatgen.core import Structure

    frac_sites = []
    for i, site in enumerate(structure):
        if len(site.species) > 1:
            frac_sites.append(i)

    species = []
    for i, site in enumerate(structure):
        if len(site.species) == 1:
            species.append(str(list(site.species.keys())[0]))
        else:
            items = sorted(site.species.items(), key=lambda kv: -kv[1])
            elem0 = str(items[0][0])
            elem1 = str(items[1][0])
            x = float(items[1][1])
            j = frac_sites.index(i)
            M = len(frac_sites)
            if (j + 1) / M <= x:
                species.append(elem1)
            else:
                species.append(elem0)
    return Structure(
        structure.lattice, species,
        [s.frac_coords for s in structure],
        coords_are_cartesian=False,
    )


def structure_seed(structure) -> int:
    """Deterministic seed from structure content (species + coords)."""
    h = hashlib.sha256()
    for site in structure:
        for el, occ in sorted(site.species.items(), key=lambda kv: kv[0].symbol):
            h.update(f"{el.symbol}:{occ:.6f};".encode())
        h.update(np.round(np.mod(site.frac_coords, 1.0), 6).tobytes())
    h.update(np.round(structure.lattice.matrix, 6).tobytes())
    return int.from_bytes(h.digest()[:8], "little") % (2**32)
