"""Coulomb matrix baseline (dscribe).

Computes the Coulomb matrix descriptor with two permutation variants:
eigenspectrum (compact) and sorted L2 (full).  Supports both per-structure
extraction and batch feature matrices.

Requires: ``dscribe`` (install with ``pip install xtaldist[baselines]``).
"""

from __future__ import annotations

import logging

import numpy as np

from ._base import (
    BaseBaselineRep,
    has_fractional_occupancy,
    stochastic_discretize,
    structure_seed,
)

logger = logging.getLogger(__name__)

DEFAULT_N_ATOMS_MAX = 20


class CoulombMatrixRep(BaseBaselineRep):
    """Coulomb matrix baseline (dscribe) with fixed-size padding.

    Two permutation modes:

    - ``"eigenspectrum"``: sorted eigenvalues (n_atoms_max dims).
    - ``"sorted_l2"``: full sorted matrix flattened (n_atoms_max^2 dims).

    The matrix is padded with zeros to ``n_atoms_max`` so that all
    structures produce the same-dimensional vector.

    Blocks returned:
        coulomb : descriptor vector
        total   : same vector
    """

    name = "coulomb_matrix"

    def __init__(
        self,
        k: int = 40,
        n_atoms_max: int = DEFAULT_N_ATOMS_MAX,
        permutation: str = "eigenspectrum",
        **_unused,
    ):
        self.k = k
        self.n_atoms_max = n_atoms_max
        self.permutation = permutation
        self._cm = None

    def _ensure_cm(self):
        if self._cm is None:
            from dscribe.descriptors import CoulombMatrix

            self._cm = CoulombMatrix(
                n_atoms_max=self.n_atoms_max,
                permutation=self.permutation,
            )
        return self._cm

    def blocks(self, structure) -> dict[str, np.ndarray]:
        if has_fractional_occupancy(structure):
            s_disc = stochastic_discretize(
                structure, seed=structure_seed(structure)
            )
            return self._blocks_ordered(s_disc)
        return self._blocks_ordered(structure)

    def _blocks_ordered(self, structure) -> dict[str, np.ndarray]:
        from pymatgen.io.ase import AseAtomsAdaptor

        cm = self._ensure_cm()
        atoms = AseAtomsAdaptor.get_atoms(structure)
        vec = cm.create(atoms)
        vec = np.asarray(vec, dtype=np.float64).ravel()
        return {"coulomb": vec, "total": vec}


# ---------------------------------------------------------------------------
# Batch convenience functions (for KNN evaluation pipelines)
# ---------------------------------------------------------------------------

def _compute_n_atoms_max(structures) -> int:
    """Determine n_atoms_max from the atom-count distribution."""
    natoms = [len(s) for s in structures]
    n = max(natoms)
    n = max(n, 20)
    n = ((n + 9) // 10) * 10
    logger.info(
        f"Coulomb n_atoms_max={n} (max of {len(natoms)} structures, "
        f"max_atoms={max(natoms)}, min={min(natoms)})"
    )
    return n


def compute_coulomb_features(
    structures,
    permutation: str = "eigenspectrum",
    n_atoms_max: int | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Compute Coulomb matrix features for a list of structures.

    Args:
        structures: list of pymatgen Structure objects.
        permutation: "eigenspectrum" or "sorted_l2".
        n_atoms_max: padding size; if None, auto-determined from data.
        n_jobs: parallel workers for dscribe.

    Returns:
        (N, D) float64 array.
    """
    from dscribe.descriptors import CoulombMatrix
    from pymatgen.io.ase import AseAtomsAdaptor

    if n_atoms_max is None:
        n_atoms_max = _compute_n_atoms_max(structures)

    cm = CoulombMatrix(
        n_atoms_max=n_atoms_max,
        permutation=permutation,
    )

    feats = np.zeros(
        (len(structures), cm.get_number_of_features()), dtype=np.float64
    )
    for i, s in enumerate(structures):
        try:
            atoms = AseAtomsAdaptor.get_atoms(s)
            vec = cm.create(atoms)
            feats[i] = np.asarray(vec, dtype=np.float64).ravel()
        except Exception as e:
            logger.warning(f"Coulomb matrix failed for structure {i}: {e}")
            feats[i] = 0.0

    return feats


def compute_coulomb_eigen_features(
    structures,
    n_atoms_max: int | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Coulomb matrix eigenspectrum features (n_atoms_max dims)."""
    return compute_coulomb_features(
        structures, permutation="eigenspectrum",
        n_atoms_max=n_atoms_max, n_jobs=n_jobs,
    )


def compute_coulomb_sorted_features(
    structures,
    n_atoms_max: int | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """Coulomb matrix sorted-l2 features (n_atoms_max^2 dims)."""
    return compute_coulomb_features(
        structures, permutation="sorted_l2",
        n_atoms_max=n_atoms_max, n_jobs=n_jobs,
    )
