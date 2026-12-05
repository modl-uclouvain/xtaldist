"""Lattice recovery helpers for xtaldist_inv.

Uses XTALDIST pure-numpy lattice utilities for supercell-safe lattice AMD
computation and primitive-lattice recovery from an AMD_lattice fingerprint.
"""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure, Lattice

try:
    from xtaldist.lattice import lattice_amd, primitive_lattice, recover_lattice
    _LATTICE_AVAILABLE = True
except ImportError as exc:
    _LATTICE_AVAILABLE = False
    _LATTICE_IMPORT_ERROR = exc


def _ensure_lattice_available():
    if not _LATTICE_AVAILABLE:
        raise ImportError("xtaldist.lattice is not available") from _LATTICE_IMPORT_ERROR


def compute_amd_lattice(structure: Structure, k: int = 200, tol: float = 1e-4) -> np.ndarray:
    """
    Compute the AMD fingerprint of the primitive lattice of ``structure``.

    This is supercell-safe because it first recovers the primitive lattice and
    then computes the AMD of the bare lattice.
    """
    _ensure_lattice_available()
    cell = np.asarray(structure.lattice.matrix, dtype=float)
    frac = np.mod(np.asarray(structure.frac_coords, dtype=float), 1.0)
    species = [str(site.specie) for site in structure]
    prim = primitive_lattice(cell, frac, species, tol=tol)
    return lattice_amd(prim, k=k)


def recover_lattice_from_amd(amd_lat: np.ndarray, **kwargs) -> tuple[np.ndarray, float]:
    """
    Recover a lower-triangular primitive cell from a lattice AMD fingerprint.

    Args:
        amd_lat: sorted shortest lattice-vector lengths (k,).
        **kwargs: passed to ``xtaldist.lattice.recover_lattice``.

    Returns:
        (cell, residual) where ``cell`` is a (3, 3) lower-triangular matrix and
        ``residual`` is the RMSD between the lattice AMD of the recovered cell and
        the target.
    """
    _ensure_lattice_available()
    return recover_lattice(amd_lat, **kwargs)


def lattice_params_from_cell(cell: np.ndarray) -> np.ndarray:
    """
    Convert a cell matrix to a 6-D lattice parameter vector.

    Returns ``[a, b, c, alpha, beta, gamma]`` (lengths in Angstrom, angles in degrees).
    """
    lattice = Lattice(np.asarray(cell, dtype=float))
    a, b, c = lattice.abc
    alpha, beta, gamma = lattice.angles
    return np.array([float(a), float(b), float(c), float(alpha), float(beta), float(gamma)])


def cell_from_lattice_params(params: np.ndarray) -> np.ndarray:
    """
    Convert a 6-D lattice parameter vector ``[a, b, c, alpha, beta, gamma]``
    to a pymatgen-compatible cell matrix.
    """
    a, b, c, alpha, beta, gamma = params
    lattice = Lattice.from_parameters(float(a), float(b), float(c),
                                       float(alpha), float(beta), float(gamma))
    return np.array(lattice.matrix, dtype=float)
