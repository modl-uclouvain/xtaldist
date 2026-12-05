"""
Reciprocal-space descriptors: lattice (d_hkl) and motif (phi_hkl) fingerprints.

Two complementary fingerprints are extracted up to a physical resolution limit
``d_min``:

  d_hkl  — the set of interplanar spacings of all (h,k,l) lattice planes with
           d >= d_min, after removing systematically absent reflections.  This
           encodes the *lattice* (cell shape + centering) but not the motif.

  phi_hkl — the phase of the structure factor F_hkl = Σ_j Z_j exp(2πi·(h·r_j))
            for every surviving plane.  Together with |F_hkl| this encodes the
            *motif* (the atomic arrangement inside the cell).

Conventions
-----------
pymatgen stores the lattice matrix with the three lattice vectors as **rows**:
    L = lattice.matrix,  rows = a, b, c
The Cartesian matrix with lattice vectors as **columns** is therefore C = Lᵀ,
and the metric tensor is
    G = Cᵀ C = L Lᵀ,   G_ij = a_i · a_j.
The reciprocal relation used for plane spacings is
    1 / d_hkl² = (h k l) · G⁻¹ · (h k l)ᵀ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


@dataclass
class ReciprocalFingerprint:
    """
    Bundled reciprocal-space descriptor of a crystal structure.

    Attributes
    ----------
    hkl   : (N, 3) int array of Miller indices that survived the resolution
            filter and the centering extinctions, sorted by descending d_hkl.
    d_hkl : (N,) interplanar spacings (Å), sorted descending (matches ``hkl``).
    F_re  : (N,) real part of the structure factor for each plane.
    F_im  : (N,) imaginary part of the structure factor for each plane.
    phi   : (N,) phase angle arctan2(F_im, F_re) in radians.
    d_min : the resolution cutoff used (Å).
    """

    hkl: np.ndarray
    d_hkl: np.ndarray
    F_re: np.ndarray
    F_im: np.ndarray
    phi: np.ndarray
    d_min: float
    f000: float = 0.0  # DC term F(0,0,0) = ΣZ (total electrons); needed for absolute ρ

    @property
    def F(self) -> np.ndarray:
        """Complex structure factors F_re + i·F_im."""
        return self.F_re + 1j * self.F_im

    @property
    def magnitude(self) -> np.ndarray:
        """Structure-factor magnitudes |F_hkl|."""
        return np.hypot(self.F_re, self.F_im)


def metric_tensor(structure: Structure) -> np.ndarray:
    """Real-space metric tensor G = L Lᵀ (G_ij = a_i · a_j)."""
    L = structure.lattice.matrix
    return L @ L.T


def _centering_symbol(structure: Structure) -> str:
    """Return the Bravais centering letter (P/I/F/A/B/C/R) of the structure."""
    try:
        sga = SpacegroupAnalyzer(structure)
        symbol = sga.get_space_group_symbol()
        centering = symbol.strip()[0].upper()
        if centering in ("P", "I", "F", "A", "B", "C", "R"):
            return centering
    except Exception:
        pass
    return "P"


def _extinction_mask(hkl: np.ndarray, centering: str) -> np.ndarray:
    """
    Boolean mask of *allowed* reflections for a given lattice centering.

    Standard systematic-absence rules for centered Bravais lattices:
      P : no absences
      I : h + k + l = even
      F : h, k, l all even or all odd (same parity)
      C : h + k = even
      A : k + l = even
      B : h + l = even
      R : (-h + k + l) = 3n   (rhombohedral, hexagonal-axes setting)
    """
    h, k, l = hkl[:, 0], hkl[:, 1], hkl[:, 2]
    if centering == "I":
        return (h + k + l) % 2 == 0
    if centering == "F":
        all_even = (h % 2 == 0) & (k % 2 == 0) & (l % 2 == 0)
        all_odd = (h % 2 != 0) & (k % 2 != 0) & (l % 2 != 0)
        return all_even | all_odd
    if centering == "C":
        return (h + k) % 2 == 0
    if centering == "A":
        return (k + l) % 2 == 0
    if centering == "B":
        return (h + l) % 2 == 0
    if centering == "R":
        return (-h + k + l) % 3 == 0
    # P or unknown → all allowed
    return np.ones(len(hkl), dtype=bool)


def compute_dhkl(
    structure: Structure,
    d_min: float = 1.0,
    *,
    apply_extinctions: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the lattice fingerprint: interplanar spacings d_hkl >= d_min.

    Parameters
    ----------
    structure         : pymatgen Structure
    d_min             : resolution cutoff in Å (planes with d < d_min are dropped)
    apply_extinctions : remove systematically absent reflections by centering

    Returns
    -------
    d_hkl : (N,) spacings sorted in descending order
    hkl   : (N, 3) integer Miller indices aligned with ``d_hkl``

    The Miller indices are returned so that the (lossless) mapping back to the
    metric tensor in the reconstruction pipeline is deterministic.
    """
    G = metric_tensor(structure)
    G_inv = np.linalg.inv(G)

    # Integer (h,k,l) grid bound: the largest |h| needed along axis i so that
    # d_hkl can reach d_min is ~ a_i / d_min.  Use generous per-axis bounds.
    a, b, c = structure.lattice.abc
    h_max = int(np.ceil(a / d_min))
    k_max = int(np.ceil(b / d_min))
    l_max = int(np.ceil(c / d_min))

    hs = np.arange(-h_max, h_max + 1)
    ks = np.arange(-k_max, k_max + 1)
    ls = np.arange(-l_max, l_max + 1)
    grid = np.array(np.meshgrid(hs, ks, ls, indexing="ij")).reshape(3, -1).T

    # Drop (0,0,0)
    grid = grid[~np.all(grid == 0, axis=1)]

    # 1/d² = hkl · G⁻¹ · hklᵀ  (vectorized quadratic form)
    inv_d2 = np.einsum("ni,ij,nj->n", grid, G_inv, grid)
    # Numerical guard against tiny negatives
    inv_d2 = np.where(inv_d2 <= 0, np.inf, inv_d2)
    d = 1.0 / np.sqrt(inv_d2)

    keep = d >= d_min
    grid = grid[keep]
    d = d[keep]

    if apply_extinctions:
        allowed = _extinction_mask(grid, _centering_symbol(structure))
        grid = grid[allowed]
        d = d[allowed]

    # Sort descending by spacing (lexicographic tie-break on hkl for determinism)
    order = np.lexsort((grid[:, 2], grid[:, 1], grid[:, 0], -d))
    return d[order], grid[order]


def compute_phihkl(
    structure: Structure,
    hkl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the motif fingerprint: structure-factor phases for the given planes.

        F_hkl = Σ_j Z_j · exp(2πi (h x_j + k y_j + l z_j))

    The atomic number Z_j is used as the scattering factor f_j in this initial
    implementation, so |F_hkl| is directly proportional to electron count.

    Parameters
    ----------
    structure : pymatgen Structure
    hkl       : (N, 3) integer Miller indices

    Returns
    -------
    F_re : (N,) real part Σ Z_j cos(2π(h·r_j))
    F_im : (N,) imag part Σ Z_j sin(2π(h·r_j))
    phi  : (N,) phase arctan2(F_im, F_re) in radians
    """
    frac = structure.frac_coords  # (n, 3)
    Z = np.array([sp.Z for sp in structure.species], dtype=np.float64)  # (n,)

    hkl = np.asarray(hkl, dtype=np.float64)
    # phase[n_plane, n_atom] = 2π (h x + k y + l z)
    arg = 2.0 * np.pi * (hkl @ frac.T)  # (N, n)
    F_re = (Z[None, :] * np.cos(arg)).sum(axis=1)
    F_im = (Z[None, :] * np.sin(arg)).sum(axis=1)
    phi = np.arctan2(F_im, F_re)
    return F_re, F_im, phi


def compute_fingerprint(
    structure: Structure,
    d_min: float = 1.0,
    *,
    apply_extinctions: bool = True,
) -> ReciprocalFingerprint:
    """
    Compute the full reciprocal-space fingerprint (lattice + motif).

    Convenience wrapper that runs :func:`compute_dhkl` then :func:`compute_phihkl`
    and bundles the result into a :class:`ReciprocalFingerprint`.
    """
    d_hkl, hkl = compute_dhkl(structure, d_min, apply_extinctions=apply_extinctions)
    F_re, F_im, phi = compute_phihkl(structure, hkl)
    f000 = float(sum(sp.Z for sp in structure.species))  # F(0,0,0) = ΣZ
    return ReciprocalFingerprint(
        hkl=hkl,
        d_hkl=d_hkl,
        F_re=F_re,
        F_im=F_im,
        phi=phi,
        d_min=d_min,
        f000=f000,
    )
