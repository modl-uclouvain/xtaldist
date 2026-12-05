"""SOAP descriptor baseline (dscribe).

Averaged SOAP descriptor with multiple compression modes and chemistry
variants.  Supports both per-structure extraction (``SoapRep.blocks``) and
batch feature matrices (``compute_soap_*_features``).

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

DEFAULT_RCUT = 6.0
DEFAULT_NMAX = 8
DEFAULT_LMAX = 8
DEFAULT_SIGMA = 0.5
DEFAULT_PCA_DIM = 832


def _z_weighting(species: list[str]) -> dict[str, float]:
    """Return atomic-number (Z) species weights for SOAP mu2 compression."""
    from pymatgen.core import Element
    return {s: float(Element(s).Z) for s in species}


class SoapRep(BaseBaselineRep):
    """Averaged SOAP descriptor (dscribe) as a baseline.

    Supports multiple compression modes via the ``compression`` parameter:

    - ``"off"`` (default): Full SOAP power spectrum with all cross-species
      terms.
    - ``"mu1nu1"``: Darby et al. tensor reduction, linear in species count.
    - ``"mu2"``: Element-agnostic, 252 dims regardless of species count.
    - ``"mu2_z"``: mu2 with atomic-number species weighting.
    - ``"crossover"``: Within-species only, linear in species count.

    Two chemistry variants via the ``chemistry`` flag:

    - ``chemistry=False`` (geometry-only): all atoms mapped to dummy "X".
    - ``chemistry=True`` (full): each species included separately.

    Blocks returned:
        soap  : 1-D SOAP power spectrum (averaged)
        total : same vector
    """

    name = "soap"

    def __init__(
        self,
        k: int = 40,
        rcut: float = DEFAULT_RCUT,
        nmax: int = DEFAULT_NMAX,
        lmax: int = DEFAULT_LMAX,
        sigma: float = DEFAULT_SIGMA,
        chemistry: bool = True,
        compression: str = "off",
        **_unused,
    ):
        self.k = k
        self.rcut = rcut
        self.nmax = nmax
        self.lmax = lmax
        self.sigma = sigma
        self.chemistry = chemistry
        self.compression = compression
        self._soap = None
        self._species_key = None
        self._path_species = None

    def prepare_path(self, s_end0, s_end1) -> None:
        if self.chemistry:
            self._path_species = sorted(
                {str(el) for el in s_end0.composition.elements}
                | {str(el) for el in s_end1.composition.elements}
            )

    def _ensure_soap(self, structure, forced_species=None):
        from dscribe.descriptors import SOAP
        from pymatgen.io.ase import AseAtomsAdaptor
        from ase import Atoms

        if self.chemistry:
            if forced_species is not None:
                species = sorted(forced_species)
            elif self._path_species is not None:
                species = self._path_species
            else:
                species = sorted(
                    {str(el) for el in structure.composition.elements}
                )
            atoms = AseAtomsAdaptor.get_atoms(structure)
        else:
            species = ["X"]
            atoms = Atoms(
                symbols=["X"] * len(structure),
                positions=structure.cart_coords,
                cell=structure.lattice.matrix,
                pbc=True,
            )

        if self.compression == "off":
            comp = None
        elif self.compression == "mu2_z":
            sw = _z_weighting(species)
            comp = {"mode": "mu2", "species_weighting": sw}
        else:
            comp = {"mode": self.compression}

        key = (tuple(species), self.compression)
        if self._soap is None or self._species_key != key:
            self._species_key = key
            kwargs = dict(
                species=species,
                r_cut=self.rcut,
                n_max=self.nmax,
                l_max=self.lmax,
                sigma=self.sigma,
                periodic=True,
                average="inner",
            )
            if comp is not None:
                kwargs["compression"] = comp
            self._soap = SOAP(**kwargs)
        return atoms

    def blocks(self, structure) -> dict[str, np.ndarray]:
        if has_fractional_occupancy(structure):
            s_disc = stochastic_discretize(
                structure, seed=structure_seed(structure)
            )
            return self._blocks_ordered(s_disc)
        return self._blocks_ordered(structure)

    def _blocks_ordered(self, structure) -> dict[str, np.ndarray]:
        atoms = self._ensure_soap(structure)
        vec = self._soap.create(atoms)
        vec = np.asarray(vec, dtype=np.float64).ravel()
        return {"soap": vec, "total": vec}


# ---------------------------------------------------------------------------
# Batch convenience functions (for KNN evaluation pipelines)
# ---------------------------------------------------------------------------

def _compute_soap_raw(
    structures,
    species,
    rcut,
    nmax,
    lmax,
    sigma,
    compression,
    n_jobs=-1,
):
    """Core SOAP batch computation with optional compression."""
    from dscribe.descriptors import SOAP
    from pymatgen.io.ase import AseAtomsAdaptor

    kwargs = dict(
        species=species,
        r_cut=rcut,
        n_max=nmax,
        l_max=lmax,
        sigma=sigma,
        periodic=True,
        average="inner",
    )
    if compression is not None:
        kwargs["compression"] = compression
    soap = SOAP(**kwargs)

    n = len(structures)
    n_feat = soap.get_number_of_features()
    features = np.full((n, n_feat), np.nan, dtype=np.float64)

    logger.info(f"SOAP features: {n_feat:,} dims (compression={compression})")

    ase_atoms = []
    valid = np.zeros(n, dtype=bool)
    for i, s in enumerate(structures):
        try:
            ase_atoms.append(AseAtomsAdaptor.get_atoms(s))
            valid[i] = True
        except Exception as e:
            logger.warning(f"Failed to convert structure {i} to ASE atoms: {e}")
            ase_atoms.append(None)

    valid_atoms = [a for a in ase_atoms if a is not None]
    if valid_atoms:
        try:
            computed = soap.create(valid_atoms, n_jobs=n_jobs)
        except Exception as e:
            logger.error(f"SOAP batch computation failed: {e}")
            computed = None
        if computed is not None:
            vi = 0
            for i in range(n):
                if valid[i]:
                    features[i] = computed[vi]
                    vi += 1

    n_failed = n - int(valid.sum())
    if n_failed:
        logger.warning(
            f"SOAP failed for {n_failed}/{n} structures (rows left as NaN)"
        )

    return features


def compute_soap_average_features(
    structures,
    rcut=DEFAULT_RCUT,
    nmax=DEFAULT_NMAX,
    lmax=DEFAULT_LMAX,
    sigma=DEFAULT_SIGMA,
    n_jobs=-1,
):
    """Full SOAP (no compression). For small species sets only."""
    species = sorted(
        {str(el) for s in structures for el in s.composition.elements}
    )
    return _compute_soap_raw(
        structures, species, rcut, nmax, lmax, sigma,
        compression=None, n_jobs=n_jobs,
    )


def compute_soap_mu1nu1_pca_features(
    structures,
    rcut=DEFAULT_RCUT,
    nmax=DEFAULT_NMAX,
    lmax=DEFAULT_LMAX,
    sigma=DEFAULT_SIGMA,
    pca_dim=DEFAULT_PCA_DIM,
    n_jobs=-1,
):
    """SOAP mu1nu1 (Darby et al.) + PCA compression to pca_dim."""
    from sklearn.decomposition import PCA

    species = sorted(
        {str(el) for s in structures for el in s.composition.elements}
    )
    raw = _compute_soap_raw(
        structures, species, rcut, nmax, lmax, sigma,
        compression={"mode": "mu1nu1"}, n_jobs=n_jobs,
    )
    raw = np.nan_to_num(raw, nan=0.0)
    n_components = min(pca_dim, raw.shape[0], raw.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    reduced = pca.fit_transform(raw)
    logger.info(
        f"SOAP mu1nu1 PCA: {raw.shape[1]:,} -> {n_components} dims "
        f"(explained var: {pca.explained_variance_ratio_.sum():.3f})"
    )
    return reduced


def compute_soap_mu2_z_features(
    structures,
    rcut=DEFAULT_RCUT,
    nmax=DEFAULT_NMAX,
    lmax=DEFAULT_LMAX,
    sigma=DEFAULT_SIGMA,
    n_jobs=-1,
):
    """SOAP mu2 (element-agnostic, 252 dims) with atomic-number weighting."""
    species = sorted(
        {str(el) for s in structures for el in s.composition.elements}
    )
    species_weighting = _z_weighting(species)
    return _compute_soap_raw(
        structures, species, rcut, nmax, lmax, sigma,
        compression={"mode": "mu2", "species_weighting": species_weighting},
        n_jobs=n_jobs,
    )
