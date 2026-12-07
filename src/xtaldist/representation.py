"""
The representation R of a periodic crystal.

R is a compact, isometry-invariant, supercell-safe descriptor built from the
Average Minimum Distance, organised as a *scale/shape split* of both the crystal
and its lattice:

    R = ( scale_crystal,  AMD_crystal(k)/scale_crystal,
          scale_lattice,  AMD_lattice(k_lat)/scale_lattice )

where the scale can be chosen in two ways:

  * ``normalization="a0"`` (default, legacy ``xtaldist_inv_gm`` behavior):
      scale_crystal = AMD(1)   (average nearest-neighbour distance, geometric)
      scale_lattice = AMD_lat(1) (shortest primitive-lattice vector)

  * ``normalization="Lc"`` (characteristic length, as defined in ``xtaldist``):
      scale_crystal = (V / n)^(1/3)
      scale_lattice = (V_primitive / 1)^(1/3)

Both lattice quantities are computed on the *primitive* lattice, recovered by
linear algebra (no symmetry library), so the whole representation is
supercell-safe.

The element species (composition) are carried alongside R as side information;
``d_hkl`` (the reciprocal dual of the lattice AMD) is retained as interpretive
metadata only and is not part of the R vector.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional
import warnings

import numpy as np
from pymatgen.core import Structure

from .amd import compute_amd
from .augmented import build_augmented, knearest_augmented
from .core import characteristic_length
from .embeddings import Embedding, load_embeddings
from .fusion import compute_amd_late_fusion
from .gaussian import DEFAULT_SIGMAS, compute_gaussian_block
from .io import structure_site_embeddings
from .lattice import (
    d_hkl_from_reciprocal_amd,
    lattice_amd,
    lattice_amd_primitive,
    primitive_lattice,
    reciprocal_amd,
    reduce_to_primitive,
)

__all__ = [
    "RepFormat",
    "CrystalRep",
    "CrystalRepLateFusion",
    "structure_to_rep",
    "structure_to_rep_late_fusion",
    "structure_to_rext",
    "representation_vector",
    "build_rep_from_amds",
    "CompositionEncoder",
    "DEFAULT_SIGMAS",
]


class RepFormat(Enum):
    """Representation format for R vector construction."""
    LATE_FUSION_SPATIAL_ORDER = "late_fusion_spatial_order"  # [Lc_geo, AMD_geo/Lc_geo, chem_embedding_dists (spatial order), Lc_lat, AMD_lat/Lc_lat]
    LATE_FUSION_CHEM_SORTED = "late_fusion_chem_sorted"  # [Lc_geo, AMD_geo/Lc_geo, chem_embedding_dists (sorted by embedding distance), Lc_lat, AMD_lat/Lc_lat]
    LATE_FUSION_FIXED_CELL = "late_fusion_fixed_cell"  # [Lc_geo, AMD_geo/Lc_geo, chem_embedding_dists (fixed-cell, geometry-invariant), Lc_lat, AMD_lat/Lc_lat]
    LATE_FUSION = "late_fusion"  # Legacy: same as LATE_FUSION_SPATIAL_ORDER
    EARLY_FUSION = "early_fusion"  # Old: [a0, AMD_crystal/a0, a0_lat, AMD_lat/a0_lat]


@dataclass
class CrystalRep:
    """The representation R of a periodic crystal (scale/shape split).

    Fields entering the R vector (AMD_lat is the AMD of the recovered
    *primitive* lattice, not of the input cell):
        a0            : float       -- crystal scale (a0 = AMD(1) when
                                        normalization="a0", or Lc when
                                        normalization="Lc")
        crystal_shape : (k,) array  -- AMD_crystal(k) / a0
        a0_lat        : float       -- primitive-lattice scale (a0_lat =
                                        AMD_lat(1) when normalization="a0",
                                        or Lc_lat when normalization="Lc")
        lattice_shape : (k,) array  -- AMD_lat(k) / a0_lat (primitive lattice)

    Side information / metadata (not part of the R vector):
        species       : list[str]   -- element symbols (composition)
        w_chem        : float       -- chemical weight used for the crystal shape
        d_hkl         : (m,) array  -- lattice-plane spacings (reciprocal dual
                                       of the lattice AMD); interpretive metadata
        normalization : str         -- "a0" or "Lc"
    """
    a0: float
    crystal_shape: np.ndarray
    a0_lat: float
    lattice_shape: np.ndarray
    species: list

    w_chem: float = 0.0
    d_hkl: Optional[np.ndarray] = field(default=None)
    normalization: str = "a0"

    # -- the R vector --------------------------------------------------

    def vector(self) -> np.ndarray:
        """The flat representation vector R = [a0, crystal_shape, a0_lat,
        lattice_shape] of length ``k + k_lat + 2``."""
        return np.concatenate([
            np.array([self.a0], float),
            np.asarray(self.crystal_shape, float),
            np.array([self.a0_lat], float),
            np.asarray(self.lattice_shape, float),
        ])

    # -- serialisation -------------------------------------------------

    def to_dict(self) -> dict:
        d = asdict(self)
        for key, val in d.items():
            if isinstance(val, np.ndarray):
                d[key] = val.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CrystalRep":
        kw = dict(d)
        for key in ("crystal_shape", "lattice_shape", "d_hkl"):
            if kw.get(key) is not None:
                kw[key] = np.asarray(kw[key], float)
        return cls(**kw)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_json(cls, s: str) -> "CrystalRep":
        return cls.from_dict(json.loads(s))


@dataclass
class CrystalRepLateFusion:
    """Late-fusion representation R with separate geometric and chemical components.

    Fields entering the R vector:
        lc_geo        : float       -- characteristic length for geometric AMD
        geo_shape     : (k,) array  -- AMD_geo(k) / lc_geo (purely geometric)
        chem_embedding_dists : (k,) array -- chemical embedding distances for spatially
                                          nearest neighbors (no normalization)
        lc_lat        : float       -- characteristic length for lattice AMD
        lat_shape     : (k_lat,) array -- AMD_lat(k_lat) / lc_lat (primitive lattice)
        composition_descriptor : (D,) array -- weighted sum of elemental embeddings
                                             (default 832-D MatterVial)

    Side information / metadata (not part of the R vector):
        species       : list[str]   -- element symbols (composition)
        d_hkl         : (m,) array  -- lattice-plane spacings (reciprocal dual
                                       of the lattice AMD); interpretive metadata
    """
    lc_geo: float
    geo_shape: np.ndarray
    chem_embedding_dists: np.ndarray
    lc_lat: float
    lat_shape: np.ndarray
    species: list
    composition_descriptor: np.ndarray
    gaussian_descriptors: np.ndarray = field(default_factory=lambda: np.array([]))

    d_hkl: Optional[np.ndarray] = field(default=None)

    def vector(self) -> np.ndarray:
        """The flat representation vector R = [lc_geo, geo_shape, chem_embedding_dists, lc_lat,
        lat_shape, composition_descriptor, gaussian_descriptors].

        Length is ``2k + k_lat + 2 + D + G`` where D is the composition embedding
        dimension and G is ``len(sigmas) * d_emb`` (5 for 1-D Pettifor embeddings)."""
        parts = [
            np.array([self.lc_geo], float),
            np.asarray(self.geo_shape, float),
            np.asarray(self.chem_embedding_dists, float),
            np.array([self.lc_lat], float),
            np.asarray(self.lat_shape, float),
            np.asarray(self.composition_descriptor, float),
        ]
        gauss = np.asarray(self.gaussian_descriptors, float)
        if gauss.size > 0:
            parts.append(gauss)
        return np.concatenate(parts)

    # -- serialisation -------------------------------------------------

    def to_dict(self) -> dict:
        d = asdict(self)
        for key, val in d.items():
            if isinstance(val, np.ndarray):
                d[key] = val.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CrystalRepLateFusion":
        kw = dict(d)
        for key in ("geo_shape", "chem_embedding_dists", "lat_shape", "d_hkl", "composition_descriptor", "gaussian_descriptors"):
            if kw.get(key) is not None:
                kw[key] = np.asarray(kw[key], float)
        return cls(**kw)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_json(cls, s: str) -> "CrystalRepLateFusion":
        return cls.from_dict(json.loads(s))


class CompositionEncoder:
    """Encoder for composition descriptors from element embeddings.

    Computes a composition descriptor as a weighted sum of elemental embeddings,
    where the weights are the stoichiometric counts of each element in the structure.

    Parameters
    ----------
    embedding : Embedding
        The elemental embedding to use (default: MATTERVIAL 832-D).
    **embedding_kwargs : dict
        Additional arguments forwarded to load_embeddings.

    Example
    -------
    >>> encoder = CompositionEncoder(embedding=Embedding.MATTERVIAL)
    >>> comp_desc = encoder(structure)  # shape: (832,)
    """

    def __init__(self, embedding: Embedding = Embedding.MATTERVIAL, **embedding_kwargs: Any):
        self.embedding = embedding
        self.embedding_kwargs = embedding_kwargs
        self._emb_dict = None

    def _load_embeddings(self) -> dict:
        """Lazy load the element embeddings."""
        if self._emb_dict is None:
            self._emb_dict = load_embeddings(self.embedding, **self.embedding_kwargs)
        return self._emb_dict

    def __call__(self, structure: Structure) -> np.ndarray:
        """Compute the composition descriptor for a structure.

        Parameters
        ----------
        structure : pymatgen Structure
            Input crystal structure.

        Returns
        -------
        composition_descriptor : np.ndarray
            Weighted sum of elemental embeddings, shape (D,) where D is the
            embedding dimension (e.g., 832 for MatterVial).
        """
        emb_dict = self._load_embeddings()
        composition_descriptor = np.zeros(next(iter(emb_dict.values())).shape)

        for site in structure:
            for element, occ in site.species.items():
                element_symbol = element.symbol
                if element_symbol in emb_dict:
                    composition_descriptor += emb_dict[element_symbol] * float(occ)

        return composition_descriptor


def _validate_normalization(normalization: str) -> None:
    if normalization not in ("a0", "Lc"):
        raise ValueError(f"normalization must be 'a0' or 'Lc', got {normalization!r}")


def _lattice_characteristic_length(cell: np.ndarray) -> float:
    """Characteristic length of a primitive lattice cell: (V / 1)^(1/3)."""
    return float(abs(np.linalg.det(np.asarray(cell, float))) ** (1.0 / 3.0))


def _compute_amd_chem_sorted(
    structure: Structure,
    site_emb: np.ndarray,
    k: int,
) -> np.ndarray:
    """Compute chemical AMD sorted by embedding distance (not spatial order).

    For each site, find the k nearest periodic neighbors by embedding distance
    only, then average the embedding distances across all sites for each rank.
    This means the chemical AMD is sorted by chemistry, not by geometry.

    Parameters
    ----------
    structure : pymatgen Structure
    site_emb  : (m, d) site embedding vectors
    k         : number of neighbors

    Returns
    -------
    amd_chem : (k,) chemical AMD vector sorted by embedding distance
    """
    # w_chem=1.0 means the augmented space is purely chemical
    aug_chem = build_augmented(structure.cart_coords, site_emb, 1.0)
    chem_dists = knearest_augmented(structure, aug_chem, k, w_chem=1.0)
    return chem_dists.mean(axis=0)


def _chem_amd_fixed_cell(
    structure: Structure,
    site_emb: np.ndarray,
    k: int,
) -> np.ndarray:
    """Geometry-invariant chemical AMD for fixed-composition paths.

    The chemical AMD is computed using only the atoms *within the given cell*
    (no periodic images), making it invariant to lattice strain and atomic
    displacement for fixed-composition structures.  When ``k`` exceeds the
    number of intra-cell neighbours (``m - 1``), the sorted distance list is
    repeated to length ``k`` — this is the natural invariant extension because
    all periodic copies of the same species pair have the same embedding
    distance.

    Use cases:
    - E9/E10 (geometry-only paths): guarantees ``delta_chem = 0``.
    - E11 (chemistry paths): the block still responds to species changes but
      is free of geometric cross-talk.

    Parameters
    ----------
    structure : pymatgen Structure
    site_emb  : (m, d) site embedding vectors
    k         : number of neighbours (output length)

    Returns
    -------
    amd_chem : (k,) geometry-invariant chemical AMD vector
    """
    m = len(structure)
    n = m - 1
    if n <= 0:
        return np.zeros(k, dtype=float)
    rows = []
    for i in range(m):
        dists = [float(np.linalg.norm(site_emb[j] - site_emb[i]))
                 for j in range(m) if j != i]
        dists = sorted(dists)
        if k > n:
            repeats = (k // n) + 1
            dists = (dists * repeats)[:k]
        rows.append(dists[:k])
    return np.array(rows, dtype=float).mean(axis=0)


def structure_to_rep_late_fusion(
    structure: Structure,
    k: int = 100,
    *,
    embedding: Embedding = Embedding.PETTIFOR,
    embedding_composition: Embedding = Embedding.MATTERVIAL,
    k_lat: Optional[int] = None,
    with_metadata: bool = True,
    tol: float = 1e-4,
    chem_sort_mode: str = "off",
    chem_sort_by_embedding: bool = False,
    geo_multiplicity_average: bool = False,
    sigmas: Optional[list[float]] = None,
    embedding_composition_kwargs: dict | None = None,
    gaussian_embedding: Optional[Embedding] = Embedding.PETTIFOR,
    gaussian_embedding_kwargs: dict | None = None,
    **embedding_kwargs: Any,
) -> CrystalRepLateFusion:
    """Convert a pymatgen Structure to the late-fusion representation R.

    Parameters
    ----------
    structure      : pymatgen Structure
    k              : number of neighbours for the AMD shapes
    embedding      : elemental embedding used for chemical AMD and Gaussian block
    embedding_composition : elemental embedding used for composition descriptor
                          (default: MATTERVIAL 832-D)
    k_lat          : number of neighbours for the lattice AMD block (defaults to
                     ``k``). A larger ``k_lat`` carries more of the lattice length
                     spectrum, which helps lattice recovery (``recover_lattice``).
    with_metadata  : also compute the interpretive ``d_hkl`` metadata
    tol            : coincidence tolerance for the primitive-lattice recovery
    chem_sort_mode : "off" (default, spatial order), "unrestricted" (sort by
                     embedding distance over periodic images), or "fixed_cell"
                     (geometry-invariant, intra-cell only).  See
                     ``_chem_amd_fixed_cell`` for the invariance guarantee.
    chem_sort_by_embedding : deprecated alias for ``chem_sort_mode="unrestricted"``.
    geo_multiplicity_average : if True, compute the geometric AMD via
                            ``compute_amd_late_fusion`` with complete-shell
                            averaging of equidistant spatial neighbours
                            (removes a tie-break discontinuity at exact
                            degeneracy; see ``fusion.compute_amd_late_fusion``
                            docstring). Default False preserves the original
                            ``compute_amd``/``knearest_augmented`` behaviour.
    sigmas         : Gaussian width parameters for antistructure descriptors.
                     If None (default), uses ``DEFAULT_SIGMAS`` = [0.25, 0.5, 1.0, 2.0, 4.0].
                     Pass an empty list to skip Gaussian descriptor computation.
    embedding_composition_kwargs : dict, optional
                         Keyword arguments for the composition embedding loader
                         (e.g. {"nmf_dim": 30} for MATTERVIAL_NMF). If None,
                         ``embedding_kwargs`` is used for both.
    gaussian_embedding : Embedding, optional
                         Elemental embedding for the Gaussian antistructure
                         block.  Defaults to the 1-D modified-Pettifor scale
                         (Eq. gaussian of the paper).  Pass None to reuse
                         ``embedding`` (the AMD_chem embedding) instead.
    gaussian_embedding_kwargs : dict, optional
                         Keyword arguments for the Gaussian embedding loader.
                         If None, an empty dict is used.
    **embedding_kwargs : forwarded to the AMD embedding loader

    Notes
    -----
    The lattice blocks are built on the *primitive* lattice (recovered from the
    given cell by linear algebra), so the representation is supercell-safe.

    The Gaussian block uses ``a0`` (geometric AMD_1, the mean
    nearest-neighbour distance) as the kernel length scale, as in Eq. gaussian.
    """
    # --- backward compatibility: chem_sort_by_embedding ---
    if chem_sort_by_embedding and chem_sort_mode == "off":
        warnings.warn(
            "chem_sort_by_embedding is deprecated; use "
            "chem_sort_mode='unrestricted' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        chem_sort_mode = "unrestricted"
    if chem_sort_mode not in ("off", "unrestricted", "fixed_cell"):
        raise ValueError(
            f"chem_sort_mode must be 'off', 'unrestricted', or 'fixed_cell', "
            f"got {chem_sort_mode!r}")

    if k_lat is None:
        k_lat = k
    cell = np.array(structure.lattice.matrix)
    frac = np.mod(np.array(structure.frac_coords), 1.0)
    species = [site.specie.symbol if len(site.species) == 1 else
               str(max(site.species, key=site.species.get)) for site in structure]

    # ── Reduce to primitive cell for supercell-safety ──────────────
    # All blocks (crystal AMD, chemical AMD, lattice AMD, composition,
    # Gaussian) are computed on the primitive cell so the representation
    # is exactly supercell-invariant by construction.
    work_structure = structure
    work_site_emb = None
    prim = cell
    try:
        prim_frac, prim_cell_arr, prim_species_list, _ = (
            reduce_to_primitive(cell, frac, species, tol=tol))
        from pymatgen.core import Lattice as PmgLattice
        work_structure = Structure(
            PmgLattice(prim_cell_arr), prim_species_list, prim_frac,
            coords_are_cartesian=False)
        prim = prim_cell_arr
    except Exception:
        # Fallback: try pymatgen's SpacegroupAnalyzer
        try:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            sga = SpacegroupAnalyzer(structure, symprec=tol)
            work_structure = sga.get_primitive_standard_structure()
            prim = np.array(work_structure.lattice.matrix)
        except Exception:
            # Both methods failed: use the original structure
            work_structure = structure
            prim = cell

    emb_dict = load_embeddings(embedding, **embedding_kwargs)
    site_emb = structure_site_embeddings(work_structure, emb_dict)

    if geo_multiplicity_average:
        # Shell-completed + shell-averaged geometric AMD (opt-in; removes
        # tie-break discontinuity at exact spatial degeneracy).
        amd_geom, amd_chem_spatial = compute_amd_late_fusion(
            work_structure, site_emb, 0.0, k=k, geo_multiplicity_average=True,
        )
    else:
        # Pure geometric AMD (w_chem=0) -- legacy behaviour
        aug_geom = build_augmented(work_structure.cart_coords, site_emb, 0.0)
        amd_geom = compute_amd(work_structure, aug_geom, k, w_chem=0.0)
        amd_chem_spatial = None

    if chem_sort_mode == "fixed_cell":
        # Already on primitive cell; use it directly
        amd_chem = _chem_amd_fixed_cell(work_structure, site_emb, k)
    elif chem_sort_mode == "unrestricted":
        amd_chem = _compute_amd_chem_sorted(work_structure, site_emb, k)
    elif amd_chem_spatial is not None:
        amd_chem = amd_chem_spatial
    else:
        # Chemical AMD using spatial neighbor order (from fusion module)
        _, amd_chem = compute_amd_late_fusion(work_structure, site_emb, 0.0, k=k)

    # Characteristic lengths
    lc_geo = characteristic_length(work_structure)

    # Lattice AMD on the primitive cell
    amd_lat = lattice_amd(prim, k=k_lat)
    lc_lat = _lattice_characteristic_length(prim)

    # Composition descriptor (on primitive, no multiplicity normalization needed)
    comp_kwargs = embedding_composition_kwargs if embedding_composition_kwargs is not None else embedding_kwargs
    comp_encoder = CompositionEncoder(embedding=embedding_composition, **comp_kwargs)
    composition_descriptor = comp_encoder(work_structure)

    # Gaussian absolute-chemistry descriptors (antistructure discrimination)
    if sigmas is None:
        sigmas = DEFAULT_SIGMAS
    if len(sigmas) > 0:
        if gaussian_embedding is not None and gaussian_embedding is not embedding:
            gauss_emb_dict = load_embeddings(
                gaussian_embedding, **(gaussian_embedding_kwargs or {}))
            gauss_site_emb = structure_site_embeddings(work_structure, gauss_emb_dict)
        else:
            gauss_site_emb = site_emb
        gaussian_descriptors = compute_gaussian_block(
            work_structure, gauss_site_emb, float(amd_geom[0]), sigmas=sigmas)
    else:
        gaussian_descriptors = np.array([])

    rep = CrystalRepLateFusion(
        lc_geo=lc_geo,
        geo_shape=amd_geom / lc_geo,
        chem_embedding_dists=amd_chem,  # no normalization
        lc_lat=lc_lat,
        lat_shape=amd_lat / lc_lat,
        species=species,
        composition_descriptor=composition_descriptor,
        gaussian_descriptors=gaussian_descriptors,
    )

    if with_metadata:
        amd_rec = reciprocal_amd(prim, k=min(k, 50))
        rep.d_hkl = d_hkl_from_reciprocal_amd(amd_rec)

    return rep


def structure_to_rext(
    structure: Structure,
    k: int = 50,
    *,
    chem_sort_mode: str = "off",
    sigmas: Optional[list[float]] = None,
    with_gaussian: bool = True,
    with_metadata: bool = True,
    descriptor: str = "global_mean",
    tol: float = 1e-4,
) -> CrystalRepLateFusion:
    """The paper-tested extended representation R^ext ("Rext").

    This is a thin, fixed-configuration wrapper around
    :func:`structure_to_rep_late_fusion` that bakes in the exact
    configuration validated in the paper (paper_v3, Section "Extended
    representation") and used in the E5 completeness / E9-E11 linearity
    benchmarks:

    ============================ =========================================
    Block                        Paper-tested choice
    ============================ =========================================
    ``k`` (neighbours)           50 (the SI linearity tests used 40)
    ``AMD_chem``                 MatterVial PCA-15  (``MATTERVIAL_PCA``)
    composition ``c``            MatterVial NMF-30  (``MATTERVIAL_NMF``)
    Gaussian ``g_Pettifor``      modified Pettifor scale (1-D)
    ``descriptor`` (h5 key)      ``global_mean``
    ``geo_multiplicity_average`` True (shell-completed geometric AMD)
    ``chem_sort_mode``           ``"off"`` (spatially ordered)
    ============================ =========================================

    The Gaussian antistructure block uses the 1-D Pettifor scale while the
    ``AMD_chem`` block uses the 15-D PCA embedding; these are deliberately
    *different* embeddings, which is why this helper exists rather than a
    single ``embedding=`` default.

    Parameters
    ----------
    structure : pymatgen Structure
    k : int
        Number of neighbours, also the lattice-block size k_lat (50, as in
        the paper). Lattice recovery from fewer than 50 lengths is not unique
        for elongated cells (c/a of about 3 or more).
    chem_sort_mode : {"off", "unrestricted", "fixed_cell"}
        Neighbour ordering for ``AMD_chem``.  ``"off"`` (spatially ordered)
        is the paper default; ``"unrestricted"`` / ``"fixed_cell"`` are the
        chemically-sorted variants also evaluated in the linearity study.
    sigmas : list[float], optional
        Gaussian widths.  If None, uses ``DEFAULT_SIGMAS`` =
        [0.25, 0.5, 1.0, 2.0, 4.0] (the 5-sigma expansion).  The paper's
        recommended single-sigma config is ``sigmas=[1.0]``.
    with_gaussian : bool
        If False, omit the Gaussian antistructure block (matches the
        linearity benchmark, which isolates the geometric/chemical blocks
        by passing ``sigmas=[]``).
    with_metadata : bool
        Also compute the interpretive ``d_hkl`` metadata.
    descriptor : str
        h5 key for the MatterVial embeddings (``global_mean`` default).
    tol : float
        Tolerance for primitive-lattice recovery.

    Returns
    -------
    CrystalRepLateFusion
        The Rext representation; use ``.vector()`` for the flat vector or
        access individual blocks (``lc_geo``, ``geo_shape``,
        ``chem_embedding_dists``, ``lc_lat``, ``lat_shape``,
        ``composition_descriptor``, ``gaussian_descriptors``).

    Notes
    -----
    Calling ``structure_to_rep_late_fusion(structure)`` with no keyword
    arguments does **not** yield the paper Rext: its defaults are the
    1-D Pettifor embedding for ``AMD_chem`` and the full 832-D
    MatterVial embedding for the composition block.  Use this function
    (or pass the paper arguments explicitly) to reproduce the tested Rext.
    """
    if sigmas is None:
        sigmas = DEFAULT_SIGMAS if with_gaussian else []
    return structure_to_rep_late_fusion(
        structure,
        k=k,
        embedding=Embedding.MATTERVIAL_PCA,
        pca_dim=15,
        descriptor=descriptor,
        embedding_composition=Embedding.MATTERVIAL_NMF,
        embedding_composition_kwargs={"nmf_dim": 30, "descriptor": descriptor},
        gaussian_embedding=Embedding.PETTIFOR if with_gaussian else None,
        chem_sort_mode=chem_sort_mode,
        geo_multiplicity_average=True,
        sigmas=sigmas,
        with_metadata=with_metadata,
        tol=tol,
    )


def structure_to_rep(
    structure: Structure,
    k: int = 100,
    *,
    w_chem: float = 0.0,
    embedding: Embedding = Embedding.PETTIFOR,
    k_lat: Optional[int] = None,
    with_metadata: bool = True,
    tol: float = 1e-4,
    normalization: str = "a0",
    **embedding_kwargs: Any,
) -> CrystalRep:
    """Convert a pymatgen Structure to the representation R.

    Parameters
    ----------
    structure      : pymatgen Structure
    k              : number of neighbours for the AMD shapes
    w_chem         : chemical weight in [0, 1] for the crystal shape
                     (0 = purely geometric, the default; 1 = purely chemical)
    embedding      : elemental embedding used when w_chem > 0
    k_lat          : number of neighbours for the lattice AMD block (defaults to
                     ``k``). A larger ``k_lat`` carries more of the lattice length
                     spectrum, which helps lattice recovery (``recover_lattice``).
    with_metadata  : also compute the interpretive ``d_hkl`` metadata
    tol            : coincidence tolerance for the primitive-lattice recovery
    normalization  : "a0" (default, scale by AMD(1) and AMD_lat(1)) or "Lc"
                     (scale by the characteristic length of the crystal and the
                     primitive lattice).
    **embedding_kwargs : forwarded to the embedding loader

    Notes
    -----
    The lattice blocks are built on the *primitive* lattice (recovered from the
    given cell by linear algebra), so the representation is supercell-safe.
    """
    _validate_normalization(normalization)
    if k_lat is None:
        k_lat = k
    cell = np.array(structure.lattice.matrix)
    frac = np.mod(np.array(structure.frac_coords), 1.0)
    species = [site.specie.symbol if len(site.species) == 1 else
               str(max(site.species, key=site.species.get)) for site in structure]

    emb_dict = load_embeddings(embedding, **embedding_kwargs)
    site_emb = structure_site_embeddings(structure, emb_dict)

    # crystal scale a0 = AMD(1), purely geometric (w_chem=0) so it stays a length
    aug_geom = build_augmented(structure.cart_coords, site_emb, 0.0)
    a0 = float(compute_amd(structure, aug_geom, 1, w_chem=0.0)[0])

    # crystal shape AMD_lambda(k)/a0
    aug = build_augmented(structure.cart_coords, site_emb, w_chem)
    amd = compute_amd(structure, aug, k, w_chem=w_chem)

    # supercell-safe lattice AMD via primitive-lattice recovery
    try:
        prim = primitive_lattice(cell, frac, species, tol=tol)
    except Exception:
        prim = cell  # fall back to the given cell if recovery fails
    amd_lat = lattice_amd(prim, k=k_lat)
    a0_lat = float(amd_lat[0])

    # Choose scale according to normalization scheme
    if normalization == "a0":
        scale_crystal = a0
        scale_lattice = a0_lat
    else:  # normalization == "Lc"
        scale_crystal = characteristic_length(structure)
        scale_lattice = _lattice_characteristic_length(prim)

    rep = CrystalRep(
        a0=scale_crystal,
        crystal_shape=amd / scale_crystal,
        a0_lat=scale_lattice,
        lattice_shape=amd_lat / scale_lattice,
        species=species,
        w_chem=w_chem,
        normalization=normalization,
    )

    if with_metadata:
        amd_rec = reciprocal_amd(prim, k=min(k, 50))
        rep.d_hkl = d_hkl_from_reciprocal_amd(amd_rec)

    return rep


def representation_vector(
    structure: Structure,
    k: int = 100,
    *,
    w_chem: float = 0.0,
    embedding: Embedding = Embedding.PETTIFOR,
    embedding_composition: Embedding = Embedding.MATTERVIAL,
    k_lat: Optional[int] = None,
    normalization: str = "a0",
    format: RepFormat = RepFormat.LATE_FUSION_SPATIAL_ORDER,
    sigmas: Optional[list[float]] = None,
    **embedding_kwargs: Any,
) -> np.ndarray:
    """The flat representation vector R for a structure.

    Parameters
    ----------
    structure      : pymatgen Structure
    k              : number of neighbours for the AMD shapes
    w_chem         : chemical weight (deprecated, only used for EARLY_FUSION)
    embedding      : elemental embedding used for chemical AMD
    embedding_composition : elemental embedding used for composition descriptor
                          (default: MATTERVIAL 832-D)
    k_lat          : number of neighbours for the lattice AMD block
    normalization  : "a0" or "Lc" (only used for EARLY_FUSION)
    format         : RepFormat.LATE_FUSION_SPATIAL_ORDER (default),
                     RepFormat.LATE_FUSION_CHEM_SORTED,
                     RepFormat.LATE_FUSION_FIXED_CELL,
                     RepFormat.LATE_FUSION (legacy), or RepFormat.EARLY_FUSION
    sigmas         : Gaussian width parameters for antistructure descriptors
                     (only used for LATE_FUSION formats). If None, uses
                     ``DEFAULT_SIGMAS`` = [0.25, 0.5, 1.0, 2.0, 4.0].
                     Pass an empty list to skip Gaussian descriptor computation.
    **embedding_kwargs : forwarded to the embedding loader

    Returns
    -------
    R : flat representation vector
    """
    if format in (RepFormat.LATE_FUSION_SPATIAL_ORDER, RepFormat.LATE_FUSION,
                  RepFormat.LATE_FUSION_CHEM_SORTED, RepFormat.LATE_FUSION_FIXED_CELL):
        if w_chem != 0.0:
            warnings.warn(
                "w_chem is deprecated and ignored for LATE_FUSION formats. "
                "Geometric and chemical components are computed separately.",
                DeprecationWarning,
                stacklevel=2,
            )
        if format == RepFormat.LATE_FUSION_CHEM_SORTED:
            chem_sort_mode = "unrestricted"
        elif format == RepFormat.LATE_FUSION_FIXED_CELL:
            chem_sort_mode = "fixed_cell"
        else:
            chem_sort_mode = "off"
        return structure_to_rep_late_fusion(
            structure,
            k,
            embedding=embedding,
            embedding_composition=embedding_composition,
            k_lat=k_lat,
            with_metadata=False,
            chem_sort_mode=chem_sort_mode,
            sigmas=sigmas,
            **embedding_kwargs,
        ).vector()
    else:  # EARLY_FUSION
        return structure_to_rep(
            structure,
            k,
            w_chem=w_chem,
            embedding=embedding,
            k_lat=k_lat,
            with_metadata=False,
            normalization=normalization,
            **embedding_kwargs,
        ).vector()


def build_rep_from_amds(
    amd_geom: np.ndarray,
    amd_chem: np.ndarray,
    amd_lat: np.ndarray,
    *,
    w_chem: float = 0.0,
    normalization: str = "a0",
    lc: Optional[float] = None,
    lc_lat: Optional[float] = None,
) -> np.ndarray:
    """Build a flat representation vector R from precomputed AMD arrays.

    This is useful for code that already computes the geometric and chemical
    AMDs separately (e.g. via ``compute_amd_late_fusion``) and the lattice AMD.

    Parameters
    ----------
    amd_geom : (k,) geometric AMD vector
    amd_chem : (k,) chemical AMD vector
    amd_lat  : (k_lat,) lattice AMD vector
    w_chem   : chemical weight for combining ``amd_geom`` and ``amd_chem``
    normalization : "a0" (default) or "Lc"
    lc       : crystal characteristic length, required when normalization="Lc"
    lc_lat   : lattice characteristic length, required when normalization="Lc"

    Returns
    -------
    R : (k + k_lat + 2,) representation vector
    """
    _validate_normalization(normalization)
    amd_geom = np.asarray(amd_geom, dtype=float)
    amd_chem = np.asarray(amd_chem, dtype=float)
    amd_lat = np.asarray(amd_lat, dtype=float)

    augmented = (1.0 - w_chem) * amd_geom + w_chem * amd_chem

    if normalization == "a0":
        scale_crystal = float(amd_geom[0])
        scale_lattice = float(amd_lat[0])
    else:
        if lc is None or lc_lat is None:
            raise ValueError(
                "normalization='Lc' requires both lc and lc_lat"
            )
        scale_crystal = float(lc)
        scale_lattice = float(lc_lat)

    return np.concatenate([
        [scale_crystal],
        augmented / scale_crystal,
        [scale_lattice],
        amd_lat / scale_lattice,
    ])
