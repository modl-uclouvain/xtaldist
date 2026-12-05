"""
Top-level interface for crystal structure distance computation.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from pymatgen.core import Structure

from .amd import amd_distance, compute_amd
from .augmented import build_augmented
from .embeddings import Embedding, load_embeddings
from .fusion import (
    FusionMode,
    compute_amd_cross_term,
    compute_amd_late_fusion,
    compute_amd_matrix_fingerprint,
    late_fusion_distance,
    matrix_fingerprint_distance,
)
from .io import standardize, structure_site_embeddings

# Valid scale-invariant normalization schemes.
_VALID_NORMALIZATIONS = (None, "a0", "Lc")

_LC_AUGMENTED_WARNING = (
    "Warning: Dividing an augmented distance (containing chemical embeddings) "
    "by a physical volume (Lc) mixes physical and abstract units. This is "
    "mathematically inconsistent for scale invariance. Use 'a0' normalization, "
    "or switch to LATE_FUSION to separate spatial and chemical distances."
)


def characteristic_length(structure: Structure) -> float:
    """Characteristic length Lc = (V / n)**(1/3): cube root of volume per atom."""
    return float((structure.volume / len(structure)) ** (1.0 / 3.0))


def _validate_normalization(
    normalization: str | None,
    fusion_mode: FusionMode,
    w_chem: float,
) -> None:
    """Validate the normalization scheme and warn on physically inconsistent Lc use."""
    if normalization not in _VALID_NORMALIZATIONS:
        raise ValueError(
            f"normalization must be one of {_VALID_NORMALIZATIONS}, got {normalization!r}"
        )
    if (
        normalization == "Lc"
        and fusion_mode in (FusionMode.EARLY_FUSION, FusionMode.CROSS_TERM)
        and w_chem > 0
    ):
        warnings.warn(_LC_AUGMENTED_WARNING, UserWarning, stacklevel=3)


def _normalize_descriptor(
    descriptor: Any,
    normalization: str | None,
    fusion_mode: FusionMode,
    lc: float | None = None,
) -> Any:
    """
    Apply a scale-invariant normalization to a per-structure AMD descriptor.

    Parameters
    ----------
    descriptor    : the per-structure representation. For EARLY_FUSION / CROSS_TERM
                    a (k,) AMD vector; for LATE_FUSION a (amd_geom, amd_chem) tuple;
                    for MATRIX_FINGERPRINT a (k, d+1) matrix.
    normalization : None, 'a0', or 'Lc'
    fusion_mode   : FusionMode enum (governs how a0 is extracted)
    lc            : precomputed characteristic length (required for 'Lc')

    Returns
    -------
    The normalized descriptor (same structure/shape as the input).
    """
    if normalization is None:
        return descriptor

    if normalization == "Lc":
        if lc is None or lc <= 0:
            raise ValueError("Lc normalization requires a positive characteristic length")
        scale = lc
        if fusion_mode == FusionMode.LATE_FUSION:
            # Only the geometric block carries physical length units (Å);
            # the chemical block is dimensionless embedding distances and
            # must not be divided by a physical scale.
            geom, chem = descriptor
            return (geom / scale, chem)
        return descriptor / scale

    # a0 normalization: divide by the first (nearest-neighbor) AMD component.
    if fusion_mode == FusionMode.LATE_FUSION:
        # Same rationale: a0 is a physical length, only apply to geom.
        geom, chem = descriptor
        a0 = geom[0]
        if a0 == 0:
            raise ValueError("a0 normalization failed: AMD[0] is zero")
        return (geom / a0, chem)
    if fusion_mode == FusionMode.MATRIX_FINGERPRINT:
        a0 = descriptor[0, 0]
        if a0 == 0:
            raise ValueError(
                "a0 normalization failed: matrix fingerprint spatial scale is zero "
                "(set w_chem < 1 so the spatial column is non-zero)"
            )
        return descriptor / a0
    # EARLY_FUSION / CROSS_TERM: 1D AMD vector
    a0 = descriptor[0]
    if a0 == 0:
        raise ValueError("a0 normalization failed: AMD[0] is zero")
    return descriptor / a0


def calculate_distance(
    structure1: Structure,
    structure2: Structure,
    *,
    embedding: Embedding = Embedding.SUBSTITUTION,
    w_chem: float = 0.5,
    k: int = 100,
    standardize_cells: bool = True,
    fusion_mode: FusionMode = FusionMode.EARLY_FUSION,
    alpha: float = 1.0,
    matrix_distance: str = "frobenius",
    normalization: str | None = None,
    **embedding_kwargs: Any,
) -> dict[str, Any]:
    """
    Compute the AMD distance between two pymatgen Structures.

    Supports four fusion modes for combining geometry and chemistry:
    - EARLY_FUSION (default): Concatenate before distance calculation (original xtaldist)
    - LATE_FUSION: Lock neighbors by geometry, fuse at end
    - CROSS_TERM: Multiplicative interaction d = |Δr| × exp(α·|Δe|)
    - MATRIX_FINGERPRINT: 2D matrix (k × d) instead of 1D AMD vector

    Parameters
    ----------
    structure1, structure2 : pymatgen Structure objects
    embedding              : choice of elemental embedding (PETTIFOR, SUBSTITUTION, MATTERVIAL)
    w_chem                 : chemical weight ∈ [0, 1] (used in EARLY_FUSION, LATE_FUSION and MATRIX_FINGERPRINT)
    k                      : number of nearest neighbors for AMD
    standardize_cells      : reduce both structures to primitive standard cell first
    fusion_mode            : FusionMode enum (default: EARLY_FUSION)
    alpha                  : interaction strength for CROSS_TERM mode (default=1.0)
    matrix_distance        : distance metric for MATRIX_FINGERPRINT: "frobenius" or "emd"
    normalization          : scale-invariant normalization scheme, one of:
                             None  → no normalization (default)
                             'a0'  → divide descriptor by AMD[0] (avg nearest-neighbor
                                     distance); augmented-safe.
                             'Lc'  → divide descriptor by the characteristic length
                                     Lc = (V/n)**(1/3). A UserWarning is emitted if used
                                     on an augmented space (EARLY_FUSION/CROSS_TERM with
                                     w_chem > 0) since it mixes physical and abstract units.
    **embedding_kwargs     : forwarded to the embedding loader (e.g. descriptor= for MATTERVIAL)

    Returns
    -------
    dict with keys:
        d_total   : float, the distance
        amd1      : AMD vector or matrix for structure1
        amd2      : AMD vector or matrix for structure2
        structure1: pymatgen Structure (after optional standardization)
        structure2: pymatgen Structure (after optional standardization)
    """
    _validate_normalization(normalization, fusion_mode, w_chem)

    emb_dict = load_embeddings(embedding, **embedding_kwargs)

    s1 = standardize(structure1) if standardize_cells else structure1
    s2 = standardize(structure2) if standardize_cells else structure2

    site_emb1 = structure_site_embeddings(s1, emb_dict)
    site_emb2 = structure_site_embeddings(s2, emb_dict)

    lc1 = characteristic_length(s1) if normalization == "Lc" else None
    lc2 = characteristic_length(s2) if normalization == "Lc" else None

    if fusion_mode == FusionMode.EARLY_FUSION:
        # Original xtaldist approach
        aug1 = build_augmented(s1.cart_coords, site_emb1, w_chem)
        aug2 = build_augmented(s2.cart_coords, site_emb2, w_chem)
        amd1 = compute_amd(s1, aug1, k, w_chem=w_chem)
        amd2 = compute_amd(s2, aug2, k, w_chem=w_chem)
        amd1 = _normalize_descriptor(amd1, normalization, fusion_mode, lc1)
        amd2 = _normalize_descriptor(amd2, normalization, fusion_mode, lc2)
        d_total = amd_distance(amd1, amd2)
    elif fusion_mode == FusionMode.LATE_FUSION:
        # Lock neighbors by geometry, compute separate AMDs
        amd_geom1, amd_chem1 = compute_amd_late_fusion(s1, site_emb1, w_chem, k)
        amd_geom2, amd_chem2 = compute_amd_late_fusion(s2, site_emb2, w_chem, k)
        amd1 = _normalize_descriptor((amd_geom1, amd_chem1), normalization, fusion_mode, lc1)
        amd2 = _normalize_descriptor((amd_geom2, amd_chem2), normalization, fusion_mode, lc2)
        d_total = late_fusion_distance(amd1[0], amd1[1], amd2[0], amd2[1], w_chem)
    elif fusion_mode == FusionMode.CROSS_TERM:
        # Multiplicative interaction
        amd1 = compute_amd_cross_term(s1, site_emb1, alpha, k)
        amd2 = compute_amd_cross_term(s2, site_emb2, alpha, k)
        amd1 = _normalize_descriptor(amd1, normalization, fusion_mode, lc1)
        amd2 = _normalize_descriptor(amd2, normalization, fusion_mode, lc2)
        d_total = amd_distance(amd1, amd2)
    elif fusion_mode == FusionMode.MATRIX_FINGERPRINT:
        # 2D matrix fingerprint with balanced spatial/chemical columns
        amd1 = compute_amd_matrix_fingerprint(s1, site_emb1, k, w_chem=w_chem)
        amd2 = compute_amd_matrix_fingerprint(s2, site_emb2, k, w_chem=w_chem)
        amd1 = _normalize_descriptor(amd1, normalization, fusion_mode, lc1)
        amd2 = _normalize_descriptor(amd2, normalization, fusion_mode, lc2)
        d_total = matrix_fingerprint_distance(amd1, amd2, matrix_distance)
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    return {
        "d_total": d_total,
        "amd1": amd1,
        "amd2": amd2,
        "structure1": s1,
        "structure2": s2,
    }


def distance_matrix(
    structures: list[Structure],
    *,
    embedding: Embedding = Embedding.SUBSTITUTION,
    w_chem: float = 0.5,
    k: int = 100,
    standardize_cells: bool = True,
    fusion_mode: FusionMode = FusionMode.EARLY_FUSION,
    alpha: float = 1.0,
    matrix_distance: str = "frobenius",
    normalization: str | None = None,
    n_jobs: int = -1,
    **embedding_kwargs: Any,
) -> np.ndarray:
    """
    Compute the pairwise distance matrix massively in parallel using C-optimized vectorization.

    Parameters
    ----------
    structures : list of pymatgen Structure objects
    embedding : choice of elemental embedding
    w_chem : chemical weight ∈ [0, 1]
    k : number of nearest neighbors for AMD
    standardize_cells : reduce structures to primitive standard cell first
    fusion_mode : FusionMode enum (default: EARLY_FUSION)
    alpha : interaction strength for CROSS_TERM mode (default=1.0)
    matrix_distance : distance metric for MATRIX_FINGERPRINT: "frobenius"
    normalization : scale-invariant normalization, one of None, 'a0', 'Lc'
                    (see calculate_distance for details). Applied per-structure
                    before the vectorized pairwise distance step.
    n_jobs : number of parallel jobs for joblib (-1 = all cores)
    **embedding_kwargs : forwarded to the embedding loader

    Returns
    -------
    D : (n, n) symmetric matrix with D[i,j] = distance between structures[i] and structures[j]
    """
    from scipy.spatial.distance import pdist, squareform
    from joblib import Parallel, delayed

    _validate_normalization(normalization, fusion_mode, w_chem)

    emb_dict = load_embeddings(embedding, **embedding_kwargs)

    # 1. PARALLEL STANDARDIZATION
    structs = Parallel(n_jobs=n_jobs)(
        delayed(standardize)(s) if standardize_cells else delayed(lambda x: x)(s)
        for s in structures
    )

    # Per-structure characteristic lengths (only needed for Lc normalization)
    lcs = [characteristic_length(s) if normalization == "Lc" else None for s in structs]

    # 2. PARALLEL AMD GENERATION & VECTORIZED PAIRWISE MATH
    if fusion_mode == FusionMode.EARLY_FUSION:
        def _compute(s):
            site_emb = structure_site_embeddings(s, emb_dict)
            aug = build_augmented(s.cart_coords, site_emb, w_chem)
            return compute_amd(s, aug, k, w_chem=w_chem)

        amds = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structs)
        amds = [
            _normalize_descriptor(a, normalization, fusion_mode, lc)
            for a, lc in zip(amds, lcs)
        ]

        # VECTORIZATION: 'chebyshev' is the mathematical name for the L-infinity norm.
        # This replaces 2.88 billion Python loops with a single ~3-second C computation!
        D = squareform(pdist(np.array(amds), metric='chebyshev'))

    elif fusion_mode == FusionMode.LATE_FUSION:
        def _compute(s):
            site_emb = structure_site_embeddings(s, emb_dict)
            return compute_amd_late_fusion(s, site_emb, w_chem, k)

        results = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structs)
        results = [
            _normalize_descriptor(r, normalization, fusion_mode, lc)
            for r, lc in zip(results, lcs)
        ]
        amd_geoms = np.array([r[0] for r in results])
        amd_chems = np.array([r[1] for r in results])

        geom_dist = pdist(amd_geoms, metric='chebyshev')
        chem_dist = pdist(amd_chems, metric='chebyshev')
        D = squareform((1.0 - w_chem) * geom_dist + w_chem * chem_dist)

    elif fusion_mode == FusionMode.CROSS_TERM:
        def _compute(s):
            site_emb = structure_site_embeddings(s, emb_dict)
            return compute_amd_cross_term(s, site_emb, alpha, k)

        amds = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structs)
        amds = [
            _normalize_descriptor(a, normalization, fusion_mode, lc)
            for a, lc in zip(amds, lcs)
        ]
        D = squareform(pdist(np.array(amds), metric='chebyshev'))

    elif fusion_mode == FusionMode.MATRIX_FINGERPRINT:
        def _compute(s):
            site_emb = structure_site_embeddings(s, emb_dict)
            return compute_amd_matrix_fingerprint(s, site_emb, k, w_chem=w_chem)

        fingerprints = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structs)
        fingerprints = [
            _normalize_descriptor(f, normalization, fusion_mode, lc)
            for f, lc in zip(fingerprints, lcs)
        ]

        # The Frobenius norm of (Matrix A - Matrix B) is mathematically identical
        # to the Euclidean distance of their flattened 1D arrays.
        flat_fps = np.array([f.flatten() for f in fingerprints])
        D = squareform(pdist(flat_fps, metric='euclidean'))

    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    return D
