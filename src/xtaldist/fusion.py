"""
Fusion modes for combining chemical and geometrical information in crystal structure distance computation.

Three approaches beyond the default Early Fusion:
- Late Fusion: Lock neighbors by geometry, compute separate geometric and chemical AMD vectors
- Cross-Term Interaction: Multiplicative interaction d = |Δr| × exp(α·|Δe|)
- Matrix Fingerprint: 2D matrix (k × d) instead of 1D AMD vector
"""

import warnings
from enum import Enum
from typing import Literal

import numpy as np
from pymatgen.core import Structure

# Hard cap on the cross-term exponent to prevent overflow.
# exp(50) ≈ 5.18e21, which is already well beyond any plausible distance scale.
# Beyond this, `r` would explode and the periodic search would never converge.
_CROSS_TERM_MAX_EXPONENT = 50.0


class FusionMode(Enum):
    """Fusion mode for combining geometry and chemistry."""
    EARLY_FUSION = "early_fusion"  # Default: concatenate before distance (original xtaldist)
    LATE_FUSION = "late_fusion"  # Lock neighbors by geometry, fuse at end
    CROSS_TERM = "cross_term"  # Multiplicative interaction
    MATRIX_FINGERPRINT = "matrix_fingerprint"  # 2D matrix (k × d)


def _knearest_spatial(
    structure: Structure,
    k: int,
) -> tuple[np.ndarray, list[list[int]]]:
    """
    For each site find the k nearest periodic neighbors by spatial distance.

    Uses the same adaptive-radius strategy as knearest_augmented:
      - neighbours outside radius r have d_spatial > r, so they are strictly
        farther than any within-sphere neighbour.  We stop when the k-th
        spatial distance for every site is ≤ r.

    Returns
    -------
    spatial_dists : (m, k) sorted spatial distances
    neighbor_idx  : list of m lists, each of length k, containing unit-cell
                    indices of the k nearest periodic neighbours in spatial order
    """
    m = len(structure)
    r = 5.0

    for _ in range(12):
        all_neighbors = structure.get_all_neighbors(r)
        site_dists: list[list[float]] = []
        site_idx: list[list[int]] = []
        sufficient = True

        for i in range(m):
            nbrs = all_neighbors[i]
            if len(nbrs) < k:
                sufficient = False
                break

            # Sort by actual spatial distance (pymatgen may return in any order)
            nbrs_sorted = sorted(nbrs, key=lambda x: x.nn_distance)
            top_k = nbrs_sorted[:k]

            dists = [nbr.nn_distance for nbr in top_k]
            indices = [nbr.index for nbr in top_k]

            # Convergence: k-th distance must be inside the sphere
            if dists[-1] > r:
                sufficient = False
                break

            site_dists.append(dists)
            site_idx.append(indices)

        if sufficient:
            return np.array(site_dists, dtype=np.float64), site_idx

        r *= 1.5

    raise RuntimeError(
        f"Could not find {k} spatial neighbours within r={r:.1f} Å after 12 iterations"
    )


def _knearest_spatial_completed(
    structure: Structure,
    k: int,
    tol: float = 1e-3,
) -> tuple[list[np.ndarray], list[list[int]]]:
    """
    Like ``_knearest_spatial`` but returns, for each site, at least ``k``
    neighbours with the *trailing equidistant shell completed*.

    Rationale
    ---------
    In high-symmetry crystals many neighbours sit at exactly the same spatial
    distance.  If the ``k``-th neighbour falls inside such a degenerate shell,
    a hard cut at ``k`` selects an arbitrary subset of the shell's members.
    Two isometric structures can then keep chemically different atoms purely
    from tie-break order, making any per-site chemical descriptor ill-defined.

    Completing the last shell (returning every neighbour whose distance is
    within ``tol`` of the ``k``-th distance) lets callers average chemical
    distances over the *full* shell, restoring permutation invariance.

    Returns
    -------
    site_dists : list of m arrays (each length >= k), sorted spatial distances
    site_idx   : list of m lists (each length >= k), unit-cell neighbour indices
    """
    m = len(structure)
    r = 5.0

    for _ in range(14):
        all_neighbors = structure.get_all_neighbors(r)
        site_dists: list[np.ndarray] = []
        site_idx: list[list[int]] = []
        sufficient = True

        for i in range(m):
            nbrs = all_neighbors[i]
            if len(nbrs) < k:
                sufficient = False
                break

            nbrs_sorted = sorted(nbrs, key=lambda x: x.nn_distance)
            dists = [nbr.nn_distance for nbr in nbrs_sorted]
            indices = [nbr.index for nbr in nbrs_sorted]

            # k-th neighbour must be strictly inside the sphere
            if dists[k - 1] > r:
                sufficient = False
                break

            # Extend past k until the distance jumps beyond tol (shell boundary)
            cut = k
            while cut < len(dists) and (dists[cut] - dists[k - 1]) <= tol:
                cut += 1

            # If we ran out of neighbours while still inside the degenerate
            # shell, the shell is not complete within r -> grow the radius.
            if cut >= len(dists) and (dists[-1] - dists[k - 1]) <= tol:
                sufficient = False
                break

            site_dists.append(np.asarray(dists[:cut], dtype=np.float64))
            site_idx.append(indices[:cut])

        if sufficient:
            return site_dists, site_idx

        r *= 1.5

    raise RuntimeError(
        f"Could not complete the k={k} spatial shell within r={r:.1f} Å after 14 iterations"
    )


def _knearest_cross_term(
    structure: Structure,
    site_emb: np.ndarray,
    alpha: float,
    k: int,
) -> np.ndarray:
    """
    For each site find the k nearest periodic neighbours by cross-term distance.

        d_cross(i, j) = d_spatial(i, j) × exp(α · |e_i − e_j|)

    Convergence guarantee (α ≥ 0): any neighbour outside radius r has
    d_spatial > r and exp(α·d_chem) ≥ 1, so d_cross > r.  We stop when the
    k-th cross-term distance for every site is ≤ r.

    Returns
    -------
    dists : (m, k) sorted cross-term distances
    """
    m = len(structure)
    r = 5.0
    saturated = False

    for _ in range(12):
        all_neighbors = structure.get_all_neighbors(r)
        site_dists: list[np.ndarray] = []
        sufficient = True

        for i in range(m):
            nbrs = all_neighbors[i]
            if len(nbrs) < k:
                sufficient = False
                break

            cross_dists = np.empty(len(nbrs))
            for ni, nbr in enumerate(nbrs):
                d_chem = float(np.linalg.norm(site_emb[nbr.index] - site_emb[i]))
                exponent = alpha * d_chem
                # Clip exponent to avoid overflow for un-normalised embeddings
                # (e.g. raw MEGNet/MatterVial vectors where |Δe| can be ~20).
                if exponent > _CROSS_TERM_MAX_EXPONENT:
                    exponent = _CROSS_TERM_MAX_EXPONENT
                    saturated = True
                cross_dists[ni] = nbr.nn_distance * np.exp(exponent)

            sorted_d = np.sort(cross_dists)

            # Convergence: outside-sphere neighbours have d_cross > r (for α ≥ 0)
            if sorted_d[k - 1] > r:
                sufficient = False
                break

            site_dists.append(sorted_d[:k])

        if sufficient:
            if saturated:
                warnings.warn(
                    f"cross_term: exponent α·|Δe| was clipped at {_CROSS_TERM_MAX_EXPONENT} "
                    f"for at least one pair. Consider normalising the embeddings or "
                    f"using a smaller α (e.g. α ≈ 1/√d).",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return np.stack(site_dists)

        r *= 1.5

    error_msg = (
        f"Could not find {k} cross-term neighbours within r={r:.1f} Å after 12 iterations."
    )
    if saturated:
        error_msg += (
            f" The exponent α·|Δe| hit the cap of {_CROSS_TERM_MAX_EXPONENT}, so "
            f"clipped cross-distances are ~exp({_CROSS_TERM_MAX_EXPONENT}) ≈ "
            f"{np.exp(_CROSS_TERM_MAX_EXPONENT):.2e} Å, far beyond any tractable "
            f"search radius. You MUST use a smaller α (e.g. α ≈ 1/√d) or "
            f"normalise the embeddings before calling cross_term."
        )
    else:
        error_msg += (
            " This may indicate α is too large for the embedding scale; "
            "try α ≈ 1/√d or normalise the embeddings."
        )
    raise RuntimeError(error_msg)


def compute_amd_late_fusion(
    structure: Structure,
    site_emb: np.ndarray,
    w_chem: float,
    k: int = 100,
    chem_multiplicity_average: bool = True,
    geo_multiplicity_average: bool = False,
    tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute separate geometric and chemical AMD vectors (Late Fusion).

    The neighbour list is locked by spatial distance.  Both AMD vectors share
    the same shell ordering: AMD_chem[j] is the average chemical distance to
    the j-th spatially nearest neighbour (NOT re-sorted by chemistry).

    Multiplicity averaging (``chem_multiplicity_average=True``, default)
    --------------------------------------------------------------------
    In high-symmetry crystals many neighbours are equidistant.  A hard cut at
    ``k`` selects an arbitrary subset of a degenerate shell, so two isometric
    structures can produce different per-shell chemical distances purely from
    tie-break order — AMD_chem then fails to be an isometry invariant.

    To fix this, chemical distances are averaged over each *complete*
    equidistant spatial shell (the trailing shell is completed via
    ``_knearest_spatial_completed``), and the shell-mean is assigned to every
    slot in that shell before truncating to ``k``.  The result is invariant to
    permutation of equidistant neighbours and continuous under perturbation.

    Set ``chem_multiplicity_average=False`` to recover the legacy behaviour
    (raw spatial-order chemical distances, tie-break dependent).

    Geometric multiplicity averaging (``geo_multiplicity_average``, default
    False -- opt-in, does NOT change default behaviour)
    ------------------------------------------------------------------------
    The same tie-break issue affects the *geometric* AMD: at the exact
    high-symmetry point (no perturbation), a degenerate spatial shell is cut
    by an arbitrary index-order tie-break; under an infinitesimal
    perturbation the shell splits and is cut by actual distance instead.
    This produces a genuine discontinuity in AMD_geom at the unperturbed
    point (not a smooth nonlinearity), which manifests as a constant-size
    kink independent of the perturbation amplitude. Set
    ``geo_multiplicity_average=True`` to apply the same complete-shell
    averaging to the geometric distances as is done for chemical distances,
    which removes this discontinuity. Left False by default so existing
    callers/production results are unaffected.

    Args:
        structure: pymatgen Structure
        site_emb: (m, d) site embeddings
        w_chem: chemical weight (kept for API consistency; not used here)
        k: number of neighbours
        chem_multiplicity_average: average chem distances over equidistant shells
        geo_multiplicity_average: average geometric distances over equidistant
            shells (opt-in; see above)
        tol: spatial-distance tolerance (Å) for grouping neighbours into shells

    Returns:
        (amd_geom, amd_chem): both (k,) arrays
    """
    m = len(structure)

    if not chem_multiplicity_average:
        # Legacy tie-break-dependent behaviour
        spatial_dists, neighbor_idx = _knearest_spatial(structure, k)
        amd_geom = spatial_dists.mean(axis=0)
        chem_dists = np.zeros((m, k))
        for i in range(m):
            for shell, j in enumerate(neighbor_idx[i]):
                chem_dists[i, shell] = float(np.linalg.norm(site_emb[j] - site_emb[i]))
        return amd_geom, chem_dists.mean(axis=0)

    # Shell-completed neighbour search so degenerate shells are whole
    site_dists, site_idx = _knearest_spatial_completed(structure, k, tol=tol)

    geom_rows = np.zeros((m, k))
    chem_rows = np.zeros((m, k))
    for i in range(m):
        d = site_dists[i]
        idx = site_idx[i]
        n = len(d)
        raw_chem = np.array(
            [np.linalg.norm(site_emb[j] - site_emb[i]) for j in idx],
            dtype=np.float64,
        )
        # Average chem distances within each equidistant shell group
        avg_chem = raw_chem.copy()
        start = 0
        for s in range(1, n + 1):
            if s == n or (d[s] - d[start]) > tol:
                avg_chem[start:s] = raw_chem[start:s].mean()
                start = s
        chem_rows[i] = avg_chem[:k]

        if geo_multiplicity_average:
            # Same complete-shell averaging applied to the spatial distances
            # themselves, so a degenerate shell's mean distance (rather than
            # an arbitrary tie-broken member) is used at every slot in that
            # shell -- removes the AMD_geom discontinuity at exact
            # degeneracy (see docstring above).
            avg_geom = d.copy()
            start = 0
            for s in range(1, n + 1):
                if s == n or (d[s] - d[start]) > tol:
                    avg_geom[start:s] = d[start:s].mean()
                    start = s
            geom_rows[i] = avg_geom[:k]
        else:
            geom_rows[i] = d[:k]

    amd_geom = geom_rows.mean(axis=0)
    amd_chem = chem_rows.mean(axis=0)
    return amd_geom, amd_chem


def late_fusion_distance(
    amd_geom1: np.ndarray,
    amd_chem1: np.ndarray,
    amd_geom2: np.ndarray,
    amd_chem2: np.ndarray,
    w_chem: float,
) -> float:
    """
    Combine geometric and chemical AMD distances with late fusion.

    D = (1−w)·‖AMD_geom(S)−AMD_geom(T)‖_∞ + w·‖AMD_chem(S)−AMD_chem(T)‖_∞
    """
    geom_dist = float(np.max(np.abs(amd_geom1 - amd_geom2)))
    chem_dist = float(np.max(np.abs(amd_chem1 - amd_chem2)))
    return (1.0 - w_chem) * geom_dist + w_chem * chem_dist


def compute_amd_cross_term(
    structure: Structure,
    site_emb: np.ndarray,
    alpha: float = 1.0,
    k: int = 100,
) -> np.ndarray:
    """
    Compute AMD using cross-term interaction distance with proper periodic images.

        d_cross(i, j) = |r_i − r_j| × exp(α · |e_i − e_j|)

    Uses an adaptive-radius periodic neighbour search identical in spirit to
    knearest_augmented.  The k nearest cross-term neighbours are selected for
    each site and their distances are averaged across sites.

    Args:
        structure: pymatgen Structure
        site_emb: (m, d) site embeddings
        alpha: interaction strength parameter (default=1.0)
        k: number of neighbours

    Returns:
        (k,) AMD vector
    """
    dists = _knearest_cross_term(structure, site_emb, alpha, k)
    return dists.mean(axis=0)


def compute_amd_matrix_fingerprint_raw(
    structure: Structure,
    site_emb: np.ndarray,
    k: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the *unscaled* geometry/chemistry components of the matrix
    fingerprint, decoupled from ``w_chem``.

    This is the cacheable primitive behind :func:`compute_amd_matrix_fingerprint`:
    the periodic-neighbour search and shell aggregation are independent of
    ``w_chem`` (which only rescales the two blocks before combining), so a
    caller sweeping many ``w_chem`` values can call this once per
    ``(structure, site_emb)`` pair and reuse the result for every weight.

    Args:
        structure: pymatgen Structure
        site_emb: (m, d) site embeddings
        k: number of neighbours

    Returns:
        (G, C): G is (k, 1) averaged spatial distances to the j-th nearest
        neighbour; C is (k, d) averaged raw embedding of the j-th nearest
        neighbour. Both are unscaled (no ``spatial_scale``/``chem_scale``
        applied) and unnormalised by any ``w_chem``.
    """
    _, d = site_emb.shape
    spatial_dists, neighbor_idx = _knearest_spatial(structure, k)
    m = len(structure)

    G = np.zeros((k, 1))
    C = np.zeros((k, d))
    for i in range(m):
        G[:, 0] += spatial_dists[i]
        for shell, j in enumerate(neighbor_idx[i]):
            C[shell] += site_emb[j]

    G /= m
    C /= m
    return G, C


def combine_matrix_fingerprint(
    G: np.ndarray,
    C: np.ndarray,
    w_chem: float,
) -> np.ndarray:
    """
    Combine cached raw ``(G, C)`` components (from
    :func:`compute_amd_matrix_fingerprint_raw`) into the ``w_chem``-scaled
    matrix fingerprint, without re-running the periodic neighbour search.

    Equivalent to calling :func:`compute_amd_matrix_fingerprint` directly,
    but at O(k·d) cost instead of O(m·k) neighbour-search cost.

    Args:
        G: (k, 1) raw spatial-distance component from ``compute_amd_matrix_fingerprint_raw``
        C: (k, d) raw chemistry component from ``compute_amd_matrix_fingerprint_raw``
        w_chem: chemical weight ∈ [0, 1]

    Returns:
        (k, d+1) matrix fingerprint, identical to
        ``compute_amd_matrix_fingerprint(structure, site_emb, k, w_chem)``.
    """
    d = C.shape[1]
    spatial_scale = float(np.sqrt(max(1.0 - w_chem, 0.0)))
    chem_scale = float(np.sqrt(max(w_chem, 0.0) / max(d, 1)))
    return np.hstack([G * spatial_scale, C * chem_scale])


def compute_amd_matrix_fingerprint(
    structure: Structure,
    site_emb: np.ndarray,
    k: int = 100,
    w_chem: float = 0.5,
) -> np.ndarray:
    """
    Compute 2D matrix fingerprint instead of 1D AMD vector.

    Returns a (k, d+1) matrix where:
    - Row j: average spatial-distance + chemical-embedding for the j-th
             spatially nearest neighbour across all m sites
    - Column 0: spatial distance to the j-th nearest neighbour (geometry)
    - Columns 1..d: raw embedding dimensions of the j-th nearest neighbour (chemistry)

    Including column 0 is critical: without it the fingerprint records only
    "which atoms are my neighbours", losing all absolute scale.  A lattice
    uniformly expanded by 10% would otherwise produce an identical fingerprint.

    Dimensional rebalancing (Frobenius-norm friendly)
    -------------------------------------------------
    The Frobenius norm sums *all* squared element differences.  Without scaling,
    1 spatial column would be statistically drowned out by d chemical columns
    (e.g. d = 758 for MatterVial), and the raw units (Å vs latent logits) would
    be inconsistent.  We therefore apply the same balancing scheme used in
    Early Fusion:

        spatial_scale = √(1 − w_chem)
        chem_scale    = √(w_chem / d)

    so that the squared Frobenius distance expands to

        ‖M₁ − M₂‖²_F = (1 − w_chem) · Σ (Δr)²  +  (w_chem / d) · ΣΣ (Δe)²

    - w_chem = 0  ⇒ pure geometry (chemical columns vanish)
    - w_chem = 1  ⇒ pure chemistry (spatial column vanishes)
    - The 1 spatial dim and the d chemical dims carry equal mathematical weight
      irrespective of d (1 for Pettifor, 200 for substitution, 758 for MatterVial).

    This is a thin wrapper around :func:`compute_amd_matrix_fingerprint_raw` +
    :func:`combine_matrix_fingerprint`. Callers sweeping many ``w_chem``
    values should call those two functions directly to avoid repeating the
    periodic-neighbour search for every weight.

    Args:
        structure: pymatgen Structure
        site_emb: (m, d) site embeddings
        k: number of neighbours
        w_chem: chemical weight ∈ [0, 1]

    Returns:
        (k, d+1) matrix fingerprint (already rescaled for Frobenius use)
    """
    G, C = compute_amd_matrix_fingerprint_raw(structure, site_emb, k)
    return combine_matrix_fingerprint(G, C, w_chem)


def matrix_fingerprint_distance(
    fingerprint1: np.ndarray,
    fingerprint2: np.ndarray,
    distance_metric: Literal["frobenius"] = "frobenius",
) -> float:
    """
    Compute distance between two matrix fingerprints.

    Only the Frobenius norm is supported.  It is the matrix-equivalent of the
    Euclidean distance and compares shell-by-shell and feature-by-feature
    symmetrically — exactly what the matrix fingerprint is designed for.

    A previous version offered a SciPy ``wasserstein_distance`` option, but
    that function treats its inputs as 1-D probability distributions and is
    not a valid metric for high-dimensional embedding vectors.  It has been
    removed to avoid silently returning meaningless distances.

    Args:
        fingerprint1, fingerprint2: (k, d+1) matrices
        distance_metric: must be "frobenius"

    Returns:
        distance scalar
    """
    if distance_metric != "frobenius":
        raise ValueError(
            f"Unsupported distance metric: {distance_metric!r}. "
            f"Only 'frobenius' is supported; EMD/Wasserstein is not a valid "
            f"metric for high-dimensional embedding rows."
        )
    return float(np.linalg.norm(fingerprint1 - fingerprint2, ord='fro'))
