"""
Gaussian absolute-chemistry descriptors for antistructure discrimination.

For each Gaussian width σ, computes a lattice sum that weights the **absolute**
chemical embedding of each neighbour by a Gaussian kernel centred on each site:

    c_σ = (1/m) Σ_i Σ_j  exp(−|r_i − r_j|² / (s·σ)²) · (e_j − ē)

where:
  * s is a length scale (a₀ = nearest-neighbour distance, or Lc = characteristic length)
  * ē is the mean embedding over all sites in the unit cell
  * the sum runs over all sites i and all periodic images j (including j=i at distance 0)

This breaks the antistructure degeneracy that standard AMD cannot resolve: when
elements are globally swapped across geometrically asymmetric sites, the Gaussian
kernel amplifies the absolute chemical mass differently at each spatial scale σ,
producing different descriptor values for structures that are identical under
purely relative (geometry-only) metrics.

Multiple σ values yield a multi-scale descriptor vector that captures the
spatial distribution of chemical mass from ultra-local to medium-range.
"""

from __future__ import annotations

import numpy as np
from pymatgen.core import Structure

__all__ = ["compute_gaussian_block", "DEFAULT_SIGMAS"]


DEFAULT_SIGMAS = [0.25, 0.5, 1.0, 2.0, 4.0]


def compute_gaussian_block(
    structure: Structure,
    site_emb: np.ndarray,
    scale: float,
    sigmas: list[float] | np.ndarray | None = None,
    weight_cutoff: float = 1e-5,
) -> np.ndarray:
    """Compute multi-scale Gaussian absolute-chemistry descriptors.

    Parameters
    ----------
    structure : pymatgen Structure
        Input crystal structure (used for periodic neighbour search).
    site_emb : (m, d) array
        Per-site elemental embedding vectors, aligned with ``structure`` sites.
    scale : float
        Length scale for the Gaussian denominator (a₀ or Lc).
    sigmas : list of float, optional
        Gaussian width parameters. Defaults to ``DEFAULT_SIGMAS``
        = [0.25, 0.5, 1.0, 2.0, 4.0].
    weight_cutoff : float
        Gaussian weights below this threshold are discarded for efficiency.
        Default 1e-5 (matches the reference implementation).

    Returns
    -------
    descriptors : (len(sigmas) * d,) array
        Flattened Gaussian block descriptors. For 1-D embeddings (e.g. Pettifor)
        this is ``(len(sigmas),)`` = ``(5,)`` by default.

    Notes
    -----
    The self-term (j = i at distance 0, weight = 1.0) is always included,
    matching the reference implementation's supercell approach where each atom
    appears at its own position with maximum Gaussian weight.
    """
    if sigmas is None:
        sigmas = DEFAULT_SIGMAS
    sigmas = list(sigmas)

    m, d = np.asarray(site_emb, dtype=np.float64).shape
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")

    # Mean embedding over all sites in the unit cell
    p_mean = np.mean(site_emb, axis=0)  # (d,)

    # Determine search radius: need all neighbours whose Gaussian weight
    # exceeds the cutoff for the *largest* sigma.
    # weight = exp(-d^2 / (scale*sigma)^2) >= cutoff
    #   => d <= scale * sigma * sqrt(-log(cutoff))
    max_sigma = max(sigmas)
    r_cutoff = scale * max_sigma * np.sqrt(-np.log(weight_cutoff))
    r = max(5.0, float(r_cutoff))

    # Adaptive neighbour search (grow radius until converged)
    all_neighbors = None
    for _ in range(12):
        all_neighbors = structure.get_all_neighbors(r)
        sufficient = True
        for i in range(m):
            if len(all_neighbors[i]) < 1:
                sufficient = False
                break
        if sufficient:
            break
        r *= 1.5
    else:
        raise RuntimeError(
            f"Could not find neighbours within r={r:.1f} Å after 12 iterations"
        )

    # Pre-extract neighbour distances and indices per site
    site_nbr_dists: list[np.ndarray] = []
    site_nbr_idx: list[np.ndarray] = []
    for i in range(m):
        nbrs = all_neighbors[i]
        if len(nbrs) > 0:
            dists = np.array([nbr.nn_distance for nbr in nbrs], dtype=np.float64)
            indices = np.array([nbr.index for nbr in nbrs], dtype=np.intp)
        else:
            dists = np.array([], dtype=np.float64)
            indices = np.array([], dtype=np.intp)
        site_nbr_dists.append(dists)
        site_nbr_idx.append(indices)

    # Compute Gaussian block for each sigma
    results = np.zeros((len(sigmas), d), dtype=np.float64)

    for s_idx, sigma in enumerate(sigmas):
        denominator = (scale * sigma) ** 2
        c_total = np.zeros(d, dtype=np.float64)

        for i in range(m):
            dists = site_nbr_dists[i]
            idx = site_nbr_idx[i]

            # Self-term: weight = 1.0, distance = 0
            c_total += site_emb[i] - p_mean

            # Neighbour terms
            if len(dists) > 0:
                weights = np.exp(-dists ** 2 / denominator)
                # Filter by weight cutoff for efficiency
                mask = weights >= weight_cutoff
                if np.any(mask):
                    w = weights[mask][:, np.newaxis]  # (n_valid, 1)
                    chem_terms = site_emb[idx[mask]] - p_mean  # (n_valid, d)
                    c_total += np.sum(w * chem_terms, axis=0)

        results[s_idx] = c_total / m

    # Flatten to 1-D: (len(sigmas) * d,)
    return results.ravel()
