"""
Augmented coordinate representation and periodic neighbor search in R^(3+d).

Each site i is represented as the point:
    x_i = [ √(1−w) · cart_coords_i | √w · e_i ]  in R^(3+d)

where w = w_chem ∈ [0, 1] interpolates between purely spatial (w=0) and
purely chemical (w=1) distances.  The augmented distance is:
    d_aug(i,j) = sqrt( (1−w)·|Δr|² + w·|Δe|² )

Key property used in the neighbor search:
    d_aug ≥ √(1−w) · d_spatial
so any neighbor with d_spatial > r/√(1−w) also has d_aug > r.
"""

import numpy as np
from pymatgen.core import Structure


def build_augmented(
    cart_coords: np.ndarray,
    site_emb: np.ndarray,
    w_chem: float,
) -> np.ndarray:
    """
    Concatenate scaled spatial and chemical coordinates.

    Parameters
    ----------
    cart_coords : (m, 3)
    site_emb    : (m, d)
    w_chem      : chemical weight in [0, 1]; 0 → pure spatial, 1 → pure chemical

    Returns
    -------
    aug : (m, 3+d)
    """
    if not 0.0 <= w_chem <= 1.0:
        raise ValueError(f"w_chem must be in [0, 1], got {w_chem}")
    return np.hstack([
        np.sqrt(1.0 - w_chem) * cart_coords,
        np.sqrt(w_chem) * site_emb,
    ])


def knearest_augmented(
    structure: Structure,
    aug: np.ndarray,
    k: int,
    w_chem: float = 0.5,
) -> np.ndarray:
    """
    For each of the m sites, find the k nearest periodic neighbors in the
    augmented space R^(3+d), using pymatgen's periodic neighbor search.

    The search radius is grown until:
      (a) every site has at least k candidates, and
      (b) the k-th nearest augmented distance for each site is ≤ the search radius,
          guaranteeing that no closer neighbor outside the search sphere was missed.

    Parameters
    ----------
    structure : pymatgen Structure (used only for lattice and neighbor search)
    aug       : (m, 3+d) augmented coordinates, rows aligned with structure sites
    k         : number of nearest neighbors
    w_chem    : chemical weight used in build_augmented (needed for the threshold)

    Returns
    -------
    dists : (m, k) sorted augmented distances, dists[i, 0] ≤ ... ≤ dists[i, k-1]
    """
    m = len(structure)
    r = 5.0
    # d_aug ≥ √(1−w)·d_spatial, so a neighbor with d_spatial > r cannot rank
    # in the top-k unless its d_aug ≤ √(1−w)·r.  Use this as the threshold.
    # When w_chem=1 every periodic image of (i,j) has the same d_aug=|Δe|,
    # so we only need one image per pair — no spatial threshold needed.
    spatial_scale = np.sqrt(max(1.0 - w_chem, 0.0))

    for _ in range(12):  # r grows as 5 * 1.5^n; cap ~5 * 1.5^12 ≈ 650 Å
        all_neighbors = structure.get_all_neighbors(r)

        site_dists: list[np.ndarray] = []
        sufficient = True

        for i in range(m):
            nbrs = all_neighbors[i]
            if len(nbrs) < k:
                sufficient = False
                break

            raw: list[float] = []
            for nbr in nbrs:
                j = nbr.index
                # Displacement in augmented space:
                #   spatial part: √(1−w)·(nbr.coords − cart_coords[i])
                #   chemical part: √w·(e_j − e_i)
                # aug stores [√(1−w)·coords, √w·emb], so:
                delta_r_aug = spatial_scale * nbr.coords - aug[i, :3]
                delta_e_aug = aug[j, 3:] - aug[i, 3:]
                d = float(np.sqrt(delta_r_aug @ delta_r_aug + delta_e_aug @ delta_e_aug))
                raw.append(d)

            sorted_d = np.sort(raw)

            # Correctness: the k-th augmented distance must not exceed the threshold.
            # Outside-sphere neighbors have d_spatial > r → d_aug > spatial_scale·r.
            # For w_chem=1 (spatial_scale=0) skip the spatial bound entirely.
            threshold = spatial_scale * r if spatial_scale > 0 else np.inf
            if sorted_d[k - 1] > threshold:
                sufficient = False
                break

            site_dists.append(sorted_d[:k])

        if sufficient:
            return np.stack(site_dists)

        r *= 1.5

    raise RuntimeError(
        f"Could not find {k} valid neighbors for all sites "
        f"within r={r:.1f} Å after 12 iterations"
    )
