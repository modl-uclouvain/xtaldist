"""
Phaseless crystal inversion: reconstruct structures from AMD + intensities (no phases).

The forward map `compute_observables` extracts the phaseless observables from a known
structure: lattice spacings d_hkl, diffraction intensities |F_hkl|², and the
geometry-only AMD vector (w_chem=0). The inverse problem `reconstruct_phaseless`
solves for atomic positions and atomic numbers by minimizing a dual loss over these
observables using global optimization (basin hopping / simulated annealing).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from functools import lru_cache

import numpy as np
from pymatgen.core import Element, Lattice, Structure
from scipy.optimize import basinhopping
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

from .amd import compute_amd
from .augmented import build_augmented
from .embeddings import Embedding, load_embeddings
from .io import standardize, structure_site_embeddings
from .reciprocal import compute_dhkl, compute_phihkl
from .reconstruction import lattice_from_metric_tensor, metric_tensor_from_dhkl


@lru_cache(maxsize=None)
def _get_pca_embeddings(c: int = 3) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Load substitution embeddings and compress them via PCA.

    Parameters
    ----------
    c : int
        Number of PCA components (default: 3)

    Returns
    -------
    tuple
        (element_to_pca_dict, projected_matrix)
        - element_to_pca_dict: mapping from element symbol to c-dimensional PCA vector
        - projected_matrix: (98, c) array of projected embeddings ordered by atomic number
    """
    # Load substitution embeddings (98 elements, 98-dimensional each)
    sub_emb = load_embeddings(Embedding.SUBSTITUTION)

    # Elements are ordered by atomic number 1..98 in the substitution embedding
    # Build matrix (98, 98) in Z order
    matrix = []
    symbols = []
    for z in range(1, 99):
        sym = Element.from_Z(z).symbol
        if sym in sub_emb:
            matrix.append(sub_emb[sym])
            symbols.append(sym)
        else:
            # Handle missing elements (e.g., isotope labels excluded)
            # Use zeros as fallback
            matrix.append(np.zeros(98))
            symbols.append(sym)

    matrix = np.array(matrix)  # (98, 98)

    # Fit PCA
    pca = PCA(n_components=c)
    projected = pca.fit_transform(matrix)  # (98, c)

    # Build symbol -> projected vector mapping
    element_to_pca = {sym: projected[i] for i, sym in enumerate(symbols)}

    return element_to_pca, projected


@dataclass(frozen=True)
class Observables:
    """
    Phaseless observables extracted from a crystal structure.

    These are the inputs to the inverse reconstruction problem: they contain
    no explicit phase information, so the AMD must actively constrain the solution.

    Attributes
    ----------
    hkl         : (N, 3) Miller indices of the measured reflections
    d_hkl       : (N,) lattice spacings (Å), sorted descending
    intensities : (N,) diffraction intensities |F_hkl|², normalized
    amd         : (k,) geometry-only AMD vector (w_chem=0)
    volume      : unit cell volume (Å³)
    amd_k       : number of nearest neighbors used for AMD
    d_min       : resolution cutoff used for d_hkl (Å)
    """
    hkl: np.ndarray
    d_hkl: np.ndarray
    intensities: np.ndarray
    amd: np.ndarray
    volume: float
    amd_k: int
    d_min: float


def compute_observables(
    structure: Structure,
    *,
    d_min: float = 1.0,
    amd_k: int = 20,
    embedding: Embedding = Embedding.PETTIFOR,
    w_chem: float = 0.0,
    c_channels: int = 3,
) -> Observables:
    """
    Extract phaseless observables from a structure.

    Parameters
    ----------
    structure : pymatgen Structure
    d_min     : resolution cutoff for d_hkl (Å)
    amd_k     : number of nearest neighbors for AMD
    embedding : chemical embedding (ignored when w_chem=0, kept for API consistency)
    w_chem    : chemical weight for AMD; must be 0.0 for phaseless inversion
                (intensities already encode chemistry via |F|∝Z)
    c_channels: number of PCA channels for alchemical intensities (default: 3)

    Returns
    -------
    Observables dataclass
    """
    if w_chem != 0.0:
        raise ValueError("Phaseless inversion requires w_chem=0 (geometry-only AMD)")

    # Standardize cell orientation (consistent with reciprocal pipeline)
    s = standardize(structure)

    # Reciprocal observables: d_hkl and intensities |F|² (phases discarded)
    d_hkl, hkl = compute_dhkl(s, d_min=d_min, apply_extinctions=True)

    # Get PCA embeddings for alchemical intensities
    element_to_pca, _ = _get_pca_embeddings(c=c_channels)

    # Map structure species to weight matrix W of shape (P, C)
    # Handle oxidation states by extracting just the element symbol
    W = np.array([element_to_pca[site.species.elements[0].symbol] for site in s])

    # Compute multi-channel structure factors
    M = _sf_matrix(hkl, s.frac_coords)  # (N, P)
    F = M @ W  # (N, C) - broadcasting
    intensities = np.abs(F) ** 2  # (N, C)

    # Flatten and normalize intensities to (N * C,)
    intensities = intensities.flatten()
    intensities = intensities / intensities.sum()

    # Real-space observable: geometry-only AMD (w_chem=0)
    # Embedding is irrelevant when w_chem=0, but we need a dummy for the API.
    dummy_emb = load_embeddings(embedding)
    site_emb = structure_site_embeddings(s, dummy_emb)
    aug = build_augmented(s.cart_coords, site_emb, w_chem=0.0)
    amd = compute_amd(s, aug, k=amd_k, w_chem=0.0)

    return Observables(
        hkl=hkl,
        d_hkl=d_hkl,
        intensities=intensities,
        amd=amd,
        volume=float(s.volume),
        amd_k=amd_k,
        d_min=d_min,
    )


def _sf_matrix(hkl: np.ndarray, frac_coords: np.ndarray) -> np.ndarray:
    """
    Build the structure-factor matrix M where M[n, j] = exp(2πi hkl_n · r_j).

    This is the shared linear operator that maps atomic numbers Z to structure
    factors F: F = M @ Z. It is used both for exact Z-solving (with known F)
    and for intensity simulation (with guessed Z).

    Parameters
    ----------
    hkl         : (N, 3) Miller indices
    frac_coords : (P, 3) fractional atomic coordinates

    Returns
    -------
    M : (N, P) complex matrix
    """
    arg = 2.0 * np.pi * (np.asarray(hkl, dtype=np.float64) @ frac_coords.T)  # (N, P)
    return np.exp(1j * arg)


def simulate_intensities(hkl: np.ndarray, frac_coords: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Simulate diffraction intensities |F_hkl|² from guessed positions and chemical weights.

    Parameters
    ----------
    hkl         : (N, 3) Miller indices
    frac_coords : (P, 3) fractional atomic coordinates
    W           : (P, C) chemical weight matrix (PCA-compressed embeddings)

    Returns
    -------
    intensities : (N * C,) |F|², flattened and normalized to sum=1
    """
    M = _sf_matrix(hkl, frac_coords)  # (N, P)
    F = M @ W  # (N, C) - broadcasting
    I = np.abs(F) ** 2  # (N, C)
    I_flat = I.flatten()
    return I_flat / I_flat.sum()


def simulate_amd_fast(
    cart_coords: np.ndarray,
    cart_shifts: np.ndarray,
    k: int = 20,
) -> np.ndarray:
    """
    Fast AMD simulation using a periodic KDTree over a supercell.

    Uses precomputed Cartesian shift vectors for the supercell and vectorized
    broadcasting to eliminate Python loops. This is suitable for inner-loop
    loss evaluation during optimization.

    Parameters
    ----------
    cart_coords   : (P, 3) Cartesian coordinates in the unit cell
    cart_shifts   : (M, 3) precomputed Cartesian shift vectors for the supercell
    k             : number of nearest neighbors

    Returns
    -------
    amd : (k,) geometry-only AMD vector
    """
    # Vectorized broadcasting: (P, 1, 3) + (1, M, 3) -> (P, M, 3)
    all_images = cart_coords[:, None, :] + cart_shifts[None, :, :]
    all_images = all_images.reshape(-1, 3)  # (P*M, 3)

    # Include original sites and all images
    all_coords = np.vstack([cart_coords, all_images])

    # Build KDTree and query k nearest neighbors for each site
    tree = cKDTree(all_coords)
    dists, _ = tree.query(cart_coords, k=k + 1)  # +1 to exclude self (dist=0)
    # dists is (P, k+1); column 0 is self (dist=0), take columns 1:
    knn_dists = dists[:, 1:]  # (P, k)
    return knn_dists.mean(axis=0)


def _dual_loss(
    frac_coords: np.ndarray,
    W: np.ndarray,
    lattice: Lattice,
    obs: Observables,
    cart_shifts: np.ndarray,
    w_amd: float = 1.0,
    w_int: float = 1.0,
    r_min: float = 1.0,
    lambda_overlap: float = 10.0,
    w_wyckoff: float = 0.0,
) -> float:
    """
    Dual loss combining AMD, intensities, overlap penalty, and Wyckoff regularization.

    Parameters
    ----------
    frac_coords   : (P, 3) fractional coordinates
    W             : (P, C) chemical weight matrix (PCA-compressed embeddings)
    lattice       : pymatgen Lattice
    obs           : target Observables
    cart_shifts   : (M, 3) precomputed Cartesian shift vectors for supercell
    w_amd, w_int  : loss weights
    r_min         : minimum allowed interatomic distance (Å)
    lambda_overlap : overlap penalty coefficient
    w_wyckoff     : Wyckoff regularization weight (penalizes non-crystallographic fractions)

    Returns
    -------
    loss : scalar
    """
    # AMD loss
    cart = lattice.get_cartesian_coords(frac_coords)
    amd_guess = simulate_amd_fast(cart, cart_shifts, k=obs.amd_k)
    loss_amd = float(np.mean((amd_guess - obs.amd) ** 2))

    # Intensity loss
    I_guess = simulate_intensities(obs.hkl, frac_coords, W)
    loss_int = float(np.mean((I_guess - obs.intensities) ** 2))

    # Overlap penalty (soft-core with PBC)
    # get_all_distances inherently computes the shortest periodic minimum image
    dist_mat = lattice.get_all_distances(frac_coords, frac_coords)
    np.fill_diagonal(dist_mat, np.inf)  # Ignore self-distance

    # Calculate penalty for any distance below r_min
    overlaps = np.maximum(0.0, r_min - dist_mat)
    # Divide by 2 to avoid double-counting pairs (i->j and j->i)
    loss_overlap = float(np.sum(overlaps ** 2) / 2.0)

    # Wyckoff regularization penalty (encourages simple crystallographic fractions)
    # High-frequency sine wave creates gutters at 0.0, 0.25, 0.5, 0.75
    wyckoff_penalty = float(np.sum(np.sin(4.0 * np.pi * frac_coords) ** 2))
    loss_wyckoff = w_wyckoff * wyckoff_penalty

    return w_amd * loss_amd + w_int * loss_int + lambda_overlap * loss_overlap + loss_wyckoff


def reconstruct_phaseless(
    obs: Observables,
    *,
    n_atoms: int | None = None,
    composition: dict[str, int] | None = None,
    w_amd: float = 1.0,
    w_int: float = 1000.0,
    r_min: float = 1.0,
    lambda_overlap: float = 10.0,
    niter: int = 100,
    T: float = 0.01,
    stepsize: float = 0.1,
    seed: int = 42,
    callback: callable | None = None,
    c_channels: int = 3,
) -> Structure:
    """
    Reconstruct a structure from phaseless observables using global optimization.

    The search space includes atomic positions (fractional coordinates) and continuous
    chemical latent space weights W (PCA-compressed substitution embeddings).
    The first atom is anchored at (0,0,0) to eliminate translation freedom.

    Parameters
    ----------
    obs              : Observables (d_hkl, intensities, AMD, etc.)
    n_atoms          : if None, estimate from cell volume (V / 15 Å³)
    composition      : optional element multiset dict (e.g. {'Nb': 6, 'Ir': 2})
                      if provided, W is constrained to these values and only
                      positions are optimized; otherwise W is optimized freely.
    w_amd, w_int     : loss weights
    r_min            : minimum allowed interatomic distance (Å)
    lambda_overlap   : overlap penalty coefficient
    niter            : number of basin-hopping iterations
    T                : initial temperature for basin hopping
    seed             : random seed for reproducibility
    callback         : optional callback function called as callback(x, f, accepted) after
                      each basin-hopping iteration
    c_channels       : number of PCA channels for chemical latent space (default: 3)

    Returns
    -------
    Structure : reconstructed pymatgen Structure
    """
    rng = np.random.default_rng(seed)

    # Get PCA embeddings for chemical latent space
    element_to_pca, projected_matrix = _get_pca_embeddings(c=c_channels)
    pca_min, pca_max = projected_matrix.min(axis=0), projected_matrix.max(axis=0)

    # Step 1: recover lattice from d_hkl
    G = metric_tensor_from_dhkl(obs.hkl, obs.d_hkl)
    lattice = lattice_from_metric_tensor(G)
    
    # Log recovered lattice parameters
    import logging
    logger = logging.getLogger(__name__)
    logger.debug(f"Recovered lattice: a={lattice.a:.3f}Å, b={lattice.b:.3f}Å, c={lattice.c:.3f}Å, α={lattice.alpha:.1f}°, β={lattice.beta:.1f}°, γ={lattice.gamma:.1f}°")
    logger.debug(f"Recovered lattice matrix:\n{lattice.matrix}")

    # Precompute supercell shifts for fast AMD simulation
    supercell_radius = 15.0
    nx = int(np.ceil(supercell_radius / np.min(lattice.abc))) + 1
    ii, jj, kk = np.meshgrid(
        np.arange(-nx, nx + 1),
        np.arange(-nx, nx + 1),
        np.arange(-nx, nx + 1),
        indexing="ij",
    )
    shifts = np.stack([ii, jj, kk], axis=-1).reshape(-1, 3)
    shifts = shifts[~np.all(shifts == 0, axis=1)]  # Remove (0,0,0)
    cart_shifts = shifts @ lattice.matrix  # (M, 3) shift vectors in Angstroms

    # Step 2: estimate atom count if not provided
    if n_atoms is None:
        v_atom = 15.0  # Å³ per atom (rough average)
        n_atoms = int(round(obs.volume / v_atom))
        # Bracket search around the estimate
        n_candidates = [max(1, n_atoms - 1), n_atoms, n_atoms + 1]
    else:
        n_candidates = [n_atoms]

    # Step 3: if composition is provided, extract W multiset
    if composition is not None:
        from collections import Counter

        comp_counter = Counter(composition)
        W_palette = []
        for elem, count in comp_counter.items():
            W_palette.extend([element_to_pca[elem]] * count)
        W_palette = np.array(W_palette)  # (n, C)
        if len(W_palette) != n_candidates[0]:
            raise ValueError(
                f"Composition sum ({len(W_palette)}) does not match n_atoms ({n_candidates[0]})"
            )
    else:
        W_palette = None

    # Step 4: optimization loop over n candidates
    best_loss = np.inf
    best_frac = None
    best_W = None

    for n in n_candidates:
        # Initial guess: random positions, anchor atom 0 at origin
        frac = rng.random((n, 3))
        frac[0] = 0.0  # anchor

        # Determine if W should be optimized
        optimize_w = (W_palette is None)
        if optimize_w:
            # Random initial W within PCA bounds
            W_initial = rng.uniform(pca_min, pca_max, size=(n, c_channels))
        else:
            W_initial = W_palette.copy()

        # ============ STAGE 1: Geometry Skeleton (AMD + Wyckoff only) ============
        logger.debug(f"Stage 1: Geometry-only optimization for n={n} atoms")
        
        # Pack/unpack for Stage 1 (coordinates only)
        def pack_stage1(f):
            return f[1:].flatten()

        def unpack_stage1(x):
            f = np.empty((n, 3))
            f[0] = 0.0
            f[1:] = x.reshape(n - 1, 3)
            return f

        # Stage 1 loss: AMD + Wyckoff, NO intensities
        def loss_stage_1(x):
            f = unpack_stage1(x)
            return _dual_loss(
                f, W_initial, lattice, obs, cart_shifts,
                w_amd=1.0, w_int=0.0, r_min=r_min, lambda_overlap=lambda_overlap, w_wyckoff=10.0
            )

        # Stage 1 bounds: only coordinates
        bounds_stage1 = [(0, 1)] * (3 * (n - 1))
        x0_stage1 = pack_stage1(frac)

        # Run Stage 1 basin hopping (fewer iterations needed)
        if len(x0_stage1) > 0:
            minimizer_kwargs = {"method": "L-BFGS-B", "bounds": bounds_stage1}
            res_stage1 = basinhopping(
                loss_stage_1,
                x0_stage1,
                niter=30,  # Few iterations - geometry is deeply funneled
                T=T,
                stepsize=stepsize,
                minimizer_kwargs=minimizer_kwargs,
                seed=seed,
            )
            best_frac_stage1 = unpack_stage1(res_stage1.x)
            logger.debug(f"Stage 1 complete: loss={res_stage1.fun:.6f}")
            
            # Compute comparable loss (AMD + intensities, no Wyckoff) for Stage 1 result
            comparable_loss_stage1 = _dual_loss(
                best_frac_stage1, W_initial, lattice, obs, cart_shifts,
                w_amd=0.1, w_int=w_int, r_min=r_min, lambda_overlap=lambda_overlap, w_wyckoff=0.0
            )
            logger.debug(f"Stage 1 comparable loss (AMD+intensities): {comparable_loss_stage1:.6f}")
        else:
            best_frac_stage1 = frac
            comparable_loss_stage1 = _dual_loss(
                best_frac_stage1, W_initial, lattice, obs, cart_shifts,
                w_amd=0.1, w_int=w_int, r_min=r_min, lambda_overlap=lambda_overlap, w_wyckoff=0.0
            )

        # ============ STAGE 2: Chemistry & Relaxation (AMD + Intensities) ============
        logger.debug(f"Stage 2: Chemistry optimization for n={n} atoms")
        
        # Pack/unpack for Stage 2 (coordinates + chemical weights)
        def pack_stage2(f, w):
            if optimize_w:
                return np.concatenate([f[1:].flatten(), w.flatten()])
            return f[1:].flatten()

        def unpack_stage2(x):
            f = np.empty((n, 3))
            f[0] = 0.0
            f[1:] = x[: 3 * (n - 1)].reshape(n - 1, 3)
            w = x[3 * (n - 1) :].reshape(n, c_channels) if optimize_w else W_initial
            return f, w

        # Stage 2 loss: AMD (lowered) + Intensities (high), NO Wyckoff
        def loss_stage_2(x):
            f, w = unpack_stage2(x)
            # Clip W to PCA bounds
            w_clipped = np.clip(w, pca_min, pca_max)
            return _dual_loss(
                f, w_clipped, lattice, obs, cart_shifts,
                w_amd=0.1, w_int=w_int, r_min=r_min, lambda_overlap=lambda_overlap, w_wyckoff=0.0
            )

        # Stage 2 bounds: coordinates + conditionally chemical weights
        bounds_stage2 = [(0, 1)] * (3 * (n - 1))
        if optimize_w:
            for c in range(c_channels):
                bounds_stage2.extend([(pca_min[c], pca_max[c])] * n)

        # Initialize Stage 2 with Stage 1 results
        x0_stage2 = pack_stage2(best_frac_stage1, W_initial)

        if len(x0_stage2) == 0:
            # 0-dimensional problem (e.g., n=1 and fixed composition)
            current_loss = loss_stage_2(x0_stage2)
            if current_loss < best_loss:
                best_loss = current_loss
                best_frac, best_W = unpack_stage2(x0_stage2)
        else:
            minimizer_kwargs = {"method": "L-BFGS-B", "bounds": bounds_stage2}
            res_stage2 = basinhopping(
                loss_stage_2,
                x0_stage2,
                niter=niter,  # User-provided iterations for Stage 2
                T=T,
                stepsize=stepsize,
                minimizer_kwargs=minimizer_kwargs,
                seed=seed,
                callback=callback,
            )

            if res_stage2.fun < best_loss:
                best_loss = res_stage2.fun
                best_frac, best_W = unpack_stage2(res_stage2.x)
                logger.debug(f"Stage 2 complete: loss={res_stage2.fun:.6f}")

    if best_frac is None:
        raise RuntimeError("Optimization failed to produce a valid structure")

    # Step 5: discretize continuous W to discrete elements via nearest-neighbor lookup
    symbols = []
    for w_j in best_W:
        # Compute distances to all 98 projected vectors
        distances = np.linalg.norm(projected_matrix - w_j, axis=1)
        # Find nearest element
        nearest_idx = np.argmin(distances)
        # Map back to element symbol (elements are ordered by Z 1..98)
        symbols.append(Element.from_Z(nearest_idx + 1).symbol)

    # Construct Structure
    return Structure(lattice, symbols, best_frac)
