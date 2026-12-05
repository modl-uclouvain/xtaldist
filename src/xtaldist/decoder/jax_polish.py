"""JAX-based gradient polish for Wyckoff free parameter optimization.

Replaces SciPy L-BFGS-B (numerical finite-difference gradients) with JAX
autodiff (exact gradients via jax.grad) for the refinement phase of
optimize_wyckoff_params.

The key insight: Wyckoff algebraic coordinates are *linear* in the free
parameters (e.g. "x, -y, z+1/2" → frac = [x, -y, z+0.5]).  We precompute a
coefficient matrix that maps free params → fractional coordinates, then
use a differentiable JAX AMD function to compute the loss and its exact
gradient w.r.t. the free parameters.

Adapted from xtaldist_GM/Code/src/xtaldist/jax/descriptor.py:
  - Fixed periodic-image grid (static autodiff graph)
  - Self-image masked to _LARGE before sqrt (prevents NaN gradients)

Performance note: the JIT-compiled loss and val_and_grad are defined at
module level so they compile **once** and are reused across all calls.
Closures would trigger recompilation on every call.
"""

from __future__ import annotations

import re
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial

# Enable float64 for accurate gradients (must be called before any JAX arrays)
jax.config.update("jax_enable_x64", True)

_LARGE = 1e12  # squared-distance sentinel for self-image masking

# Precompute the default image grid (n_shell=2 is sufficient for polish;
# the discrete grid search already found the right basin).
_SHIFTS = jnp.asarray(
    np.stack(
        np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), np.arange(-2, 3),
                    indexing="ij")
    ).reshape(3, -1).T.astype(float)
)


def _make_shifts(n_shell: int = 3) -> np.ndarray:
    """Integer lattice-image offsets in [-n_shell, n_shell]^3 as (M, 3)."""
    r = np.arange(-n_shell, n_shell + 1)
    a, b, c = np.meshgrid(r, r, r, indexing="ij")
    return np.stack([a.ravel(), b.ravel(), c.ravel()], axis=1).astype(float)


# ---------------------------------------------------------------------------
# Precompute linear coefficient matrix: free params → fractional coordinates
# ---------------------------------------------------------------------------

def precompute_wyckoff_coef_matrix(sg: int, orbit_specs: list, wyckoff_db):
    """Build a coefficient matrix mapping free parameters → fractional coords.

    Each algebraic coordinate is linear in the free params: coord = sum(c_i * p_i) + const.
    We parse each coordinate string to extract (coeffs, const) for x, y, z components.

    Returns:
        coef_matrix: (n_total_atoms, 3, n_free+1) array
            coef_matrix[i, :, :n_free] = coefficients for each free param
            coef_matrix[i, :, n_free] = constant term
        free_param_names: flat list of free param names across all orbits
        n_free: total number of free parameters
    """
    all_rows = []
    free_param_names = []

    for orbit in orbit_specs:
        letter = orbit["letter"]
        wp = wyckoff_db.get_wyckoff_position(sg, letter)
        if wp is None:
            continue

        free_names = wp.free_params  # e.g. ['x', 'y', 'z']
        for fn in free_names:
            free_param_names.append(fn)

        for ac in wp.algebraic_coordinates:
            parts = [p.strip() for p in ac.split(",")]
            row = []
            for part in parts:
                # Parse: "x", "-x", "x+1/2", "1/2-x", "0", "1/2", "-y+1/4"
                expr = re.sub(r'(\d+)/(\d+)', lambda m: str(int(m.group(1)) / int(m.group(2))), part)
                expr = expr.replace(" ", "")

                # Determine constant term
                const = 0.0
                coeffs = {fn: 0.0 for fn in free_names}

                # Split by + and - while keeping signs
                # Tokenize: split on + and - but keep the operator
                tokens = re.split(r'([+-])', expr)
                # Reassemble: first token has no sign, subsequent have sign prefix
                terms = []
                for i, tok in enumerate(tokens):
                    if tok in ('+', '-'):
                        continue
                    sign = '+' if i == 0 else tokens[i - 1]
                    if tok == '':
                        continue
                    terms.append(f"{sign}{tok}")

                for term in terms:
                    term = term.strip()
                    if term.startswith('+'):
                        term = term[1:]
                    matched = False
                    for fn in free_names:
                        if term == fn:
                            coeffs[fn] += 1.0
                            matched = True
                            break
                        elif term == f"-{fn}":
                            coeffs[fn] -= 1.0
                            matched = True
                            break
                        elif fn in term:
                            # e.g. "2x" or "-0.5x"
                            coeff_str = term.replace(fn, "")
                            if coeff_str == "" or coeff_str == "+":
                                coeffs[fn] += 1.0
                            elif coeff_str == "-":
                                coeffs[fn] -= 1.0
                            else:
                                try:
                                    coeffs[fn] += float(coeff_str)
                                except ValueError:
                                    pass
                            matched = True
                            break
                    if not matched:
                        try:
                            const += float(term)
                        except ValueError:
                            pass

                # Build coefficient vector for this coordinate component
                row.append(coeffs)
                row.append(const)  # will be reshaped later

            # row is [coeffs_x, const_x, coeffs_y, const_y, coeffs_z, const_z]
            # Reshape to (3, n_free+1)
            n_free = len(free_names)
            coef_row = np.zeros((3, n_free + 1))
            for dim in range(3):
                coeffs = row[dim * 2]
                const = row[dim * 2 + 1]
                for fi, fn in enumerate(free_names):
                    coef_row[dim, fi] = coeffs[fn]
                coef_row[dim, n_free] = const
            all_rows.append(coef_row)

    if not all_rows:
        return np.zeros((0, 3, 0)), [], 0

    # Stack: (n_atoms, 3, n_free+1)
    # But free_param_names accumulates per-orbit, and coef_row uses local free_names.
    # We need to map local indices to global indices.
    n_free_total = len(free_param_names)
    n_atoms = len(all_rows)

    # Rebuild with global free param indices
    global_coef = np.zeros((n_atoms, 3, n_free_total + 1))
    atom_idx = 0
    global_fp_idx = 0
    for orbit in orbit_specs:
        letter = orbit["letter"]
        wp = wyckoff_db.get_wyckoff_position(sg, letter)
        if wp is None:
            continue
        free_names = wp.free_params
        n_local = len(free_names)
        for ac in wp.algebraic_coordinates:
            # Parse this coordinate
            parts = [p.strip() for p in ac.split(",")]
            for dim in range(3):
                expr = re.sub(r'(\d+)/(\d+)', lambda m: str(int(m.group(1)) / int(m.group(2))), parts[dim])
                expr = expr.replace(" ", "")
                tokens = re.split(r'([+-])', expr)
                terms = []
                for i, tok in enumerate(tokens):
                    if tok in ('+', '-'):
                        continue
                    sign = '+' if i == 0 else tokens[i - 1]
                    if tok == '':
                        continue
                    terms.append(f"{sign}{tok}")

                const = 0.0
                local_coeffs = {fn: 0.0 for fn in free_names}
                for term in terms:
                    term = term.strip()
                    if term.startswith('+'):
                        term = term[1:]
                    matched = False
                    for fn in free_names:
                        if term == fn:
                            local_coeffs[fn] += 1.0
                            matched = True
                            break
                        elif term == f"-{fn}":
                            local_coeffs[fn] -= 1.0
                            matched = True
                            break
                        elif fn in term:
                            coeff_str = term.replace(fn, "")
                            if coeff_str == "" or coeff_str == "+":
                                local_coeffs[fn] += 1.0
                            elif coeff_str == "-":
                                local_coeffs[fn] -= 1.0
                            else:
                                try:
                                    local_coeffs[fn] += float(coeff_str)
                                except ValueError:
                                    pass
                            matched = True
                            break
                    if not matched:
                        try:
                            const += float(term)
                        except ValueError:
                            pass

                for fi, fn in enumerate(free_names):
                    global_coef[atom_idx, dim, global_fp_idx + fi] = local_coeffs[fn]
                global_coef[atom_idx, dim, n_free_total] = const
            atom_idx += 1
        global_fp_idx += n_local

    return global_coef, free_param_names, n_free_total


# ---------------------------------------------------------------------------
# Differentiable AMD (JAX) — module-level JIT functions (compile once)
# ---------------------------------------------------------------------------

def _jax_amd(frac: jnp.ndarray, cell: jnp.ndarray, k: int,
             shifts: jnp.ndarray) -> jnp.ndarray:
    """Differentiable geometric AMD vector of length k.

    For each atom, compute distances to all periodic images on shifts,
    mask self-image, sort, take k nearest, average over atoms.
    """
    n = frac.shape[0]
    cart = frac @ cell
    img = (frac[:, None, :] + shifts[None, :, :]) @ cell  # (n, M, 3)
    diff = cart[:, None, None, :] - img[None, :, :, :]    # (i, j, m, 3)
    sq = jnp.sum(diff ** 2, axis=-1)                       # (i, j, m)

    # Mask self-image (i==j, shift==0)
    shift0 = jnp.all(shifts == 0, axis=1)                  # (M,)
    self_mask = jnp.eye(n)[:, :, None] * shift0[None, None, :]
    sq = jnp.where(self_mask > 0, _LARGE, sq)

    # Epsilon (1e-16) prevents sqrt(0) -> NaN gradients when distinct atoms
    # collide during L-BFGS-B optimization (not just self-images).
    d = jnp.sqrt(sq.reshape(n, -1) + 1e-16)
    return jnp.sort(d, axis=1)[:, :k].mean(axis=0)


@partial(jax.jit, static_argnames=('k',))
def _jax_loss_fn(free_params: jnp.ndarray,
                 coef_matrix: jnp.ndarray,
                 cell: jnp.ndarray,
                 target_amd: jnp.ndarray,
                 k: int,
                 shifts: jnp.ndarray,
                 lc: jnp.ndarray) -> jnp.ndarray:
    """Differentiable loss: ||AMD(free_params) - target||^2.

    All array args are traced by JIT; k is static.  This function compiles
    once per (shape, k) combination and is reused across all calls.
    """
    n_free = free_params.shape[0]
    # Map free params → fractional coordinates
    # frac[i, dim] = sum_j(coef[i, dim, j] * fp[j]) + coef[i, dim, n_free]
    fp_aug = jnp.concatenate([free_params, jnp.array([1.0])])  # (n_free+1,)
    frac = jnp.einsum('idj,j->id', coef_matrix, fp_aug)        # (n_atoms, 3)
    frac = jnp.mod(frac, 1.0)

    amd = _jax_amd(frac, cell, k, shifts) / lc
    return jnp.sum((amd - target_amd) ** 2)


# Module-level val_and_grad — compiles once, reused everywhere.
# This is the key to avoiding per-call recompilation overhead.
_jax_val_and_grad = jax.jit(
    jax.value_and_grad(lambda fp, coef, cell, tgt, k, shifts, lc:
                       _jax_loss_fn(fp, coef, cell, tgt, k, shifts, lc)),
    static_argnames=('k',),
)


# ---------------------------------------------------------------------------
# Public API: JAX polish
# ---------------------------------------------------------------------------

def jax_polish_wyckoff(sg: int, lattice_params: np.ndarray,
                       orbit_specs: list, amd_geom_target: np.ndarray,
                       x0: np.ndarray, bounds: list,
                       k: int = 100, maxiter: int = 200,
                       wyckoff_db=None) -> np.ndarray:
    """Refine Wyckoff free parameters using JAX exact gradients.

    Uses SciPy L-BFGS-B with JAX-computed exact gradients (via jax.grad).
    The JIT-compiled loss/grad functions are defined at module level and
    compile once per (shape, k) combination, so repeated calls are fast.

    Args:
        sg: space group number
        lattice_params: [a, b, c, alpha, beta, gamma]
        orbit_specs: list of orbit dicts
        amd_geom_target: (k,) target geometric AMD (normalized)
        x0: initial free parameter values
        bounds: list of (lo, hi) bounds
        k: number of AMD neighbors
        maxiter: max L-BFGS-B iterations
        wyckoff_db: Wyckoff database instance

    Returns:
        Refined free parameter values as numpy array.
    """
    if wyckoff_db is None:
        from wyckoff_database_real import get_real_wyckoff_database
        wyckoff_db = get_real_wyckoff_database()

    n_free = len(x0)
    if n_free == 0:
        return np.array(x0)

    # Precompute coefficient matrix
    coef_matrix, _, _ = precompute_wyckoff_coef_matrix(sg, orbit_specs, wyckoff_db)
    if coef_matrix.shape[0] == 0:
        return np.array(x0)

    # Build cell matrix
    from reconstruct_optimize import lattice_params_to_cell
    cell = np.array(lattice_params_to_cell(lattice_params), dtype=np.float64)

    # Compute characteristic length
    n_atoms = coef_matrix.shape[0]
    vol = abs(np.linalg.det(cell))
    lc = (vol / n_atoms) ** (1.0 / 3.0)

    # Prepare JAX arrays (traced by JIT — values change, shapes trigger recompile)
    coef_jax = jnp.asarray(coef_matrix)
    cell_jax = jnp.asarray(cell)
    target_jax = jnp.asarray(amd_geom_target[:k], dtype=jnp.float64)
    lc_jax = jnp.asarray(lc, dtype=jnp.float64)

    # Use module-level JIT-compiled val_and_grad (compiles once per shape)
    def scipy_objective(x):
        x_jax = jnp.asarray(x, dtype=jnp.float64)
        val, grad = _jax_val_and_grad(x_jax, coef_jax, cell_jax, target_jax,
                                      k, _SHIFTS, lc_jax)
        return float(val), np.array(grad)

    from scipy.optimize import minimize as scipy_minimize
    result = scipy_minimize(
        scipy_objective,
        np.array(x0, dtype=np.float64),
        jac=True,
        method='L-BFGS-B',
        bounds=bounds,
        options=dict(maxiter=maxiter, ftol=1e-15, gtol=1e-12),
    )
    x_refined = np.clip(result.x, [b[0] for b in bounds], [b[1] for b in bounds])

    return x_refined


# ---------------------------------------------------------------------------
# Differentiable Chemical AMD (JAX) — late-fusion, spatially-ordered
# ---------------------------------------------------------------------------
# Matches XTALDIST's compute_amd_late_fusion (chem_multiplicity_average=False):
#   1. Find k nearest periodic neighbours by PURE SPATIAL distance.
#   2. For each spatially-sorted neighbour, record the PURE embedding
#      distance ||e_j - e_i||  (no w_chem weighting, no augmentation).
#   3. Average over atoms for each rank.
#   4. NO normalisation by lc  (the cache stores raw chem_embedding_dists).
#
# This is NOT the early-fusion augmented AMD.  The neighbour ordering is
# locked by geometry; the reported distance is pure chemistry.
# ---------------------------------------------------------------------------

def _jax_amd_chem_spatial_ordered(frac: jnp.ndarray, cell: jnp.ndarray,
                                   site_emb: jnp.ndarray, k: int,
                                   shifts: jnp.ndarray) -> jnp.ndarray:
    """Late-fusion chemical AMD: spatially-ordered pure embedding distances.

    Neighbours are sorted by spatial distance only.  For each spatially-
    sorted neighbour, the pure embedding distance ||e_j - e_i|| is recorded.
    This matches XTALDIST's compute_amd_late_fusion with w_chem=0.0 and
    chem_multiplicity_average=False.

    Returns: (k,) vector of raw (unnormalised) chemical AMD.
    """
    n = frac.shape[0]
    M = shifts.shape[0]

    # --- Spatial distances (for neighbour ordering only) ---
    cart = frac @ cell
    img = (frac[:, None, :] + shifts[None, :, :]) @ cell   # (n, M, 3)
    diff = cart[:, None, None, :] - img[None, :, :, :]     # (i, j, M, 3)
    sq_spatial = jnp.sum(diff ** 2, axis=-1)                # (i, j, M)

    # Mask self-image (i==j, shift==0) with sentinel
    shift0 = jnp.all(shifts == 0, axis=1)                   # (M,)
    self_mask = jnp.eye(n)[:, :, None] * shift0[None, None, :]
    sq_spatial = jnp.where(self_mask > 0, _LARGE, sq_spatial)

    # Flatten: (n, n*M) — each column is (j, m)
    sq_flat = sq_spatial.reshape(n, -1)

    # Sort by spatial distance → indices into the flattened (j, m) space
    sort_idx = jnp.argsort(sq_flat, axis=1)                 # (n, n*M)

    # Map flat index → atom index j = idx // M
    atom_idx = sort_idx // M                                # (n, n*M)

    # --- Pure embedding distances ||e_j - e_i|| (no spatial component) ---
    de = jnp.sqrt(
        jnp.sum((site_emb[:, None, :] - site_emb[None, :, :]) ** 2, axis=-1)
        + 1e-16
    )                                                       # (n, n)

    # Gather embedding distances in spatial-neighbour order
    row_idx = jnp.arange(n)[:, None]                        # (n, 1)
    de_ordered = de[row_idx, atom_idx]                      # (n, n*M)

    # Take k nearest spatial neighbours, average over atoms
    return de_ordered[:, :k].mean(axis=0)


@partial(jax.jit, static_argnames=('k',))
def _jax_chem_loss_fn(logits: jnp.ndarray, frac: jnp.ndarray, cell: jnp.ndarray,
                      element_matrix: jnp.ndarray, orbit_map: jnp.ndarray,
                      target_amd: jnp.ndarray, k: int,
                      shifts: jnp.ndarray) -> jnp.ndarray:
    """Loss: ||AMD_chem_spatial_ordered(logits) - target||^2.

    The target is the raw chem_embedding_dists from the late-fusion R vector
    (no lc normalisation).
    """
    probs = jax.nn.softmax(logits, axis=-1)       # (n_orbits, n_elements)
    orbit_emb = probs @ element_matrix            # (n_orbits, chem_dim)
    site_emb = orbit_emb[orbit_map]               # (n_atoms, chem_dim)

    amd_c = _jax_amd_chem_spatial_ordered(frac, cell, site_emb, k, shifts)
    return jnp.sum((amd_c - target_amd) ** 2)


def _make_chem_val_and_grad(k: int):
    """Create a JIT-compiled val_and_grad for specific k.

    k is a static (compile-time) constant, curried into a closure.
    """
    def _loss(logits, frac, cell, element_matrix, orbit_map, target_amd, shifts):
        return _jax_chem_loss_fn(logits, frac, cell, element_matrix, orbit_map,
                                 target_amd, k, shifts)
    return jax.jit(jax.value_and_grad(_loss))


def jax_polish_chemistry(final_struct, orbit_specs, transport_matrix,
                         amd_chem_target, element_dict, num_elements=89,
                         k=50, maxiter=200, sg=0):
    """Continuous chemistry polish via JAX exact gradients.

    Optimises unconstrained assignment logits so that the late-fusion
    chemical AMD (spatially-ordered pure embedding distances) matches the
    target chem_embedding_dists from the R vector.

    Constraints:
      - Only elements present in the composition (from orbit_specs) are
        considered.  Logits for other elements are fixed at -inf.
      - A fallback guard compares the polished assignment against the
        original Transport Model assignment.  The polished result is only
        accepted if it achieves a lower chemical AMD loss.

    Args:
        sg: space group number (needed to compute actual atoms per orbit)
    """
    from eval_pipeline import ELEMENT_LIST
    from pymatgen.core import Structure
    from scipy.optimize import minimize

    # 1. Build the fixed chemical basis (zero vector for missing elements)
    chem_dim = len(next(iter(element_dict.values())))
    element_matrix = np.zeros((num_elements, chem_dim))
    for idx, el in enumerate(ELEMENT_LIST[:num_elements]):
        if el in element_dict:
            element_matrix[idx] = element_dict[el]
    n_orbits = len(orbit_specs)

    # 1b. Determine the valid element set from the composition dicts
    valid_element_indices = set()
    for spec in orbit_specs:
        comp = spec.get('composition', {})
        for el in comp:
            if el in ELEMENT_LIST[:num_elements]:
                valid_element_indices.add(ELEMENT_LIST.index(el))
    if not valid_element_indices:
        return final_struct  # no composition info, keep original
    valid_mask = np.zeros(num_elements, dtype=bool)
    for idx in valid_element_indices:
        valid_mask[idx] = True

    # 2. Initialize logits from Transport Model (warm start) & build orbit-to-atom map
    #    Invalid elements get -1e6 (effectively excluded from softmax)
    NEG = -1e6
    initial_logits = np.full((n_orbits, num_elements), NEG, dtype=np.float64)

    # Compute actual atoms per orbit using Wyckoff positions (not spec['multiplicity'],
    # which may differ from the conventional cell atom count due to centering).
    from reconstruct_optimize import get_wyckoff_seed_coords, get_wyckoff_free_params
    orbit_map = []
    fp_idx = 0
    for i, spec in enumerate(orbit_specs):
        letter = spec['letter']
        free_names = get_wyckoff_free_params(sg, letter)
        free_values = {}
        for fn in free_names:
            free_values[fn] = 0.5  # dummy value — only need the count
            fp_idx += 1
        seed_coords = get_wyckoff_seed_coords(sg, letter, free_values)
        n_atoms_this = len(seed_coords)
        orbit_map.extend([i] * n_atoms_this)

    orbit_map = np.array(orbit_map, dtype=np.int32)

    # Safety: if orbit_map doesn't match structure, fall back to multiplicities
    if len(orbit_map) != len(final_struct):
        orbit_map = []
        for i, spec in enumerate(orbit_specs):
            orbit_map.extend([i] * spec['multiplicity'])
        orbit_map = np.array(orbit_map, dtype=np.int32)

    # Initialize logits from Transport Model
    for i, spec in enumerate(orbit_specs):
        site_idx = spec['site_idx']
        site_dist = transport_matrix[site_idx].copy()
        site_dist[~valid_mask] = 0.0
        site_frac = site_dist / max(site_dist.sum(), 1e-8)
        initial_logits[i] = np.log(site_frac + 1e-10)
        initial_logits[i, ~valid_mask] = NEG

    # 3. Extract fixed geometry
    frac = np.mod(final_struct.frac_coords, 1.0)
    cell = np.array(final_struct.lattice.matrix, dtype=float)

    # Cast to JAX arrays
    frac_j = jnp.asarray(frac)
    cell_j = jnp.asarray(cell)
    elem_j = jnp.asarray(element_matrix)
    omap_j = jnp.asarray(orbit_map)
    tgt_j = jnp.asarray(amd_chem_target[:k])

    # 4. SciPy Optimization with JAX exact gradients
    chem_val_and_grad = _make_chem_val_and_grad(k)

    def scipy_objective(x_flat):
        x_j = jnp.asarray(x_flat.reshape(n_orbits, num_elements))
        val, grad = chem_val_and_grad(
            x_j, frac_j, cell_j, elem_j, omap_j, tgt_j, _SHIFTS
        )
        return float(val), np.array(grad).flatten()

    # 4b. Compute the loss of the ORIGINAL assignment (for fallback guard)
    #     Use weighted embeddings from the composition dicts, not arbitrary
    #     single-element picks for disordered sites.
    from pymatgen.core.composition import Composition
    original_probs = np.zeros((n_orbits, num_elements))
    for i, spec in enumerate(orbit_specs):
        comp = spec.get('composition', {})
        for el, frac_val in comp.items():
            if el in ELEMENT_LIST[:num_elements]:
                original_probs[i, ELEMENT_LIST.index(el)] = frac_val
    # Normalise each row (composition dicts may not sum to 1)
    row_sums = original_probs.sum(axis=1, keepdims=True)
    original_probs = np.where(row_sums > 1e-8, original_probs / row_sums, original_probs)

    original_orbit_emb = original_probs @ element_matrix   # (n_orbits, chem_dim)
    original_site_emb = original_orbit_emb[orbit_map]       # (n_atoms, chem_dim)
    original_loss = float(np.sum(
        (np.array(_jax_amd_chem_spatial_ordered(
            jnp.asarray(frac), jnp.asarray(cell), jnp.asarray(original_site_emb),
            k, _SHIFTS
        )) - amd_chem_target[:k]) ** 2
    ))

    res = minimize(
        scipy_objective,
        initial_logits.flatten(),
        jac=True,
        method='L-BFGS-B',
        options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-10)
    )

    polished_loss = float(res.fun)

    # 5. Fallback guard: only accept polished assignment if it improves the loss
    if polished_loss >= original_loss:
        return final_struct

    # 6. Convert optimized logits to probabilities, then snap
    #    - If dominant element > 0.95: snap to pure single element
    #    - Otherwise: keep partial occupation as Composition
    optimized_logits = res.x.reshape(n_orbits, num_elements)
    optimized_probs = np.array(jax.nn.softmax(jnp.asarray(optimized_logits), axis=-1))

    PURE_THRESHOLD = 0.95

    new_species_list = []
    for i, spec in enumerate(orbit_specs):
        # Count actual atoms for this orbit (same logic as orbit_map above)
        n_atoms_this = sum(1 for om in orbit_map if om == i)
        probs_i = optimized_probs[i]

        # Mask out invalid elements
        probs_i = np.where(valid_mask, probs_i, 0.0)
        probs_i = probs_i / max(probs_i.sum(), 1e-8)

        max_prob = probs_i.max()
        if max_prob >= PURE_THRESHOLD:
            # Snap to pure element
            elem = ELEMENT_LIST[np.argmax(probs_i)]
            new_species_list.extend([elem] * n_atoms_this)
        else:
            # Keep partial occupation
            comp_dict = {}
            for ei in range(num_elements):
                if probs_i[ei] > 0.01:  # drop trace fractions
                    comp_dict[ELEMENT_LIST[ei]] = float(probs_i[ei])
            # Normalise
            total = sum(comp_dict.values())
            comp_dict = {e: v / total for e, v in comp_dict.items()}
            comp = Composition(comp_dict)
            new_species_list.extend([comp] * n_atoms_this)

    return Structure(final_struct.lattice, new_species_list, final_struct.frac_coords)
