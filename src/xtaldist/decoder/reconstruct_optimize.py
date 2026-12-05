#!/usr/bin/env python3
"""Reconstruct crystal structures by optimization instead of pyxtal.

Two-stage approach:
  Stage 1: Optimize lattice in standard setting for the predicted SG.
           - Search over free lattice parameters (e.g., c/a for tetragonal)
           - Objective: match lattice_amd(primitive_cell) to cached amd_lat
  Stage 2: Optimize free Wyckoff parameters.
           - Build structure from Wyckoff orbits using pymatgen SpaceGroup ops
           - Objective: match geometric AMD to cached amd_geom

Usage:
  python reconstruct_optimize.py [--idx 3 7] [--k 200] [--k_lat 200]
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "n_sg"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "wyckoff"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "transport"))

import os
from pathlib import Path
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import re
import h5py
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from pymatgen.core import Structure, Lattice, Composition
from pymatgen.symmetry.groups import SpaceGroup as PMGSpaceGroup
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF
from eval_pipeline import ELEMENT_LIST

from xtaldist.lattice import lattice_amd

WYCKOFF_DB = get_real_wyckoff_database()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sg_lattice_type(sg: int) -> str:
    """Return the lattice type string for pyxtal/pymatgen conventions."""
    sg_obj = PMGSpaceGroup.from_int_number(sg)
    system = sg_obj.crystal_system
    if system == "trigonal":
        return "hexagonal"
    return system


def get_centering_factor(sg: int) -> int:
    return WYCKOFF_DB.get_centering_factor(sg)


def standard_lattice_params(sg: int, volume: float, free_params: np.ndarray) -> np.ndarray:
    """Build standard-setting lattice params [a, b, c, alpha, beta, gamma]
    for the given SG's lattice type, given the volume and free parameters.

    free_params interpretation by lattice type:
      cubic:          [] (no free params, a = V^(1/3))
      tetragonal:     [c/a]  → a = (V/(c/a))^(1/3), c = a * (c/a)
      hexagonal/trig: [c/a]  → a = (V/(c/a))^(1/3), c = a * (c/a)
      orthorhombic:   [b/a, c/a]
      monoclinic:     [b/a, c/a, beta_deg]
      triclinic:      [b/a, c/a, alpha_deg, beta_deg, gamma_deg]
    """
    ltype = sg_lattice_type(sg)
    fp = np.asarray(free_params, float)

    if ltype == "cubic":
        a = volume ** (1.0 / 3.0)
        return np.array([a, a, a, 90.0, 90.0, 90.0])

    elif ltype in ("tetragonal", "hexagonal"):
        ca_ratio = fp[0]
        a = (volume / ca_ratio) ** (1.0 / 3.0)
        c = a * ca_ratio
        if ltype == "hexagonal":
            return np.array([a, a, c, 90.0, 90.0, 120.0])
        else:
            return np.array([a, a, c, 90.0, 90.0, 90.0])

    elif ltype == "orthorhombic":
        ba, ca = fp[0], fp[1]
        a = (volume / (ba * ca)) ** (1.0 / 3.0)
        b = a * ba
        c = a * ca
        return np.array([a, b, c, 90.0, 90.0, 90.0])

    elif ltype == "monoclinic":
        ba, ca, beta_deg = fp[0], fp[1], fp[2]
        beta_rad = np.radians(beta_deg)
        a = (volume / (ba * ca * np.sin(beta_rad))) ** (1.0 / 3.0)
        b = a * ba
        c = a * ca
        return np.array([a, b, c, 90.0, beta_deg, 90.0])

    elif ltype == "triclinic":
        ba, ca, alpha_deg, beta_deg, gamma_deg = fp
        alpha, beta, gamma = np.radians([alpha_deg, beta_deg, gamma_deg])
        # V = a^3 * ba * ca * sqrt(1 - cos^2(a) - cos^2(b) - cos^2(g) + 2cos(a)cos(b)cos(g))
        inner_term = (1 - np.cos(alpha)**2 - np.cos(beta)**2 - np.cos(gamma)**2
                      + 2 * np.cos(alpha) * np.cos(beta) * np.cos(gamma))
        inner_term = max(inner_term, 1e-8)
        vol_factor = ba * ca * np.sqrt(inner_term)
        a = (volume / vol_factor) ** (1.0 / 3.0)
        b = a * ba
        c = a * ca
        return np.array([a, b, c, alpha_deg, beta_deg, gamma_deg])

    else:
        raise ValueError(f"Unknown lattice type: {ltype}")


def lattice_params_to_cell(params: np.ndarray) -> np.ndarray:
    """Convert [a, b, c, alpha, beta, gamma] to a 3x3 cell matrix."""
    a, b, c, alpha, beta, gamma = params
    lat = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    return np.array(lat.matrix, dtype=float)


def n_free_lattice_params(sg: int) -> int:
    """Number of free lattice parameters for the SG's lattice type."""
    ltype = sg_lattice_type(sg)
    return {
        "cubic": 0,
        "tetragonal": 1,
        "hexagonal": 1,
        "orthorhombic": 2,
        "monoclinic": 3,
        "triclinic": 5,
    }.get(ltype, 5)


def lattice_free_param_bounds(sg: int) -> list:
    """Bounds for free lattice parameters (for scipy.optimize)."""
    ltype = sg_lattice_type(sg)
    if ltype == "cubic":
        return []
    elif ltype in ("tetragonal", "hexagonal"):
        return [(0.2, 10.0)]
    elif ltype == "orthorhombic":
        return [(0.2, 10.0), (0.2, 10.0)]
    elif ltype == "monoclinic":
        return [(0.2, 10.0), (0.2, 10.0), (30.0, 150.0)]
    else:
        return [(0.2, 10.0), (0.2, 10.0), (30.0, 150.0), (30.0, 150.0), (30.0, 150.0)]


# ---------------------------------------------------------------------------
# Fast AMD computation (direct cKDTree, no augmented machinery)
# ---------------------------------------------------------------------------

def fast_amd(cart_coords: np.ndarray, cell: np.ndarray, k: int = 100,
              n_images: int = 3) -> np.ndarray:
    """Compute geometric AMD using cKDTree on periodic images.

    Much faster than xtaldist's augmented AMD for pure geometric case.
    """
    frac = cart_coords @ np.linalg.inv(cell)
    frac = np.mod(frac, 1.0)
    cart = frac @ cell

    # Generate periodic images
    images = []
    for dx in range(-n_images, n_images + 1):
        for dy in range(-n_images, n_images + 1):
            for dz in range(-n_images, n_images + 1):
                shift = np.array([dx, dy, dz]) @ cell
                images.append(cart + shift)
    all_pts = np.vstack(images)

    tree = cKDTree(all_pts)
    # Query k+1 neighbors (first is self)
    dists, _ = tree.query(cart, k=k + 1)
    # Sentinel masking: clip near-zero self-distances to 1e-12
    # to prevent zero-division / NaN propagation in L-BFGS finite differences
    dists = np.maximum(dists[:, 1:], 1e-12)
    return dists.mean(axis=0)


def fast_amd_normalized(cart_coords: np.ndarray, cell: np.ndarray, k: int = 100) -> np.ndarray:
    """AMD normalized by characteristic length (V/n)^(1/3)."""
    n = len(cart_coords)
    vol = abs(np.linalg.det(cell))
    lc = (vol / n) ** (1.0 / 3.0)
    amd = fast_amd(cart_coords, cell, k=k)
    return amd / lc


def min_interatomic_distance(cart_coords: np.ndarray, cell: np.ndarray,
                              n_images: int = 3) -> float:
    """Minimum interatomic distance in the periodic structure."""
    frac = cart_coords @ np.linalg.inv(cell)
    frac = np.mod(frac, 1.0)
    cart = frac @ cell

    images = []
    for dx in range(-n_images, n_images + 1):
        for dy in range(-n_images, n_images + 1):
            for dz in range(-n_images, n_images + 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                shift = np.array([dx, dy, dz]) @ cell
                images.append(cart + shift)
    all_pts = np.vstack(images)

    tree = cKDTree(all_pts)
    dists, _ = tree.query(cart, k=1)
    return float(dists.min())


# ---------------------------------------------------------------------------
# Stage 1: Lattice optimization (grid search)
# ---------------------------------------------------------------------------

def get_primitive_cell_from_conventional(sg: int, cell: np.ndarray) -> np.ndarray:
    """Exact algebraic extraction of the primitive cell from a conventional cell matrix.
    Uses the transformation matrix dictated by the space group centering.
    """
    symbol = PMGSpaceGroup.from_int_number(sg).symbol
    lattice_type = symbol[0]

    # Transformation matrices (T @ Conv_Cell = Prim_Cell)
    if lattice_type == 'P':
        T = np.eye(3)
    elif lattice_type == 'I':
        T = np.array([
            [-0.5,  0.5,  0.5],
            [ 0.5, -0.5,  0.5],
            [ 0.5,  0.5, -0.5]
        ])
    elif lattice_type == 'F':
        T = np.array([
            [ 0.0,  0.5,  0.5],
            [ 0.5,  0.0,  0.5],
            [ 0.5,  0.5,  0.0]
        ])
    elif lattice_type == 'C':
        T = np.array([
            [ 0.5,  0.5,  0.0],
            [-0.5,  0.5,  0.0],
            [ 0.0,  0.0,  1.0]
        ])
    elif lattice_type == 'A':
        T = np.array([
            [ 1.0,  0.0,  0.0],
            [ 0.0,  0.5,  0.5],
            [ 0.0, -0.5,  0.5]
        ])
    elif lattice_type == 'B':
        T = np.array([
            [ 0.5,  0.0,  0.5],
            [ 0.0,  1.0,  0.0],
            [-0.5,  0.0,  0.5]
        ])
    elif lattice_type == 'R':
        # Obverse setting (standard for R space groups in hex axes)
        T = np.array([
            [ 2/3,  1/3,  1/3],
            [-1/3,  1/3,  1/3],
            [-1/3, -2/3,  1/3]
        ])
    else:
        T = np.eye(3)

    prim_matrix = T @ cell

    # Niggli-reduce to ensure standard XTALDIST primitive cell matching
    return Lattice(prim_matrix).get_niggli_reduced_lattice().matrix


def optimize_lattice(sg: int, volume: float, amd_lat_target: np.ndarray,
                     k_lat: int = 200, n_grid: int = 200) -> np.ndarray:
    """Optimize lattice parameters via grid search (fast for 1-2 free params).

    Returns the best [a, b, c, alpha, beta, gamma] in standard setting.
    """
    n_free = n_free_lattice_params(sg)
    centering = get_centering_factor(sg)

    if n_free == 0:
        params = standard_lattice_params(sg, volume, [])
        return params

    def eval_lattice(fp):
        params = standard_lattice_params(sg, volume, fp)
        cell = lattice_params_to_cell(params)
        prim = get_primitive_cell_from_conventional(sg, cell)
        amd = lattice_amd(prim, k=k_lat)
        lc = abs(np.linalg.det(prim)) ** (1.0 / 3.0)
        amd_norm = amd / lc
        return np.sum((amd_norm - amd_lat_target) ** 2)

    if n_free == 1:
        # Grid search over single parameter (e.g., c/a for tetragonal/hexagonal)
        lo, hi = lattice_free_param_bounds(sg)[0]
        grid = np.linspace(lo, hi, n_grid)
        losses = [eval_lattice(np.array([g])) for g in grid]
        best_idx = np.argmin(losses)
        best_fp = np.array([grid[best_idx]])
        # Polish with L-BFGS-B
        res = minimize(eval_lattice, best_fp, method="L-BFGS-B",
                       bounds=[(lo, hi)], options=dict(maxiter=100))
        if res.fun < losses[best_idx]:
            best_fp = res.x

    elif n_free == 2:
        # 2D grid search
        (lo1, hi1), (lo2, hi2) = lattice_free_param_bounds(sg)
        g1 = np.linspace(lo1, hi1, n_grid // 5)
        g2 = np.linspace(lo2, hi2, n_grid // 5)
        best_loss = np.inf
        best_fp = None
        for v1 in g1:
            for v2 in g2:
                loss = eval_lattice(np.array([v1, v2]))
                if loss < best_loss:
                    best_loss = loss
                    best_fp = np.array([v1, v2])
        res = minimize(eval_lattice, best_fp, method="L-BFGS-B",
                       bounds=lattice_free_param_bounds(sg), options=dict(maxiter=200))
        if res.fun < best_loss:
            best_fp = res.x
    else:
        # For 3+ params: random sampling + L-BFGS-B
        bounds = lattice_free_param_bounds(sg)
        rng = np.random.default_rng(42)
        best_loss = np.inf
        best_fp = None
        for _ in range(500):
            fp = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
            loss = eval_lattice(fp)
            if loss < best_loss:
                best_loss = loss
                best_fp = fp
        res = minimize(eval_lattice, best_fp, method="L-BFGS-B",
                       bounds=bounds, options=dict(maxiter=500))
        if res.fun < best_loss:
            best_fp = res.x

    params = standard_lattice_params(sg, volume, best_fp)

    # -----------------------------------------------------------------------
    # AXIS STANDARDIZATION
    # Lattice AMD is blind to axis permutations, but Wyckoff algebra is not.
    # We must align the optimized axes with standard ITC/pymatgen conventions.
    # -----------------------------------------------------------------------
    ltype = sg_lattice_type(sg)
    if ltype == "orthorhombic":
        # Standard convention: a <= b <= c
        a, b, c = params[:3]
        params[:3] = sorted([a, b, c])
    elif ltype == "monoclinic":
        # Standard convention: unique axis is b, and a <= c
        a, b, c = params[:3]
        if a > c:
            params[0], params[2] = c, a
    # -----------------------------------------------------------------------

    cell = lattice_params_to_cell(params)
    prim = get_primitive_cell_from_conventional(sg, cell)
    amd = lattice_amd(prim, k=k_lat)
    lc = abs(np.linalg.det(prim)) ** (1.0 / 3.0)
    amd_norm = amd / lc
    dist = np.max(np.abs(amd_norm - amd_lat_target))
    print(f"  [Lattice] SG={sg}: a={params[0]:.4f} b={params[1]:.4f} c={params[2]:.4f} "
          f"α={params[3]:.1f} β={params[4]:.1f} γ={params[5]:.1f}  AMD_err={dist:.2e}")

    return params


# ---------------------------------------------------------------------------
# Wyckoff position parsing and structure building
# ---------------------------------------------------------------------------

def parse_algebraic_coord(coord_str: str, free_values: dict) -> np.ndarray:
    """Parse an algebraic coordinate string like 'x, -y, z+1/2' with given
    free parameter values {'x': 0.3, 'y': 0.4, 'z': 0.5}.

    Returns a (3,) fractional coordinate array.
    """
    parts = [p.strip() for p in coord_str.split(",")]
    coords = []
    for part in parts:
        # Replace fractions like 1/2, 1/4, 3/4
        def replace_frac(m):
            num, den = int(m.group(1)), int(m.group(2))
            return str(num / den)
        expr = re.sub(r'(\d+)/(\d+)', replace_frac, part)
        # Replace free parameters
        for var, val in free_values.items():
            expr = expr.replace(var, str(val))
        # Handle expressions like "-0.0" or "0.5+0.0"
        try:
            val = eval(expr)
        except Exception:
            # Try handling cases like "0.5+0.0" or "-0.0"
            val = 0.0
        coords.append(float(val) % 1.0)
    return np.array(coords)


def get_wyckoff_free_params(sg: int, letter: str) -> list:
    """Return list of free parameter names for a Wyckoff position."""
    wp = WYCKOFF_DB.get_wyckoff_position(sg, letter)
    if wp is None:
        return []
    return wp.free_params


def get_wyckoff_seed_coords(sg: int, letter: str, free_values: dict) -> list:
    """Get all fractional coordinates for a Wyckoff orbit given free param values.

    Uses the algebraic coordinates from the database and parses them.
    """
    wp = WYCKOFF_DB.get_wyckoff_position(sg, letter)
    if wp is None:
        return []
    coords = []
    for ac in wp.algebraic_coordinates:
        c = parse_algebraic_coord(ac, free_values)
        coords.append(c)
    return coords


def build_conventional_structure(sg: int, lattice_params: np.ndarray,
                                 orbit_specs: list, free_param_values: list) -> Structure:
    """Build a conventional cell structure from orbit specs and free param values.

    Args:
        sg: space group number
        lattice_params: [a, b, c, alpha, beta, gamma]
        orbit_specs: list of dicts with 'letter', 'dominant', 'multiplicity'
        free_param_values: flat list of free parameter values for all orbits
                           (in order of orbits that have free params)

    Returns:
        pymatgen Structure in the conventional setting
    """
    a, b, c, alpha, beta, gamma = lattice_params
    lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)

    all_coords = []
    all_species = []

    fp_idx = 0
    for orbit in orbit_specs:
        letter = orbit["letter"]
        comp_dict = orbit.get("composition", None)
        if comp_dict and len(comp_dict) > 1:
            species = Composition(comp_dict)
        else:
            species = orbit["dominant"]
        free_names = get_wyckoff_free_params(sg, letter)

        # Assign free param values for this orbit
        free_values = {}
        for fn in free_names:
            free_values[fn] = free_param_values[fp_idx]
            fp_idx += 1

        # Get coordinates from algebraic description (already the full orbit)
        seed_coords = get_wyckoff_seed_coords(sg, letter, free_values)

        for pt in seed_coords:
            all_coords.append(pt)
            all_species.append(species)

    struct = Structure(lattice, all_species, all_coords)
    return struct


# ---------------------------------------------------------------------------
# Stage 3.5: Exact Combinatorial Late-Fusion Chemistry Solver
# ---------------------------------------------------------------------------
# Replaces the continuous JAX chemistry polish.  Instead of optimising
# unconstrained logits (which can collapse the composition), this solver
# enumerates ALL valid pure-element assignments that strictly satisfy the
# global composition histogram, scores each against the late-fusion
# chemical AMD target (spatially-ordered pure embedding distances), and
# picks the best one.
#
# The target amd_chem_target is the raw chem_embedding_dists from the
# late-fusion R vector: neighbours sorted by spatial distance, distance
# value is pure ||e_j - e_i||, no lc normalisation.
# ---------------------------------------------------------------------------

# --pure_chemistry (2026-12-01; off by default, so earlier runs are reproduced exactly): optimize_chemistry_exact
# returns only pure one-species-per-orbit assignments that satisfy the integer composition (Stage A); the soft
# Transport baseline and the Stage-B mixed orbit are not used. When no pure assignment exists it returns None and
# appends the reason to PURE_LOG (multiplicities | counts_sum | no_pure_assignment); a truncated enumeration
# (MAX_ASSIGNMENTS reached) is scored as enumerated and logged as "truncated".
PURE_LOG = []


def optimize_chemistry_exact(final_struct: Structure, orbit_specs: list,
                             amd_chem_target: np.ndarray, comp_hist: np.ndarray,
                             element_dict: dict, k: int = 50,
                             transport_matrix: np.ndarray = None,
                             num_elements: int = 89,
                             verbose: bool = False,
                             featuriser_scoring: bool = False,
                             pure_only: bool = False) -> Structure:
    """Exact Combinatorial Late-Fusion Chemistry Solver.

    pure_only: see PURE_LOG above (--pure_chemistry).

    featuriser_scoring (S2, COMPUTE_PLAN 2026-11-23): score assignments exactly as the featuriser
    computes AMD_chem (xtaldist.fusion.compute_amd_late_fusion with xtaldist.io.site_embedding):
    unit-normalised site embeddings and the trailing equidistant shell completed before truncation
    to k. Default False keeps the original scoring (raw embeddings, shell cut at k).

    Two-stage approach:
      Stage A: Enumerate all valid pure-element assignments that strictly
               satisfy the integer-rounded composition histogram.  Score each
               against the late-fusion AMD target.
      Stage B: If the best pure assignment has non-zero loss, try disordered
               assignments: split one orbit into a 2-element mixture to match
               the exact fractional composition histogram.  Score using
               weighted embeddings.

    Fallback guard: the Transport Model's actual per-site predictions
    (including disorder) are scored as a baseline.  The exact solver's result
    is only accepted if it achieves a lower AMD_chem loss than the Transport
    baseline.

    Args:
        transport_matrix: (n_sites, num_elements) Transport Model predictions.
                          If None, no fallback guard is applied.
        num_elements: number of elements in the periodic table dimension.
    """
    n_atoms_total = len(final_struct)
    n_orbits = len(orbit_specs)
    chem_dim = len(next(iter(element_dict.values())))

    # Normalise comp_hist to fractions if it stores atom counts
    comp_sum = float(comp_hist.sum())
    if comp_sum > 1.5:
        comp_hist = comp_hist / comp_sum

    # Build element matrix (num_elements × chem_dim)
    element_matrix = np.zeros((num_elements, chem_dim))
    for ei, el in enumerate(ELEMENT_LIST[:num_elements]):
        if el in element_dict:
            element_matrix[ei] = element_dict[el]

    # --- Precompute spatial neighbour ordering ONCE via cKDTree ---
    cart = final_struct.cart_coords
    cell = np.array(final_struct.lattice.matrix, dtype=float)

    n_images = 3
    frac_coords = cart @ np.linalg.inv(cell)
    frac_coords = np.mod(frac_coords, 1.0)
    cart_wrapped = frac_coords @ cell

    images_spatial = []
    for dx in range(-n_images, n_images + 1):
        for dy in range(-n_images, n_images + 1):
            for dz in range(-n_images, n_images + 1):
                shift = np.array([dx, dy, dz]) @ cell
                images_spatial.append(cart_wrapped + shift)
    all_spatial = np.vstack(images_spatial)

    tree = cKDTree(all_spatial)
    neighbor_dists, idxs = tree.query(cart_wrapped, k=k + 1)
    # Drop self (index 0), keep spatial distances for shell grouping
    neighbor_dists = neighbor_dists[:, 1:]  # (n_atoms, k)
    target_atom_idxs = (idxs[:, 1:] % n_atoms_total)  # (n_atoms, k)

    # Precompute shell groups for each site (indices into the k-length array
    # that belong to the same equidistant spatial shell). This matches
    # XTALDIST's _knearest_spatial_completed + chem_multiplicity_average=True.
    _SHELL_TOL = 1e-3
    site_shell_groups = []  # list of list of (start, end) slices per site
    for i in range(n_atoms_total):
        d = neighbor_dists[i]
        groups = []
        start = 0
        for s in range(1, k + 1):
            if s == k or (d[s] - d[start]) > _SHELL_TOL:
                groups.append((start, s))
                start = s
        site_shell_groups.append(groups)

    if featuriser_scoring:
        from xtaldist.fusion import _knearest_spatial_completed
        _fd, _fi = _knearest_spatial_completed(final_struct, k, tol=_SHELL_TOL)
        _f_idx = [np.asarray(ix, dtype=int) for ix in _fi]
        _f_groups = []
        for d in _fd:
            d = np.asarray(d)
            g, start = [], 0
            for s_ in range(1, len(d) + 1):
                if s_ == len(d) or (d[s_] - d[start]) > _SHELL_TOL:
                    g.append((start, s_))
                    start = s_
            _f_groups.append(g)

    def _score_site_emb_featuriser(site_emb):
        norms = np.linalg.norm(site_emb, axis=1, keepdims=True)
        if site_emb.shape[1] > 1:
            site_emb = np.where(norms > 0, site_emb / np.where(norms > 0, norms, 1.0), site_emb)
        chem_rows = np.zeros((n_atoms_total, k))
        for i in range(n_atoms_total):
            raw = np.linalg.norm(site_emb[_f_idx[i]] - site_emb[i], axis=1)
            avg = raw.copy()
            for (a, b) in _f_groups[i]:
                avg[a:b] = raw[a:b].mean()
            chem_rows[i] = avg[:k]
        amd_chem = chem_rows.mean(axis=0)
        return float(np.sum((amd_chem - amd_chem_target[:k]) ** 2))

    def _score_site_emb(site_emb):
        """Compute late-fusion AMD_chem loss with shell averaging
        (chem_multiplicity_average=True) for a given (n_atoms, chem_dim) embedding array."""
        if featuriser_scoring:
            return _score_site_emb_featuriser(site_emb)
        emb_i = site_emb[:, None, :]
        emb_j = site_emb[target_atom_idxs]
        de = np.sqrt(np.sum((emb_i - emb_j) ** 2, axis=-1) + 1e-16)  # (n_atoms, k)

        # Average chemical distances within each equidistant shell
        chem_rows = np.zeros((n_atoms_total, k))
        for i in range(n_atoms_total):
            for (start, end) in site_shell_groups[i]:
                chem_rows[i, start:end] = de[i, start:end].mean()

        amd_chem = chem_rows.mean(axis=0)
        return float(np.sum((amd_chem - amd_chem_target[:k]) ** 2))

    def _score_assignment(assignment_per_orbit):
        """Score an assignment where each orbit gets either a pure element
        (str) or a Composition-like dict {el: frac}."""
        site_emb = np.zeros((n_atoms_total, chem_dim))
        atom_idx = 0
        species_list = []
        for orbit_idx, assign in enumerate(assignment_per_orbit):
            m = orbit_mults[orbit_idx]
            if isinstance(assign, str):
                # Pure element
                emb = element_dict.get(assign, np.zeros(chem_dim))
                site_emb[atom_idx:atom_idx + m] = emb
                species_list.extend([assign] * m)
            elif isinstance(assign, dict):
                # Mixed occupancy — weighted embedding
                weighted = np.zeros(chem_dim)
                for el, w in assign.items():
                    weighted += w * element_dict.get(el, np.zeros(chem_dim))
                site_emb[atom_idx:atom_idx + m] = weighted
                comp = Composition({el: w for el, w in assign.items()})
                species_list.extend([comp] * m)
            atom_idx += m
        return _score_site_emb(site_emb), species_list

    orbit_mults = [spec['multiplicity'] for spec in orbit_specs]

    # --- Safety: total multiplicities must match atom count ---
    if sum(orbit_mults) != n_atoms_total:
        if pure_only:
            PURE_LOG.append("multiplicities")
            return None
        return final_struct

    # --- Fallback guard: compute Transport baseline ---
    transport_loss = float('inf')
    if verbose:
        print(f"      [ExactSolver] Computing Transport baseline...")
    if transport_matrix is not None and not pure_only:
        transport_assignment = []
        for i, spec in enumerate(orbit_specs):
            site_idx = spec['site_idx']
            site_dist = transport_matrix[site_idx].copy()
            # Normalise to probabilities
            total = site_dist.sum()
            if total > 1e-8:
                site_dist = site_dist / total
            # Build composition dict from Transport prediction
            comp_dict = {}
            for ei in range(num_elements):
                if site_dist[ei] > 0.01:
                    comp_dict[ELEMENT_LIST[ei]] = float(site_dist[ei])
            if not comp_dict:
                # Fallback to dominant from spec
                comp_dict = {spec['dominant']: 1.0}
            # Normalise
            total = sum(comp_dict.values())
            comp_dict = {e: v / total for e, v in comp_dict.items()}
            if len(comp_dict) == 1:
                transport_assignment.append(list(comp_dict.keys())[0])
            else:
                transport_assignment.append(comp_dict)

        try:
            transport_loss, _ = _score_assignment(transport_assignment)
        except Exception:
            transport_loss = float('inf')

        if verbose:
            print(f"      [ExactSolver] Transport baseline loss: {transport_loss:.6f}")
            print(f"      [ExactSolver] Transport assignment: {transport_assignment}")

    # --- Stage A: Pure integer assignment search ---
    elem_counts = {}
    for ei, frac_val in enumerate(comp_hist):
        if frac_val > 1e-4:
            count = int(round(frac_val * n_atoms_total))
            if count > 0:
                elem_counts[ELEMENT_LIST[ei]] = count

    if sum(elem_counts.values()) != n_atoms_total:
        if pure_only:
            PURE_LOG.append("counts_sum")
            return None
        # Integer decomposition fails — return Transport baseline if available
        if verbose:
            print(f"      [ExactSolver] Integer decomposition fails: "
                  f"{elem_counts} (sum={sum(elem_counts.values())}) != {n_atoms_total}")
            print(f"      [ExactSolver] Falling back to Transport baseline")
        if transport_loss < float('inf'):
            try:
                _, sp_list = _score_assignment(transport_assignment)
                return Structure(final_struct.lattice, sp_list, final_struct.frac_coords)
            except Exception:
                pass
        return final_struct

    MAX_ASSIGNMENTS = 10000
    assignments = []

    def recurse(orbit_idx, current_assignment, current_counts):
        if len(assignments) >= MAX_ASSIGNMENTS:
            return
        if orbit_idx == len(orbit_mults):
            assignments.append(list(current_assignment))
            return
        m = orbit_mults[orbit_idx]
        for el, count in current_counts.items():
            if count >= m:
                current_counts[el] -= m
                current_assignment.append(el)
                recurse(orbit_idx + 1, current_assignment, current_counts)
                current_assignment.pop()
                current_counts[el] += m

    recurse(0, [], dict(elem_counts))

    if verbose:
        print(f"      [ExactSolver] Stage A: {len(assignments)} valid pure assignments "
              f"(elem_counts={elem_counts}, orbit_mults={orbit_mults})")

    # Score all pure assignments
    best_pure_loss = float('inf')
    best_pure_assignment = None
    if pure_only and len(assignments) >= MAX_ASSIGNMENTS:
        PURE_LOG.append("truncated")
    if assignments and (len(assignments) < MAX_ASSIGNMENTS or pure_only):
        for assignment in assignments:
            try:
                loss, _ = _score_assignment(assignment)
                if loss < best_pure_loss:
                    best_pure_loss = loss
                    best_pure_assignment = assignment
            except Exception:
                continue

        if verbose and best_pure_assignment is not None:
            print(f"      [ExactSolver] Best pure assignment: {best_pure_assignment}")
            print(f"      [ExactSolver] Best pure loss: {best_pure_loss:.6f}")

    # --- Stage B: Disorder refinement ---
    # Try splitting orbits into 2-element mixtures to match the exact
    # fractional composition.  This runs in two cases:
    #   (a) Pure assignments exist but have non-zero loss
    #   (b) No pure assignments exist (composition doesn't decompose into
    #       orbit-sized integer chunks) — use Transport assignment as base
    if pure_only:
        if best_pure_assignment is None:
            PURE_LOG.append("no_pure_assignment")
            return None
        _, sp_list = _score_assignment(best_pure_assignment)
        return Structure(final_struct.lattice, sp_list, final_struct.frac_coords)

    best_loss = best_pure_loss
    best_assignment = best_pure_assignment

    # Determine base assignment for disorder refinement
    if best_pure_assignment is not None:
        disorder_base = best_pure_assignment
        disorder_base_loss = best_pure_loss
    elif transport_loss < float('inf'):
        disorder_base = transport_assignment
        disorder_base_loss = transport_loss
    else:
        disorder_base = None
        disorder_base_loss = float('inf')

    if disorder_base is not None:
        if verbose:
            print(f"      [ExactSolver] Stage B: Disorder refinement (base={'pure' if best_pure_assignment is not None else 'transport'})")
        # Compute exact fractional atom counts
        exact_counts = {}
        for ei, frac_val in enumerate(comp_hist):
            if frac_val > 1e-4:
                exact_counts[ELEMENT_LIST[ei]] = frac_val * n_atoms_total

        # Compute integer counts from base assignment
        base_counts = {}
        for orbit_idx, assign in enumerate(disorder_base):
            m = orbit_mults[orbit_idx]
            if isinstance(assign, str):
                base_counts[assign] = base_counts.get(assign, 0) + m
            elif isinstance(assign, dict):
                for el, w in assign.items():
                    base_counts[el] = base_counts.get(el, 0) + w * m

        # Find element pairs where integer != fractional
        all_elements = set(list(exact_counts.keys()) + list(base_counts.keys()))
        for el in all_elements:
            exact = exact_counts.get(el, 0.0)
            integer = base_counts.get(el, 0)
            diff = exact - integer
            if abs(diff) < 1e-6:
                continue

            for el2 in all_elements:
                if el2 == el:
                    continue
                exact2 = exact_counts.get(el2, 0.0)
                integer2 = base_counts.get(el2, 0)
                diff2 = exact2 - integer2
                if abs(diff2) < 1e-6:
                    continue
                if (diff > 0 and diff2 < 0) or (diff < 0 and diff2 > 0):
                    if diff2 < 0:
                        excess_el = el2
                        deficit_el = el
                        excess_amt = abs(diff2)
                    else:
                        excess_el = el
                        deficit_el = el2
                        excess_amt = abs(diff)

                    for orbit_idx, orbit_assign in enumerate(disorder_base):
                        m = orbit_mults[orbit_idx]
                        # Can only split pure-element orbits
                        if not isinstance(orbit_assign, str):
                            continue
                        if orbit_assign != excess_el:
                            continue
                        delta = excess_amt / m
                        if delta <= 0 or delta >= 1:
                            continue
                        mixed = list(disorder_base)
                        mixed[orbit_idx] = {excess_el: 1.0 - delta,
                                           deficit_el: delta}
                        try:
                            loss, _ = _score_assignment(mixed)
                            if verbose and loss < best_loss:
                                print(f"      [ExactSolver]   Mixed orbit {orbit_idx}: "
                                      f"{excess_el}={1.0-delta:.3f}+{deficit_el}={delta:.3f} "
                                      f"-> loss={loss:.6f} (improved)")
                            if loss < best_loss:
                                best_loss = loss
                                best_assignment = mixed
                        except Exception:
                            continue

    # --- Final selection: compare against Transport baseline ---
    if verbose:
        print(f"      [ExactSolver] Final: best_loss={best_loss:.6f}, transport_loss={transport_loss:.6f}")
        if best_assignment is not None:
            print(f"      [ExactSolver] Final assignment: {best_assignment}")
        winner = 'exact' if (best_assignment is not None and best_loss < transport_loss) else 'transport'
        print(f"      [ExactSolver] Winner: {winner}")

    if best_assignment is not None and best_loss < transport_loss:
        try:
            _, sp_list = _score_assignment(best_assignment)
            return Structure(final_struct.lattice, sp_list, final_struct.frac_coords)
        except Exception:
            pass

    # Transport baseline is better (or exact solver failed)
    if transport_loss < float('inf'):
        try:
            _, sp_list = _score_assignment(transport_assignment)
            return Structure(final_struct.lattice, sp_list, final_struct.frac_coords)
        except Exception:
            pass

    return final_struct


def get_free_param_info(sg: int, orbit_specs: list):
    """Return info about free parameters across all orbits.

    Returns:
        free_param_names: flat list of names like ['z', 'z', 'x', ...]
        free_param_bounds: list of (min, max) bounds for each
        n_free: total count
    """
    free_param_names = []
    free_param_bounds = []
    for orbit in orbit_specs:
        letter = orbit["letter"]
        free_names = get_wyckoff_free_params(sg, letter)
        for fn in free_names:
            free_param_names.append(fn)
            free_param_bounds.append((0.0, 1.0))

    return free_param_names, free_param_bounds, len(free_param_names)


# ---------------------------------------------------------------------------
# Stage 2: Wyckoff free parameter optimization (random + L-BFGS-B)
# ---------------------------------------------------------------------------

MAX_SEED_SLOTS = 8  # refinement slots available to extra seeds per candidate
SEED_EXACT = 1e-3   # L-inf residual at which a refined extra seed ends the refinement step (= S1b exact_stop)


def optimize_wyckoff_params(sg: int, lattice_params: np.ndarray,
                            orbit_specs: list, amd_geom_target: np.ndarray,
                            k: int = 100, n_random: int = None,
                            n_restarts: int = None,
                            coarse_threshold: float = 0.3,
                            force_jax_polish: bool = False,
                            n_random_mult: int = 1, n_restarts_mult: int = 1,
                            seed: int = 42, extra_seeds=None) -> list:
    """Optimize free Wyckoff parameters with linear scaling and a coarse low-pass filter.

    Tier 1: Lightweight linear-scaled random sampling to ping the landscape.
            If best L-inf error exceeds coarse_threshold, skip JAX polish entirely.
    Tier 2: JAX gradient-based refinement on surviving candidates.

    extra_seeds: optional (M, n_free) array, or list of such arrays in priority order (retrieval, then
            coordinate prior; coord_diffusion/). They replace random samples in the refinement step (up to
            MAX_SEED_SLOTS slots per group, at most half of n_restarts in total), are refined first in
            group order, and end the refinement step when one reaches an exact fit
            (L-inf < SEED_EXACT), so a seeded fit never uses more refinements than an unseeded one; the
            lowest-MSE result is kept as before. None reproduces the original search.
    """
    free_names, bounds, n_free = get_free_param_info(sg, orbit_specs)

    if n_free == 0:
        print(f"  [Wyckoff] No free parameters to optimize")
        return []

    # --- LINEAR SCALING ---
    if n_random is None:
        if n_free >= 8:
            n_random = min(800, 40 + 30 * n_free)
        else:
            n_random = min(300, 30 + 15 * n_free)
    if n_restarts is None:
        n_restarts = min(12, 1 + n_free // 2)
    if n_random_mult != 1 or n_restarts_mult != 1:  # wider search (I-n): caps 3200 / 36
        n_random = min(3200, n_random * n_random_mult)
        n_restarts = min(36, n_restarts * n_restarts_mult)

    # Adaptive coarse threshold: scales with n_free so high-param configs
    # get a chance at JAX polish instead of being rejected outright.
    effective_coarse_threshold = max(coarse_threshold, 0.04 * n_free)

    cell = lattice_params_to_cell(lattice_params)
    centering = get_centering_factor(sg)

    amd_geom_target_k = amd_geom_target[:k]
    min_dist_threshold = 0.8
    n_tried = 0

    def build_and_eval(params):
        try:
            struct = build_conventional_structure(sg, lattice_params, orbit_specs, list(params))
            cart = struct.cart_coords
            n_atoms = len(cart)
            if n_atoms < 2:
                return 1e10, 1e10, False

            min_d = min_interatomic_distance(cart, cell)
            if min_d < min_dist_threshold:
                return 1e10, 1e10, False

            amd_norm = fast_amd_normalized(cart, cell, k=k)
            if not np.all(np.isfinite(amd_norm)):
                return 1e10, 1e10, False

            diff = amd_norm - amd_geom_target_k
            mse_loss = float(np.sum(diff ** 2))
            linf_error = float(np.max(np.abs(diff)))

            if not np.isfinite(mse_loss):
                return 1e10, 1e10, False
            return mse_loss, linf_error, True
        except Exception:
            return 1e10, 1e10, False

    rng = np.random.default_rng(seed)
    valid_samples = []
    valid_mse_losses = []
    valid_linf_errors = []

    discrete_grid = np.array([
        0.0, 0.125, 0.1667, 0.25, 0.3333, 0.375, 0.5,
        0.625, 0.6667, 0.75, 0.8333, 0.875
    ])

    # --- TIER 1: Coarse Low-Pass Filter ---
    while len(valid_samples) < n_random and n_tried < n_random * 10:
        if rng.random() < 0.5:
            fp = rng.choice(discrete_grid, size=n_free)
        else:
            fp = np.array([rng.uniform(b[0], b[1]) for b in bounds])

        fp = np.clip(fp, bounds[0][0], bounds[0][1])
        mse_loss, linf_error, valid = build_and_eval(fp)
        n_tried += 1
        if valid:
            valid_samples.append(fp)
            valid_mse_losses.append(mse_loss)
            valid_linf_errors.append(linf_error)

    # Extra seeds come as groups in priority order (retrieval, then coordinate prior). Each group takes up to
    # MAX_SEED_SLOTS refinement slots, ranked within the group by unrefined residual; all groups together take
    # at most half of the n_restarts slots; the remaining slots go to the best random samples. Seeds are
    # refined first, in group order, and an exact fit ends the refinement step.
    groups = [] if extra_seeds is None else (
        [extra_seeds] if isinstance(extra_seeds, np.ndarray) else list(extra_seeds))
    cap = n_restarts // 2 if valid_samples else n_restarts
    seeds, seed_mse, seed_linf = [], [], []
    for grp in groups:  # priority order (retrieval, then coordinate prior); each group ranked by residual
        cand = []
        for x in ([] if grp is None else grp):
            if len(x) != n_free:
                continue
            x = np.clip(np.asarray(x, float) % 1.0, bounds[0][0], bounds[0][1])
            m, l, ok = build_and_eval(x)
            if ok:
                cand.append((m, l, x))
        cand.sort(key=lambda t: t[0])
        for m, l, x in cand[:min(MAX_SEED_SLOTS, cap - len(seeds))]:
            seeds.append(x); seed_mse.append(m); seed_linf.append(l)
    n_seed = len(seeds)
    seed_order = list(range(n_seed))

    if not valid_samples and not seeds:
        print(f"  [Wyckoff] No valid samples found! Using midpoints.")
        fp = np.array([(lo + hi) / 2 for lo, hi in bounds])
        return list(fp)

    order = np.argsort(valid_mse_losses) if valid_samples else np.array([], int)
    starts = [seeds[j] for j in seed_order] + [valid_samples[i] for i in order[:n_restarts - n_seed]]
    init = [(seed_mse[j], seed_linf[j], seeds[j]) for j in seed_order] + \
           [(valid_mse_losses[i], valid_linf_errors[i], valid_samples[i]) for i in order[:1]]
    best_mse, best_linf, best_fp = min(init, key=lambda t: t[0])

    # --- THE GATE: Coarse Reject (adaptive) ---
    if best_linf > effective_coarse_threshold and not force_jax_polish:
        print(f"  [Wyckoff] Coarse reject: {n_free} params, L-inf={best_linf:.4f} > {effective_coarse_threshold:.4f}. Skipping JAX polish.")
        return list(best_fp)

    if best_linf > effective_coarse_threshold and force_jax_polish:
        print(f"  [Wyckoff] Coarse bypass (forced): {n_free} params, L-inf={best_linf:.4f} > {effective_coarse_threshold:.4f}. Running JAX polish anyway...")
    else:
        print(f"  [Wyckoff] Coarse passed: {n_free} params, best L-inf={best_linf:.4f} <= {effective_coarse_threshold:.4f}. Starting JAX polish ({len(starts)} restarts, {n_seed} from extra seeds)...")

    # --- TIER 2: Deep JAX Polish ---
    from jax_polish import jax_polish_wyckoff
    for i_start, x0 in enumerate(starts):
        refined = jax_polish_wyckoff(
            sg, lattice_params, orbit_specs, amd_geom_target,
            x0, bounds, k=k, maxiter=250, wyckoff_db=WYCKOFF_DB,
        )
        refined_mse, refined_linf, refined_valid = build_and_eval(refined)
        if refined_valid and refined_mse < best_mse:
            best_mse = refined_mse
            best_linf = refined_linf
            best_fp = refined
        if i_start < n_seed and best_linf < SEED_EXACT:  # extra seeds are refined first; stop on an exact fit
            print(f"  [Wyckoff] Exact fit from extra seed {i_start + 1}/{n_seed}; skipping {len(starts) - i_start - 1} restarts")
            break

    print(f"  [Wyckoff] Polished: {n_free} params, {len(valid_samples)}/{n_tried} sampled, L-inf={best_linf:.4f}")
    return list(best_fp)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_cache_data(cache_path, idx):
    with h5py.File(cache_path, "r") as f:
        r_vec_raw = f["r_vector"][idx].astype(np.float32)
        if "gaussian_descriptors" in f:
            r_vec_raw = np.concatenate([r_vec_raw, f["gaussian_descriptors"][idx].astype(np.float32)])
        lattice_params_recovered = f["lattice_params"][idx].astype(np.float64)
        pymatgen_prim_params = f["pymatgen_prim_params"][idx].astype(np.float64)
        true_n = int(f["count"][idx])
        true_sg = int(f["sg"][idx])
        true_wyckoff = f["wyckoff_hist"][idx].astype(np.float32)
        comp_hist = f["composition_histogram"][idx].astype(np.float32)
        assignment_matrix = f["assignment_matrix"][idx]

        # Extract amd_lat and amd_geom from r_vector
        # R = [lc_geo(1), geo_shape(k), chem_embedding_dists(k), lc_lat(1),
        #      lat_shape(k_lat), composition_descriptor(D), gaussian...]
        k = 200
        k_lat = 200
        amd_geom_target = r_vec_raw[1:1+k]           # geo_shape (normalized by lc_geo)
        scale_lattice = r_vec_raw[1+2*k]              # lc_lat
        amd_lat_target = r_vec_raw[1+2*k+1:1+2*k+1+k_lat]  # lat_shape (normalized by lc_lat)

    return {
        "r_vector": r_vec_raw,
        "lattice_params_recovered": lattice_params_recovered,
        "pymatgen_prim_params": pymatgen_prim_params,
        "true_n": true_n,
        "true_sg": true_sg,
        "true_wyckoff": true_wyckoff,
        "comp_hist": comp_hist,
        "assignment_matrix": assignment_matrix,
        "amd_geom_target": amd_geom_target,
        "amd_lat_target": amd_lat_target,
        "k": k,
        "k_lat": k_lat,
    }


def build_orbit_specs(sg, wyckoff_hist, transport_matrix, num_elements=89, threshold=0.05):
    """Build orbit specs with conventional multiplicities and element assignments."""
    centering = WYCKOFF_DB.get_centering_factor(sg)
    orbit_specs = []
    for site_idx in range(27):
        count = int(wyckoff_hist[site_idx])
        if count <= 0:
            continue
        letter = IDX_TO_WYCKOFF[site_idx]
        prim_mult = WYCKOFF_DB.get_primitive_multiplicity(sg, letter)
        conv_mult = int(round(prim_mult * centering))

        site_dist = transport_matrix[site_idx]
        total = site_dist.sum()
        site_frac = site_dist / total if total > 1e-8 else site_dist

        comp = {}
        for ei in range(num_elements):
            if site_frac[ei] >= threshold:
                comp[ELEMENT_LIST[ei]] = float(site_frac[ei])
        if not comp:
            ei = int(site_dist.argmax())
            comp[ELEMENT_LIST[ei]] = 1.0
        comp_sum = sum(comp.values())
        if comp_sum > 1e-8:
            comp = {e: v / comp_sum for e, v in comp.items()}

        dominant = max(comp.items(), key=lambda x: x[1])[0]

        for orbit_idx in range(count):
            orbit_specs.append({
                "letter": letter,
                "multiplicity": conv_mult,
                "composition": comp,
                "dominant": dominant,
                "site_idx": site_idx,
                "orbit_idx": orbit_idx,
            })
    return orbit_specs


def reconstruct_sample(idx, cache_path, parquet_path, device="cpu", k=200, k_lat=200):
    """Full reconstruction pipeline for a single sample."""
    import time
    from eval_pipeline import (
        load_nsg_model, load_wyckoff_model, load_transport_model,
        phase1_nsg, phase2_wyckoff, phase3_transport, verify_candidate,
    )

    root = Path(__file__).resolve().parent

    print(f"\n{'='*70}")
    print(f"RECONSTRUCTING SAMPLE idx={idx}")
    print(f"{'='*70}")

    t_start = time.time()

    # Load data
    data = load_cache_data(cache_path, idx)
    true_n = data["true_n"]
    true_sg = data["true_sg"]
    true_wyckoff = data["true_wyckoff"]

    # Load real structure
    df = pd.read_parquet(parquet_path,
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    cell = np.vstack(df.iloc[idx]["cell"]).astype(np.float64)
    positions = np.vstack(df.iloc[idx]["positions"]).astype(np.float64)
    atomic_numbers = [int(z) for z in df.iloc[idx]["atomic_numbers"].tolist()]
    real_struct = Structure(lattice=cell, species=atomic_numbers, coords=positions,
                            coords_are_cartesian=True)

    sga = SpacegroupAnalyzer(real_struct, symprec=0.1)
    real_prim = sga.get_primitive_standard_structure()
    real_conv = sga.get_conventional_standard_structure()

    print(f"\nReal structure: {len(real_struct)} atoms, SG={true_sg}, N={true_n}")
    print(f"  Real lattice (from parquet): {real_struct.lattice.parameters}")
    print(f"  Real primitive: {len(real_prim)} atoms, lattice={real_prim.lattice.parameters}")
    print(f"  Real conventional: {len(real_conv)} atoms, lattice={real_conv.lattice.parameters}")
    print(f"  Recovered lattice (AMD): {data['lattice_params_recovered']}")
    print(f"  pymatgen prim params:    {data['pymatgen_prim_params']}")

    # Run prediction pipeline to get transport matrix
    r_vector = torch.from_numpy(data["r_vector"]).unsqueeze(0).to(device)
    lat_tensor = torch.from_numpy(data["lattice_params_recovered"].astype(np.float32)).unsqueeze(0).to(device)
    comp_hist = torch.from_numpy(data["comp_hist"]).unsqueeze(0).to(device)

    nsg_model, _ = load_nsg_model(root / "n_sg" / "checkpoints_n_sg" / "best_model.pt", device)
    wyckoff_model, _ = load_wyckoff_model(root / "wyckoff" / "checkpoints_wyckoff_ranker" / "best_model.pt", device)
    transport_model, tcfg = load_transport_model(root / "transport" / "checkpoints_transport" / "best_model.pt", device)
    num_elements = tcfg.get("num_elements", 89)

    top_n, top_sg, _ = phase1_nsg(nsg_model, r_vector, lat_tensor, device, top_k=5)
    candidates, _, _, _ = phase2_wyckoff(wyckoff_model, r_vector, lat_tensor,
        top_n, top_sg, device, top_k_wyckoff=30,
        true_n=true_n, true_sg=true_sg, true_wyckoff=true_wyckoff)
    transport_results = phase3_transport(transport_model, r_vector, lat_tensor,
        comp_hist, candidates, device, batch_size=64)

    # Find true candidate (use true N, SG, Wyckoff)
    true_cand = None
    true_tres = None
    true_assignment_t = data["assignment_matrix"].T.astype(np.float32)
    for ci, (cand, tres) in enumerate(zip(candidates, transport_results)):
        v = verify_candidate(cand, tres, true_n, true_sg, true_wyckoff,
                             true_assignment_t, data["comp_hist"], num_elements)
        if v["n_match"] and v["sg_match"] and v["wyckoff_match"]:
            true_cand = cand
            true_tres = tres
            break

    if true_cand is None:
        print("\n  No true candidate found! Skipping.")
        return None

    sg = true_cand["sg"]
    wh = true_cand["wyckoff_hist"]
    tm = true_tres["transport_matrix"]

    print(f"\nPredicted (true) candidate: SG={sg}")
    centering = get_centering_factor(sg)
    for si in range(27):
        if wh[si] > 0:
            letter = IDX_TO_WYCKOFF[si]
            wp = WYCKOFF_DB.get_wyckoff_position(sg, letter)
            prim_mult = WYCKOFF_DB.get_primitive_multiplicity(sg, letter)
            conv_mult = int(round(prim_mult * centering))
            print(f"  {letter}: {int(wh[si])} orbits, mult={conv_mult}, free={wp.free_params}")

    # Build orbit specs
    orbit_specs = build_orbit_specs(sg, wh, tm, num_elements)
    print(f"\nOrbit specs: {len(orbit_specs)} orbits, "
          f"{sum(o['multiplicity'] for o in orbit_specs)} total atoms (conventional)")
    for o in orbit_specs:
        free = get_wyckoff_free_params(sg, o["letter"])
        print(f"  {o['letter']} mult={o['multiplicity']} dom={o['dominant']} free={free}")

    # ─── Stage 1: Lattice optimization ────────────────────────────────────
    print(f"\n{'─'*50}")
    print("STAGE 1: Lattice optimization")
    print(f"{'─'*50}")

    # FIX: Use the exact scale factor encoded in the XTALDIST representation
    # to perfectly reconstruct the ground-truth primitive volume.
    lc_lat = r_vector[0, 1 + 2 * data["k"]].item()
    prim_vol = lc_lat ** 3

    # For centered SGs, conventional volume = centering * primitive volume
    conv_volume = prim_vol * centering

    print(f"  Exact primitive volume from lc_lat: {prim_vol:.4f}")
    print(f"  Real primitive volume: {real_prim.volume:.4f}")
    print(f"  Conventional volume for optimization: {conv_volume:.4f}")

    amd_lat_target = data["amd_lat_target"]
    lat_params = optimize_lattice(sg, conv_volume, amd_lat_target, k_lat=k_lat)

    # Compare with real lattice
    print(f"\n  Optimized lattice: {lat_params}")
    print(f"  Real conventional: {real_conv.lattice.parameters}")

    # ─── Stage 2: Wyckoff free parameter optimization ─────────────────────
    print(f"\n{'─'*50}")
    print("STAGE 2: Wyckoff free parameter optimization")
    print(f"{'─'*50}")

    amd_geom_target = data["amd_geom_target"]
    free_values = optimize_wyckoff_params(sg, lat_params, orbit_specs,
                                          amd_geom_target, k=50)

    # ─── Build final structure ────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print("BUILDING FINAL STRUCTURE")
    print(f"{'─'*50}")

    final_struct = build_conventional_structure(sg, lat_params, orbit_specs, free_values)
    print(f"  Conventional structure: {len(final_struct)} atoms")
    print(f"  Lattice: {final_struct.lattice.parameters}")

    # Convert to primitive for comparison
    try:
        sga2 = SpacegroupAnalyzer(final_struct, symprec=0.1)
        final_prim = sga2.get_primitive_standard_structure()
        print(f"  Primitive: {len(final_prim)} atoms, lattice={final_prim.lattice.parameters}")
    except Exception as e:
        print(f"  Primitive conversion failed: {e}")
        final_prim = final_struct

    # ─── Comparison with real structure ───────────────────────────────────
    print(f"\n{'='*50}")
    print("COMPARISON WITH REAL STRUCTURE")
    print(f"{'='*50}")

    # AMD distance (geometric) — use fast cKDTree AMD
    try:
        real_cell = np.array(real_prim.lattice.matrix, dtype=float)
        real_cart = real_prim.cart_coords
        amd_real_norm = fast_amd_normalized(real_cart, real_cell, k=k)

        final_cell = np.array(final_prim.lattice.matrix, dtype=float)
        final_cart = final_prim.cart_coords
        amd_final_norm = fast_amd_normalized(final_cart, final_cell, k=k)

        amd_dist = np.max(np.abs(amd_real_norm - amd_final_norm))
        print(f"  AMD distance (L-inf, normalized): {amd_dist:.6f}")
        print(f"  AMD distance (L2, normalized): {np.sqrt(np.sum((amd_real_norm - amd_final_norm)**2)):.6f}")
    except Exception as e:
        print(f"  AMD computation error: {e}")

    # Lattice AMD distance
    try:
        real_cell = np.array(real_prim.lattice.matrix, dtype=float)
        final_cell = np.array(final_prim.lattice.matrix, dtype=float)
        amd_lat_real = lattice_amd(real_cell, k=k_lat)
        amd_lat_final = lattice_amd(final_cell, k=k_lat)
        lc_lat_real = abs(np.linalg.det(real_cell)) ** (1.0/3.0)
        lc_lat_final = abs(np.linalg.det(final_cell)) ** (1.0/3.0)
        lat_dist = np.max(np.abs(amd_lat_real/lc_lat_real - amd_lat_final/lc_lat_final))
        print(f"  Lattice AMD distance (L-inf, normalized): {lat_dist:.6f}")
    except Exception as e:
        print(f"  Lattice AMD error: {e}")

    # StructureMatcher
    try:
        from pymatgen.analysis.structure_matcher import StructureMatcher
        sm = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True)
        match = sm.fit(final_struct, real_struct)
        print(f"  StructureMatcher: {match}")
        if match:
            rmsd = sm.get_rms_dist(final_struct, real_struct)
            print(f"  RMSD: {rmsd}")
    except Exception as e:
        print(f"  StructureMatcher error: {e}")

    # Save structures to CIF files for visual verification
    save_dir = root / "reconstruction_results" / f"idx_{idx}"
    save_dir.mkdir(parents=True, exist_ok=True)
    final_struct.to(filename=str(save_dir / "reconstructed.cif"))
    real_struct.to(filename=str(save_dir / "real.cif"))
    final_prim.to(filename=str(save_dir / "reconstructed_prim.cif"))
    real_prim.to(filename=str(save_dir / "real_prim.cif"))
    print(f"\n  Structures saved to: {save_dir}")

    t_total = time.time() - t_start
    print(f"\n  Total time: {t_total:.1f}s")

    return {
        "idx": idx,
        "sg": sg,
        "n": true_n,
        "lat_params": lat_params.tolist(),
        "free_values": free_values,
        "n_atoms_conv": len(final_struct),
        "n_atoms_prim": len(final_prim),
        "time_s": t_total,
        "amd_dist": float(amd_dist) if 'amd_dist' in dir() else None,
        "lat_amd_dist": float(lat_dist) if 'lat_dist' in dir() else None,
        "structure_match": bool(match) if 'match' in dir() else None,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--idx", type=int, nargs="+", default=[3, 7],
                        help="Sample indices to reconstruct")
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--k_lat", type=int, default=200)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    cache_path = root / "cache" / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"
    parquet_path = root / "data" / "alex_mp_20" / "test.parquet"
    device = "cpu"

    results = []
    for idx in args.idx:
        res = reconstruct_sample(idx, cache_path, parquet_path, device,
                                 k=args.k, k_lat=args.k_lat)
        if res is not None:
            results.append(res)

    print(f"\n\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for r in results:
        print(f"  idx={r['idx']}: SG={r['sg']}, N={r['n']}, "
              f"atoms_conv={r['n_atoms_conv']}, atoms_prim={r['n_atoms_prim']}, "
              f"time={r['time_s']:.1f}s")
        print(f"    lattice: {r['lat_params']}")
        print(f"    free_values: {r['free_values']}")


if __name__ == "__main__":
    main()
