#!/usr/bin/env python3
"""Pruned pipeline evaluation with 4-stage architecture.

Stage 1: Predict top-5 (N, SG) pairs → Lattice pruning via Stage 1 lattice AMD.
Stage 2: Dynamic Wyckoff enumeration (budget scaled by N) for surviving pairs.
Stage 3: Calibrated Joint Log-Likelihood ranking → top-K candidates.
Stage 4: 3D reconstruction (Stage 2 Wyckoff optimization) for top-K candidates.

Usage:
  python eval_pipeline_pruned.py --limit 1000 --device cuda
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "n_sg"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "wyckoff"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "transport"))

import argparse
import json
import pickle
import os
import sys
import time
from pathlib import Path

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import h5py
import numpy as np
import torch
from tqdm import tqdm

from train_n_sg import NSGModel
from wyckoff_ranker import WyckoffRanker
from wyckoff_enumerator import enumerate_wyckoff_candidates
from transport_model import TransportModel
from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF

from eval_pipeline import (
    load_nsg_model, load_wyckoff_model, load_transport_model,
    phase1_nsg, phase3_transport, verify_candidate, ELEMENT_LIST,
)
from reconstruct_optimize import (
    optimize_lattice, get_centering_factor, sg_lattice_type,
    n_free_lattice_params, standard_lattice_params, lattice_params_to_cell,
    get_primitive_cell_from_conventional, build_orbit_specs,
    optimize_wyckoff_params, build_conventional_structure,
    fast_amd_normalized, load_cache_data,
)

from xtaldist.lattice import lattice_amd
import reconstruct_optimize as _ro  # PURE_LOG of --pure_chemistry
from pymatgen.symmetry.groups import SpaceGroup as PMGSpaceGroup

WYCKOFF_DB = get_real_wyckoff_database()


# ─── Stage 1: Lattice Pruning ────────────────────────────────────────────────

# --lattice_fixes (2026-11-26; off by default, so earlier runs are reproduced exactly):
#  (1) triclinic lattice fit: an invalid random angle triple (or a failed refinement) is skipped instead of
#      aborting the whole fit, which made SG 1/2 candidates fail almost always;
#  (2) recovered cell: accepted when its lattice system matches the candidate's lattice system (trigonal P groups
#      have a hexagonal lattice, R groups a rhombohedral one), not only when the crystal systems coincide.
LATTICE_FIXES = False
# --cell_check_either (2026-11-26; off by default): the recovered cell is checked against the candidate's crystal
# system at symprec 0.01 and, if rejected there, again at symprec 0.1 (the tolerance at which all space-group labels
# are assigned); the 0.01 cell is used when both accept. Rule fixed on the validation split
# (XTALDIST/inversion/diagnostics/cell_check) before being applied to any test set.
CELL_CHECK_EITHER = False


def compute_lattice_amd_error(sg, volume, amd_lat_target, k_lat=200):
    """Run Stage 1 lattice optimization and return the lattice AMD L-inf error.

    Returns (lattice_params, amd_error) or (None, inf) on failure.
    """
    try:
        n_free = n_free_lattice_params(sg)
        centering = get_centering_factor(sg)

        if n_free == 0:
            params = standard_lattice_params(sg, volume, [])
            cell = lattice_params_to_cell(params)
            prim = get_primitive_cell_from_conventional(sg, cell)
            amd = lattice_amd(prim, k=k_lat)
            lc = abs(np.linalg.det(prim)) ** (1.0 / 3.0)
            amd_norm = amd / lc
            error = float(np.max(np.abs(amd_norm - amd_lat_target)))
            return params, error

        # For pruning, use a coarser grid search (faster)
        from scipy.optimize import minimize

        def eval_lattice(fp):
            if LATTICE_FIXES and n_free == 5:
                # triclinic [b/a, c/a, alpha, beta, gamma]: reject angle triples whose cell is invalid or nearly flat
                # (volume factor below 0.1); their lattice AMD is undefined or very slow to compute
                ca, cb, cg = np.cos(np.radians(fp[2:5]))
                if 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg < 0.1:
                    return 1e6
            params = standard_lattice_params(sg, volume, fp)
            cell = lattice_params_to_cell(params)
            prim = get_primitive_cell_from_conventional(sg, cell)
            amd = lattice_amd(prim, k=k_lat)
            lc = abs(np.linalg.det(prim)) ** (1.0 / 3.0)
            amd_norm = amd / lc
            return np.sum((amd_norm - amd_lat_target) ** 2)

        from reconstruct_optimize import lattice_free_param_bounds
        bounds = lattice_free_param_bounds(sg)

        if n_free == 1:
            lo, hi = bounds[0]
            grid = np.linspace(lo, hi, 100)
            losses = [eval_lattice(np.array([g])) for g in grid]
            best_idx = np.argmin(losses)
            best_fp = np.array([grid[best_idx]])
            res = minimize(eval_lattice, best_fp, method="L-BFGS-B",
                           bounds=[(lo, hi)], options=dict(maxiter=50))
            if res.fun < losses[best_idx]:
                best_fp = res.x
        elif n_free == 2:
            lo1, hi1 = bounds[0]
            lo2, hi2 = bounds[1]
            g1 = np.linspace(lo1, hi1, 30)
            g2 = np.linspace(lo2, hi2, 30)
            best_loss = np.inf
            best_fp = None
            for v1 in g1:
                for v2 in g2:
                    loss = eval_lattice(np.array([v1, v2]))
                    if loss < best_loss:
                        best_loss = loss
                        best_fp = np.array([v1, v2])
            res = minimize(eval_lattice, best_fp, method="L-BFGS-B",
                           bounds=bounds, options=dict(maxiter=100))
            if res.fun < best_loss:
                best_fp = res.x
        else:
            rng = np.random.default_rng(42)
            best_loss = np.inf
            best_fp = None
            for _ in range(50):
                fp = np.array([rng.uniform(lo, hi) for lo, hi in bounds])
                if LATTICE_FIXES:
                    try:
                        loss = eval_lattice(fp)
                    except Exception:
                        continue
                    if not np.isfinite(loss):
                        continue
                else:
                    loss = eval_lattice(fp)
                if loss < best_loss:
                    best_loss = loss
                    best_fp = fp
            if LATTICE_FIXES:
                if best_fp is None:
                    return None, float('inf')
                try:
                    res = minimize(eval_lattice, best_fp, method="L-BFGS-B",
                                   bounds=bounds, options=dict(maxiter=50))
                    if np.isfinite(res.fun) and res.fun < best_loss:
                        best_fp = res.x
                except Exception:
                    pass
            else:
                res = minimize(eval_lattice, best_fp, method="L-BFGS-B",
                               bounds=bounds, options=dict(maxiter=50))
                if res.fun < best_loss:
                    best_fp = res.x

        params = standard_lattice_params(sg, volume, best_fp)

        # Compute L-inf error
        cell = lattice_params_to_cell(params)
        prim = get_primitive_cell_from_conventional(sg, cell)
        amd = lattice_amd(prim, k=k_lat)
        lc = abs(np.linalg.det(prim)) ** (1.0 / 3.0)
        amd_norm = amd / lc
        error = float(np.max(np.abs(amd_norm - amd_lat_target)))

        # Axis standardization
        ltype = sg_lattice_type(sg)
        if ltype == "orthorhombic":
            a, b, c = params[:3]
            params[:3] = sorted([a, b, c])
        elif ltype == "monoclinic":
            a, b, c = params[:3]
            if a > c:
                params[0], params[2] = c, a

        return params, error

    except Exception as e:
        return None, float('inf')


def extract_amd_targets(r_vec_raw, k=200, k_lat=200):
    """Extract AMD targets and volume from the raw r_vector.

    R layout: [lc_geo(1), geo_shape(k), chem_shape(k), lc_lat(1), lat_shape(k_lat), ...]
    """
    amd_geom_target = r_vec_raw[1:1+k]
    amd_chem_target = r_vec_raw[1+k:1+2*k]
    lc_lat = r_vec_raw[1+2*k]
    amd_lat_target = r_vec_raw[1+2*k+1:1+2*k+1+k_lat]
    prim_vol = lc_lat ** 3
    return amd_geom_target, amd_chem_target, amd_lat_target, prim_vol, lc_lat


# ─── Stage 2: Dynamic Wyckoff Enumeration ────────────────────────────────────

def dynamic_wyckoff_budget(n, base_budget=30, multiplier=10, max_budget=300):
    """Scale Wyckoff budget by N: budget = base + N * multiplier, capped."""
    return min(max_budget, base_budget + n * multiplier)


def phase2_wyckoff_pruned(wyckoff_model, r_vector, lattice_params,
                          surviving_pairs, device, score_batch_size=4096,
                          true_n=None, true_sg=None, true_wyckoff=None):
    """Enumerate and rank Wyckoff candidates for surviving (N, SG) pairs only.
    Uses dynamic budget per pair based on N.

    Returns (all_candidates, pair_stats).
    """
    all_candidates = []
    pair_stats = []

    for n, sg, budget in surviving_pairs:
        try:
            result = enumerate_wyckoff_candidates(
                int(n), int(sg),
                max_candidates=50000, timeout=30.0,
            )
        except ValueError:
            pair_stats.append({"n": int(n), "sg": int(sg), "num_candidates": 0,
                               "truncated": False, "budget": budget, "kept": 0})
            continue

        if result.num_candidates == 0:
            pair_stats.append({"n": int(n), "sg": int(sg), "num_candidates": 0,
                               "truncated": False, "budget": budget, "kept": 0})
            continue

        candidates_t = torch.from_numpy(result.candidates.astype(np.float32)).unsqueeze(0).to(device)
        n_t = torch.tensor([int(n) - 1], dtype=torch.long, device=device)
        sg_t = torch.tensor([int(sg) - 1], dtype=torch.long, device=device)

        num_cand = result.num_candidates
        all_scores = []
        for start in range(0, num_cand, score_batch_size):
            end = min(start + score_batch_size, num_cand)
            chunk = candidates_t[:, start:end, :]
            with torch.no_grad():
                scores = wyckoff_model(r_vector, lattice_params, n_t, sg_t, chunk)
            all_scores.append(scores[0].cpu())

        scores = torch.cat(all_scores, dim=0)
        order = torch.argsort(scores, descending=True)
        k_this = min(budget, num_cand)
        top_indices = order[:k_this]

        for rank, idx in enumerate(top_indices):
            all_candidates.append({
                "n": int(n),
                "sg": int(sg),
                "wyckoff_hist": result.candidates[idx.item()].copy(),
                "score": float(scores[idx.item()].item()),
                "rank_in_pair": rank,
                "all_scores": scores.cpu().numpy(),  # for calibration
                "pair_order": order.cpu().numpy(),    # for calibration
            })

        pair_stats.append({
            "n": int(n), "sg": int(sg),
            "num_candidates": num_cand,
            "truncated": result.truncated,
            "budget": budget,
            "kept": k_this,
        })

    return all_candidates, pair_stats


# ─── Stage 3: Calibrated Joint Log-Likelihood ────────────────────────────────

def compute_calibrated_joint_scores(candidates, transport_results,
                                    nsg_outputs, wyckoff_temp=1.0):
    """Compute calibrated joint log-likelihood for all candidates.

    log P(Cand) = log P(N) + log P(SG) + log P(W|N,SG)

    Transport Model is excluded from ranking — it now serves only as a
    warm-start prior for the continuous JAX chemistry optimizer.
    Wyckoff scores are calibrated via log-softmax within each (N,SG) pair.
    """
    n_log_probs = np.log(nsg_outputs["n_probs"] + 1e-12)
    sg_log_probs = np.log(nsg_outputs["sg_probs"] + 1e-12)

    # Build lookup from (n, sg) → (log P(N), log P(SG))
    top_n = nsg_outputs.get("top_n", None)
    top_sg = nsg_outputs.get("top_sg", None)
    nsg_logp = {}
    for i in range(len(nsg_outputs["n_probs"])):
        for j in range(len(nsg_outputs["sg_probs"])):
            nsg_logp[(int(top_n[i]), int(top_sg[j]))] = (n_log_probs[i], sg_log_probs[j])

    # Group candidates by (n, sg) pair for Wyckoff calibration
    pair_groups = {}
    for ci, cand in enumerate(candidates):
        key = (cand["n"], cand["sg"])
        if key not in pair_groups:
            pair_groups[key] = []
        pair_groups[key].append(ci)

    # Compute calibrated Wyckoff log-probs per pair
    wyckoff_logp = np.zeros(len(candidates))
    for (n_val, sg_val), indices in pair_groups.items():
        scores = np.array([candidates[ci]["score"] for ci in indices])
        # Log-softmax with temperature
        scaled = scores / wyckoff_temp
        scaled = scaled - scaled.max()
        log_softmax = scaled - np.log(np.exp(scaled).sum())
        for local_i, ci in enumerate(indices):
            wyckoff_logp[ci] = log_softmax[local_i]

    # Compute joint scores WITHOUT Transport Model penalty
    joint_scores = []
    for ci, (cand, tres) in enumerate(zip(candidates, transport_results)):
        log_p_n, log_p_sg = nsg_logp.get((cand["n"], cand["sg"]), (-20.0, -20.0))
        log_p_w = wyckoff_logp[ci]

        joint_score = log_p_n + log_p_sg + log_p_w
        joint_scores.append(joint_score)

    return np.array(joint_scores)


# ─── Stage 4: 3D Reconstruction ──────────────────────────────────────────────

def _compute_amd_chem_loss(struct, amd_chem_target, element_dict, k=50):
    """Compute late-fusion AMD_chem loss for a structure."""
    try:
        from xtaldist.fusion import compute_amd_late_fusion
        from xtaldist.io import structure_site_embeddings
        site_emb = structure_site_embeddings(struct, element_dict)
        _, amd_chem = compute_amd_late_fusion(struct, site_emb, 0.0, k=k)
        return float(np.sum((amd_chem[:k] - amd_chem_target[:k]) ** 2))
    except Exception:
        return float('inf')


def reconstruct_candidate(sg, wyckoff_hist, transport_matrix, lat_params,
                          amd_geom_target, num_elements=89, k=50,
                          amd_chem_target=None, element_dict=None,
                          comp_hist=None, verbose=False, rank=0,
                          run_chemistry=True, coarse_threshold=0.3,
                          precomputed_free_values=None,
                          force_jax_polish=False, search=None, chem_featuriser=False, seed_fn=None,
                          stage2=None, s2_log=None, s2_inputs=None, pure_chemistry=False):
    """Run Stage 4 reconstruction for a single candidate.

    pure_chemistry: --pure_chemistry (reconstruct_optimize.PURE_LOG); False reproduces the original chemistry.

    seed_fn: optional callable orbit_specs -> (M, n_free) extra initial free parameters for the coordinate
    fit (--retrieval_index / --seed_file); None reproduces the original search.
    stage2: optional stage2_solver.pipeline_hook.Context (--stage2_solver gm). When set, the free values of the
    geometry phase come from its solver (s2_inputs = (comp_hist, row, rank, is_true); per-candidate summary written
    to the dict s2_log); when it returns None (no free parameter, no valid or mapped start) the coordinate search
    runs as before. None reproduces the original search.

    Two phases:
      1. Geometry: optimize Wyckoff free params, build structure, compute geom AMD error.
      2. Chemistry (optional): exact combinatorial assignment on the pinned point cloud.

    Returns (final_struct, free_values, amd_geom_error, amd_chem_loss) or
    (None, None, inf, inf) on failure.
    """
    try:
        orbit_specs = build_orbit_specs(sg, wyckoff_hist, transport_matrix, num_elements)
        if not orbit_specs:
            if verbose:
                print(f"    [Rank {rank}] SG={sg}: No valid orbit specs — skipping")
            return None, None, float('inf'), float('inf')

        if verbose:
            print(f"    [Rank {rank}] SG={sg}: {len(orbit_specs)} orbits, "
                  f"mults={[s['multiplicity'] for s in orbit_specs]}, "
                  f"elements={[s['dominant'] for s in orbit_specs]}")

        # --- Phase 1: Geometry optimization ---
        if precomputed_free_values is not None:
            free_values = precomputed_free_values
            if verbose:
                print(f"    [Rank {rank}] Reusing pre-computed geometry (skipping Wyckoff optimization)")
        else:
            search = search or {}
            free_values = None
            if stage2 is not None:
                free_values = stage2.solve(sg, lat_params, orbit_specs, amd_geom_target, transport_matrix,
                                           *s2_inputs, s2_log)
            if free_values is None:
                free_values = optimize_wyckoff_params(sg, lat_params, orbit_specs,
                                                       amd_geom_target, k=k,
                                                       coarse_threshold=coarse_threshold,
                                                       force_jax_polish=force_jax_polish or search.get("force_polish", False),
                                                       n_random_mult=search.get("n_random_mult", 1),
                                                       n_restarts_mult=search.get("n_restarts_mult", 1),
                                                       seed=search.get("seed", 42),
                                                       extra_seeds=seed_fn(orbit_specs) if seed_fn else None)
        final_struct = build_conventional_structure(sg, lat_params, orbit_specs, free_values)

        # Compute geometric AMD error
        final_cell = np.array(final_struct.lattice.matrix, dtype=float)
        final_cart = final_struct.cart_coords
        amd_final = fast_amd_normalized(final_cart, final_cell, k=k)
        amd_geom_error = float(np.max(np.abs(amd_final - amd_geom_target[:k])))

        if verbose:
            print(f"    [Rank {rank}] Wyckoff free params: {free_values}")
            print(f"    [Rank {rank}] Geometric AMD error (L-inf): {amd_geom_error:.6f}")
            print(f"    [Rank {rank}] Structure (Transport assignments, pre-chem):")
            print(f"      Composition: {final_struct.composition}")
            print(f"      Formula: {final_struct.formula}")

        # --- Phase 2: Chemistry optimization (optional) ---
        amd_chem_loss = float('inf')
        if run_chemistry and element_dict is not None and amd_chem_target is not None and comp_hist is not None:
            if verbose:
                print(f"    [Rank {rank}] Running chemistry solver on best geometry...")
                print(f"    [Rank {rank}] Structure BEFORE chem optimization (Transport assignments):")
                for i, site in enumerate(final_struct):
                    print(f"      Site {i}: {site.species} at ({site.frac_coords[0]:.4f}, "
                          f"{site.frac_coords[1]:.4f}, {site.frac_coords[2]:.4f})")
                transport_amd_loss = _compute_amd_chem_loss(final_struct, amd_chem_target, element_dict, k=k)
                print(f"      AMD_chem loss (Transport): {transport_amd_loss:.6f}")
                print(f"      AMD_chem target (first 10): {np.round(amd_chem_target[:10], 6)}")

            from reconstruct_optimize import optimize_chemistry_exact
            pre_chem_struct = final_struct
            final_struct = optimize_chemistry_exact(
                final_struct, orbit_specs, amd_chem_target,
                comp_hist, element_dict, k=k,
                transport_matrix=transport_matrix,
                num_elements=num_elements,
                verbose=verbose,
                featuriser_scoring=chem_featuriser,
                **({"pure_only": True} if pure_chemistry else {}),
            )

            amd_chem_loss = _compute_amd_chem_loss(final_struct, amd_chem_target, element_dict, k=k)

            if verbose:
                print(f"    [Rank {rank}] Structure AFTER chem optimization (exact solver):")
                print(f"      Composition: {final_struct.composition}")
                print(f"      Formula: {final_struct.formula}")
                for i, site in enumerate(final_struct):
                    print(f"      Site {i}: {site.species} at ({site.frac_coords[0]:.4f}, "
                          f"{site.frac_coords[1]:.4f}, {site.frac_coords[2]:.4f})")
                print(f"      AMD_chem loss (exact solver): {amd_chem_loss:.6f}")

                pre_species = [str(s.species) for s in pre_chem_struct]
                post_species = [str(s.species) for s in final_struct]
                if pre_species != post_species:
                    print(f"      *** CHEMISTRY CHANGED ***")
                    changed = [(i, pre, post) for i, (pre, post) in enumerate(zip(pre_species, post_species)) if pre != post]
                    for i, pre, post in changed:
                        print(f"        Site {i}: {pre} -> {post}")
                else:
                    print(f"      (no chemistry change — Transport assignment kept)")

        return final_struct, free_values, amd_geom_error, amd_chem_loss

    except Exception as e:
        if verbose:
            import traceback
            print(f"    [Rank {rank}] EXCEPTION: {e}")
            traceback.print_exc()
        return None, None, float('inf'), float('inf')


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pruned pipeline: lattice prune → Wyckoff → rank → reconstruct")
    root = Path(__file__).resolve().parent
    parser.add_argument("--nsg_checkpoint", type=Path,
                        default=root / "n_sg" / "checkpoints_n_sg" / "best_model.pt")
    parser.add_argument("--wyckoff_checkpoint", type=Path,
                        default=root / "wyckoff" / "checkpoints_wyckoff_ranker" / "best_model.pt")
    parser.add_argument("--transport_checkpoint", type=Path,
                        default=root / "transport" / "checkpoints_transport" / "best_model.pt")
    parser.add_argument("--test_cache", type=Path,
                        default=root / "cache" / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--top_n", type=int, default=5)
    parser.add_argument("--top_sg", type=int, default=5)
    parser.add_argument("--lattice_threshold", type=float, default=0.05,
                        help="Base lattice AMD L-inf threshold for pruning pairs (adaptive, capped at max_adaptive_threshold)")
    parser.add_argument("--max_adaptive_threshold", type=float, default=0.15,
                        help="Maximum adaptive lattice threshold for large N / low-symmetry SGs")
    parser.add_argument("--wyckoff_base", type=int, default=30,
                        help="Base Wyckoff budget per pair")
    parser.add_argument("--wyckoff_multiplier", type=int, default=10,
                        help="Additional Wyckoff budget per N atom")
    parser.add_argument("--wyckoff_max", type=int, default=300,
                        help="Maximum Wyckoff budget per pair")
    parser.add_argument("--wyckoff_temp", type=float, default=1.0,
                        help="Temperature for Wyckoff score calibration")
    parser.add_argument("--top_k_reconstruct", type=int, default=30,
                        help="Number of top candidates to reconstruct in 3D")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n_show", type=int, default=20)
    parser.add_argument("--verbose", action="store_true",
                        help="Print detailed per-candidate info: structures before/after chem optimization, AMD chem losses, etc.")
    parser.add_argument("--geom_early_stop", type=float, default=0.06,
                        help="Stop geometry search when a candidate with geom AMD error below this threshold is found (set to 0 to disable)")
    parser.add_argument("--coarse_reject_threshold", type=float, default=0.3,
                        help="Max L-inf AMD error allowed after coarse search to trigger JAX polish")
    parser.add_argument("--top_k_chemistry", type=int, default=2,
                        help="Number of best-geometry candidates to run exact chemistry optimization on")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_dir", type=Path, default=root / "pruned_pipeline_results")
    parser.add_argument("--parquet_path", type=Path,
                        default=root / "data" / "alex_mp_20" / "test.parquet",
                        help="Parquet file with ground-truth structures")
    parser.add_argument("--indices", type=Path, default=None,
                        help=".npy of test-cache rows to evaluate (overrides --limit)")
    parser.add_argument("--composition_source", choices=["label", "recovered"], default="label",
                        help="label: cached species histogram; recovered: NNLS on the R_ext "
                             "composition block, scaled to the top-1 predicted N")
    parser.add_argument("--lattice_source", choices=["fit", "recovered"], default="fit",
                        help="cell used for coordinate reconstruction: 'fit' = per-SG fit to AMD_lat "
                             "(lattice stage); 'recovered' = the primitive cell recovered from AMD_lat "
                             "(R_ext lattice_params input) converted to the conventional standard cell of "
                             "its lattice symmetry, used when its crystal system equals the candidate's, "
                             "otherwise the per-SG fit")
    parser.add_argument("--retrieval_index", type=Path, default=None,
                        help="retrieval initialiser (coord_diffusion/retrieval.py): free Wyckoff parameters of "
                             "the --retrieval_nb training structures with the candidate's SG and Wyckoff histogram "
                             "nearest in AMD_geom are polished as extra seeds of the coordinate fit")
    parser.add_argument("--retrieval_nb", type=int, default=8)
    parser.add_argument("--seed_file", type=Path, default=None,
                        help="precomputed extra seeds (coordinate diffusion prior, coord_diffusion/): pickle "
                             "{(row, sg, wyckoff_hist bytes): (M, n_free) in orbit_specs order}")
    parser.add_argument("--wide_search", action="store_true",
                        help="coordinate fit with forced gradient polish, n_random x4 (cap 3200), "
                             "n_restarts x3 (cap 36)")
    parser.add_argument("--stage", choices=["all", "nsg", "lattice", "rank", "recon"], default="all",
                        help="Run one stage and cache its outputs per row in --state_dir: nsg (GPU), "
                             "lattice (CPU), rank = Wyckoff ranking + transport (GPU), recon (CPU, "
                             "writes records.jsonl). 'all' runs everything in one process (no cache).")
    parser.add_argument("--state_dir", type=Path, default=None,
                        help="per-row stage cache (default <save_dir>/state)")
    parser.add_argument("--timeout_s", type=int, default=300,
                        help="Per-structure wall-clock limit; a timeout is recorded as a failure")
    parser.add_argument("--exact_stop", type=float, default=None,
                        help="S1 two-tier stopping (COMPUTE_PLAN 2026-11-23). If set, the geometry search "
                             "stops at once only below this residual; a residual in [exact_stop, "
                             "geom_early_stop) extends the search by --extend_k ranked candidates, then "
                             "refits the lowest-residual candidate with a second seed. Off by default.")
    parser.add_argument("--extend_k", type=int, default=10)
    parser.add_argument("--chem_scorer", choices=["solver", "featuriser"], default="solver",
                        help="S2: score chemistry assignments with the solver's original AMD_chem "
                             "(raw embeddings, shell cut at k) or exactly as the featuriser computes it")
    parser.add_argument("--refine_seed", type=int, default=43)
    parser.add_argument("--extend_deadline", type=float, default=0.6,
                        help="fraction of --timeout_s after which the extension and refit are skipped")
    parser.add_argument("--pure_chemistry", action="store_true",
                        help="chemistry stage restricted to pure one-species-per-orbit assignments with the integer "
                             "composition; no soft Transport fallback, no mixed orbit; a row without any such "
                             "assignment is not decoded (2026-12-01, generated vectors only; off by default)")
    parser.add_argument("--lattice_fixes", action="store_true",
                        help="triclinic lattice-fit and trigonal recovered-cell fixes (2026-11-26; see LATTICE_FIXES)")
    parser.add_argument("--no_refit", action="store_true",
                        help="S1b: skip the second-seed refit after the extension")
    parser.add_argument("--extend_exact_only", action="store_true",
                        help="S1b: candidates fitted during the extension enter the chemistry stage only "
                             "if their residual is below --exact_stop; otherwise they are discarded and "
                             "selection uses the candidates up to the trigger rank")
    parser.add_argument("--geom_budget_s", type=float, default=None,
                        help="T1: wall-clock budget of the geometry stage. When it runs out the fit in "
                             "progress is abandoned and chemistry runs on the geometries found so far, "
                             "within the remaining --timeout_s. Off by default (a timeout is a failure).")
    parser.add_argument("--cell_check_either", action="store_true",
                        help="recovered-cell crystal-system check at symprec 0.01, else 0.1 (see CELL_CHECK_EITHER)")
    # Stage-2 solver of G.-M. Rignanese (2026-12-01, XTALDIST reports/v6/DESIGN_solver.md §5); off reproduces the decoder
    parser.add_argument("--stage2_solver", choices=["off", "gm"], default="off",
                        help="gm: free Wyckoff parameters of every fitted candidate from symmetric starts + MACE "
                             "relaxation + Wyckoff-space polish + R>mace selection (stage2_solver/pipeline_hook.py)")
    parser.add_argument("--s2_starts", type=int, default=32, help="symmetric starts per candidate")
    parser.add_argument("--s2_mace_model", choices=["small", "medium-0b3"], default="small")
    parser.add_argument("--s2_device", default="cuda", help="MACE device; the run fails without CUDA (no CPU fallback)")
    parser.add_argument("--s2_workers", type=int, default=7, help="CPU processes for the polishes (0: main process)")
    parser.add_argument("--s2_seed", type=int, default=5000011, help="per candidate seed = s2_seed + 1000 row + rank")
    args = parser.parse_args()
    global LATTICE_FIXES, CELL_CHECK_EITHER
    LATTICE_FIXES = bool(args.lattice_fixes)
    CELL_CHECK_EITHER = bool(args.cell_check_either)

    device = torch.device(args.device)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PRUNED PIPELINE: Lattice Prune → Dynamic Wyckoff → Calibrated Rank → Reconstruct")
    print("=" * 70)
    print(f"\nDevice: {device}")
    print(f"Top-{args.top_n} N × Top-{args.top_sg} SG = {args.top_n * args.top_sg} pairs")
    print(f"Lattice pruning threshold: {args.lattice_threshold}")
    print(f"Wyckoff budget: base={args.wyckoff_base} + N*{args.wyckoff_multiplier} (max={args.wyckoff_max})")
    print(f"Wyckoff calibration temperature: {args.wyckoff_temp}")
    print(f"Top-{args.top_k_reconstruct} candidates reconstructed in 3D")

    print(f"\nLoading models:")
    nsg_model, nsg_config = load_nsg_model(args.nsg_checkpoint, device)
    wyckoff_model, wyckoff_config = load_wyckoff_model(args.wyckoff_checkpoint, device)
    transport_model, transport_config = load_transport_model(args.transport_checkpoint, device)
    num_elements = transport_config.get("num_elements", 89)

    S2 = None
    if args.stage2_solver == "gm":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "stage2_solver"))
        import pipeline_hook
        S2 = pipeline_hook.Context(args, args.save_dir)
        print(f"Stage-2 solver on: MACE {args.s2_mace_model} on {args.s2_device}, {args.s2_starts} starts, "
              f"{args.s2_workers} polish workers")

    # Load element embeddings for Stage 3.5 chemistry swap tie-breaker
    print(f"\nLoading chemical embeddings for tie-breaker...")
    from alexandria_dataset import load_element_embeddings
    _, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    print(f"  Loaded {len(element_dict)} element embeddings")

    print(f"\nLoading test data from {args.test_cache}...")
    with h5py.File(args.test_cache, "r") as f:
        n_total = f["count"].shape[0]
        if args.indices is not None:
            rows = np.load(args.indices).astype(np.int64)
            assert np.all(np.diff(rows) > 0) and rows[-1] < n_total, "indices must be sorted, unique, in range"
            if args.limit is not None:
                rows = rows[:args.limit]
        else:
            rows = np.arange(n_total if args.limit is None else min(n_total, args.limit))
        n_limit = len(rows)
        r_vectors = f["r_vector"][rows].astype(np.float32)
        lattice_params_arr = f["lattice_params"][rows].astype(np.float32)
        counts = f["count"][rows].astype(np.int64)
        sgs = f["sg"][rows].astype(np.int64)
        wyckoff_hists = f["wyckoff_hist"][rows].astype(np.float32)
        composition_hists = f["composition_histogram"][rows].astype(np.float32)
        assignment_matrices = f["assignment_matrix"][rows].astype(np.float32) if "assignment_matrix" in f else None
        if "gaussian_descriptors" in f:
            gauss = f["gaussian_descriptors"][rows].astype(np.float32)
            r_vectors = np.concatenate([r_vectors, gauss], axis=1)

    if assignment_matrices is not None:
        valid = assignment_matrices.sum(axis=(1, 2)) > 1e-8
    else:
        valid = np.ones(n_limit, dtype=bool)
    valid_indices = np.flatnonzero(valid)
    n_valid = len(valid_indices)
    print(f"Total samples: {n_limit}, valid: {n_valid}")

    # Load parquet for ground-truth structure comparison
    import pandas as pd
    from pymatgen.core.structure import Structure as PmgStructure
    print(f"Loading ground-truth structures from {args.parquet_path}...")
    gt_df = pd.read_parquet(args.parquet_path,
                            columns=["positions", "cell", "atomic_numbers", "material_id"])
    gt_df = gt_df[gt_df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    print(f"  Loaded {len(gt_df)} ground-truth structures")

    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm_fixed = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    sm_scaled = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True)

    def gt_structure(row):
        r = gt_df.iloc[row]
        return PmgStructure(np.vstack(r["cell"]).astype(np.float64),
                            [int(z) for z in r["atomic_numbers"]],
                            np.vstack(r["positions"]).astype(np.float64),
                            coords_are_cartesian=True)

    def match(recon, gt):
        try:
            ok = bool(sm_fixed.fit(gt, recon))
            rms = sm_fixed.get_rms_dist(gt, recon) if ok else None
            return {"sm_match": ok, "sm_rms": None if rms is None else float(rms[0]),
                    "sm_match_scaled": bool(sm_scaled.fit(gt, recon)),
                    "formula_match": recon.composition.reduced_formula == gt.composition.reduced_formula}
        except Exception as e:
            return {"sm_match": False, "sm_rms": None, "sm_match_scaled": False,
                    "formula_match": False, "sm_error": str(e)}

    # R_ext layout [lc_geo | geo k | chem k | lc_lat | lat k_lat | composition | Gaussian]; sizes from the
    # N/SG model config so the same code serves k=200 (MatterVial-832 composition) and k=50 (NMF-30)
    R_K, R_KLAT = int(nsg_config.get("k", 200)), int(nsg_config.get("k_lat", 200))
    COMP_DIM = int(nsg_config.get("comp_dim", 832))
    comp_start = 1 + 2 * R_K + 1 + R_KLAT
    comp_slice = slice(comp_start, comp_start + COMP_DIM)
    COMP_EMBEDDING = {832: "mattervial", 30: "mattervial_nmf"}[COMP_DIM]
    if args.composition_source == "recovered":
        from composition_recovery import CompositionRecovery
        _, comp_element_dict = load_element_embeddings(None, pca_dim=None, embedding=COMP_EMBEDDING)
        comp_recovery = CompositionRecovery(comp_element_dict, ELEMENT_LIST[:num_elements])

    import signal

    class _SampleTimeout(BaseException):
        pass

    def _on_alarm(signum, frame):
        raise _SampleTimeout()

    signal.signal(signal.SIGALRM, _on_alarm)
    (args.save_dir / "cifs").mkdir(exist_ok=True)
    records_path = args.save_dir / "records.jsonl"
    done_rows = set()
    if records_path.exists():
        with open(records_path) as fh:
            done_rows = {json.loads(line)["row"] for line in fh if line.strip()}
        print(f"  Resuming: {len(done_rows)} rows already in {records_path}")
    state_dir = args.state_dir or (args.save_dir / "state")
    SEARCH = {"force_polish": True, "n_random_mult": 4, "n_restarts_mult": 3} if args.wide_search else {}
    RETRIEVER = SEED_FILE = None
    if args.retrieval_index is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "coord_diffusion"))
        from retrieval import Retriever
        RETRIEVER = Retriever(args.retrieval_index, n_nb=args.retrieval_nb)
    if args.seed_file is not None:
        import pickle as _pkl
        SEED_FILE = _pkl.load(open(args.seed_file, "rb"))

    def make_seed_fn(row, cand, amd_geom_target):
        """Extra coordinate-fit seeds for one candidate (retrieval and/or precomputed prior), or None."""
        if RETRIEVER is None and SEED_FILE is None:
            return None
        key = np.rint(np.asarray(cand["wyckoff_hist"])).astype(np.int16).tobytes()

        def fn(orbit_specs):
            groups = []  # priority order: retrieval, then coordinate prior; random starts fill the rest
            if RETRIEVER is not None:
                groups.append(RETRIEVER.seeds(cand["sg"], cand["wyckoff_hist"], amd_geom_target, orbit_specs))
            if SEED_FILE is not None:
                groups.append(SEED_FILE.get((row, int(cand["sg"]), key), np.zeros((0, 0))))
            groups = [g for g in groups if g.size]
            return groups or None
        return fn
    if args.stage != "all":
        state_dir.mkdir(parents=True, exist_ok=True)
    # last cached key of each caching stage; a row is done for that stage when the key exists
    STAGE_LAST = {"nsg": "nsg", "lattice": "lattice", "rank": "transport"}
    STAGE_KEYS = {"nsg": {"nsg"}, "lattice": {"lattice"}, "rank": {"wyckoff", "transport"},
                  "recon": set(), "all": {"nsg", "lattice", "wyckoff", "transport"}}
    ORDER = ["nsg", "lattice", "wyckoff", "transport"]

    class _StageDone(Exception):
        pass

    class _MissingState(Exception):
        pass

    def load_state(row):
        fp = state_dir / f"{row}.pkl"
        if args.stage == "all" or not fp.exists():
            return {}
        with open(fp, "rb") as fh:
            return pickle.load(fh)

    def save_state(row, st):
        fp = state_dir / f"{row}.pkl"
        tmp = fp.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(st, fh)
        tmp.replace(fp)

    def staged(row, st, key, fn):
        """Return the cached value of `key` or compute it if this stage owns it. Raises
        _StageDone when the current stage has finished, _MissingState when an earlier stage
        has not produced `key`."""
        if key in st:
            return st[key]
        if key not in STAGE_KEYS[args.stage]:
            if ORDER.index(key) > max([ORDER.index(k) for k in STAGE_KEYS[args.stage]], default=-1) \
                    and args.stage != "recon":
                raise _StageDone()
            raise _MissingState(key)
        t0 = time.time()
        val = fn()
        st[key] = val
        st[key + "_s"] = time.time() - t0
        if args.stage != "all":
            save_state(row, st)
        return val

    # Aggregate stats
    all_stats = {
        # Stage 1
        "n_top1": [], "sg_top1": [], "joint_top1": [], "true_pair_in_25": [],
        "pairs_after_pruning": [], "true_pair_survived_pruning": [],
        "true_pair_lattice_error": [],
        # Stage 2
        "num_candidates_after_pruning": [],
        "true_wyckoff_in_candidates": [],
        # Stage 3
        "true_joint_rank": [], "true_pair_joint_rank": [],
        "true_joint_top1": [], "true_joint_top3": [], "true_joint_top5": [],
        # Stage 4
        "true_in_top_k_reconstruct": [],
        "best_recon_amd_error": [],
        "best_recon_chem_loss": [],
        "true_recon_amd_error": [],
        "true_recon_chem_loss": [],
        # Timing
        "time_lattice_prune_s": [], "time_wyckoff_s": [], "time_transport_s": [],
        "time_joint_score_s": [], "time_reconstruct_s": [], "time_total_s": [],
    }

    per_sample_records = []
    all_structures = []

    show_indices = set()
    if args.n_show > 0:
        step = max(1, n_valid // args.n_show)
        show_indices = set(range(0, n_valid, step))

    print(f"\nEvaluating {n_valid} samples...")
    progress = tqdm(total=n_valid, desc="Pruned Pipeline", file=sys.stderr,
                    mininterval=10, miniters=10)
    t_global = time.time()

    for global_i in range(n_valid):
        li = int(valid_indices[global_i])
        idx = int(rows[li])
        if args.stage in ("all", "recon") and idx in done_rows:
            progress.update(1)
            continue
        if args.stage in STAGE_LAST and STAGE_LAST[args.stage] in load_state(idx):
            progress.update(1)
            continue
        if not np.isfinite(lattice_params_arr[li]).all():
            if args.stage not in ("all", "recon"):
                progress.update(1)
                continue
            # the cell could not be recovered from AMD_lat; the decoder has no lattice input
            with open(records_path, "a") as fh:
                fh.write(json.dumps({"row": idx, "material_id": str(gt_df.iloc[idx]["material_id"]),
                                     "true_n": int(counts[li]), "true_sg": int(sgs[li]),
                                     "timeout": False, "lattice_not_recovered": True,
                                     "composition_source": args.composition_source}) + "\n")
            progress.update(1)
            continue
        signal.alarm(args.timeout_s)
        record = None
        t_sample_wall = time.time()
        try:
            r_vec_raw = r_vectors[li]
            r_vec = torch.from_numpy(r_vec_raw).unsqueeze(0).to(device)
            lat = torch.from_numpy(lattice_params_arr[li]).unsqueeze(0).to(device)
            true_n = int(counts[li])
            true_sg = int(sgs[li])
            true_wyckoff = np.rint(wyckoff_hists[li]).astype(np.int32)
            true_assignment = assignment_matrices[li] if assignment_matrices is not None else None
            true_assignment_t = true_assignment.T if true_assignment is not None else None

            t_sample_start = time.time()

            # Extract AMD targets and volume from r_vector
            amd_geom_target, amd_chem_target, amd_lat_target, prim_vol, lc_lat = extract_amd_targets(
                r_vec_raw, k=R_K, k_lat=R_KLAT)
            state = load_state(idx)
            _rec_cache = {}

            def recovered_triclinic():
                """--lattice_fixes: for P1 / P-1 any cell is admissible, so the Niggli-reduced R_ext-recovered cell is
                the candidate cell; returns (params, lattice-AMD error against the target) or None if no cell."""
                if "tri" not in _rec_cache:
                    _rec_cache["tri"] = None
                    try:
                        from pymatgen.core import Lattice
                        lp = lattice_params_arr[li].astype(float)
                        if np.isfinite(lp).all():
                            red = Lattice.from_parameters(*lp).get_niggli_reduced_lattice()
                            prim = red.matrix
                            amd = lattice_amd(prim, k=R_KLAT)
                            lc = abs(np.linalg.det(prim)) ** (1.0 / 3.0)
                            err = float(np.max(np.abs(amd / lc - amd_lat_target)))
                            _rec_cache["tri"] = (np.array(red.parameters, float), err)
                    except Exception:
                        _rec_cache["tri"] = None
                return _rec_cache["tri"]

            def recovered_conventional(sg_cand):
                """Conventional standard cell of the R_ext-recovered primitive lattice (lattice
                symmetry only, one-point structure), if its crystal system matches sg_cand."""
                from pymatgen.core import Lattice, Structure as _S
                from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
                from pymatgen.symmetry.groups import SpaceGroup
                def _sga(key, tol):
                    if key not in _rec_cache:
                        try:
                            one = _S(Lattice.from_parameters(*lattice_params_arr[li].astype(float)), ["H"], [[0, 0, 0]])
                            sga = SpacegroupAnalyzer(one, symprec=tol)
                            _rec_cache[key] = (sga.get_crystal_system(),
                                               np.array(sga.get_conventional_standard_structure().lattice.parameters,
                                                        float),
                                               sga.get_lattice_type())
                        except Exception:
                            _rec_cache[key] = (None, None, None)
                    return _rec_cache[key]
                if LATTICE_FIXES and int(sg_cand) in (1, 2):
                    rt = recovered_triclinic()
                    return rt[0] if rt is not None else None
                sgo = SpaceGroup.from_int_number(int(sg_cand))
                for key, tol in ((("sga", 0.01), ("sga_0.1", 0.1)) if CELL_CHECK_EITHER else (("sga", 0.01),)):
                    system, params, ltype = _sga(key, tol)
                    if system is not None and system == sgo.crystal_system:
                        return params
                    if LATTICE_FIXES and ltype is not None and sgo.crystal_system == "trigonal":
                        want = "rhombohedral" if sgo.symbol.startswith("R") else "hexagonal"
                        if ltype == want:
                            return params
                return None

            if args.verbose:
                print(f"\n{'='*80}")
                print(f"Sample {global_i}/{n_valid} (idx={idx}): N={true_n}, SG={true_sg}")
                print(f"  AMD_geom target (first 10): {np.round(amd_geom_target[:10], 6)}")
                print(f"  AMD_chem target (first 10): {np.round(amd_chem_target[:10], 6)}")
                print(f"  Composition histogram (non-zero): "
                      f"{[(ELEMENT_LIST[i], round(float(composition_hists[li][i]), 4)) for i in range(len(composition_hists[li])) if composition_hists[li][i] > 1e-4]}")
                print(f"  lc_lat={lc_lat:.4f}, prim_vol={prim_vol:.4f}")
                print(f"{'='*80}")

            # ─── Stage 1: N/SG prediction + Lattice pruning ───────────────────
            top_n, top_sg, nsg_outputs = staged(
                idx, state, "nsg", lambda: phase1_nsg(nsg_model, r_vec, lat, device, top_k=args.top_n))
            nsg_outputs = dict(nsg_outputs)

            # Store top_n/top_sg in nsg_outputs for calibration lookup
            nsg_outputs["top_n"] = top_n
            nsg_outputs["top_sg"] = top_sg

            if args.composition_source == "label":
                comp_hist_used = composition_hists[li]
            else:
                comp_hist_used = comp_recovery.counts(r_vec_raw[comp_slice], int(top_n[0]))
            comp_equals_label = bool(np.array_equal(comp_hist_used, np.rint(composition_hists[li])))
            comp = torch.from_numpy(comp_hist_used).unsqueeze(0).to(device)

            n_top1 = bool(true_n in top_n[:1])
            sg_top1 = bool(true_sg in top_sg[:1])
            joint_top1 = n_top1 and sg_top1
            true_pair_in_25 = any(n == true_n and sg == true_sg for n in top_n for sg in top_sg)

            if args.verbose:
                print(f"\n  --- Stage 1: N/SG Prediction ---")
                print(f"  Top-N: {top_n.tolist()} (true N={true_n}, top1={n_top1})")
                print(f"  Top-SG: {top_sg.tolist()} (true SG={true_sg}, top1={sg_top1})")
                print(f"  True pair in top-25: {true_pair_in_25}")

            t_lattice_start = time.time()

            # Run lattice optimization once per unique SG (lattice AMD error is volume-invariant)
            unique_sgs = sorted(set(int(s) for s in top_sg))

            def _lattice_fits():
                cache = {}  # sg → (lat_params, lat_error)
                for sg_val in unique_sgs:
                    if LATTICE_FIXES and sg_val in (1, 2):
                        rec_tri = recovered_triclinic()
                        if rec_tri is not None:
                            cache[sg_val] = rec_tri
                            continue
                    centering = get_centering_factor(sg_val)
                    conv_volume = prim_vol * centering  # volume doesn't affect normalized error
                    cache[sg_val] = compute_lattice_amd_error(
                        sg_val, conv_volume, amd_lat_target, k_lat=R_KLAT
                    )
                return cache
            sg_lattice_cache = staged(idx, state, "lattice", _lattice_fits)

            # Build surviving pairs from cached results
            # Top-1 predicted (N,SG) pair is always kept regardless of lattice error.
            # Threshold is adaptive: increases for larger N and lower-symmetry SGs
            # where lattice prediction is harder, capped at max_adaptive_threshold.
            top1_n, top1_sg = int(top_n[0]), int(top_sg[0])

            def adaptive_lattice_threshold(n, sg):
                """Compute adaptive lattice pruning threshold based on N and SG.

                Base threshold is args.lattice_threshold (default 0.05).
                Increases for larger N (more atoms → harder lattice prediction)
                and for lower-symmetry crystal systems (monoclinic/triclinic).
                Capped at max_adaptive_threshold (default 0.15).
                """
                threshold = args.lattice_threshold
                # Increase for larger N: +0.01 per 5 atoms above 6
                if n > 6:
                    threshold += 0.01 * ((n - 6) // 5)
                # Increase for low-symmetry crystal systems
                sg_obj = PMGSpaceGroup.from_int_number(sg)
                system = sg_obj.crystal_system
                if system == "monoclinic":
                    threshold += 0.03
                elif system == "triclinic":
                    threshold += 0.05
                elif system == "orthorhombic":
                    threshold += 0.01
                return min(threshold, args.max_adaptive_threshold)

            surviving_pairs = []
            true_pair_survived = False
            true_pair_lattice_error = None
            top1_pair_added = False

            for n_val in top_n:
                for sg_val in top_sg:
                    sg_int = int(sg_val)
                    lat_params, lat_error = sg_lattice_cache[sg_int]

                    is_true = (int(n_val) == true_n and sg_int == true_sg)
                    if is_true:
                        true_pair_lattice_error = lat_error

                    is_top1 = (int(n_val) == top1_n and sg_int == top1_sg)
                    threshold = adaptive_lattice_threshold(int(n_val), sg_int)

                    if lat_error < threshold or is_top1:
                        budget = dynamic_wyckoff_budget(
                            int(n_val), args.wyckoff_base,
                            args.wyckoff_multiplier, args.wyckoff_max
                        )
                        surviving_pairs.append((int(n_val), sg_int, budget))
                        if is_true:
                            true_pair_survived = True
                        if is_top1:
                            top1_pair_added = True

            t_lattice = time.time() - t_lattice_start

            # Boost Wyckoff budget when very few pairs survive — maximises the
            # chance of including the true Wyckoff in a small candidate pool.
            if len(surviving_pairs) <= 2:
                surviving_pairs = [
                    (n, sg, min(budget * 2, args.wyckoff_max))
                    for n, sg, budget in surviving_pairs
                ]
                if args.verbose:
                    print(f"  [Budget boost] {len(surviving_pairs)} pairs survived → doubled Wyckoff budgets (capped at {args.wyckoff_max})")

            if args.verbose:
                print(f"\n  --- Stage 1b: Lattice Pruning ---")
                print(f"  Unique SGs: {unique_sgs}")
                for sg_val in unique_sgs:
                    lp, le = sg_lattice_cache[sg_val]
                    print(f"    SG={sg_val}: lat_params={np.round(lp, 4) if lp is not None else None}, "
                          f"lattice_AMD_error={le:.6f}")
                print(f"  Surviving pairs: {[(n, s) for n, s, _ in surviving_pairs]}")
                if true_pair_lattice_error is not None:
                    print(f"  True pair survived: {true_pair_survived} "
                          f"(error={true_pair_lattice_error:.6f})")
                if top1_pair_added and top1_n == int(top_n[0]) and top1_sg == int(top_sg[0]):
                    top1_err = sg_lattice_cache[top1_sg][1]
                    if top1_err >= adaptive_lattice_threshold(top1_n, top1_sg):
                        print(f"  Top-1 pair (N={top1_n}, SG={top1_sg}) kept by guarantee "
                              f"(error={top1_err:.6f} >= threshold {adaptive_lattice_threshold(top1_n, top1_sg):.4f})")
                print(f"  Lattice pruning time: {t_lattice:.3f}s")

            # ─── Stage 2: Dynamic Wyckoff enumeration ─────────────────────────
            t_wyckoff_start = time.time()

            candidates, pair_stats = staged(idx, state, "wyckoff", lambda: phase2_wyckoff_pruned(
                wyckoff_model, r_vec, lat,
                surviving_pairs, device,
                true_n=true_n, true_sg=true_sg, true_wyckoff=true_wyckoff,
            ))

            t_wyckoff = time.time() - t_wyckoff_start

            # Check if true wyckoff is in candidates
            true_wyckoff_in_candidates = False
            for c in candidates:
                if c["n"] == true_n and c["sg"] == true_sg and np.array_equal(c["wyckoff_hist"], true_wyckoff):
                    true_wyckoff_in_candidates = True
                    break

            if args.verbose:
                print(f"\n  --- Stage 2: Wyckoff Enumeration ---")
                print(f"  Total candidates: {len(candidates)}")
                print(f"  True Wyckoff in candidates: {true_wyckoff_in_candidates}")
                print(f"  Wyckoff time: {t_wyckoff:.3f}s")
                for ps in pair_stats:
                    print(f"    N={ps['n']}, SG={ps['sg']}: {ps['num_candidates']} enum, "
                          f"{ps['kept']} kept, budget={ps['budget']}")

            # ─── Stage 3: Transport + Calibrated Joint Score ──────────────────
            t_transport_start = time.time()

            transport_results = staged(idx, state, "transport", lambda: phase3_transport(
                transport_model, r_vec, lat, comp, candidates,
                device, batch_size=64,
            ))
            if args.stage not in ("all", "recon"):
                raise _StageDone()

            t_transport = time.time() - t_transport_start

            t_joint_start = time.time()

            joint_scores = compute_calibrated_joint_scores(
                candidates, transport_results, nsg_outputs, args.wyckoff_temp
            )
            joint_order = np.argsort(joint_scores)[::-1]

            t_joint = time.time() - t_joint_start

            # Find rank of true candidate
            true_joint_rank = 999
            for rank, ci in enumerate(joint_order):
                cand = candidates[ci]
                if cand["n"] == true_n and cand["sg"] == true_sg and np.array_equal(cand["wyckoff_hist"], true_wyckoff):
                    true_joint_rank = rank + 1
                    break

            true_pair_joint_rank = 999
            for rank, ci in enumerate(joint_order):
                cand = candidates[ci]
                if cand["n"] == true_n and cand["sg"] == true_sg:
                    true_pair_joint_rank = rank + 1
                    break

            if args.verbose:
                print(f"\n  --- Stage 3: Transport + Joint Scoring ---")
                print(f"  Transport time: {t_transport:.3f}s, Joint score time: {t_joint:.3f}s")
                print(f"  True joint rank: {true_joint_rank}")
                print(f"  True pair joint rank: {true_pair_joint_rank}")
                print(f"  Top-{min(10, len(joint_order))} candidates by joint score:")
                for rank in range(min(10, len(joint_order))):
                    ci = joint_order[rank]
                    cand = candidates[ci]
                    is_true = (cand["n"] == true_n and cand["sg"] == true_sg and
                               np.array_equal(cand["wyckoff_hist"], true_wyckoff))
                    marker = " *** TRUE ***" if is_true else ""
                    print(f"    Rank {rank+1}: N={cand['n']}, SG={cand['sg']}, "
                          f"joint_score={joint_scores[ci]:.4f}{marker}")

            # ─── Stage 4: 3D Reconstruction for top-K candidates ─────────────
            t_recon_start = time.time()

            top_k = min(args.top_k_reconstruct, len(joint_order))
            true_in_top_k = False

            # ─── Phase 1: Geometry-only reconstruction with Early Stopping ───
            geom_results = []
            best_geom = None
            best_geom_error = float('inf')
            ext_limit = None  # S1: last rank (exclusive) of the extended search, set on the first ambiguous fit
            two_tier = None

            def _past_deadline():
                return time.time() - t_sample_wall > args.extend_deadline * args.timeout_s

            # T1: geometry budget; on expiry keep the geometries fitted so far
            geom_budget_hit = False
            if args.geom_budget_s is not None:
                signal.alarm(max(1, int(round(args.geom_budget_s - (time.time() - t_sample_wall)))))
            try:
                for rank in range(top_k):
                    if ext_limit is not None and (rank >= ext_limit or _past_deadline()):
                        two_tier["deadline_hit"] = rank < ext_limit
                        break
                    ci = joint_order[rank]
                    cand = candidates[ci]
                    tres = transport_results[ci]

                    pair_lat_params = sg_lattice_cache.get(cand["sg"], (None, None))[0]
                    cell_src = "fit"
                    if args.lattice_source == "recovered":
                        rec = recovered_conventional(cand["sg"])
                        if rec is not None:
                            pair_lat_params = rec
                            cell_src = "recovered"
                    if pair_lat_params is None:
                        geom_results.append({"rank": rank + 1, "amd_error": float('inf'),
                                             "struct": None, "cand": cand, "tres": tres,
                                             "is_true": False, "n": cand["n"], "sg": cand["sg"],
                                             "free_values": None, "pair_lat_params": None})
                        continue

                    is_true = (cand["n"] == true_n and cand["sg"] == true_sg and
                               np.array_equal(cand["wyckoff_hist"], true_wyckoff))
                    if is_true:
                        true_in_top_k = True

                    if args.verbose:
                        print(f"\n  --- Stage 4 (geometry): Rank {rank+1} "
                              f"(N={cand['n']}, SG={cand['sg']}){' *** TRUE ***' if is_true else ''} ---")

                    t_fit = time.time()
                    s2_log = {} if S2 is not None else None
                    final_struct, free_values, amd_geom_error, _ = reconstruct_candidate(
                        cand["sg"], cand["wyckoff_hist"], tres["transport_matrix"],
                        pair_lat_params, amd_geom_target, num_elements, k=50,
                        amd_chem_target=None, element_dict=None,
                        comp_hist=None, verbose=args.verbose, rank=rank+1,
                        run_chemistry=False,
                        coarse_threshold=args.coarse_reject_threshold,
                        force_jax_polish=(rank == 0), search=SEARCH,
                        seed_fn=make_seed_fn(idx, cand, amd_geom_target),
                        stage2=S2, s2_log=s2_log, s2_inputs=(comp_hist_used, idx, rank + 1, is_true),
                    )

                    gr = {
                        "rank": rank + 1, "n": cand["n"], "sg": cand["sg"],
                        "amd_error": amd_geom_error, "struct": final_struct,
                        "is_true": is_true, "cand": cand, "tres": tres,
                        "free_values": free_values, "pair_lat_params": pair_lat_params, "cell_src": cell_src,
                        "t_s": time.time() - t_fit,
                    }
                    if S2 is not None:
                        gr["s2"] = s2_log
                    geom_results.append(gr)

                    if amd_geom_error < best_geom_error:
                        best_geom_error = amd_geom_error
                        best_geom = gr

                    if args.exact_stop is not None:  # S1 two-tier stopping
                        if amd_geom_error < args.exact_stop:
                            if two_tier is not None:
                                two_tier["exact_rank"] = rank + 1
                            break
                        if amd_geom_error < args.geom_early_stop and ext_limit is None:
                            ext_limit = rank + 1 + args.extend_k
                            two_tier = {"trigger_rank": rank + 1, "trigger_error": amd_geom_error,
                                        "exact_rank": None, "deadline_hit": False, "refined_rank": None}
                        if rank >= 9 and best_geom_error > 0.15:
                            break
                        continue

                    # EARLY STOPPING: excellent geometry found — stop searching
                    if amd_geom_error < args.geom_early_stop:
                        if args.verbose:
                            print(f"\n    [Rank {rank+1}] *** EARLY STOP *** — geom AMD {amd_geom_error:.6f} < "
                                  f"threshold {args.geom_early_stop:.4f}")
                        break

                    # HOPELESS STOP: if after 10 candidates the best geom is still very poor,
                    # the lattice error is too high — no candidate will be useful.
                    if rank >= 9 and best_geom_error > 0.15:
                        if args.verbose:
                            print(f"\n    [Rank {rank+1}] *** HOPELESS STOP *** — best geom AMD {best_geom_error:.6f} > 0.15 "
                                  f"after {rank+1} candidates")
                        break

                # S1 refit: the lowest-residual candidate is still ambiguous -> one more fit with a second seed
                if (not args.no_refit and two_tier is not None and two_tier["exact_rank"] is None
                        and best_geom is not None
                        and best_geom_error >= args.exact_stop and not _past_deadline()):
                    bg = best_geom
                    fs, fv, err, _ = reconstruct_candidate(
                        bg["cand"]["sg"], bg["cand"]["wyckoff_hist"], bg["tres"]["transport_matrix"],
                        bg["pair_lat_params"], amd_geom_target, num_elements, k=50,
                        run_chemistry=False, coarse_threshold=args.coarse_reject_threshold,
                        force_jax_polish=True, search={**SEARCH, "seed": args.refine_seed},
                        verbose=args.verbose, rank=bg["rank"],
                    )
                    two_tier.update(refined_rank=bg["rank"], refit_before=bg["amd_error"], refit_after=err)
                    if err < bg["amd_error"]:
                        bg.update(struct=fs, free_values=fv, amd_error=err)
                        best_geom_error = err
            except _SampleTimeout:
                if args.geom_budget_s is None:
                    raise
                geom_budget_hit = True
                if S2 is not None:
                    S2.reset()
            t_geom_s = time.time() - t_sample_wall
            if args.geom_budget_s is not None:
                signal.alarm(max(1, int(round(args.timeout_s - t_geom_s))))
                if geom_budget_hit and not any(gr["struct"] is not None for gr in geom_results):
                    raise _SampleTimeout()
            # S1b: inexact candidates fitted during the extension do not enter the chemistry stage
            if args.extend_exact_only and two_tier is not None:
                kept = [gr for gr in geom_results
                        if gr["rank"] <= two_tier["trigger_rank"] or gr["amd_error"] < args.exact_stop]
                two_tier["discarded"] = len(geom_results) - len(kept)
                two_tier["discarded_fits"] = [{"rank": gr["rank"], "amd_error": gr["amd_error"], "t_s": gr.get("t_s"),
                                               "is_true": gr["is_true"]} for gr in geom_results if gr not in kept]
                geom_results = kept
                true_in_top_k = any(gr["is_true"] for gr in geom_results)
                best_geom = min(geom_results, key=lambda r: r["amd_error"]) if geom_results else None
                best_geom_error = best_geom["amd_error"] if best_geom else float('inf')

            # ─── Phase 2: Run Exact Chemistry on Top-K Best Geometries ───
            # Sort geom results by AMD error (ascending) and pick top_k_chemistry
            geom_sorted = sorted(geom_results, key=lambda r: r["amd_error"])
            chem_candidates = [gr for gr in geom_sorted[:args.top_k_chemistry] if gr["struct"] is not None]
            chem_ranks = set(gr["rank"] for gr in chem_candidates)

            if args.verbose:
                print(f"\n  {'─'*60}")
                print(f"  PHASE 2: EXACT CHEMISTRY OPTIMIZATION")
                print(f"  Selected top-{len(chem_candidates)} by geometric AMD error:")
                for gr in chem_candidates:
                    true_marker = " ◀ TRUE" if gr["is_true"] else ""
                    print(f"    Rank {gr['rank']}: N={gr['n']}, SG={gr['sg']}, "
                          f"geom_AMD={gr['amd_error']:.6f}{true_marker}")
                print(f"  {'─'*60}")

            recon_results = []
            chem_early_stop = False
            if args.pure_chemistry:
                _ro.PURE_LOG.clear()
            for gr in geom_results:
                amd_chem_loss = float('inf')
                final_struct = gr["struct"]

                if chem_early_stop:
                    recon_results.append({
                        "rank": gr["rank"],
                        "n": gr["n"],
                        "sg": gr["sg"],
                        "amd_error": gr["amd_error"],
                        "amd_chem_loss": amd_chem_loss,
                        "struct": final_struct,
                        "is_true": gr["is_true"],
                        "t_s": gr.get("t_s"), "cell_src": gr.get("cell_src"),
                        **({"s2": gr["s2"]} if "s2" in gr else {}),
                    })
                    continue

                if (gr["rank"] in chem_ranks
                        and final_struct is not None
                        and element_dict is not None and amd_chem_target is not None
                        and comp_hist_used is not None):
                    if args.verbose:
                        print(f"\n  >>> Chemistry optimization: Rank {gr['rank']} "
                              f"(N={gr['n']}, SG={gr['sg']}, geom_AMD={gr['amd_error']:.6f})")

                    cand = gr["cand"]
                    tres = gr["tres"]
                    final_struct, _, _, amd_chem_loss = reconstruct_candidate(
                        cand["sg"], cand["wyckoff_hist"], tres["transport_matrix"],
                        gr["pair_lat_params"], amd_geom_target, num_elements, k=50,
                        amd_chem_target=amd_chem_target, element_dict=element_dict,
                        comp_hist=comp_hist_used,
                        verbose=args.verbose, rank=gr["rank"],
                        run_chemistry=True,
                        coarse_threshold=args.coarse_reject_threshold,
                        precomputed_free_values=gr["free_values"],
                        chem_featuriser=(args.chem_scorer == "featuriser"),
                        **({"pure_chemistry": True} if args.pure_chemistry else {}),
                    )

                    if args.verbose:
                        if amd_chem_loss < float('inf'):
                            print(f"  <<< Rank {gr['rank']} chemistry DONE: "
                                  f"chem_loss={amd_chem_loss:.6f}, "
                                  f"formula={final_struct.formula if final_struct else 'N/A'}")
                        else:
                            print(f"  <<< Rank {gr['rank']} chemistry FAILED")

                    # CHEMISTRY EARLY STOP: perfect assignment found — skip remaining
                    if amd_chem_loss == 0.0:
                        chem_early_stop = True
                        if args.verbose:
                            print(f"  *** CHEM EARLY STOP *** — perfect assignment (chem_loss=0)")

                elif args.verbose and gr["rank"] in chem_ranks:
                    print(f"\n  !!! Rank {gr['rank']} selected for chemistry but skipped "
                          f"(missing element_dict/amd_chem_target/comp_hist or no struct)")

                recon_results.append({
                    "rank": gr["rank"],
                    "n": gr["n"],
                    "sg": gr["sg"],
                    "amd_error": gr["amd_error"],
                    "amd_chem_loss": amd_chem_loss,
                    "struct": final_struct,
                    "is_true": gr["is_true"],
                    "t_s": gr.get("t_s"), "cell_src": gr.get("cell_src"),
                    **({"s2": gr["s2"]} if "s2" in gr else {}),
                })

            if args.verbose:
                print(f"\n  {'─'*60}")
                print(f"  CHEMISTRY PHASE SUMMARY:")
                for gr in chem_candidates:
                    rr = next(r for r in recon_results if r["rank"] == gr["rank"])
                    true_marker = " ◀ TRUE" if gr["is_true"] else ""
                    chem_str = f"chem_loss={rr['amd_chem_loss']:.6f}" if rr['amd_chem_loss'] < float('inf') else "chem_loss=N/A"
                    print(f"    Rank {gr['rank']}: geom_AMD={gr['amd_error']:.6f}, {chem_str}{true_marker}")
                print(f"  {'─'*60}")

            t_recon = time.time() - t_recon_start
            t_total = time.time() - t_sample_start
            if args.stage == "recon":  # stage times measured when the cached values were computed
                t_lattice = state.get("lattice_s", t_lattice)
                t_wyckoff = state.get("wyckoff_s", t_wyckoff)
                t_transport = state.get("transport_s", t_transport)
                t_total = t_total + sum(state.get(k + "_s", 0.0) for k in ORDER)

            # Best reconstruction = lowest chem loss among those that had chemistry run;
            # fall back to lowest geom AMD error if none had chemistry
            chem_evaluated = [r for r in recon_results if r.get("amd_chem_loss", float('inf')) < float('inf')]
            if chem_evaluated:
                best_recon = min(chem_evaluated, key=lambda r: r["amd_chem_loss"])
            elif args.pure_chemistry:  # no pure assignment in any candidate: the row is not decoded
                best_recon = None
            else:
                best_recon = min(recon_results, key=lambda r: r["amd_error"]) if recon_results else None
            best_recon_amd = best_recon["amd_error"] if best_recon else float('inf')

            # True candidate's reconstruction AMD (if it was in top-K)
            true_recon_amd = float('inf')
            true_recon_chem = float('inf')
            for r in recon_results:
                if r.get("is_true"):
                    true_recon_amd = r["amd_error"]
                    true_recon_chem = r.get("amd_chem_loss", float('inf'))
                    break

            if args.verbose:
                print(f"\n  --- Reconstruction Summary ---")
                if best_recon is not None:
                    selection = "lowest chem_loss" if chem_evaluated else "lowest geom_AMD (no chem evaluated)"
                    print(f"  Best recon: rank={best_recon['rank']}, geom_AMD={best_recon_amd:.6f}, "
                          f"chem_loss={best_recon.get('amd_chem_loss', float('inf')):.6f} "
                          f"(selected by {selection})")
                    if chem_evaluated:
                        print(f"  All chemistry-evaluated candidates:")
                        for r in chem_evaluated:
                            marker = " ◀ TRUE" if r.get("is_true") else ""
                            best_marker = " ★ BEST" if r["rank"] == best_recon["rank"] else ""
                            print(f"    Rank {r['rank']}: geom_AMD={r['amd_error']:.6f}, "
                                  f"chem_loss={r['amd_chem_loss']:.6f}{marker}{best_marker}")
                else:
                    print(f"  Best recon: NONE (all candidates failed)")
                print(f"  True candidate: geom_AMD={true_recon_amd:.6f}, chem_loss={true_recon_chem:.6f}" if true_recon_amd < float('inf') else "  True candidate: NOT in top-K")
                print(f"  Total sample time: {t_total:.3f}s")
                if best_recon is not None and best_recon.get("struct") is not None:
                    bs = best_recon["struct"]
                    print(f"  Best recon: N={best_recon['n']}, SG={best_recon['sg']}, "
                          f"composition={bs.composition}")
                    print(f"  Best recon formula: {bs.formula}")
                print(f"\n{'='*80}\n")

            # ─── Record stats ─────────────────────────────────────────────────
            all_stats["n_top1"].append(n_top1)
            all_stats["sg_top1"].append(sg_top1)
            all_stats["joint_top1"].append(joint_top1)
            all_stats["true_pair_in_25"].append(true_pair_in_25)
            all_stats["pairs_after_pruning"].append(len(surviving_pairs))
            all_stats["true_pair_survived_pruning"].append(true_pair_survived)
            all_stats["true_pair_lattice_error"].append(
                true_pair_lattice_error if true_pair_lattice_error is not None else 999.0
            )
            all_stats["num_candidates_after_pruning"].append(len(candidates))
            all_stats["true_wyckoff_in_candidates"].append(true_wyckoff_in_candidates)
            all_stats["true_joint_rank"].append(true_joint_rank)
            all_stats["true_pair_joint_rank"].append(true_pair_joint_rank)
            all_stats["true_joint_top1"].append(true_joint_rank == 1)
            all_stats["true_joint_top3"].append(true_joint_rank <= 3)
            all_stats["true_joint_top5"].append(true_joint_rank <= 5)
            all_stats["true_in_top_k_reconstruct"].append(true_in_top_k)
            all_stats["best_recon_amd_error"].append(best_recon_amd)
            all_stats["best_recon_chem_loss"].append(best_recon.get("amd_chem_loss", float('inf')) if best_recon else float('inf'))
            all_stats["true_recon_amd_error"].append(true_recon_amd)
            all_stats["true_recon_chem_loss"].append(true_recon_chem)
            all_stats["time_lattice_prune_s"].append(t_lattice)
            all_stats["time_wyckoff_s"].append(t_wyckoff)
            all_stats["time_transport_s"].append(t_transport)
            all_stats["time_joint_score_s"].append(t_joint)
            all_stats["time_reconstruct_s"].append(t_recon)
            all_stats["time_total_s"].append(t_total)

            per_sample_records.append({
                "idx": idx,
                "true_n": true_n,
                "true_sg": true_sg,
                "n_top1": n_top1, "sg_top1": sg_top1,
                "joint_top1": joint_top1,
                "true_pair_in_25": true_pair_in_25,
                "pairs_after_pruning": len(surviving_pairs),
                "true_pair_survived": true_pair_survived,
                "true_pair_lattice_error": true_pair_lattice_error if true_pair_lattice_error is not None else 999.0,
                "num_candidates": len(candidates),
                "true_wyckoff_in_candidates": true_wyckoff_in_candidates,
                "true_joint_rank": true_joint_rank,
                "true_pair_joint_rank": true_pair_joint_rank,
                "true_in_top_k": true_in_top_k,
                "best_recon_amd": best_recon_amd,
                "best_recon_chem": best_recon.get("amd_chem_loss", float('inf')) if best_recon else float('inf'),
                "true_recon_amd": true_recon_amd,
                "true_recon_chem": true_recon_chem,
                "time_total_s": t_total,
            })

            all_structures.append({
                "idx": idx,
                "true_n": true_n,
                "true_sg": true_sg,
                "top_n": top_n.tolist(),
                "top_sg": top_sg.tolist(),
                "pairs_after_pruning": len(surviving_pairs),
                "surviving_pairs": [(n, s, b) for n, s, b in surviving_pairs],
                "true_pair_survived": true_pair_survived,
                "true_pair_lattice_error": true_pair_lattice_error,
                "num_candidates": len(candidates),
                "true_wyckoff_in_candidates": true_wyckoff_in_candidates,
                "true_joint_rank": true_joint_rank,
                "true_pair_joint_rank": true_pair_joint_rank,
                "true_in_top_k": true_in_top_k,
                "best_recon_amd": best_recon_amd,
                "best_recon_chem": best_recon.get("amd_chem_loss", float('inf')) if best_recon else float('inf'),
                "true_recon_amd": true_recon_amd if true_recon_amd < float('inf') else None,
                "true_recon_chem": true_recon_chem if true_recon_chem < float('inf') else None,
                "recon_results": [{
                    "rank": r["rank"], "n": r.get("n"), "sg": r.get("sg"),
                    "amd_error": r["amd_error"], "amd_chem_loss": r.get("amd_chem_loss", float('inf')),
                    "is_true": r.get("is_true", False),
                } for r in recon_results],
                "time_total_s": t_total,
            })

            # Detailed report
            if global_i in show_indices:
                print(f"\n{'━' * 80}")
                print(f"  SAMPLE idx={idx}  |  Ground truth: N={true_n}, SG={true_sg}")
                print(f"{'━' * 80}")

                # Stage 1
                print(f"\n  ┌─ Stage 1: N/SG Prediction + Lattice Pruning")
                print(f"  │  Predicted top-5 N:  {top_n.tolist()}")
                print(f"  │  Predicted top-5 SG: {top_sg.tolist()}")
                print(f"  │  N correct: {n_top1}  |  SG correct: {sg_top1}  |  Pair in top-25: {true_pair_in_25}")
                print(f"  │  Lattice pruning: {len(surviving_pairs)}/{args.top_n * args.top_sg} pairs survived (threshold={args.lattice_threshold})")
                print(f"  │  True pair survived: {true_pair_survived}  (lattice AMD error: {true_pair_lattice_error})")
                if surviving_pairs:
                    print(f"  │  Surviving pairs:")
                    for n_val, sg_val, budget in surviving_pairs:
                        marker = " ◀ TRUE" if (n_val == true_n and sg_val == true_sg) else ""
                        print(f"  │    N={n_val:2d} SG={sg_val:3d}  budget={budget:3d}{marker}")

                # Stage 2
                print(f"\n  ┌─ Stage 2: Dynamic Wyckoff Enumeration")
                print(f"  │  Total candidates: {len(candidates)}")
                print(f"  │  True Wyckoff in pool: {true_wyckoff_in_candidates}")
                if pair_stats:
                    for ps in pair_stats:
                        marker = " ◀ TRUE" if (ps["n"] == true_n and ps["sg"] == true_sg) else ""
                        print(f"  │    N={ps['n']:2d} SG={ps['sg']:3d}: {ps['num_candidates']:5d} enumerated → kept {ps['kept']}{marker}")

                # Stage 3
                print(f"\n  ┌─ Stage 3: Calibrated Joint Log-Likelihood Ranking")
                print(f"  │  True candidate rank:    {true_joint_rank}{' (not found)' if true_joint_rank == 999 else ''}")
                print(f"  │  True (N,SG) pair rank:  {true_pair_joint_rank}{' (not found)' if true_pair_joint_rank == 999 else ''}")
                if len(joint_order) > 0:
                    print(f"  │  Top-5 by joint score:")
                    for rank in range(min(5, len(joint_order))):
                        ci = joint_order[rank]
                        c = candidates[ci]
                        is_true = (c["n"] == true_n and c["sg"] == true_sg and
                                   np.array_equal(c["wyckoff_hist"], true_wyckoff))
                        marker = " ◀ TRUE" if is_true else ""
                        print(f"  │    #{rank+1}: N={c['n']} SG={c['sg']} score={joint_scores[ci]:.2f}{marker}")

                # Stage 4
                print(f"\n  ┌─ Stage 4: 3D Reconstruction (top-{top_k})")
                for r in recon_results:
                    marker = " ◀ TRUE" if r.get("is_true") else ""
                    chem_str = f" chem_loss={r.get('amd_chem_loss', float('inf')):.6f}" if r.get('amd_chem_loss', float('inf')) < float('inf') else ""
                    print(f"  │  Rank {r['rank']}: N={r.get('n')} SG={r.get('sg')} AMD_error={r['amd_error']:.6f}{chem_str}{marker}")

                # Ground-truth vs best reconstruction comparison
                print(f"\n  ┌─ Structure Comparison: Ground Truth vs Best Reconstruction")
                try:
                    gt_cell = np.vstack(gt_df.iloc[idx]["cell"]).astype(np.float64)
                    gt_pos = np.vstack(gt_df.iloc[idx]["positions"]).astype(np.float64)
                    gt_az = [int(z) for z in gt_df.iloc[idx]["atomic_numbers"].tolist()]
                    gt_prim = PmgStructure(lattice=gt_cell, species=gt_az, coords=gt_pos,
                                           coords_are_cartesian=True)

                    # Convert ground truth primitive to conventional for fair comparison
                    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
                    try:
                        gt_sga = SpacegroupAnalyzer(gt_prim, symprec=0.1)
                        gt_struct = gt_sga.get_conventional_standard_structure()
                        gt_sg_detected = gt_sga.get_space_group_number()
                    except Exception:
                        gt_struct = gt_prim
                        gt_sg_detected = true_sg

                    best_recon_struct = best_recon.get("struct") if best_recon else None

                    print(f"  │")
                    print(f"  │  ▼ GROUND TRUTH (conventional, SG={gt_sg_detected})")
                    print(f"  │  {gt_struct}")

                    if best_recon_struct is not None:
                        print(f"  │")
                        print(f"  │  ▼ BEST RECONSTRUCTION (rank {best_recon['rank']}, AMD={best_recon['amd_error']:.6f})")
                        print(f"  │  {best_recon_struct}")

                        # Quick comparison metrics
                        print(f"  │")
                        print(f"  │  GT lattice:    {gt_struct.lattice.parameters}")
                        print(f"  │  Recon lattice: {best_recon_struct.lattice.parameters}")
                        print(f"  │  GT atoms: {len(gt_struct)}  |  Recon atoms: {len(best_recon_struct)}")
                        print(f"  │  GT formula:    {gt_struct.composition.reduced_formula}")
                        print(f"  │  Recon formula: {best_recon_struct.composition.reduced_formula}")
                        # Show site-level composition for mixed-occupancy sites
                        gt_mixed = [s for s in gt_struct if isinstance(s.species, dict) and len(s.species) > 1]
                        recon_mixed = [s for s in best_recon_struct if isinstance(s.species, dict) and len(s.species) > 1]
                        if gt_mixed:
                            print(f"  │  GT mixed-occupancy sites: {len(gt_mixed)}")
                            for i, s in enumerate(gt_mixed[:5]):
                                print(f"  │    GT  site {i}: {dict(s.species.as_dict())}")
                        if recon_mixed:
                            print(f"  │  Recon mixed-occupancy sites: {len(recon_mixed)}")
                            for i, s in enumerate(recon_mixed[:5]):
                                print(f"  │    Rec site {i}: {dict(s.species.as_dict())}")
                    else:
                        print(f"  │  No successful reconstruction to compare.")
                except Exception as e:
                    print(f"  │  Structure comparison error: {e}")

                print(f"\n  ┌─ Timing")
                print(f"  │  Lattice prune: {t_lattice:6.1f}s  |  Wyckoff: {t_wyckoff:6.1f}s  |  Transport: {t_transport:6.1f}s")
                print(f"  │  Joint score:   {t_joint:6.3f}s  |  Reconstruct: {t_recon:6.1f}s  |  TOTAL: {t_total:6.1f}s")


            # ─── I3: structure check, CIFs, per-structure record ─────────────
            gt = gt_structure(idx)
            for r in recon_results:
                if r.get("struct") is not None and r["amd_error"] < args.geom_early_stop:
                    r["match"] = match(r["struct"], gt)
            best_match = None
            if best_recon is not None and best_recon.get("struct") is not None:
                best_match = best_recon.get("match") or match(best_recon["struct"], gt)
                best_recon["struct"].to(filename=str(args.save_dir / "cifs" / f"row{idx}_best.cif"))
            true_r = next((r for r in recon_results if r.get("is_true") and r.get("struct") is not None), None)
            if true_r is not None and true_r is not best_recon:
                true_r["struct"].to(filename=str(args.save_dir / "cifs" / f"row{idx}_truecand.cif"))
            # lowest geometric residual among the fitted candidates (L2 analysis; selection itself unchanged)
            geo_r = min((r for r in recon_results if r.get("struct") is not None),
                        key=lambda r: r["amd_error"], default=None)
            if geo_r is not None:
                geo_r["struct"].to(filename=str(args.save_dir / "cifs" / f"row{idx}_geobest.cif"))
            record = dict(per_sample_records[-1])
            record.update({
                "row": idx, "material_id": str(gt_df.iloc[idx]["material_id"]), "timeout": False,
                "composition_source": args.composition_source,
                "composition_equals_label": comp_equals_label,
                "best_rank": best_recon["rank"] if best_recon else None,
                "best_is_true_candidate": bool(best_recon["is_true"]) if best_recon else False,
                "best_match": best_match,
                "true_candidate_match": (true_r.get("match") or match(true_r["struct"], gt)) if true_r else None,
                "recon": [{"rank": r["rank"], "n": r.get("n"), "sg": r.get("sg"),
                           "amd_error": r["amd_error"], "amd_chem_loss": r.get("amd_chem_loss"),
                           "is_true": r.get("is_true", False), "match": r.get("match"), "t_s": r.get("t_s"),
                           "cell_src": r.get("cell_src"), **({"s2": r["s2"]} if "s2" in r else {})}
                          for r in recon_results],
            })
            if args.exact_stop is not None:
                record["two_tier"] = two_tier
            record["t_geom_s"] = t_geom_s
            if args.pure_chemistry:
                record["pure_chemistry"] = {"fail_reasons": list(_ro.PURE_LOG), "decoded": best_recon is not None}
            if args.geom_budget_s is not None:
                record["geom_budget_hit"] = geom_budget_hit
        except _StageDone:
            progress.update(1)
            continue
        except _MissingState as exc:
            record = {"row": idx, "material_id": str(gt_df.iloc[idx]["material_id"]),
                      "true_n": int(counts[li]), "true_sg": int(sgs[li]), "timeout": False,
                      "missing_state": str(exc), "composition_source": args.composition_source}
        except _SampleTimeout:
            record = {"row": idx, "material_id": str(gt_df.iloc[idx]["material_id"]),
                      "true_n": int(counts[li]), "true_sg": int(sgs[li]), "timeout": True,
                      "composition_source": args.composition_source}
            print(f"  TIMEOUT row={idx} after {args.timeout_s}s", file=sys.stderr)
            if S2 is not None:
                S2.reset()
        finally:
            signal.alarm(0)
        record["wall_s"] = time.time() - t_sample_wall
        with open(records_path, "a") as fh:
            fh.write(json.dumps(record, default=float) + "\n")
        progress.update(1)

    progress.close()
    elapsed = time.time() - t_global

    # ─── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("PRUNED PIPELINE SUMMARY")
    print(f"{'=' * 70}")
    print(f"\nSamples evaluated: {n_valid}")
    print(f"Elapsed: {elapsed:.1f}s ({elapsed/n_valid:.2f}s/sample)")

    print(f"\n{'─' * 70}")
    print("Stage 1: N/SG + Lattice Pruning")
    print(f"{'─' * 70}")
    print(f"  N top-1:                    {np.mean(all_stats['n_top1']):.4f}")
    print(f"  SG top-1:                   {np.mean(all_stats['sg_top1']):.4f}")
    print(f"  Joint top-1:                {np.mean(all_stats['joint_top1']):.4f}")
    print(f"  True pair in 25:            {np.mean(all_stats['true_pair_in_25']):.4f}")
    print(f"  Mean pairs after pruning:   {np.mean(all_stats['pairs_after_pruning']):.2f}/{args.top_n * args.top_sg}")
    print(f"  True pair survived pruning: {np.mean(all_stats['true_pair_survived_pruning']):.4f}")
    tp_err = np.array(all_stats['true_pair_lattice_error'])
    tp_valid = tp_err[tp_err < 999]
    if len(tp_valid) > 0:
        print(f"  True pair lattice error:    mean={tp_valid.mean():.6f}, median={np.median(tp_valid):.6f}")

    print(f"\n{'─' * 70}")
    print("Stage 2: Dynamic Wyckoff Enumeration")
    print(f"{'─' * 70}")
    print(f"  Mean candidates after pruning: {np.mean(all_stats['num_candidates_after_pruning']):.1f}")
    print(f"  True wyckoff in candidates:    {np.mean(all_stats['true_wyckoff_in_candidates']):.4f}")

    print(f"\n{'─' * 70}")
    print("Stage 3: Calibrated Joint Log-Likelihood Ranking")
    print(f"{'─' * 70}")
    jr = np.array(all_stats['true_joint_rank'])
    found_jr = jr < 999
    print(f"  True candidate found:  {found_jr.sum()}/{n_valid}")
    if found_jr.sum() > 0:
        jr_valid = jr[found_jr]
        print(f"  True candidate rank:  mean={jr_valid.mean():.1f}, median={np.median(jr_valid):.0f}")
        for threshold in [1, 2, 3, 5, 10, 20, 50]:
            pct = (jr_valid <= threshold).sum() / len(jr_valid) * 100
            print(f"    Rank <= {threshold:3d}:  {pct:.1f}%  ({(jr_valid <= threshold).sum()}/{len(jr_valid)})")

    pr = np.array(all_stats['true_pair_joint_rank'])
    found_pr = pr < 999
    print(f"\n  True pair found:  {found_pr.sum()}/{n_valid}")
    if found_pr.sum() > 0:
        pr_valid = pr[found_pr]
        print(f"  True pair rank:  mean={pr_valid.mean():.1f}, median={np.median(pr_valid):.0f}")
        for threshold in [1, 2, 3, 5, 10]:
            pct = (pr_valid <= threshold).sum() / len(pr_valid) * 100
            print(f"    Rank <= {threshold:3d}:  {pct:.1f}%  ({(pr_valid <= threshold).sum()}/{len(pr_valid)})")

    print(f"\n{'─' * 70}")
    print(f"Stage 4: 3D Reconstruction (top-{args.top_k_reconstruct})")
    print(f"{'─' * 70}")
    print(f"  True candidate in top-{args.top_k_reconstruct}:  {np.mean(all_stats['true_in_top_k_reconstruct']):.4f}")
    best_amd = np.array(all_stats['best_recon_amd_error'])
    best_valid = best_amd[best_amd < float('inf')]
    if len(best_valid) > 0:
        print(f"  Best recon AMD error:  mean={best_valid.mean():.6f}, median={np.median(best_valid):.6f}")
    best_chem = np.array(all_stats['best_recon_chem_loss'])
    best_chem_valid = best_chem[best_chem < float('inf')]
    if len(best_chem_valid) > 0:
        print(f"  Best recon chem loss:  mean={best_chem_valid.mean():.6f}, median={np.median(best_chem_valid):.6f}")
    true_amd = np.array(all_stats['true_recon_amd_error'])
    true_valid = true_amd[true_amd < float('inf')]
    if len(true_valid) > 0:
        print(f"  True candidate AMD error (when reconstructed):  mean={true_valid.mean():.6f}, "
              f"median={np.median(true_valid):.6f}, count={len(true_valid)}")
    true_chem = np.array(all_stats['true_recon_chem_loss'])
    true_chem_valid = true_chem[true_chem < float('inf')]
    if len(true_chem_valid) > 0:
        print(f"  True candidate chem loss (when reconstructed):  mean={true_chem_valid.mean():.6f}, "
              f"median={np.median(true_chem_valid):.6f}, count={len(true_chem_valid)}")

    print(f"\n{'─' * 70}")
    print("Timing Breakdown (per sample)")
    print(f"{'─' * 70}")
    print(f"  Lattice pruning:  {np.mean(all_stats['time_lattice_prune_s']):.2f}s")
    print(f"  Wyckoff enum:     {np.mean(all_stats['time_wyckoff_s']):.2f}s")
    print(f"  Transport:        {np.mean(all_stats['time_transport_s']):.2f}s")
    print(f"  Joint scoring:    {np.mean(all_stats['time_joint_score_s']):.3f}s")
    print(f"  3D reconstruction: {np.mean(all_stats['time_reconstruct_s']):.2f}s")
    print(f"  Total per sample: {np.mean(all_stats['time_total_s']):.2f}s")

    # ─── Per-N breakdown ─────────────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("Breakdown by Atom Count (N)")
    print(f"{'─' * 70}")
    n_values = sorted(set(r["true_n"] for r in per_sample_records))
    print(f"  {'N':>3s}  {'cnt':>4s}  {'prune':>5s}  {'surv':>5s}  {'cands':>5s}  {'jRank':>6s}  {'topK':>5s}  {'bestAMD':>8s}  {'time':>6s}")
    for n_val in n_values:
        subset = [r for r in per_sample_records if r["true_n"] == n_val]
        cnt = len(subset)
        prune = np.mean([r["true_pair_in_25"] for r in subset])
        surv = np.mean([r["true_pair_survived"] for r in subset])
        cands = np.mean([r["num_candidates"] for r in subset])
        jr_vals = [r["true_joint_rank"] for r in subset if r["true_joint_rank"] < 999]
        jr_mean = np.mean(jr_vals) if jr_vals else 999
        topk = np.mean([r["true_in_top_k"] for r in subset])
        amd_vals = [r["best_recon_amd"] for r in subset if r["best_recon_amd"] < float('inf')]
        amd_mean = np.mean(amd_vals) if amd_vals else 999
        t_mean = np.mean([r["time_total_s"] for r in subset])
        print(f"  {n_val:3d}  {cnt:4d}  {prune:5.3f}  {surv:5.3f}  {cands:5.1f}  {jr_mean:6.1f}  {topk:5.3f}  {amd_mean:8.4f}  {t_mean:6.1f}s")

    # ─── Save results ───────────────────────────────────────────────────
    summary = {key: float(np.mean(vals)) if vals else 0.0 for key, vals in all_stats.items()}
    summary["n_samples"] = n_valid
    summary["elapsed_seconds"] = elapsed
    summary["config"] = {
        "top_n": args.top_n,
        "top_sg": args.top_sg,
        "lattice_threshold": args.lattice_threshold,
        "wyckoff_base": args.wyckoff_base,
        "wyckoff_multiplier": args.wyckoff_multiplier,
        "wyckoff_max": args.wyckoff_max,
        "wyckoff_temp": args.wyckoff_temp,
        "top_k_reconstruct": args.top_k_reconstruct,
    }
    # Per-N breakdown
    per_n = {}
    for n_val in n_values:
        subset = [r for r in per_sample_records if r["true_n"] == n_val]
        per_n[str(n_val)] = {
            "count": len(subset),
            "true_pair_survived": float(np.mean([r["true_pair_survived"] for r in subset])),
            "true_wyckoff_in_candidates": float(np.mean([r["true_wyckoff_in_candidates"] for r in subset])),
            "true_in_top_k": float(np.mean([r["true_in_top_k"] for r in subset])),
            "mean_joint_rank": float(np.mean([r["true_joint_rank"] for r in subset if r["true_joint_rank"] < 999])) if any(r["true_joint_rank"] < 999 for r in subset) else 999,
            "mean_time_s": float(np.mean([r["time_total_s"] for r in subset])),
        }
    summary["per_n_breakdown"] = per_n

    output_path = args.save_dir / "pruned_pipeline_summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {output_path}")

    structures_path = args.save_dir / "pruned_pipeline_structures.json"
    with open(structures_path, "w") as f:
        json.dump(all_structures, f, indent=2, default=str)
    print(f"Saved all structures ({len(all_structures)}) to {structures_path}")

    print(f"\nPruned pipeline complete: {time.ctime()}")


if __name__ == "__main__":
    main()
