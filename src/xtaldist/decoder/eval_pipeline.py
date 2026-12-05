#!/usr/bin/env python3
"""Full pipeline evaluation: N/SG → Wyckoff → Transport → Verification.

For each test sample:
  1. Predict top-5 N and top-5 SG (25 pairs) from NSGModel.
  2. For each (N, SG) pair, enumerate Wyckoff candidates and rank with
     WyckoffRanker; keep top-10 → up to 250 candidates.
  3. Run TransportModel on each candidate to predict element placement.
  4. Verify against ground truth at each phase.

Reports per-phase and end-to-end statistics.
"""

import sys as _sys
import sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "n_sg"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "wyckoff"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "transport"))

import argparse
import json
import os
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

WYCKOFF_DB = get_real_wyckoff_database()

ELEMENT_LIST = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es",
]


# ─── Model loading ───────────────────────────────────────────────────────────

def load_nsg_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = NSGModel(
        seq_len=config.get("k", 200),
        k_lat=config.get("k_lat", 200),
        comp_dim=config.get("comp_dim", 832),
        gauss_dim=config.get("gauss_dim", 0),
        max_atoms=config.get("max_atoms", 20),
        dropout=config.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  NSGModel: epoch={ckpt.get('epoch', '?')}, best_val_loss={ckpt.get('best_val_loss', '?')}")
    return model, config


def load_wyckoff_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = WyckoffRanker(
        seq_len=config.get("k", 200),
        k_lat=config.get("k_lat", 200),
        comp_dim=config.get("comp_dim", 832),
        gauss_dim=config.get("gauss_dim", 0),
        max_atoms=config.get("max_atoms", 20),
        dropout=config.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  WyckoffRanker: epoch={ckpt.get('epoch', '?')}, best_val_loss={ckpt.get('best_val_loss', '?')}")
    return model, config


def load_transport_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = TransportModel(
        seq_len=config.get("k", 200),
        k_lat=config.get("k_lat", 200),
        comp_dim=config.get("comp_dim", 832),
        gauss_dim=config.get("gauss_dim", 0),
        max_atoms=config.get("max_atoms", 20),
        num_elements=config.get("num_elements", 89),
        dropout=config.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  TransportModel: epoch={ckpt.get('epoch', '?')}, best_val_loss={ckpt.get('best_val_loss', '?')}")
    return model, config


# ─── Pipeline phases ─────────────────────────────────────────────────────────

def phase1_nsg(nsg_model, r_vector, lattice_params, device, top_k=5):
    """Predict top-k N and top-k SG. Returns (top_n, top_sg, probs).
    probs is a dict with 'n_probs' and 'sg_probs' arrays of length top_k."""
    with torch.no_grad():
        outputs = nsg_model(r_vector, lattice_params)
    n_logits = outputs["logits_count"][0]
    sg_logits = outputs["logits_sg"][0]
    n_topk = n_logits.topk(top_k)
    sg_topk = sg_logits.topk(top_k)
    top_n = n_topk.indices.cpu().numpy() + 1  # 1-indexed
    top_sg = sg_topk.indices.cpu().numpy() + 1  # 1-indexed
    n_probs = torch.softmax(n_logits, dim=0)[n_topk.indices].cpu().numpy()
    sg_probs = torch.softmax(sg_logits, dim=0)[sg_topk.indices].cpu().numpy()
    return top_n, top_sg, {"n_probs": n_probs, "sg_probs": sg_probs}


def compute_pair_budgets(top_n, top_sg, n_probs, sg_probs, total_budget,
                         temp=2.0, min_per_pair=1):
    """Distribute a total Wyckoff candidate budget across (N, SG) pairs.
    
    Uses the product of smoothed N and SG probabilities as pair weights.
    Smoothing with temperature temp makes the distribution less peaked
    (the model is often overconfident, e.g. 0.998 for top-1).
    
    Args:
        top_n: array of top-k N predictions
        top_sg: array of top-k SG predictions
        n_probs: array of N probabilities (length top_k)
        sg_probs: array of SG probabilities (length top_k)
        total_budget: total candidates to distribute
        temp: temperature for smoothing (higher = more uniform)
        min_per_pair: minimum candidates per pair
    
    Returns:
        dict mapping (n, sg) -> budget (int)
    """
    # Smooth probabilities with temperature
    n_smoothed = n_probs ** (1.0 / temp)
    sg_smoothed = sg_probs ** (1.0 / temp)
    n_smoothed = n_smoothed / n_smoothed.sum()
    sg_smoothed = sg_smoothed / sg_smoothed.sum()
    
    # Joint pair weights
    pair_weights = {}
    for i, n in enumerate(top_n):
        for j, sg in enumerate(top_sg):
            pair_weights[(int(n), int(sg))] = n_smoothed[i] * sg_smoothed[j]
    
    # Normalize and distribute
    total_weight = sum(pair_weights.values())
    budgets = {}
    for key, w in pair_weights.items():
        budgets[key] = max(min_per_pair, int(round(total_budget * w / total_weight)))
    
    return budgets


def phase2_wyckoff(wyckoff_model, r_vector, lattice_params,
                   top_n, top_sg, device, top_k_wyckoff=10,
                   max_candidates=50000, timeout=30.0, score_batch_size=4096,
                   true_n=None, true_sg=None, true_wyckoff=None,
                   pair_budgets=None):
    """For each (N, SG) pair, enumerate and rank Wyckoff candidates.
    Returns (all_candidates, pair_stats, true_wyckoff_full_rank).
    true_wyckoff_full_rank is the 0-indexed rank of the true wyckoff among
    ALL candidates for the true (N, SG) pair, or None if not found."""
    all_candidates = []
    pair_stats = []
    true_wyckoff_full_rank = None
    true_wyckoff_full_num_cands = None

    for n in top_n:
        for sg in top_sg:
            # Determine budget for this pair
            if pair_budgets is not None:
                k_this = pair_budgets.get((int(n), int(sg)), 0)
                if k_this == 0:
                    pair_stats.append({"n": int(n), "sg": int(sg), "num_candidates": 0, "truncated": False})
                    continue
            else:
                k_this = top_k_wyckoff
            try:
                result = enumerate_wyckoff_candidates(
                    int(n), int(sg),
                    max_candidates=max_candidates, timeout=timeout,
                )
            except ValueError:
                pair_stats.append({"n": int(n), "sg": int(sg), "num_candidates": 0, "truncated": False})
                continue

            if result.num_candidates == 0:
                pair_stats.append({"n": int(n), "sg": int(sg), "num_candidates": 0, "truncated": False})
                continue

            candidates_t = torch.from_numpy(result.candidates.astype(np.float32)).unsqueeze(0).to(device)
            n_t = torch.tensor([int(n) - 1], dtype=torch.long, device=device)
            sg_t = torch.tensor([int(sg) - 1], dtype=torch.long, device=device)

            # Score in batches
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
            top_indices = order[:k_this]

            # Find true wyckoff full rank among ALL candidates
            is_true_pair = (true_n is not None and true_sg is not None and
                            int(n) == true_n and int(sg) == true_sg)
            if is_true_pair and true_wyckoff is not None:
                true_wyckoff_int = np.rint(true_wyckoff).astype(np.int32)
                for full_rank, idx in enumerate(order):
                    cand_hist = result.candidates[idx.item()]
                    if np.array_equal(cand_hist, true_wyckoff_int):
                        true_wyckoff_full_rank = full_rank
                        true_wyckoff_full_num_cands = num_cand
                        break

            for rank, idx in enumerate(top_indices):
                all_candidates.append({
                    "n": int(n),
                    "sg": int(sg),
                    "wyckoff_hist": result.candidates[idx.item()].copy(),
                    "score": float(scores[idx.item()].item()),
                    "rank_in_pair": rank,
                })

            pair_stats.append({
                "n": int(n), "sg": int(sg),
                "num_candidates": num_cand,
                "truncated": result.truncated,
            })

    return all_candidates, pair_stats, true_wyckoff_full_rank, true_wyckoff_full_num_cands


def phase3_transport(transport_model, r_vector, lattice_params, composition_histogram,
                     candidates, device, batch_size=64):
    """Run transport model on all candidates. Returns list of transport matrices."""
    num_cand = len(candidates)
    transport_matrices = []

    for start in range(0, num_cand, batch_size):
        end = min(start + batch_size, num_cand)
        batch_cands = candidates[start:end]

        bsz = len(batch_cands)
        r_batch = r_vector.expand(bsz, -1)
        lat_batch = lattice_params.expand(bsz, -1)
        comp_batch = composition_histogram.expand(bsz, -1)
        count_batch = torch.tensor([c["n"] - 1 for c in batch_cands], dtype=torch.long, device=device)
        sg_batch = torch.tensor([c["sg"] - 1 for c in batch_cands], dtype=torch.long, device=device)
        wyckoff_batch = torch.stack([
            torch.from_numpy(c["wyckoff_hist"].astype(np.float32)) for c in batch_cands
        ]).to(device)

        with torch.no_grad():
            outputs = transport_model(r_batch, lat_batch, count_batch, sg_batch,
                                      wyckoff_batch, comp_batch)

        for b in range(bsz):
            transport_matrices.append({
                "transport_logits": outputs["transport_logits"][b].cpu().numpy(),
                "transport_matrix": outputs["transport_matrix"][b].cpu().numpy(),
                "row_marginals": outputs["row_marginals"][b].cpu().numpy(),
            })

    return transport_matrices


# ─── Verification ────────────────────────────────────────────────────────────

def get_site_multiplicity(sg, site_idx):
    """Get primitive multiplicity for a Wyckoff site."""
    letter = IDX_TO_WYCKOFF[site_idx]
    return int(WYCKOFF_DB.get_primitive_multiplicity(sg, letter))


def describe_wyckoff_structure(n, sg, wyckoff_hist, assignment_t=None, num_elements=89):
    """Return a human-readable description of a Wyckoff structure.
    If assignment_t is provided (27, 89), include element per site."""
    lines = []
    total_atoms = 0
    for site_idx in range(27):
        count = int(wyckoff_hist[site_idx])
        if count <= 0:
            continue
        letter = IDX_TO_WYCKOFF[site_idx]
        mult = get_site_multiplicity(sg, site_idx)
        atoms_here = count * mult
        total_atoms += atoms_here

        elem_str = ""
        if assignment_t is not None:
            site_dist = assignment_t[site_idx]
            if site_dist.sum() > 1e-8:
                elem_idx = int(site_dist.argmax())
                elem_str = f"  elem={ELEMENT_LIST[elem_idx]}"
                # Show full element distribution if site is disordered (more than 1 element > 0.1)
                site_frac = site_dist / site_dist.sum()
                top_elems = [(ei, site_frac[ei]) for ei in np.argsort(site_frac)[::-1] if site_frac[ei] > 0.05]
                if len(top_elems) > 1:
                    dist_str = "  ".join(f"{ELEMENT_LIST[ei]}_{frac:.2f}" for ei, frac in top_elems)
                    elem_str = f"  elem={dist_str}"

        lines.append(f"      {letter} (mult={mult}): {count} orbit(s) × {mult} = {atoms_here} atoms{elem_str}")

    lines.append(f"      Total atoms: {total_atoms} (N={n})")
    return lines, total_atoms


def verify_candidate(cand, transport_result, true_n, true_sg, true_wyckoff,
                     true_assignment_t, composition_histogram, num_elements):
    """Check a single candidate against ground truth at all levels.
    Returns per-site element errors for aggregate tracking."""
    n_match = (cand["n"] == true_n)
    sg_match = (cand["sg"] == true_sg)
    wyckoff_match = np.array_equal(cand["wyckoff_hist"], true_wyckoff)

    # Transport: use post-Sinkhorn transport matrix as the model's prediction
    # (consistent with predict_one in transport_model.py)
    transport_matrix = transport_result["transport_matrix"]  # (27, 89) post-Sinkhorn
    row_marginals = transport_result["row_marginals"]  # (27,)
    active = row_marginals > 1e-8

    transport_match = False
    transport_site_correct = 0
    transport_site_total = 0
    element_errors = []  # list of (pred_elem, true_elem, site_idx)
    site_details = []  # per-site detail records for disordered sites

    DISORDER_THRESH = 0.1  # fraction threshold for considering an element present
    DIST_MATCH_THRESH = 0.3  # L1 distance threshold for distribution matching

    if true_assignment_t is not None:
        true_active = true_assignment_t.sum(axis=1) > 1e-8
        overlap_sites = active & true_active
        missing_sites = true_active & ~active  # true sites not in candidate
        extra_sites = active & ~true_active     # candidate sites not in true

        # Check overlapping sites: element prediction from transport matrix
        for site_idx in range(27):
            if not overlap_sites[site_idx]:
                continue
            true_dist = true_assignment_t[site_idx]
            true_row_sum = true_dist.sum()
            true_frac = true_dist / true_row_sum if true_row_sum > 1e-8 else true_dist
            true_elems = [ei for ei in range(num_elements) if true_frac[ei] > DISORDER_THRESH]
            is_disordered = len(true_elems) > 1

            pred_dist = transport_matrix[site_idx]
            pred_row_sum = pred_dist.sum()
            pred_frac = pred_dist / pred_row_sum if pred_row_sum > 1e-8 else pred_dist

            transport_site_total += 1

            if is_disordered:
                # For disordered sites: compare full distributions
                # Check if predicted elements match true elements (same set)
                pred_elems = [ei for ei in range(num_elements) if pred_frac[ei] > DISORDER_THRESH]
                l1_dist = np.sum(np.abs(true_frac - pred_frac))
                if set(true_elems) == set(pred_elems) and l1_dist < DIST_MATCH_THRESH:
                    transport_site_correct += 1
                    site_details.append({
                        "site_idx": site_idx, "disordered": True,
                        "status": "OK", "l1_dist": float(l1_dist),
                        "true_elems": true_elems, "pred_elems": pred_elems,
                    })
                else:
                    # Report the primary mismatch
                    pred_elem = int(pred_dist.argmax())
                    true_elem = int(true_dist.argmax())
                    element_errors.append((pred_elem, true_elem, site_idx))
                    site_details.append({
                        "site_idx": site_idx, "disordered": True,
                        "status": "DIFF", "l1_dist": float(l1_dist),
                        "true_elems": true_elems, "pred_elems": pred_elems,
                    })
            else:
                # Ordered site: use argmax as before
                pred_elem = int(pred_dist.argmax())
                true_elem = int(true_dist.argmax())
                if pred_elem == true_elem:
                    transport_site_correct += 1
                    site_details.append({
                        "site_idx": site_idx, "disordered": False,
                        "status": "OK", "pred_elem": pred_elem, "true_elem": true_elem,
                    })
                else:
                    element_errors.append((pred_elem, true_elem, site_idx))
                    site_details.append({
                        "site_idx": site_idx, "disordered": False,
                        "status": "DIFF", "pred_elem": pred_elem, "true_elem": true_elem,
                    })

        # Missing true sites count as errors (element = "MISSING")
        for site_idx in range(27):
            if not missing_sites[site_idx]:
                continue
            true_elem = int(true_assignment_t[site_idx].argmax())
            transport_site_total += 1
            element_errors.append((-1, true_elem, site_idx))  # -1 = MISSING
            site_details.append({
                "site_idx": site_idx, "disordered": False,
                "status": "MISSING", "pred_elem": -1, "true_elem": true_elem,
            })

        if wyckoff_match and n_match and sg_match:
            if transport_site_total > 0 and transport_site_correct == transport_site_total:
                transport_match = True

    # Site overlap metrics
    n_true_sites = int(true_active.sum()) if true_assignment_t is not None else 0
    n_cand_sites = int(active.sum())
    n_overlap = int(overlap_sites.sum()) if true_assignment_t is not None else 0
    n_missing = int(missing_sites.sum()) if true_assignment_t is not None else 0
    n_extra = int(extra_sites.sum()) if true_assignment_t is not None else 0

    # Predicted composition from transport matrix column sums
    pred_composition = transport_matrix.sum(axis=0)
    comp_match = np.allclose(pred_composition, composition_histogram, atol=5e-2)

    return {
        "n_match": n_match,
        "sg_match": sg_match,
        "wyckoff_match": wyckoff_match,
        "transport_match": transport_match,
        "transport_site_correct": transport_site_correct,
        "transport_site_total": transport_site_total,
        "transport_site_acc": transport_site_correct / max(1, transport_site_total),
        "site_details": site_details,
        "composition_match": comp_match,
        "full_match": n_match and sg_match and wyckoff_match and transport_match,
        "transport_elements_match": n_match and sg_match and wyckoff_match and comp_match,
        "element_errors": element_errors,
        "n_true_sites": n_true_sites,
        "n_cand_sites": n_cand_sites,
        "n_overlap_sites": n_overlap,
        "n_missing_sites": n_missing,
        "n_extra_sites": n_extra,
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Full pipeline evaluation: N/SG → Wyckoff → Transport")
    root = Path(__file__).resolve().parent
    parser.add_argument("--nsg_checkpoint", type=Path,
                        default=root / "n_sg" / "checkpoints_n_sg" / "best_model.pt")
    parser.add_argument("--wyckoff_checkpoint", type=Path,
                        default=root / "wyckoff" / "checkpoints_wyckoff_ranker" / "best_model.pt")
    parser.add_argument("--transport_checkpoint", type=Path,
                        default=root / "transport" / "checkpoints_transport" / "best_model.pt")
    parser.add_argument("--test_cache", type=Path,
                        default=root / "cache" / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--top_n", type=int, default=5, help="Top-k for N prediction")
    parser.add_argument("--top_sg", type=int, default=5, help="Top-k for SG prediction")
    parser.add_argument("--top_wyckoff", type=int, default=10, help="Top-k Wyckoff per (N,SG) pair (used when --wyckoff_budget=0)")
    parser.add_argument("--wyckoff_budget", type=int, default=0,
                        help="Total Wyckoff candidate budget across all pairs (0 = use fixed top_wyckoff per pair)")
    parser.add_argument("--budget_temp", type=float, default=2.0,
                        help="Temperature for smoothing N/SG probs when distributing budget (higher = more uniform)")
    parser.add_argument("--budget_min", type=int, default=1,
                        help="Minimum candidates per pair when using dynamic budget")
    parser.add_argument("--max_candidates", type=int, default=50000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--score_batch_size", type=int, default=4096)
    parser.add_argument("--transport_batch_size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N samples")
    parser.add_argument("--n_show", type=int, default=5, help="Detailed per-sample reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_dir", type=Path, default=root / "pipeline_eval_results")
    parser.add_argument("--indices", type=Path, default=None,
                        help=".npy of test-cache rows to evaluate (overrides --limit)")
    parser.add_argument("--composition_source", choices=["label", "recovered"], default="label",
                        help="transport input: cached species histogram, or NNLS recovery from the "
                             "R_ext composition block scaled to the top-1 predicted N")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FULL PIPELINE EVALUATION: N/SG → Wyckoff → Transport → Verify")
    print("=" * 70)
    print(f"\nDevice: {device}")
    print(f"Top-{args.top_n} N × Top-{args.top_sg} SG = {args.top_n * args.top_sg} pairs")
    if args.wyckoff_budget > 0:
        print(f"Dynamic Wyckoff budget: {args.wyckoff_budget} total, temp={args.budget_temp}, min={args.budget_min}")
    else:
        print(f"Top-{args.top_wyckoff} Wyckoff per pair → max {args.top_n * args.top_sg * args.top_wyckoff} candidates")

    print(f"\nLoading models:")
    nsg_model, nsg_config = load_nsg_model(args.nsg_checkpoint, device)
    wyckoff_model, wyckoff_config = load_wyckoff_model(args.wyckoff_checkpoint, device)
    transport_model, transport_config = load_transport_model(args.transport_checkpoint, device)

    num_elements = transport_config.get("num_elements", 89)

    print(f"\nLoading test data from {args.test_cache}...")
    with h5py.File(args.test_cache, "r") as f:
        n_total = f["count"].shape[0]
        if args.indices is not None:
            rows = np.load(args.indices).astype(np.int64)
            assert np.all(np.diff(rows) > 0) and rows[-1] < n_total, "indices must be sorted, unique, in range"
        else:
            rows = np.arange(n_total if args.limit is None else min(n_total, args.limit))
        n_limit = len(rows)
        r_vectors = f["r_vector"][rows].astype(np.float32)
        lattice_params = f["lattice_params"][rows].astype(np.float32)
        counts = f["count"][rows].astype(np.int64)
        sgs = f["sg"][rows].astype(np.int64)
        wyckoff_hists = f["wyckoff_hist"][rows].astype(np.float32)
        composition_hists = f["composition_histogram"][rows].astype(np.float32)
        assignment_matrices = f["assignment_matrix"][rows].astype(np.float32) if "assignment_matrix" in f else None
        if "gaussian_descriptors" in f:
            gauss = f["gaussian_descriptors"][rows].astype(np.float32)
            r_vectors = np.concatenate([r_vectors, gauss], axis=1)

    # Filter samples with valid assignments
    if assignment_matrices is not None:
        valid = assignment_matrices.sum(axis=(1, 2)) > 1e-8
    else:
        valid = np.ones(n_limit, dtype=bool)
    lattice_ok = np.isfinite(lattice_params).all(axis=1)
    print(f"Rows whose cell was not recovered from AMD_lat (excluded, counted as failures): "
          f"{int((valid & ~lattice_ok).sum())}")
    valid &= lattice_ok
    valid_indices = np.flatnonzero(valid)
    n_valid = len(valid_indices)
    print(f"Total samples: {n_limit}, valid: {n_valid}")

    # Aggregate stats
    all_stats = {
        # Phase 1
        "n_top1": [], "n_top3": [], "n_top5": [],
        "sg_top1": [], "sg_top3": [], "sg_top5": [],
        "joint_top1": [], "joint_top5": [],
        "true_pair_in_25": [],
        # Phase 2
        "true_wyckoff_in_top10": [],  # actually top-{top_wyckoff}
        "true_wyckoff_best_rank": [],
        "true_wyckoff_full_rank": [],
        "true_wyckoff_full_num_cands": [],
        "num_candidates_total": [],
        "num_pairs_with_candidates": [],
        "pairs_truncated": [],
        # Phase 3
        "transport_site_acc_best": [],
        "composition_match_best": [],
        # Phase 4
        "full_match": [],
        "transport_elements_match": [],
        "n_sg_wyckoff_match": [],
        "n_sg_match": [],
    }

    # Per-sample records for per-N analysis
    per_sample_records = []
    # Compact records for all structures JSON
    all_structures = []
    # Element error tracking
    element_error_counts = {}  # (pred_elem_name, true_elem_name) -> count
    element_true_counts = {}   # true_elem_name -> total sites
    element_correct_counts = {}  # true_elem_name -> correct sites

    show_indices = set()
    if args.n_show > 0:
        step = max(1, n_valid // args.n_show)
        show_indices = set(range(0, n_valid, step))

    print(f"\nEvaluating {n_valid} samples...")
    progress = tqdm(total=n_valid, desc="Pipeline", file=sys.stderr, mininterval=10, miniters=10)
    sample_reports = []
    t_start = time.time()

    # R_ext layout [lc_geo | geo k | chem k | lc_lat | lat k_lat | composition | Gaussian]; sizes from the
    # N/SG model config so the same code serves k=200 (MatterVial-832 composition) and k=50 (NMF-30)
    R_K, R_KLAT = int(nsg_config.get("k", 200)), int(nsg_config.get("k_lat", 200))
    COMP_DIM = int(nsg_config.get("comp_dim", 832))
    comp_start = 1 + 2 * R_K + 1 + R_KLAT
    comp_slice = slice(comp_start, comp_start + COMP_DIM)
    COMP_EMBEDDING = {832: "mattervial", 30: "mattervial_nmf"}[COMP_DIM]
    if args.composition_source == "recovered":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
        from alexandria_dataset import load_element_embeddings
        from composition_recovery import CompositionRecovery
        _, comp_element_dict = load_element_embeddings(None, pca_dim=None, embedding=COMP_EMBEDDING)
        comp_recovery = CompositionRecovery(comp_element_dict, ELEMENT_LIST[:num_elements])

    for global_i in range(n_valid):
        li = int(valid_indices[global_i])
        idx = int(rows[li])
        r_vec = torch.from_numpy(r_vectors[li]).unsqueeze(0).to(device)
        lat = torch.from_numpy(lattice_params[li]).unsqueeze(0).to(device)
        true_n = int(counts[li])
        true_sg = int(sgs[li])
        true_wyckoff = np.rint(wyckoff_hists[li]).astype(np.int32)
        true_assignment = assignment_matrices[li] if assignment_matrices is not None else None
        true_assignment_t = true_assignment.T if true_assignment is not None else None  # (27, 89)

        # Phase 1: N/SG
        top_n, top_sg, nsg_outputs = phase1_nsg(nsg_model, r_vec, lat, device, top_k=args.top_n)
        if args.composition_source == "label":
            comp_hist_used = composition_hists[li]
        else:
            comp_hist_used = comp_recovery.counts(r_vectors[li][comp_slice], int(top_n[0]))
        comp_equals_label = bool(np.array_equal(comp_hist_used, np.rint(composition_hists[li])))
        comp = torch.from_numpy(comp_hist_used).unsqueeze(0).to(device)

        # Compute pair budgets if dynamic budget is enabled
        if args.wyckoff_budget > 0:
            pair_budgets = compute_pair_budgets(
                top_n, top_sg, nsg_outputs["n_probs"], nsg_outputs["sg_probs"],
                total_budget=args.wyckoff_budget,
                temp=args.budget_temp, min_per_pair=args.budget_min,
            )
        else:
            pair_budgets = None

        n_top1 = bool(true_n in top_n[:1])
        n_top3 = bool(true_n in top_n[:3])
        n_top5 = bool(true_n in top_n[:5])
        sg_top1 = bool(true_sg in top_sg[:1])
        sg_top3 = bool(true_sg in top_sg[:3])
        sg_top5 = bool(true_sg in top_sg[:5])
        joint_top1 = n_top1 and sg_top1
        joint_top5 = n_top5 and sg_top5
        true_pair_in_25 = any(n == true_n and sg == true_sg for n in top_n for sg in top_sg)

        # Phase 2: Wyckoff
        candidates, pair_stats, true_wyckoff_full_rank, true_wyckoff_full_num_cands = phase2_wyckoff(
            wyckoff_model, r_vec, lat, top_n, top_sg, device,
            top_k_wyckoff=args.top_wyckoff,
            max_candidates=args.max_candidates, timeout=args.timeout,
            score_batch_size=args.score_batch_size,
            true_n=true_n, true_sg=true_sg, true_wyckoff=true_wyckoff,
            pair_budgets=pair_budgets,
        )
        num_cands = len(candidates)
        num_pairs_with_cands = sum(1 for p in pair_stats if p["num_candidates"] > 0)
        pairs_truncated = sum(1 for p in pair_stats if p["truncated"])

        # Check if true wyckoff is in top-k for the true (N, SG) pair
        true_wyckoff_in_top10 = False
        true_wyckoff_best_rank = None
        for c in candidates:
            if c["n"] == true_n and c["sg"] == true_sg:
                if np.array_equal(c["wyckoff_hist"], true_wyckoff):
                    true_wyckoff_in_top10 = True
                    if true_wyckoff_best_rank is None:
                        true_wyckoff_best_rank = c["rank_in_pair"]
        if true_wyckoff_best_rank is None:
            true_wyckoff_best_rank = 999

        # Full rank among ALL candidates (not just top-k)
        if true_wyckoff_full_rank is None:
            true_wyckoff_full_rank = 999  # not found at all (truncated or pair missing)
        if true_wyckoff_full_num_cands is None:
            true_wyckoff_full_num_cands = 0

        # Phase 3: Transport
        transport_results = phase3_transport(
            transport_model, r_vec, lat, comp, candidates,
            device, batch_size=args.transport_batch_size,
        )

        # ─── Joint Log-Likelihood Scoring ────────────────────────────────────
        # Compute joint_score = log P(N) + log P(SG) + Wyckoff score + log P(Transport)
        # for every candidate, then find where the true candidate ranks.
        n_log_probs = np.log(nsg_outputs["n_probs"] + 1e-12)  # (top_n,)
        sg_log_probs = np.log(nsg_outputs["sg_probs"] + 1e-12)  # (top_sg,)
        # Build lookup from (n, sg) → (log P(N), log P(SG))
        nsg_logp = {}
        for i, n_val in enumerate(top_n):
            for j, sg_val in enumerate(top_sg):
                nsg_logp[(int(n_val), int(sg_val))] = (n_log_probs[i], sg_log_probs[j])

        joint_scores = []
        for ci, (cand, tres) in enumerate(zip(candidates, transport_results)):
            log_p_n, log_p_sg = nsg_logp.get((cand["n"], cand["sg"]), (-20.0, -20.0))
            wyckoff_score = cand["score"]  # raw WyckoffRanker score

            # Transport log-prob: mean log-softmax at argmax for active sites
            transport_logits = tres["transport_logits"]  # (27, 89)
            row_marginals = tres["row_marginals"]  # (27,)
            active = row_marginals > 1e-8
            if active.any():
                active_logits = transport_logits[active]  # (n_active, 89)
                # stable log-softmax
                log_softmax = active_logits - active_logits.max(axis=1, keepdims=True)
                log_softmax = log_softmax - np.log(np.exp(log_softmax).sum(axis=1, keepdims=True))
                transport_logp = float(np.mean(log_softmax.max(axis=1)))
            else:
                transport_logp = 0.0

            joint_score = log_p_n + log_p_sg + wyckoff_score + transport_logp
            joint_scores.append(joint_score)

        # Sort candidates by joint_score (descending)
        joint_order = np.argsort(joint_scores)[::-1]

        # Find rank of true candidate (matching N, SG, and Wyckoff)
        true_joint_rank = None
        for rank, ci in enumerate(joint_order):
            cand = candidates[ci]
            if cand["n"] == true_n and cand["sg"] == true_sg and np.array_equal(cand["wyckoff_hist"], true_wyckoff):
                true_joint_rank = rank + 1  # 1-indexed
                break
        if true_joint_rank is None:
            true_joint_rank = 999

        # Also find rank of true (N, SG) pair only (ignoring Wyckoff)
        true_pair_joint_rank = None
        for rank, ci in enumerate(joint_order):
            cand = candidates[ci]
            if cand["n"] == true_n and cand["sg"] == true_sg:
                true_pair_joint_rank = rank + 1
                break
        if true_pair_joint_rank is None:
            true_pair_joint_rank = 999

        # Phase 4: Verify ALL candidates
        # Track aggregate stats across all candidates
        any_full_match = False
        any_n_sg_wyckoff_match = False
        any_n_sg_match = False
        any_transport_elements_match = False

        # Find the TRUE candidate (matching N, SG, and Wyckoff) if it was sampled
        true_candidate_ci = -1
        true_candidate_verification = None
        for ci, (cand, tres) in enumerate(zip(candidates, transport_results)):
            v = verify_candidate(
                cand, tres, true_n, true_sg, true_wyckoff,
                true_assignment_t, composition_hists[li], num_elements,
            )
            if v["full_match"]:
                any_full_match = True
            if v["transport_elements_match"]:
                any_transport_elements_match = True
            if v["n_match"] and v["sg_match"] and v["wyckoff_match"]:
                any_n_sg_wyckoff_match = True
                # This is the true candidate — use it for transport evaluation
                if true_candidate_ci < 0:
                    true_candidate_ci = ci
                    true_candidate_verification = v
            if v["n_match"] and v["sg_match"]:
                any_n_sg_match = True

        # Select the candidate for transport evaluation:
        #   1. If the true Wyckoff candidate was sampled → use it
        #   2. Otherwise → use the candidate with the best Wyckoff ranker score
        if true_candidate_ci >= 0:
            eval_ci = true_candidate_ci
            eval_verification = true_candidate_verification
            eval_source = "true_wyckoff"
        elif len(candidates) > 0:
            # Pick candidate with highest Wyckoff ranker score
            eval_ci = max(range(len(candidates)), key=lambda i: candidates[i]["score"])
            eval_verification = verify_candidate(
                candidates[eval_ci], transport_results[eval_ci],
                true_n, true_sg, true_wyckoff,
                true_assignment_t, composition_hists[li], num_elements,
            )
            eval_source = "best_score"
        else:
            eval_ci = -1
            eval_verification = None
            eval_source = "none"

        best_match_candidate = candidates[eval_ci] if eval_ci >= 0 else None
        best_match_verification = eval_verification
        best_match_ci = eval_ci
        best_transport_acc = eval_verification["transport_site_acc"] if eval_verification else 0.0
        best_comp_match = eval_verification["composition_match"] if eval_verification else False

        # Track element errors from the evaluated candidate
        if best_match_verification and best_match_verification["element_errors"]:
            for pred_elem, true_elem, site_idx in best_match_verification["element_errors"]:
                pred_name = ELEMENT_LIST[pred_elem] if pred_elem >= 0 else "MISSING"
                true_name = ELEMENT_LIST[true_elem]
                key = (pred_name, true_name)
                element_error_counts[key] = element_error_counts.get(key, 0) + 1

        # Track per-element accuracy from the evaluated candidate (on true pair only)
        if best_match_verification and true_assignment_t is not None and best_match_candidate:
            if best_match_candidate["n"] == true_n and best_match_candidate["sg"] == true_sg:
                transport_matrix = transport_results[best_match_ci]["transport_matrix"]
                for sd in best_match_verification.get("site_details", []):
                    site_idx = sd["site_idx"]
                    if sd["status"] == "MISSING":
                        # Missing site: count the true element as incorrect
                        true_elem = sd["true_elem"]
                        true_name = ELEMENT_LIST[true_elem]
                        element_true_counts[true_name] = element_true_counts.get(true_name, 0) + 1
                        continue
                    if sd["disordered"]:
                        # Disordered site: count each true element, check if predicted
                        true_dist = true_assignment_t[site_idx]
                        true_row_sum = true_dist.sum()
                        true_frac = true_dist / true_row_sum if true_row_sum > 1e-8 else true_dist
                        pred_dist = transport_matrix[site_idx]
                        pred_row_sum = pred_dist.sum()
                        pred_frac = pred_dist / pred_row_sum if pred_row_sum > 1e-8 else pred_dist
                        for ei in sd["true_elems"]:
                            true_name = ELEMENT_LIST[ei]
                            element_true_counts[true_name] = element_true_counts.get(true_name, 0) + 1
                            # Correct if predicted fraction for this element is close
                            if abs(pred_frac[ei] - true_frac[ei]) < 0.2:
                                element_correct_counts[true_name] = element_correct_counts.get(true_name, 0) + 1
                    else:
                        # Ordered site
                        true_elem = sd["true_elem"]
                        pred_elem = sd["pred_elem"]
                        true_name = ELEMENT_LIST[true_elem]
                        element_true_counts[true_name] = element_true_counts.get(true_name, 0) + 1
                        if pred_elem == true_elem:
                            element_correct_counts[true_name] = element_correct_counts.get(true_name, 0) + 1

        # Record stats
        all_stats["n_top1"].append(n_top1)
        all_stats["n_top3"].append(n_top3)
        all_stats["n_top5"].append(n_top5)
        all_stats["sg_top1"].append(sg_top1)
        all_stats["sg_top3"].append(sg_top3)
        all_stats["sg_top5"].append(sg_top5)
        all_stats["joint_top1"].append(joint_top1)
        all_stats["joint_top5"].append(joint_top5)
        all_stats["true_pair_in_25"].append(true_pair_in_25)
        all_stats["true_wyckoff_in_top10"].append(true_wyckoff_in_top10)
        all_stats["true_wyckoff_best_rank"].append(true_wyckoff_best_rank)
        all_stats["true_wyckoff_full_rank"].append(true_wyckoff_full_rank)
        all_stats["true_wyckoff_full_num_cands"].append(true_wyckoff_full_num_cands)
        all_stats["num_candidates_total"].append(num_cands)
        all_stats["num_pairs_with_candidates"].append(num_pairs_with_cands)
        all_stats["pairs_truncated"].append(pairs_truncated)
        all_stats["transport_site_acc_best"].append(best_transport_acc)
        all_stats["composition_match_best"].append(best_comp_match)
        all_stats["full_match"].append(any_full_match)
        all_stats["transport_elements_match"].append(any_transport_elements_match)
        all_stats["n_sg_wyckoff_match"].append(any_n_sg_wyckoff_match)
        all_stats["n_sg_match"].append(any_n_sg_match)

        # Joint log-likelihood ranking stats
        all_stats.setdefault("true_joint_rank", []).append(true_joint_rank)
        all_stats.setdefault("true_pair_joint_rank", []).append(true_pair_joint_rank)
        all_stats.setdefault("true_joint_top1", []).append(true_joint_rank == 1)
        all_stats.setdefault("true_joint_top3", []).append(true_joint_rank <= 3)
        all_stats.setdefault("true_joint_top5", []).append(true_joint_rank <= 5)
        all_stats.setdefault("true_joint_top10", []).append(true_joint_rank <= 10)
        all_stats.setdefault("true_pair_joint_top1", []).append(true_pair_joint_rank == 1)
        all_stats.setdefault("true_pair_joint_top3", []).append(true_pair_joint_rank <= 3)
        all_stats.setdefault("true_pair_joint_top5", []).append(true_pair_joint_rank <= 5)

        # Per-sample record for per-N analysis
        per_sample_records.append({
            "true_n": true_n,
            "true_sg": true_sg,
            "n_top1": n_top1, "n_top3": n_top3, "n_top5": n_top5,
            "sg_top1": sg_top1, "sg_top3": sg_top3, "sg_top5": sg_top5,
            "joint_top1": joint_top1, "true_pair_in_25": true_pair_in_25,
            "true_wyckoff_in_top10": true_wyckoff_in_top10,
            "true_wyckoff_full_rank": true_wyckoff_full_rank,
            "true_wyckoff_full_num_cands": true_wyckoff_full_num_cands,
            "full_match": any_full_match,
            "transport_elements_match": any_transport_elements_match,
            "n_sg_wyckoff_match": any_n_sg_wyckoff_match,
            "n_sg_match": any_n_sg_match,
            "best_transport_acc": best_transport_acc,
            "true_joint_rank": true_joint_rank,
            "true_pair_joint_rank": true_pair_joint_rank,
        })

        # Compact record for all-structures JSON
        all_structures.append({
            "idx": idx, "composition_equals_label": comp_equals_label,
            "true_n": true_n,
            "true_sg": true_sg,
            "top_n": top_n.tolist(),
            "top_sg": top_sg.tolist(),
            "n_probs": nsg_outputs["n_probs"].tolist(),
            "sg_probs": nsg_outputs["sg_probs"].tolist(),
            "n_correct": n_top1,
            "sg_correct": sg_top1,
            "true_pair_in_25": true_pair_in_25,
            "num_candidates": num_cands,
            "true_wyckoff_in_top": true_wyckoff_in_top10,
            "true_wyckoff_best_rank": true_wyckoff_best_rank,
            "true_wyckoff_full_rank": true_wyckoff_full_rank,
            "true_wyckoff_full_num_cands": true_wyckoff_full_num_cands,
            "best_transport_acc": best_transport_acc,
            "eval_source": eval_source,
            "composition_match": best_comp_match,
            "full_match": any_full_match,
            "transport_elements_match": any_transport_elements_match,
            "n_sg_wyckoff_match": any_n_sg_wyckoff_match,
            "n_sg_match": any_n_sg_match,
            "true_joint_rank": true_joint_rank,
            "true_pair_joint_rank": true_pair_joint_rank,
            "joint_top1": {
                "n": candidates[joint_order[0]]["n"],
                "sg": candidates[joint_order[0]]["sg"],
                "score": float(joint_scores[joint_order[0]]),
                "wyckoff_hist": candidates[joint_order[0]]["wyckoff_hist"].tolist()
                                if hasattr(candidates[joint_order[0]]["wyckoff_hist"], "tolist")
                                else candidates[joint_order[0]]["wyckoff_hist"],
            } if len(joint_order) > 0 else None,
            "best_candidate": {
                "n": best_match_candidate["n"],
                "sg": best_match_candidate["sg"],
                "score": best_match_candidate["score"],
                "rank_in_pair": best_match_candidate["rank_in_pair"],
                "wyckoff_hist": best_match_candidate["wyckoff_hist"].tolist()
                                if hasattr(best_match_candidate["wyckoff_hist"], "tolist")
                                else best_match_candidate["wyckoff_hist"],
            } if best_match_candidate else None,
            "best_verification": {
                "n_match": best_match_verification["n_match"],
                "sg_match": best_match_verification["sg_match"],
                "wyckoff_match": best_match_verification["wyckoff_match"],
                "transport_site_correct": best_match_verification["transport_site_correct"],
                "transport_site_total": best_match_verification["transport_site_total"],
                "transport_site_acc": best_match_verification["transport_site_acc"],
                "composition_match": best_match_verification["composition_match"],
                "full_match": best_match_verification["full_match"],
                "n_overlap_sites": best_match_verification["n_overlap_sites"],
                "n_missing_sites": best_match_verification["n_missing_sites"],
                "n_extra_sites": best_match_verification["n_extra_sites"],
            } if best_match_verification else None,
        })

        # Detailed report
        if global_i in show_indices:
            report = {
                "idx": idx, "composition_equals_label": comp_equals_label,
                "true_n": true_n,
                "true_sg": true_sg,
                "top_n": top_n.tolist(),
                "top_sg": top_sg.tolist(),
                "n_correct": n_top1,
                "sg_correct": sg_top1,
                "true_pair_in_25": true_pair_in_25,
                "num_candidates": num_cands,
                "num_pairs_with_cands": num_pairs_with_cands,
                "true_wyckoff_in_top10": true_wyckoff_in_top10,
                "true_wyckoff_best_rank": true_wyckoff_best_rank,
                "true_wyckoff_full_rank": true_wyckoff_full_rank,
                "true_wyckoff_full_num_cands": true_wyckoff_full_num_cands,
                "best_transport_acc": best_transport_acc,
                "eval_source": eval_source,
                "any_full_match": any_full_match,
                "any_transport_elements_match": any_transport_elements_match,
                "any_n_sg_wyckoff_match": any_n_sg_wyckoff_match,
                "any_n_sg_match": any_n_sg_match,
                "pair_stats": pair_stats,
                "true_wyckoff": true_wyckoff.tolist(),
                "best_match_candidate": best_match_candidate,
                "best_match_verification": best_match_verification,
                "best_match_ci": best_match_ci,
                "true_assignment_t": true_assignment_t.tolist() if true_assignment_t is not None else None,
                "best_transport_result": {
                    "transport_logits": transport_results[best_match_ci]["transport_logits"].tolist() if best_match_ci >= 0 else None,
                    "transport_matrix": transport_results[best_match_ci]["transport_matrix"].tolist() if best_match_ci >= 0 else None,
                    "row_marginals": transport_results[best_match_ci]["row_marginals"].tolist() if best_match_ci >= 0 else None,
                } if best_match_ci >= 0 else None,
                "composition_histogram": composition_hists[li].tolist(),
            }
            sample_reports.append(report)

        progress.update(1)

    progress.close()
    elapsed = time.time() - t_start

    # ─── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("PIPELINE EVALUATION SUMMARY")
    print(f"{'=' * 70}")
    print(f"\nSamples evaluated: {n_valid}")
    print(f"Elapsed: {elapsed:.1f}s ({elapsed/n_valid:.2f}s/sample)")

    print(f"\n{'─' * 70}")
    print("Phase 1: N/SG Prediction")
    print(f"{'─' * 70}")
    print(f"  N  top-1: {np.mean(all_stats['n_top1']):.4f}")
    print(f"  N  top-3: {np.mean(all_stats['n_top3']):.4f}")
    print(f"  N  top-5: {np.mean(all_stats['n_top5']):.4f}")
    print(f"  SG top-1: {np.mean(all_stats['sg_top1']):.4f}")
    print(f"  SG top-3: {np.mean(all_stats['sg_top3']):.4f}")
    print(f"  SG top-5: {np.mean(all_stats['sg_top5']):.4f}")
    print(f"  Joint top-1 (N&SG):     {np.mean(all_stats['joint_top1']):.4f}")
    print(f"  Joint top-5 (N&SG):     {np.mean(all_stats['joint_top5']):.4f}")
    print(f"  True pair in 25:        {np.mean(all_stats['true_pair_in_25']):.4f}")

    print(f"\n{'─' * 70}")
    print("Phase 2: Wyckoff Ranking")
    print(f"{'─' * 70}")
    print(f"  True wyckoff in top-{args.top_wyckoff} (for true pair): {np.mean(all_stats['true_wyckoff_in_top10']):.4f}")
    ranks = np.array(all_stats['true_wyckoff_best_rank'])
    valid_ranks = ranks[ranks < 999]
    if len(valid_ranks) > 0:
        print(f"  Best rank in top-{args.top_wyckoff} (when found):  mean={valid_ranks.mean():.2f}, median={np.median(valid_ranks):.1f}")
    print(f"  True wyckoff found in top-{args.top_wyckoff}:      {len(valid_ranks)}/{n_valid}")

    # Full rank among ALL candidates
    full_ranks = np.array(all_stats['true_wyckoff_full_rank'])
    full_cands = np.array(all_stats['true_wyckoff_full_num_cands'])
    found_full = full_ranks < 999
    print(f"\n  Full rank among ALL candidates (true pair):")
    print(f"    True wyckoff found:  {found_full.sum()}/{n_valid}")
    if found_full.sum() > 0:
        fr = full_ranks[found_full]
        print(f"    Full rank:  mean={fr.mean():.1f}, median={np.median(fr):.0f}, min={fr.min()}, max={fr.max()}")
        for threshold in [10, 20, 30, 50, 100, 200]:
            pct = (fr < threshold).sum() / len(fr) * 100
            print(f"    Rank < {threshold:3d}:  {pct:.1f}%  ({(fr < threshold).sum()}/{len(fr)})")
    not_found = ~found_full
    if not_found.sum() > 0:
        nf_cands = full_cands[not_found]
        print(f"    Not found ({not_found.sum()} samples): mean #candidates in true pair = {nf_cands.mean():.0f}")

    print(f"\n  Mean candidates/sample:  {np.mean(all_stats['num_candidates_total']):.1f}")
    print(f"  Mean pairs with cands:   {np.mean(all_stats['num_pairs_with_candidates']):.1f}/{args.top_n * args.top_sg}")
    print(f"  Samples with truncated pairs: {np.sum(np.array(all_stats['pairs_truncated']) > 0)}")

    print(f"\n{'─' * 70}")
    print("Phase 3: Transport (true wyckoff candidate, or best-score fallback)")
    print(f"{'─' * 70}")
    print(f"  Transport site acc:  mean={np.mean(all_stats['transport_site_acc_best']):.4f}")
    print(f"  Composition match:   {np.mean(all_stats['composition_match_best']):.4f}")

    print(f"\n{'─' * 70}")
    print("Phase 4: End-to-End Verification")
    print(f"{'─' * 70}")
    print(f"  N&SG match (any candidate):           {np.mean(all_stats['n_sg_match']):.4f}")
    print(f"  N&SG&Wyckoff match (any candidate):   {np.mean(all_stats['n_sg_wyckoff_match']):.4f}")
    print(f"  Full match (exact elements):          {np.mean(all_stats['transport_elements_match']):.4f}  # correct elems, may be on wrong sites")
    print(f"  Full match (exact distribution):      {np.mean(all_stats['full_match']):.4f}  # correct elems on correct sites")

    # ─── Joint Log-Likelihood Ranking ────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("Joint Log-Likelihood Ranking (log P(N) + log P(SG) + Wyckoff score + log P(Transport))")
    print(f"{'─' * 70}")
    jr = np.array(all_stats['true_joint_rank'])
    pr = np.array(all_stats['true_pair_joint_rank'])
    found_jr = jr < 999
    found_pr = pr < 999
    print(f"  True candidate (N+SG+Wyckoff) found in candidate pool: {found_jr.sum()}/{n_valid}")
    if found_jr.sum() > 0:
        jr_valid = jr[found_jr]
        print(f"  True candidate joint rank:  mean={jr_valid.mean():.1f}, median={np.median(jr_valid):.0f}, min={jr_valid.min()}, max={jr_valid.max()}")
        for threshold in [1, 2, 3, 5, 10, 20, 50]:
            pct = (jr_valid <= threshold).sum() / len(jr_valid) * 100
            print(f"    Rank <= {threshold:3d}:  {pct:.1f}%  ({(jr_valid <= threshold).sum()}/{len(jr_valid)})")
    print(f"\n  True (N,SG) pair found in candidate pool: {found_pr.sum()}/{n_valid}")
    if found_pr.sum() > 0:
        pr_valid = pr[found_pr]
        print(f"  True pair joint rank:  mean={pr_valid.mean():.1f}, median={np.median(pr_valid):.0f}, min={pr_valid.min()}, max={pr_valid.max()}")
        for threshold in [1, 2, 3, 5, 10, 20, 50]:
            pct = (pr_valid <= threshold).sum() / len(pr_valid) * 100
            print(f"    Rank <= {threshold:3d}:  {pct:.1f}%  ({(pr_valid <= threshold).sum()}/{len(pr_valid)})")
    not_found_jr = ~found_jr
    if not_found_jr.sum() > 0:
        print(f"\n  True candidate not found ({not_found_jr.sum()} samples): "
              f"true pair in 25 = {np.mean(np.array(all_stats['true_pair_in_25'])[not_found_jr]):.3f}, "
              f"true wyckoff in top-{args.top_wyckoff} = {np.mean(np.array(all_stats['true_wyckoff_in_top10'])[not_found_jr]):.3f}")

    # ─── Per-N-atom breakdown ────────────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("Breakdown by Atom Count (N)")
    print(f"{'─' * 70}")
    n_values = sorted(set(r["true_n"] for r in per_sample_records))
    print(f"  {'N':>3s}  {'count':>5s}  {'N@1':>5s}  {'SG@1':>5s}  {'joint':>5s}  {'pair25':>5s}  {'wyck@10':>6s}  {'elem':>5s}  {'full':>5s}  {'transp':>6s}  {'fullRank':>7s}  {'jRank':>7s}")
    for n_val in n_values:
        subset = [r for r in per_sample_records if r["true_n"] == n_val]
        cnt = len(subset)
        n1 = np.mean([r["n_top1"] for r in subset])
        sg1 = np.mean([r["sg_top1"] for r in subset])
        joint = np.mean([r["joint_top1"] for r in subset])
        pair25 = np.mean([r["true_pair_in_25"] for r in subset])
        wyck10 = np.mean([r["true_wyckoff_in_top10"] for r in subset])
        elem = np.mean([r["transport_elements_match"] for r in subset])
        full = np.mean([r["full_match"] for r in subset])
        transp = np.mean([r["best_transport_acc"] for r in subset])
        fr_vals = [r["true_wyckoff_full_rank"] for r in subset if r["true_wyckoff_full_rank"] < 999]
        fr_mean = np.mean(fr_vals) if fr_vals else 999
        jr_vals = [r["true_joint_rank"] for r in subset if r["true_joint_rank"] < 999]
        jr_mean = np.mean(jr_vals) if jr_vals else 999
        print(f"  {n_val:3d}  {cnt:5d}  {n1:5.3f}  {sg1:5.3f}  {joint:5.3f}  {pair25:5.3f}  {wyck10:6.3f}  {elem:5.3f}  {full:5.3f}  {transp:6.3f}  {fr_mean:7.1f}  {jr_mean:7.1f}")

    # ─── Per-SG breakdown ─────────────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("Breakdown by Space Group (SG)")
    print(f"{'─' * 70}")
    sg_values = sorted(set(r["true_sg"] for r in per_sample_records))
    print(f"  {'SG':>4s}  {'count':>5s}  {'N@1':>5s}  {'SG@1':>5s}  {'joint':>5s}  {'pair25':>5s}  {'wyck@10':>6s}  {'elem':>5s}  {'full':>5s}  {'transp':>6s}  {'fullRank':>7s}  {'jRank':>7s}")
    for sg_val in sg_values:
        subset = [r for r in per_sample_records if r["true_sg"] == sg_val]
        cnt = len(subset)
        n1 = np.mean([r["n_top1"] for r in subset])
        sg1 = np.mean([r["sg_top1"] for r in subset])
        joint = np.mean([r["joint_top1"] for r in subset])
        pair25 = np.mean([r["true_pair_in_25"] for r in subset])
        wyck10 = np.mean([r["true_wyckoff_in_top10"] for r in subset])
        elem = np.mean([r["transport_elements_match"] for r in subset])
        full = np.mean([r["full_match"] for r in subset])
        transp = np.mean([r["best_transport_acc"] for r in subset])
        fr_vals = [r["true_wyckoff_full_rank"] for r in subset if r["true_wyckoff_full_rank"] < 999]
        fr_mean = np.mean(fr_vals) if fr_vals else 999
        jr_vals = [r["true_joint_rank"] for r in subset if r["true_joint_rank"] < 999]
        jr_mean = np.mean(jr_vals) if jr_vals else 999
        print(f"  {sg_val:4d}  {cnt:5d}  {n1:5.3f}  {sg1:5.3f}  {joint:5.3f}  {pair25:5.3f}  {wyck10:6.3f}  {elem:5.3f}  {full:5.3f}  {transp:6.3f}  {fr_mean:7.1f}  {jr_mean:7.1f}")

    # ─── Element-level error analysis ─────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("Element-Level Transport Accuracy (best candidate, true pair only)")
    print(f"{'─' * 70}")
    if element_true_counts:
        print(f"  {'Element':>8s}  {'total':>5s}  {'correct':>7s}  {'acc':>5s}")
        for elem_name in sorted(element_true_counts.keys(), key=lambda e: -element_true_counts[e]):
            total = element_true_counts[elem_name]
            correct = element_correct_counts.get(elem_name, 0)
            acc = correct / total if total > 0 else 0.0
            print(f"  {elem_name:>8s}  {total:5d}  {correct:7d}  {acc:5.3f}")
    else:
        print("  (no true-pair candidates found)")

    if element_error_counts:
        print(f"\n  Most common element misassignments (pred → true: count):")
        sorted_errors = sorted(element_error_counts.items(), key=lambda x: -x[1])
        for (pred_name, true_name), cnt in sorted_errors[:15]:
            print(f"    {pred_name:>4s} → {true_name:>4s}: {cnt}")

    # ─── Detailed reports ─────────────────────────────────────────────────────
    if sample_reports:
        print(f"\n{'=' * 70}")
        print(f"DETAILED REPORTS ({len(sample_reports)} samples)")
        print(f"{'=' * 70}")
        for r in sample_reports:
            print(f"\n{'━' * 70}")
            print(f"Sample idx={r['idx']}: true N={r['true_n']}, true SG={r['true_sg']}")
            print(f"{'━' * 70}")

            # Ground truth structure (shown first for context)
            true_wyckoff = np.array(r["true_wyckoff"], dtype=np.int32)
            true_assignment_t = np.array(r["true_assignment_t"]) if r["true_assignment_t"] else None
            print(f"\n  {'═' * 60}")
            print(f"  GROUND TRUTH STRUCTURE (N={r['true_n']}, SG={r['true_sg']})")
            print(f"  {'═' * 60}")
            gt_lines, gt_total = describe_wyckoff_structure(
                r["true_n"], r["true_sg"], true_wyckoff, true_assignment_t, num_elements)
            for line in gt_lines:
                print(line)
            print(f"  {'═' * 60}")

            # Phase 1
            print(f"\n  Phase 1 — N/SG Prediction:")
            print(f"    Top-5 N:  {r['top_n']}  (correct: {r['n_correct']})")
            print(f"    Top-5 SG: {r['top_sg']}  (correct: {r['sg_correct']})")
            print(f"    True pair in 25: {r['true_pair_in_25']}")

            # Phase 2
            print(f"\n  Phase 2 — Wyckoff Ranking:")
            print(f"    Candidates: {r['num_candidates']} from {r['num_pairs_with_cands']} pairs")
            if r['true_wyckoff_in_top10']:
                print(f"    True wyckoff in top-{args.top_wyckoff}: True (rank: {r['true_wyckoff_best_rank']})")
            else:
                full_rank = r['true_wyckoff_full_rank']
                full_nc = r['true_wyckoff_full_num_cands']
                if full_rank < 999:
                    print(f"    True wyckoff in top-{args.top_wyckoff}: False (rank: {full_rank} / {full_nc})")
                else:
                    print(f"    True wyckoff in top-{args.top_wyckoff}: False (not found among {full_nc} candidates)")
            print(f"    All pair stats:")
            for p in r["pair_stats"]:
                trunc = " [TRUNCATED]" if p["truncated"] else ""
                marker = " ← TRUE" if (p["n"] == r["true_n"] and p["sg"] == r["true_sg"]) else ""
                print(f"      (N={p['n']:2d}, SG={p['sg']:3d}): {p['num_candidates']:6d} candidates{trunc}{marker}")

            # Best matching candidate
            if r["best_match_candidate"]:
                bmc = r["best_match_candidate"]
                bmv = r["best_match_verification"]
                print(f"\n  Evaluated Candidate (ci={r['best_match_ci']}, source={r.get('eval_source','?')}, score={bmc['score']:+.4f}):")
                print(f"    N={bmc['n']}, SG={bmc['sg']}, rank_in_pair={bmc['rank_in_pair']}")
                print(f"    N match: {bmv['n_match']}, SG match: {bmv['sg_match']}, "
                      f"Wyckoff match: {bmv['wyckoff_match']}")
                print(f"    Site overlap: {bmv['n_overlap_sites']} overlap, "
                      f"{bmv['n_missing_sites']} missing (true sites not in candidate), "
                      f"{bmv['n_extra_sites']} extra (candidate sites not in true)")
                print(f"    Transport: {bmv['transport_site_correct']}/{bmv['transport_site_total']} sites correct "
                      f"({bmv['transport_site_acc']:.3f})  [missing sites counted as errors]")
                print(f"    Composition match: {bmv['composition_match']}")
                print(f"    Full match: {bmv['full_match']}")

                # Show candidate structure with transport predictions
                cand_wyckoff = np.array(bmc["wyckoff_hist"], dtype=np.int32)
                print(f"\n    Candidate Wyckoff structure:")
                cand_lines, cand_total = describe_wyckoff_structure(
                    bmc["n"], bmc["sg"], cand_wyckoff)
                for line in cand_lines:
                    print(line)

                # Per-site transport comparison (all true active sites)
                if r["best_transport_result"] and true_assignment_t is not None:
                    transport_logits = np.array(r["best_transport_result"]["transport_logits"])
                    transport_matrix = np.array(r["best_transport_result"]["transport_matrix"])
                    row_marginals = np.array(r["best_transport_result"]["row_marginals"])
                    active = row_marginals > 1e-8
                    true_active = true_assignment_t.sum(axis=1) > 1e-8

                    print(f"\n    Per-site transport comparison (all true active sites):")
                    print(f"      {'site':>4s} {'mult':>4s} {'orb_c':>5s} {'orb_t':>5s}  {'pred_elem':<30s}  {'true_elem':<30s}  {'status':<14s}")
                    print(f"      {'─'*4} {'─'*4} {'─'*5} {'─'*5}  {'─'*30}  {'─'*30}  {'─'*14}")
                    # Build a lookup from site_details for status
                    sd_map = {sd["site_idx"]: sd for sd in bmv.get("site_details", [])}
                    for site_idx in range(27):
                        if not true_active[site_idx]:
                            continue
                        letter = IDX_TO_WYCKOFF[site_idx]
                        mult = get_site_multiplicity(bmc["sg"], site_idx) if bmc["sg"] == r["true_sg"] else get_site_multiplicity(r["true_sg"], site_idx)
                        cand_orbit = int(cand_wyckoff[site_idx]) if active[site_idx] else 0
                        true_orbit = int(true_wyckoff[site_idx])
                        # True element display: comma-separated for disordered sites
                        true_dist = true_assignment_t[site_idx]
                        true_row_sum = true_dist.sum()
                        true_frac = true_dist / true_row_sum if true_row_sum > 1e-8 else true_dist
                        true_elems = [ei for ei in range(num_elements) if true_frac[ei] > 0.05]
                        if len(true_elems) > 1:
                            true_name = ",".join(f"{ELEMENT_LIST[ei]}_{true_frac[ei]:.2f}" for ei in true_elems)
                        else:
                            true_name = ELEMENT_LIST[int(true_dist.argmax())]
                        sd = sd_map.get(site_idx, {})
                        if active[site_idx]:
                            site_dist = transport_matrix[site_idx]
                            row_sum = site_dist.sum()
                            pred_frac = site_dist / row_sum if row_sum > 1e-8 else site_dist
                            pred_elems = [ei for ei in range(num_elements) if pred_frac[ei] > 0.05]
                            if len(pred_elems) > 1:
                                pred_name = ",".join(f"{ELEMENT_LIST[ei]}_{pred_frac[ei]:.2f}" for ei in pred_elems)
                            else:
                                pred_name = ELEMENT_LIST[int(site_dist.argmax())]
                            status = sd.get("status", "?")
                            if status == "OK" and sd.get("disordered"):
                                status = f"OK(l1={sd.get('l1_dist', 0):.2f})"
                        else:
                            pred_name = "---"
                            status = "MISSING"
                        print(f"      {letter:>4s} {mult:4d} {cand_orbit:5d} {true_orbit:5d}  {pred_name:<30s}  {true_name:<30s}  {status:<14s}")

                    # Show composition comparison: true vs predicted
                    comp_hist = np.array(r["composition_histogram"])
                    pred_comp = transport_matrix.sum(axis=0)
                    all_elems = np.flatnonzero((comp_hist > 1e-8) | (pred_comp > 1e-8))
                    print(f"\n    Composition (true vs predicted from transport matrix):")
                    print(f"      {'elem':>4s}  {'true':>8s}  {'pred':>8s}  {'diff':>8s}")
                    for ei in all_elems:
                        t_val = comp_hist[ei]
                        p_val = pred_comp[ei]
                        diff = p_val - t_val
                        print(f"      {ELEMENT_LIST[ei]:>4s}  {t_val:8.3f}  {p_val:8.3f}  {diff:+8.3f}")

                # Show element errors if any
                if bmv["element_errors"]:
                    print(f"\n    Element misassignments:")
                    for pred_elem, true_elem, site_idx in bmv["element_errors"]:
                        letter = IDX_TO_WYCKOFF[site_idx]
                        pred_name = ELEMENT_LIST[pred_elem] if pred_elem >= 0 else "MISSING"
                        print(f"      Site {letter}: predicted {pred_name}, true {ELEMENT_LIST[true_elem]}")
            else:
                print(f"\n  No candidates generated.")

            # Overall summary for this sample
            print(f"\n  Summary: N&SG={r['any_n_sg_match']}, "
                  f"N&SG&Wyckoff={r['any_n_sg_wyckoff_match']}, "
                  f"Elem={r['any_transport_elements_match']}, "
                  f"Full={r['any_full_match']}, "
                  f"Transport acc={r['best_transport_acc']:.3f}")

    # Save full results
    summary = {key: float(np.mean(vals)) if vals else 0.0 for key, vals in all_stats.items()}
    summary["n_samples"] = n_valid
    summary["elapsed_seconds"] = elapsed
    summary["config"] = {
        "top_n": args.top_n,
        "top_sg": args.top_sg,
        "top_wyckoff": args.top_wyckoff,
        "wyckoff_budget": args.wyckoff_budget,
        "budget_temp": args.budget_temp,
        "budget_min": args.budget_min,
        "max_candidates": args.max_candidates,
    }
    # Per-N breakdown
    per_n_summary = {}
    for n_val in sorted(set(r["true_n"] for r in per_sample_records)):
        subset = [r for r in per_sample_records if r["true_n"] == n_val]
        per_n_summary[str(n_val)] = {
            "count": len(subset),
            "n_top1": float(np.mean([r["n_top1"] for r in subset])),
            "sg_top1": float(np.mean([r["sg_top1"] for r in subset])),
            "joint_top1": float(np.mean([r["joint_top1"] for r in subset])),
            "true_pair_in_25": float(np.mean([r["true_pair_in_25"] for r in subset])),
            "true_wyckoff_in_top10": float(np.mean([r["true_wyckoff_in_top10"] for r in subset])),
            "full_match": float(np.mean([r["full_match"] for r in subset])),
            "best_transport_acc": float(np.mean([r["best_transport_acc"] for r in subset])),
            "true_joint_rank_mean": float(np.mean([r["true_joint_rank"] for r in subset if r["true_joint_rank"] < 999])) if any(r["true_joint_rank"] < 999 for r in subset) else 999,
            "true_joint_top1": float(np.mean([r["true_joint_rank"] == 1 for r in subset])),
            "true_joint_top3": float(np.mean([r["true_joint_rank"] <= 3 for r in subset])),
        }
    summary["per_n_breakdown"] = per_n_summary
    # Per-SG breakdown
    per_sg_summary = {}
    for sg_val in sorted(set(r["true_sg"] for r in per_sample_records)):
        subset = [r for r in per_sample_records if r["true_sg"] == sg_val]
        per_sg_summary[str(sg_val)] = {
            "count": len(subset),
            "n_top1": float(np.mean([r["n_top1"] for r in subset])),
            "sg_top1": float(np.mean([r["sg_top1"] for r in subset])),
            "joint_top1": float(np.mean([r["joint_top1"] for r in subset])),
            "true_pair_in_25": float(np.mean([r["true_pair_in_25"] for r in subset])),
            "true_wyckoff_in_top10": float(np.mean([r["true_wyckoff_in_top10"] for r in subset])),
            "full_match": float(np.mean([r["full_match"] for r in subset])),
            "best_transport_acc": float(np.mean([r["best_transport_acc"] for r in subset])),
            "true_joint_rank_mean": float(np.mean([r["true_joint_rank"] for r in subset if r["true_joint_rank"] < 999])) if any(r["true_joint_rank"] < 999 for r in subset) else 999,
            "true_joint_top1": float(np.mean([r["true_joint_rank"] == 1 for r in subset])),
            "true_joint_top3": float(np.mean([r["true_joint_rank"] <= 3 for r in subset])),
        }
    summary["per_sg_breakdown"] = per_sg_summary
    # Element error data
    summary["element_accuracy"] = {
        elem: {"total": element_true_counts[elem], "correct": element_correct_counts.get(elem, 0)}
        for elem in element_true_counts
    }
    summary["element_misassignments"] = {
        f"{pred}→{true}": cnt for (pred, true), cnt in element_error_counts.items()
    }
    output_path = args.save_dir / "pipeline_eval_summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {output_path}")

    # Save detailed reports
    if sample_reports:
        detail_path = args.save_dir / "pipeline_eval_details.json"
        with open(detail_path, "w") as f:
            json.dump(sample_reports, f, indent=2, default=str)
        print(f"Saved details to {detail_path}")

    # Save all structures (compact per-sample data)
    structures_path = args.save_dir / "pipeline_eval_structures.json"
    with open(structures_path, "w") as f:
        json.dump(all_structures, f, indent=2, default=str)
    print(f"Saved all structures ({len(all_structures)}) to {structures_path}")

    print(f"\nPipeline evaluation complete: {time.ctime()}")


if __name__ == "__main__":
    main()
