#!/usr/bin/env python3
"""Evaluate standalone TransportModel on validation data with true (N, SG, wyckoff_hist).

Loads the best checkpoint, runs the transport model on all (or a subset of)
validation samples, and reports site-level top-1/top-3 accuracy, exact match,
partial match, and marginal errors.
"""

import sys as _sys
import sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import os
from pathlib import Path

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import h5py
import numpy as np
import torch
from tqdm import tqdm

from transport_model import TransportModel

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


def load_model(checkpoint_path, device):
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
    print(f"Loaded checkpoint: epoch={ckpt.get('epoch', '?')}, "
          f"best_val_loss={ckpt.get('best_val_loss', '?')}")
    print(f"Model config: comp_dim={model.comp_dim}, gauss_dim={model.gauss_dim}, "
          f"num_elements={model.num_elements}")
    return model, config


def evaluate_batch(model, batch, device):
    r_vector = batch["r_vector"].to(device, non_blocking=True)
    lattice_params = batch["lattice_params"].to(device, non_blocking=True)
    count = batch["count"].to(device, non_blocking=True)
    sg = batch["sg"].to(device, non_blocking=True)
    wyckoff_hist = batch["wyckoff_hist"].to(device, non_blocking=True)
    composition_histogram = batch["composition_histogram"].to(device, non_blocking=True)

    with torch.no_grad():
        outputs = model(r_vector, lattice_params, count, sg, wyckoff_hist, composition_histogram)

    transport_logits = outputs["transport_logits"].cpu()
    transport_matrix = outputs["transport_matrix"].cpu()
    row_marginals = outputs["row_marginals"].cpu()
    return transport_logits, transport_matrix, row_marginals


def compute_metrics(transport_logits, transport_matrix, row_marginals,
                    assignment_true, wyckoff_hist, batch_size):
    """Compute per-sample metrics for a batch."""
    transport_logits_t = transport_logits  # (B, 27, 89)
    transport_matrix_t = transport_matrix  # (B, 27, 89)
    assignment_true_t = assignment_true.transpose(1, 2)  # (B, 27, 89)

    row_mass = row_marginals  # (B, 27)
    active_rows = row_mass > 1e-8  # (B, 27)

    pred_top1 = transport_logits_t.argmax(dim=-1)  # (B, 27)
    true_top1 = assignment_true_t.argmax(dim=-1)  # (B, 27)
    correct_top1 = (pred_top1 == true_top1) & active_rows  # (B, 27)

    site_top1 = correct_top1.float().sum(dim=1) / active_rows.float().sum(dim=1).clamp_min(1)

    pred_top3 = transport_logits_t.topk(3, dim=-1).indices  # (B, 27, 3)
    true_top1_exp = true_top1.unsqueeze(-1)  # (B, 27, 1)
    top3_correct = (pred_top3 == true_top1_exp).any(dim=-1) & active_rows
    site_top3 = top3_correct.float().sum(dim=1) / active_rows.float().sum(dim=1).clamp_min(1)

    exact_match = []
    partial_match = []
    for b in range(batch_size):
        active_b = active_rows[b]
        if active_b.any():
            if (correct_top1[b][active_b]).all():
                exact_match.append(1.0)
            else:
                exact_match.append(0.0)
            partial_match.append(correct_top1[b][active_b].float().mean().item())
        else:
            exact_match.append(0.0)
            partial_match.append(0.0)

    col_marginal_error = (transport_matrix_t.sum(dim=1) - assignment_true_t.sum(dim=1)).abs().mean(dim=1)
    row_marginal_error = (transport_matrix_t.sum(dim=2) - row_marginals).abs().mean(dim=1)

    return {
        "site_top1_acc": site_top1.numpy(),
        "site_top3_acc": site_top3.numpy(),
        "exact_match": np.array(exact_match),
        "partial_match": np.array(partial_match),
        "col_marginal_error": col_marginal_error.numpy(),
        "row_marginal_error": row_marginal_error.numpy(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate standalone TransportModel")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to TransportModel checkpoint")
    parser.add_argument("--val_cache", type=Path, default=None,
                        help="Validation H5 cache (auto-detected if None)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only first N samples")
    parser.add_argument("--n_show", type=int, default=10,
                        help="Number of detailed per-sample reports to print")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    root = Path(__file__).resolve().parent.parent / "cache"

    if args.val_cache is None:
        args.val_cache = root / "val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"

    print("=" * 70)
    print("TRANSPORT MODEL EVALUATION (true N, SG, wyckoff_hist)")
    print("=" * 70)

    model, config = load_model(args.checkpoint, device)
    k = config.get("k", 200)
    k_lat = config.get("k_lat", 200)
    max_atoms = config.get("max_atoms", 20)
    num_elements = config.get("num_elements", 89)

    print(f"\nLoading validation data from {args.val_cache}...")
    with h5py.File(args.val_cache, "r") as f:
        n_total = f["count"].shape[0]
        n_limit = n_total if args.limit is None else min(n_total, args.limit)
        r_vectors = f["r_vector"][:n_limit].astype(np.float32)
        lattice_params = f["lattice_params"][:n_limit].astype(np.float32)
        counts = f["count"][:n_limit].astype(np.int64)
        sgs = f["sg"][:n_limit].astype(np.int64)
        wyckoff_hists = f["wyckoff_hist"][:n_limit].astype(np.float32)
        composition_hists = f["composition_histogram"][:n_limit].astype(np.float32)
        assignment_matrices = f["assignment_matrix"][:n_limit].astype(np.float32)
        if "gaussian_descriptors" in f:
            gauss = f["gaussian_descriptors"][:n_limit].astype(np.float32)
            r_vectors = np.concatenate([r_vectors, gauss], axis=1)

    # Filter out samples with empty assignments
    assignment_sums = assignment_matrices.sum(axis=(1, 2))
    valid = assignment_sums > 1e-8
    valid_indices = np.flatnonzero(valid)
    n_valid = len(valid_indices)
    print(f"Total samples: {n_limit}, valid (non-empty assignment): {n_valid}")

    # Run evaluation in batches
    all_metrics = {key: [] for key in [
        "site_top1_acc", "site_top3_acc", "exact_match",
        "partial_match", "col_marginal_error", "row_marginal_error",
    ]}

    show_indices = set()
    if args.n_show > 0:
        step = max(1, n_valid // args.n_show)
        show_indices = set(range(0, n_valid, step))

    print(f"\nEvaluating {n_valid} samples in batches of {args.batch_size}...")
    progress = tqdm(total=n_valid, desc="Eval", file=sys.stderr, mininterval=10, miniters=50)

    sample_details = []
    for batch_start in range(0, n_valid, args.batch_size):
        batch_end = min(batch_start + args.batch_size, n_valid)
        batch_global_indices = valid_indices[batch_start:batch_end]
        bsz = len(batch_global_indices)

        batch = {
            "r_vector": torch.from_numpy(r_vectors[batch_global_indices]),
            "lattice_params": torch.from_numpy(lattice_params[batch_global_indices]),
            "count": torch.from_numpy(counts[batch_global_indices] - 1),
            "sg": torch.from_numpy(sgs[batch_global_indices] - 1),
            "wyckoff_hist": torch.from_numpy(wyckoff_hists[batch_global_indices]),
            "composition_histogram": torch.from_numpy(composition_hists[batch_global_indices]),
        }
        assignment_true = torch.from_numpy(assignment_matrices[batch_global_indices])

        transport_logits, transport_matrix, row_marginals = evaluate_batch(model, batch, device)
        metrics = compute_metrics(
            transport_logits, transport_matrix, row_marginals,
            assignment_true, wyckoff_hists[batch_global_indices], bsz,
        )

        for key in all_metrics:
            all_metrics[key].append(metrics[key])

        # Collect detailed reports for selected samples
        for i in range(bsz):
            global_i = batch_start + i
            if global_i in show_indices:
                gi = int(batch_global_indices[i])
                active = row_marginals[i] > 1e-8
                true_t = assignment_true[i].T  # (27, 89)
                pred_t = transport_logits[i]  # (27, 89)
                details = []
                for site_idx in range(27):
                    if not active[site_idx]:
                        continue
                    pred_elem = int(pred_t[site_idx].argmax().item())
                    true_elem = int(true_t[site_idx].argmax().item())
                    ok = "OK" if pred_elem == true_elem else "DIFF"
                    details.append({
                        "site": site_idx,
                        "pred_elem": ELEMENT_LIST[pred_elem],
                        "true_elem": ELEMENT_LIST[true_elem],
                        "correct": pred_elem == true_elem,
                    })
                sample_details.append({
                    "global_idx": gi,
                    "count": int(counts[gi]),
                    "sg": int(sgs[gi]),
                    "site_top1": float(metrics["site_top1_acc"][i]),
                    "exact_match": bool(metrics["exact_match"][i]),
                    "details": details,
                })

        progress.update(bsz)

    progress.close()

    # Aggregate
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    for key in all_metrics:
        all_metrics[key] = np.concatenate(all_metrics[key])

    print(f"\nSamples evaluated: {n_valid}")
    print(f"Site top-1 accuracy:  {all_metrics['site_top1_acc'].mean():.4f}")
    print(f"Site top-3 accuracy:  {all_metrics['site_top3_acc'].mean():.4f}")
    print(f"Exact match:          {all_metrics['exact_match'].mean():.4f}")
    print(f"Partial match:        {all_metrics['partial_match'].mean():.4f}")
    print(f"Col marginal error:   {all_metrics['col_marginal_error'].mean():.6f}")
    print(f"Row marginal error:   {all_metrics['row_marginal_error'].mean():.6f}")

    # Detailed reports
    if sample_details:
        print(f"\n{'=' * 70}")
        print(f"DETAILED REPORTS ({len(sample_details)} samples)")
        print(f"{'=' * 70}")
        for s in sample_details:
            print(f"\nSample idx={s['global_idx']}: N={s['count']}, SG={s['sg']}")
            print(f"  Site top-1: {s['site_top1']:.3f}, exact: {s['exact_match']}")
            for d in s["details"]:
                status = "OK" if d["correct"] else "DIFF"
                print(f"    Site {d['site']:2d}: pred={d['pred_elem']:3s}, true={d['true_elem']:3s} [{status}]")

    # Save metrics
    output_path = args.checkpoint.parent / "eval_transport_metrics.json"
    summary = {key: float(all_metrics[key].mean()) for key in all_metrics}
    summary["n_samples"] = n_valid
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics to {output_path}")


if __name__ == "__main__":
    main()
