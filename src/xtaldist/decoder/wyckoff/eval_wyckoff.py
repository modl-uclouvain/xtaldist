#!/usr/bin/env python3
"""Evaluate standalone WyckoffRanker on validation data with true (N, SG).

Loads the best checkpoint, enumerates all Wyckoff candidates for each sample's
true (N, SG) pair, scores them in GPU batches, and reports top-1/top-5/top-10
accuracy, MRR, and mean rank of the true candidate.
"""

import sys as _sys
import sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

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

from wyckoff_enumerator import enumerate_wyckoff_candidates
from wyckoff_ranker import WyckoffRanker


def load_model(checkpoint_path, device):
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
    print(f"Loaded checkpoint: epoch={ckpt.get('epoch', '?')}, "
          f"best_val_loss={ckpt.get('best_val_loss', '?')}")
    print(f"Model config: comp_dim={model.comp_dim}, gauss_dim={model.gauss_dim}")
    return model, config


def score_candidates_batched(model, r_vector, lattice_params, atom_count, space_group,
                             candidates, device, batch_size=4096):
    """Score all candidates in GPU batches. Returns scores tensor (num_candidates,)."""
    num_candidates = candidates.shape[0]
    all_scores = []

    r_vec_batch = r_vector.unsqueeze(0).to(device)
    lat_batch = lattice_params.unsqueeze(0).to(device)
    count_tensor = torch.tensor([atom_count - 1], dtype=torch.long, device=device)
    sg_tensor = torch.tensor([space_group - 1], dtype=torch.long, device=device)

    for start in range(0, num_candidates, batch_size):
        end = min(start + batch_size, num_candidates)
        cand_chunk = torch.from_numpy(
            candidates[start:end].astype(np.float32)
        ).unsqueeze(0).to(device)
        with torch.no_grad():
            scores = model(r_vec_batch, lat_batch, count_tensor, sg_tensor, cand_chunk)
        all_scores.append(scores[0].cpu())

    return torch.cat(all_scores, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Evaluate standalone WyckoffRanker")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to WyckoffRanker checkpoint")
    parser.add_argument("--val_cache", type=Path, default=None,
                        help="Validation H5 cache (auto-detected if None)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only first N samples")
    parser.add_argument("--n_show", type=int, default=10,
                        help="Number of detailed per-sample reports to print")
    parser.add_argument("--max_candidates", type=int, default=50000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--score_batch_size", type=int, default=4096)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    root = Path(__file__).resolve().parent.parent / "cache"

    if args.val_cache is None:
        args.val_cache = root / "val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"

    print("=" * 70)
    print("WYCKOFF RANKER EVALUATION (true N, SG)")
    print("=" * 70)

    model, config = load_model(args.checkpoint, device)

    print(f"\nLoading validation data from {args.val_cache}...")
    with h5py.File(args.val_cache, "r") as f:
        n_total = f["count"].shape[0]
        n_limit = n_total if args.limit is None else min(n_total, args.limit)
        r_vectors = f["r_vector"][:n_limit].astype(np.float32)
        lattice_params = f["lattice_params"][:n_limit].astype(np.float32)
        counts = f["count"][:n_limit].astype(np.int64)
        sgs = f["sg"][:n_limit].astype(np.int64)
        wyckoff_hists = f["wyckoff_hist"][:n_limit].astype(np.float32)
        if "gaussian_descriptors" in f:
            gauss = f["gaussian_descriptors"][:n_limit].astype(np.float32)
            r_vectors = np.concatenate([r_vectors, gauss], axis=1)

    print(f"Total samples: {n_limit}")

    # Enumerate candidates per (N, SG) pair, cache to avoid re-enumeration
    pair_cache = {}
    print(f"\nEnumerating Wyckoff candidates (cached per pair)...")
    pair_keys = set()
    for i in range(n_limit):
        pair_keys.add((int(counts[i]), int(sgs[i])))
    print(f"Unique (N, SG) pairs: {len(pair_keys)}")

    t0 = time.time()
    for key in sorted(pair_keys):
        n_atoms, sg = key
        result = enumerate_wyckoff_candidates(n_atoms, sg,
                                              max_candidates=args.max_candidates,
                                              timeout=args.timeout)
        pair_cache[key] = result
        if result.truncated:
            print(f"  WARNING: ({n_atoms}, {sg}) truncated at {args.max_candidates}")
    print(f"Enumeration done in {time.time()-t0:.1f}s")

    # Evaluate each sample
    all_ranks = []
    all_top1 = []
    all_top5 = []
    all_top10 = []
    all_num_candidates = []
    all_truncated = []
    skipped = 0
    sample_details = []

    show_indices = set()
    if args.n_show > 0:
        step = max(1, n_limit // args.n_show)
        show_indices = set(range(0, n_limit, step))

    print(f"\nScoring {n_limit} samples...")
    progress = tqdm(total=n_limit, desc="Eval", file=sys.stderr, mininterval=10, miniters=50)

    for i in range(n_limit):
        n_atoms = int(counts[i])
        sg = int(sgs[i])
        target = np.rint(wyckoff_hists[i]).astype(np.int32)

        result = pair_cache[(n_atoms, sg)]
        candidates = result.candidates

        # Find true candidate index
        matches = np.flatnonzero(np.all(candidates == target[None, :], axis=1))
        if matches.size == 0:
            # True candidate not in enumerated set (truncated or non-integer)
            skipped += 1
            progress.update(1)
            continue

        target_idx = int(matches[0])

        # Score all candidates
        r_vec = torch.from_numpy(r_vectors[i])
        lat = torch.from_numpy(lattice_params[i])
        scores = score_candidates_batched(
            model, r_vec, lat, n_atoms, sg, candidates,
            device, batch_size=args.score_batch_size,
        )

        # Compute rank of true candidate
        order = torch.argsort(scores, descending=True)
        rank = int((order == target_idx).nonzero(as_tuple=True)[0].item()) + 1
        num_cand = len(scores)

        all_ranks.append(rank)
        all_top1.append(1.0 if rank <= 1 else 0.0)
        all_top5.append(1.0 if rank <= 5 else 0.0)
        all_top10.append(1.0 if rank <= 10 else 0.0)
        all_num_candidates.append(num_cand)
        all_truncated.append(result.truncated)

        if i in show_indices:
            top5_indices = order[:5].numpy()
            top5_scores = scores[order[:5]].numpy()
            top5_cands = candidates[top5_indices]
            sample_details.append({
                "idx": i,
                "count": n_atoms,
                "sg": sg,
                "num_candidates": num_cand,
                "truncated": result.truncated,
                "true_rank": rank,
                "top5_indices": top5_indices.tolist(),
                "top5_scores": top5_scores.tolist(),
                "true_idx": target_idx,
                "true_is_top1": rank == 1,
                "top5_cands": top5_cands.tolist(),
                "true_cand": target.tolist(),
            })

        progress.update(1)

    progress.close()

    all_ranks = np.array(all_ranks)
    all_top1 = np.array(all_top1)
    all_top5 = np.array(all_top5)
    all_top10 = np.array(all_top10)
    all_num_candidates = np.array(all_num_candidates)
    n_evaluated = len(all_ranks)

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    print(f"\nSamples evaluated: {n_evaluated}/{n_limit} (skipped: {skipped})")
    print(f"Top-1 accuracy:  {all_top1.mean():.4f}")
    print(f"Top-5 accuracy:  {all_top5.mean():.4f}")
    print(f"Top-10 accuracy: {all_top10.mean():.4f}")
    print(f"MRR:             {(1.0 / all_ranks).mean():.4f}")
    print(f"Mean rank:       {all_ranks.mean():.2f}")
    print(f"Median rank:     {np.median(all_ranks):.1f}")
    print(f"Mean #candidates: {all_num_candidates.mean():.1f}")
    print(f"Max #candidates:  {all_num_candidates.max()}")
    truncated_count = sum(all_truncated)
    if truncated_count > 0:
        print(f"Truncated pairs:  {truncated_count} samples had truncated candidate sets")

    # Per-pair breakdown
    print(f"\nPer (N, SG) pair breakdown:")
    pair_stats = {}
    for i in range(n_evaluated):
        # We need the pair key — reconstruct from index
        pass  # Skip for now, can add if needed

    # Detailed reports
    if sample_details:
        print(f"\n{'=' * 70}")
        print(f"DETAILED REPORTS ({len(sample_details)} samples)")
        print(f"{'=' * 70}")
        for s in sample_details:
            print(f"\nSample idx={s['idx']}: N={s['count']}, SG={s['sg']}")
            print(f"  Candidates: {s['num_candidates']} (truncated={s['truncated']})")
            print(f"  True candidate rank: {s['true_rank']} (top-1: {s['true_is_top1']})")
            print(f"  Top-5 candidates:")
            for j in range(min(5, len(s["top5_indices"]))):
                is_true = s["top5_indices"][j] == s["true_idx"]
                marker = " <-- TRUE" if is_true else ""
                active = np.flatnonzero(np.array(s["top5_cands"][j]) > 0)
                print(f"    {j+1}. idx={s['top5_indices'][j]:5d}, "
                      f"score={s['top5_scores'][j]:+.4f}, "
                      f"orbits={np.array(s['top5_cands'][j])[active].tolist()}{marker}")
            true_active = np.flatnonzero(np.array(s["true_cand"]) > 0)
            print(f"  True candidate: orbits={np.array(s['true_cand'])[true_active].tolist()}")

    # Save metrics
    output_path = args.checkpoint.parent / "eval_wyckoff_metrics.json"
    summary = {
        "n_evaluated": n_evaluated,
        "n_skipped": skipped,
        "top1": float(all_top1.mean()),
        "top5": float(all_top5.mean()),
        "top10": float(all_top10.mean()),
        "mrr": float((1.0 / all_ranks).mean()),
        "mean_rank": float(all_ranks.mean()),
        "median_rank": float(np.median(all_ranks)),
        "mean_num_candidates": float(all_num_candidates.mean()),
        "max_num_candidates": int(all_num_candidates.max()),
        "truncated_samples": int(truncated_count),
    }
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics to {output_path}")


if __name__ == "__main__":
    main()
