#!/usr/bin/env python3
"""Inference for Wyckoff candidate ranking from R vector + (N, SG) hypotheses.

Given an R vector (AMD + composition + lattice + Gaussian descriptors) and a
list of (atom_count, space_group) hypotheses (e.g. top-k from the n_sg model),
enumerate all Wyckoff candidates for each hypothesis, score them in GPU batches,
and return the top-k ranked candidates per hypothesis.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import h5py
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional

from wyckoff_enumerator import enumerate_wyckoff_candidates
from wyckoff_ranker import WyckoffRanker


def load_model(checkpoint_path: str, device: torch.device) -> WyckoffRanker:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    model = WyckoffRanker(
        seq_len=config.get("k", 200),
        k_lat=config.get("k_lat", 200),
        comp_dim=config.get("comp_dim", 832),
        gauss_dim=config.get("gauss_dim", 0),
        max_atoms=config.get("max_atoms", 20),
        dropout=config.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def score_candidates_batched(
    model: WyckoffRanker,
    r_vector: torch.Tensor,
    lattice_params: torch.Tensor,
    atom_count: int,
    space_group: int,
    candidates: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Score all candidates in GPU batches. Returns scores tensor of shape (num_candidates,)."""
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


def rank_wyckoff_for_hypothesis(
    model: WyckoffRanker,
    r_vector: torch.Tensor,
    lattice_params: torch.Tensor,
    atom_count: int,
    space_group: int,
    device: torch.device,
    max_candidates: int = 50000,
    timeout: float = 30.0,
    top_k: int = 10,
    batch_size: int = 4096,
) -> Dict:
    """Enumerate and rank Wyckoff candidates for a single (N, SG) hypothesis."""
    result = enumerate_wyckoff_candidates(
        atom_count, space_group,
        max_candidates=max_candidates, timeout=timeout,
    )
    candidates = result.candidates
    num_cand = candidates.shape[0]

    scores = score_candidates_batched(
        model, r_vector, lattice_params,
        atom_count, space_group, candidates,
        device, batch_size=batch_size,
    )

    probabilities = torch.softmax(scores, dim=0)
    order = torch.argsort(scores, descending=True)

    if top_k is not None and top_k < num_cand:
        order = order[:top_k]

    return {
        "atom_count": atom_count,
        "space_group": space_group,
        "num_candidates": num_cand,
        "truncated": result.truncated,
        "top_indices": order.numpy(),
        "top_candidates": candidates[order.numpy()],
        "top_scores": scores[order].numpy(),
        "top_probabilities": probabilities[order].numpy(),
    }


def rank_wyckoff_multi_hypothesis(
    model: WyckoffRanker,
    r_vector: torch.Tensor,
    lattice_params: torch.Tensor,
    hypotheses: List[Tuple[int, int]],
    device: torch.device,
    max_candidates: int = 50000,
    timeout: float = 30.0,
    top_k: int = 10,
    batch_size: int = 4096,
) -> List[Dict]:
    """Rank Wyckoff candidates for multiple (N, SG) hypotheses.

    Returns a list of results, one per hypothesis, sorted by the best
    candidate score across all hypotheses (descending).
    """
    results = []
    for atom_count, space_group in hypotheses:
        result = rank_wyckoff_for_hypothesis(
            model, r_vector, lattice_params,
            atom_count, space_group,
            device, max_candidates, timeout, top_k, batch_size,
        )
        results.append(result)

    results.sort(key=lambda r: r["top_scores"][0] if len(r["top_scores"]) > 0 else -np.inf, reverse=True)
    return results


def load_sample_from_cache(
    cache_path: str, sample_index: int,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Load a single sample's R vector, lattice params, count, and SG from an H5 cache."""
    with h5py.File(cache_path, "r") as f:
        r_vector = torch.from_numpy(
            np.asarray(f["r_vector"][sample_index], dtype=np.float32)
        )
        lattice_params = torch.from_numpy(
            np.asarray(f["lattice_params"][sample_index], dtype=np.float32)
        )
        if "gaussian_descriptors" in f:
            gauss = np.asarray(f["gaussian_descriptors"][sample_index], dtype=np.float32)
            r_vector = torch.from_numpy(np.concatenate([r_vector.numpy(), gauss]))
        count = int(f["count"][sample_index])
        sg = int(f["sg"][sample_index])
    return r_vector, lattice_params, count, sg


def main():
    parser = argparse.ArgumentParser(description="Wyckoff inference from R + (N, SG) hypotheses")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained WyckoffRanker checkpoint")
    parser.add_argument("--cache", type=str, default=None,
                        help="H5 cache file to load a sample from (for testing)")
    parser.add_argument("--sample_index", type=int, default=0,
                        help="Sample index in the cache file")
    parser.add_argument("--r_vector", type=str, default=None,
                        help="Numpy file containing R vector (if not using cache)")
    parser.add_argument("--lattice_params", type=str, default=None,
                        help="Numpy file containing lattice params (if not using cache)")
    parser.add_argument("--hypotheses", type=str, default=None,
                        help="Comma-separated list of N:SG pairs, e.g. '8:63,4:123,12:12'")
    parser.add_argument("--top_k", type=int, default=10,
                        help="Number of top candidates to return per hypothesis")
    parser.add_argument("--max_candidates", type=int, default=50000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--k_lat", type=int, default=200)
    parser.add_argument("--comp_dim", type=int, default=832)
    parser.add_argument("--gauss_dim", type=int, default=0)
    parser.add_argument("--max_atoms", type=int, default=20)
    parser.add_argument("--output", type=str, default=None,
                        help="Save results as .npz file")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)

    if args.cache is not None:
        r_vector, lattice_params, true_count, true_sg = load_sample_from_cache(
            args.cache, args.sample_index
        )
        print(f"Loaded sample {args.sample_index} from {args.cache}")
        print(f"  True N={true_count}, SG={true_sg}")
    elif args.r_vector is not None and args.lattice_params is not None:
        r_vector = torch.from_numpy(np.load(args.r_vector))
        lattice_params = torch.from_numpy(np.load(args.lattice_params))
        true_count, true_sg = None, None
    else:
        parser.error("Must provide --cache or (--r_vector and --lattice_params)")

    if args.hypotheses is not None:
        hypotheses = []
        for pair_str in args.hypotheses.split(","):
            n_str, sg_str = pair_str.strip().split(":")
            hypotheses.append((int(n_str), int(sg_str)))
    elif true_count is not None:
        hypotheses = [(true_count, true_sg)]
        print(f"  Using true (N, SG) as single hypothesis")
    else:
        parser.error("Must provide --hypotheses or --cache (to infer true N, SG)")

    print(f"  Hypotheses: {hypotheses}")
    print(f"  Top-K per hypothesis: {args.top_k}")
    print()

    results = rank_wyckoff_multi_hypothesis(
        model, r_vector, lattice_params, hypotheses,
        device, args.max_candidates, args.timeout, args.top_k, args.batch_size,
    )

    for rank, result in enumerate(results):
        print(f"Hypothesis #{rank + 1}: N={result['atom_count']}, SG={result['space_group']}")
        print(f"  Total candidates: {result['num_candidates']} (truncated={result['truncated']})")
        print(f"  Top-{args.top_k} candidates:")
        for i in range(min(args.top_k, len(result["top_scores"]))):
            cand = result["top_candidates"][i]
            score = result["top_scores"][i]
            prob = result["top_probabilities"][i]
            active = np.flatnonzero(cand > 0)
            print(f"    {i + 1:3d}. score={score:+.4f}  prob={prob:.6f}  "
                  f"orbit_counts={cand[active].tolist()}  positions={active.tolist()}")
        print()

    if true_count is not None:
        best = results[0]
        correct = (best["atom_count"] == true_count and best["space_group"] == true_sg)
        print(f"Best hypothesis matches true (N, SG): {correct}")

    if args.output is not None:
        save_dict = {}
        for i, result in enumerate(results):
            prefix = f"h{i}"
            save_dict[f"{prefix}_N"] = result["atom_count"]
            save_dict[f"{prefix}_SG"] = result["space_group"]
            save_dict[f"{prefix}_num_candidates"] = result["num_candidates"]
            save_dict[f"{prefix}_top_candidates"] = result["top_candidates"]
            save_dict[f"{prefix}_top_scores"] = result["top_scores"]
            save_dict[f"{prefix}_top_probabilities"] = result["top_probabilities"]
        np.savez(args.output, **save_dict)
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
