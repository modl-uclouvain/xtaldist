#!/usr/bin/env python3
"""Evaluate standalone NSGModel on validation data.

Loads the best checkpoint, runs the N/SG predictor on all (or a subset of)
validation samples, and reports count top-1/top-3/top-5, MAE,
SG top-1/top-3/top-5, and joint accuracy (both N and SG correct).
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

from train_n_sg import NSGModel


def load_model(checkpoint_path, device):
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
    print(f"Loaded checkpoint: epoch={ckpt.get('epoch', '?')}, "
          f"best_val_loss={ckpt.get('best_val_loss', '?')}")
    print(f"Model config: comp_dim={model.comp_dim}, gauss_dim={model.gauss_dim}, "
          f"max_atoms={model.max_atoms}")
    return model, config


def top_k_accuracy(logits, targets, k):
    k = min(k, logits.shape[1])
    predictions = logits.topk(k, dim=1).indices
    return predictions.eq(targets.unsqueeze(1)).any(dim=1).float().mean().item()


def main():
    parser = argparse.ArgumentParser(description="Evaluate standalone NSGModel")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to NSGModel checkpoint")
    parser.add_argument("--val_cache", type=Path, default=None,
                        help="Validation H5 cache (auto-detected if None)")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only first N samples")
    parser.add_argument("--n_show", type=int, default=10,
                        help="Number of detailed per-sample reports to print")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None,
                        help="Metrics JSON path (default: <checkpoint dir>/eval_n_sg_metrics.json)")
    args = parser.parse_args()

    device = torch.device(args.device)
    root = Path(__file__).resolve().parent.parent / "cache"

    if args.val_cache is None:
        args.val_cache = root / "val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"

    print("=" * 70)
    print("N/SG MODEL EVALUATION")
    print("=" * 70)

    model, config = load_model(args.checkpoint, device)
    k = config.get("k", 200)
    k_lat = config.get("k_lat", 200)
    max_atoms = config.get("max_atoms", 20)
    comp_dim = config.get("comp_dim", 832)

    print(f"\nLoading validation data from {args.val_cache}...")
    with h5py.File(args.val_cache, "r") as f:
        n_total = f["count"].shape[0]
        n_limit = n_total if args.limit is None else min(n_total, args.limit)
        r_vectors = f["r_vector"][:n_limit].astype(np.float32)
        lattice_params = f["lattice_params"][:n_limit].astype(np.float32)
        counts = f["count"][:n_limit].astype(np.int64)
        sgs = f["sg"][:n_limit].astype(np.int64)
        if "gaussian_descriptors" in f:
            gauss = f["gaussian_descriptors"][:n_limit].astype(np.float32)
            r_vectors = np.concatenate([r_vectors, gauss], axis=1)

    print(f"Total samples: {n_limit}")

    # Run evaluation in batches
    all_count_logits = []
    all_sg_logits = []
    all_count_pred = []
    all_sg_pred = []

    print(f"\nEvaluating {n_limit} samples in batches of {args.batch_size}...")
    progress = tqdm(total=n_limit, desc="Eval", file=sys.stderr, mininterval=10, miniters=50)

    for start in range(0, n_limit, args.batch_size):
        end = min(start + args.batch_size, n_limit)
        r_batch = torch.from_numpy(r_vectors[start:end]).to(device)
        lat_batch = torch.from_numpy(lattice_params[start:end]).to(device)

        with torch.no_grad():
            outputs = model(r_batch, lat_batch)

        all_count_logits.append(outputs["logits_count"].cpu())
        all_sg_logits.append(outputs["logits_sg"].cpu())
        all_count_pred.append(outputs["logits_count"].argmax(dim=1).cpu())
        all_sg_pred.append(outputs["logits_sg"].argmax(dim=1).cpu())
        progress.update(end - start)

    progress.close()

    count_logits = torch.cat(all_count_logits, dim=0)
    sg_logits = torch.cat(all_sg_logits, dim=0)
    count_pred = torch.cat(all_count_pred, dim=0)
    sg_pred = torch.cat(all_sg_pred, dim=0)

    count_true = torch.from_numpy(counts - 1)
    sg_true = torch.from_numpy(sgs - 1)

    # Compute metrics
    count_top1 = (count_pred == count_true).float().mean().item()
    count_top3 = top_k_accuracy(count_logits, count_true, 3)
    count_top5 = top_k_accuracy(count_logits, count_true, 5)
    count_mae = (count_pred.float() - count_true.float()).abs().mean().item()

    sg_top1 = (sg_pred == sg_true).float().mean().item()
    sg_top3 = top_k_accuracy(sg_logits, sg_true, 3)
    sg_top5 = top_k_accuracy(sg_logits, sg_true, 5)

    joint_top1 = ((count_pred == count_true) & (sg_pred == sg_true)).float().mean().item()

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    print(f"\nSamples evaluated: {n_limit}")
    print(f"\nAtom Count (N):")
    print(f"  Top-1 accuracy:  {count_top1:.4f}")
    print(f"  Top-3 accuracy:  {count_top3:.4f}")
    print(f"  Top-5 accuracy:  {count_top5:.4f}")
    print(f"  MAE:             {count_mae:.4f}")
    print(f"\nSpace Group (SG):")
    print(f"  Top-1 accuracy:  {sg_top1:.4f}")
    print(f"  Top-3 accuracy:  {sg_top3:.4f}")
    print(f"  Top-5 accuracy:  {sg_top5:.4f}")
    print(f"\nJoint (N & SG both correct):")
    print(f"  Top-1 accuracy:  {joint_top1:.4f}")

    # Detailed per-sample reports
    if args.n_show > 0:
        step = max(1, n_limit // args.n_show)
        show_indices = list(range(0, n_limit, step))[:args.n_show]

        print(f"\n{'=' * 70}")
        print(f"DETAILED REPORTS ({len(show_indices)} samples)")
        print(f"{'=' * 70}")

        for i in show_indices:
            true_n = int(counts[i])
            true_sg = int(sgs[i])
            pred_n = int(count_pred[i].item()) + 1
            pred_sg = int(sg_pred[i].item()) + 1

            n_top3 = count_logits[i].topk(3).indices.tolist()
            sg_top3 = sg_logits[i].topk(3).indices.tolist()
            n_probs = torch.softmax(count_logits[i], dim=0)
            sg_probs = torch.softmax(sg_logits[i], dim=0)

            n_ok = "OK" if pred_n == true_n else "DIFF"
            sg_ok = "OK" if pred_sg == true_sg else "DIFF"

            print(f"\nSample idx={i}:")
            print(f"  Atom count:")
            print(f"    True:      {true_n}")
            print(f"    Predicted: {pred_n} [{n_ok}]")
            print(f"    Top-3:     {[(idx+1, f'{n_probs[idx]:.3f}') for idx in n_top3]}")
            print(f"  Space group:")
            print(f"    True:      {true_sg}")
            print(f"    Predicted: {pred_sg} [{sg_ok}]")
            print(f"    Top-3:     {[(idx+1, f'{sg_probs[idx]:.3f}') for idx in sg_top3]}")

    # Save metrics
    output_path = args.output or args.checkpoint.parent / "eval_n_sg_metrics.json"
    summary = {
        "n_samples": n_limit,
        "count_top1": count_top1,
        "count_top3": count_top3,
        "count_top5": count_top5,
        "count_mae": count_mae,
        "sg_top1": sg_top1,
        "sg_top3": sg_top3,
        "sg_top5": sg_top5,
        "joint_top1": joint_top1,
    }
    # Rows whose cell was not recovered from AMD_lat carry NaN lattice params; the model
    # cannot predict for them. Report the metrics on the remaining rows as well.
    ok = torch.from_numpy(np.isfinite(lattice_params).all(axis=1))
    summary["n_lattice_not_recovered"] = int((~ok).sum())
    summary["lattice_recovered"] = {
        "n_samples": int(ok.sum()),
        "count_top1": (count_pred[ok] == count_true[ok]).float().mean().item(),
        "count_top3": top_k_accuracy(count_logits[ok], count_true[ok], 3),
        "count_top5": top_k_accuracy(count_logits[ok], count_true[ok], 5),
        "sg_top1": (sg_pred[ok] == sg_true[ok]).float().mean().item(),
        "sg_top3": top_k_accuracy(sg_logits[ok], sg_true[ok], 3),
        "sg_top5": top_k_accuracy(sg_logits[ok], sg_true[ok], 5),
        "joint_top1": ((count_pred[ok] == count_true[ok]) & (sg_pred[ok] == sg_true[ok])).float().mean().item(),
    }
    print(f"\nRows with cell not recovered from AMD_lat: {summary['n_lattice_not_recovered']}")
    print(f"Metrics on the {int(ok.sum())} recovered rows: {summary['lattice_recovered']}")
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics to {output_path}")


if __name__ == "__main__":
    main()
