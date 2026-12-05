#!/usr/bin/env python3
"""Train a Wyckoff candidate ranker with true atom count and space group."""

import sys as _sys
import sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))

import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from wyckoff_enumerator import enumerate_wyckoff_candidates, validate_candidates
from wyckoff_ranker import WyckoffRanker


def _neg_cache_path(cache_dir, cache_path, max_atoms, max_candidates, timeout, k_max):
    mc = "none" if max_candidates is None else str(max_candidates)
    to = "none" if timeout is None else f"{timeout:.1f}"
    dataset_name = Path(cache_path).stem
    return Path(cache_dir) / f"wyckoff_neg_{dataset_name}_ma{max_atoms}_mc{mc}_to{to}_km{k_max}.pkl"


def _build_or_load_negative_cache(cache_path, cache_dir, max_atoms, max_candidates, timeout, k_max, seed, limit):
    neg_path = _neg_cache_path(cache_dir, cache_path, max_atoms, max_candidates, timeout, k_max)
    if neg_path.exists():
        print(f"[wyckoff] Loading negative-sampling cache from {neg_path}")
        t0 = time.time()
        with open(neg_path, "rb") as fh:
            data = pickle.load(fh)
        print(f"[wyckoff] Loaded cache in {time.time()-t0:.1f}s "
              f"({len(data['pair_keys'])} pairs, {len(data['sample_pair_id'])} samples)")
        return data

    print(f"[wyckoff] Building negative-sampling cache (this is a one-time operation)...")
    rng = np.random.default_rng(seed)
    with h5py.File(cache_path, "r") as handle:
        n = handle["count"].shape[0]
        n_limit = n if limit is None else min(n, limit)
        counts = np.asarray(handle["count"][:n_limit], dtype=np.int64)
        sgs = np.asarray(handle["sg"][:n_limit], dtype=np.int64)
        histograms = np.asarray(handle["wyckoff_hist"][:n_limit], dtype=np.float32)

    pair_keys = sorted(set(zip(counts.tolist(), sgs.tolist())))
    print(f"[wyckoff] Enumerating {len(pair_keys)} (N, SG) pairs...")
    pair_candidates = {}
    t_enum = time.time()
    for i, key in enumerate(pair_keys):
        result = enumerate_wyckoff_candidates(
            key[0], key[1], max_candidates=max_candidates, timeout=timeout
        )
        if not validate_candidates(result):
            raise ValueError(f"Invalid enumeration for N={key[0]}, SG={key[1]}")
        pair_candidates[key] = result.candidates.astype(np.int16)
        if (i + 1) % 100 == 0 or i == 0:
            print(f"[wyckoff]   {i+1}/{len(pair_keys)} pairs ({time.time()-t_enum:.1f}s)", flush=True)
    print(f"[wyckoff] Enumeration done in {time.time()-t_enum:.1f}s")

    pair_id_map = {key: idx for idx, key in enumerate(pair_keys)}
    pair_neg_pools = {}
    for key, candidates in pair_candidates.items():
        num_cand = candidates.shape[0]
        if num_cand <= k_max + 1:
            neg_indices = np.arange(num_cand, dtype=np.int32)
        else:
            neg_indices = rng.choice(num_cand, size=min(k_max * 4, num_cand), replace=False).astype(np.int32)
        pair_neg_pools[key] = neg_indices

    print(f"[wyckoff] Matching samples and building negative pools...")
    t0 = time.time()
    sample_pair_id = []
    sample_target_idx = []
    sample_neg_pool = []
    skipped_noninteger = 0
    skipped_nomatch = 0
    added_candidates = {}
    for index in range(n_limit):
        key = (int(counts[index]), int(sgs[index]))
        target = np.rint(histograms[index]).astype(np.int32)
        if not np.allclose(target, histograms[index], atol=1e-4):
            skipped_noninteger += 1
            continue
        candidates = pair_candidates[key]
        matches = np.flatnonzero(np.all(candidates == target[None, :], axis=1))
        if matches.size == 0:
            new_idx = candidates.shape[0]
            pair_candidates[key] = np.vstack([candidates, target.astype(np.int16)])
            added_candidates[key] = added_candidates.get(key, 0) + 1
            target_idx = new_idx
        else:
            target_idx = int(matches[0])
        neg_pool = pair_neg_pools[key]
        neg_pool = neg_pool[neg_pool != target_idx]
        if len(neg_pool) > k_max:
            neg_pool = neg_pool[:k_max]
        if len(neg_pool) < k_max:
            pad = np.full(k_max - len(neg_pool), -1, dtype=np.int32)
            neg_pool = np.concatenate([neg_pool, pad])
        updated_candidates = pair_candidates[key]
        target_cand = updated_candidates[target_idx]
        num_valid = int(np.sum(neg_pool >= 0))
        if num_valid > 0:
            valid_neg_indices = neg_pool[:num_valid]
            neg_cands = updated_candidates[valid_neg_indices]
            hamming = np.sum(neg_cands != target_cand[None, :], axis=1).astype(np.float32)
            sort_order = np.argsort(-hamming)
            neg_pool[:num_valid] = valid_neg_indices[sort_order]
        sample_pair_id.append(pair_id_map[key])
        sample_target_idx.append(target_idx)
        sample_neg_pool.append(neg_pool)
    total_skipped = skipped_noninteger + skipped_nomatch
    added_total = sum(added_candidates.values())
    print(f"[wyckoff] Matched {len(sample_pair_id)}/{n_limit} samples "
          f"(skipped {total_skipped}: {skipped_noninteger} non-integer, {skipped_nomatch} no-match) "
          f"in {time.time()-t0:.1f}s")
    if added_total > 0:
        print(f"[wyckoff] Added {added_total} missing true candidates across "
              f"{len(added_candidates)} pairs")

    data = {
        "pair_keys": pair_keys,
        "pair_candidates": pair_candidates,
        "pair_neg_pools": pair_neg_pools,
        "sample_pair_id": np.asarray(sample_pair_id, dtype=np.int32),
        "sample_target_idx": np.asarray(sample_target_idx, dtype=np.int32),
        "sample_neg_pool": np.asarray(sample_neg_pool, dtype=np.int32),
        "k_max": k_max,
    }
    neg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(neg_path, "wb") as fh:
        pickle.dump(data, fh)
    print(f"[wyckoff] Saved negative-sampling cache to {neg_path}")
    return data


class WyckoffNegativeSamplingDataset(Dataset):
    def __init__(self, cache_path, k=200, k_lat=200, max_atoms=20, comp_dim=832,
                 max_candidates=50000, timeout=30, limit=None,
                 wyckoff_cache_dir=None, k_max=256, k_negatives=16, seed=42):
        self.cache_path = Path(cache_path)
        self.k = k
        self.k_lat = k_lat
        self.max_atoms = max_atoms
        self._file = None
        self.k_max = k_max
        self.k_negatives = k_negatives

        neg_data = _build_or_load_negative_cache(
            cache_path, wyckoff_cache_dir, max_atoms, max_candidates, timeout,
            k_max, seed, limit,
        )
        self.pair_keys = neg_data["pair_keys"]
        self.pair_candidates = neg_data["pair_candidates"]
        self.sample_pair_id = neg_data["sample_pair_id"]
        self.sample_target_idx = neg_data["sample_target_idx"]
        self.sample_neg_pool = neg_data["sample_neg_pool"]

        with h5py.File(self.cache_path, "r") as handle:
            r_dim = handle["r_vector"].shape[1]
            expected_min = 2 * k + k_lat + 2
            if r_dim < expected_min:
                raise ValueError(f"r_vector width {r_dim} is too small for k={k}, k_lat={k_lat}")
            if "gaussian_descriptors" in handle:
                self.gauss_dim = handle["gaussian_descriptors"].shape[1]
                self.comp_dim = r_dim - expected_min
                self.has_separate_gaussian = True
            else:
                excess = r_dim - expected_min
                if excess > comp_dim:
                    self.comp_dim = comp_dim
                    self.gauss_dim = excess - comp_dim
                else:
                    self.comp_dim = excess
                    self.gauss_dim = 0
                self.has_separate_gaussian = False
            self.r_dim = r_dim
            self.total_samples = handle["count"].shape[0]
            # sample arrays are indexed by cache row; drop rows whose cell could not be
            # recovered from AMD_lat (lattice_params NaN)
            finite = np.isfinite(handle["lattice_params"][:len(self.sample_pair_id)]).all(axis=1)
            self.indices = np.flatnonzero(finite).astype(np.int64)
            self.skipped_samples = self.total_samples - len(self.indices)

        if len(self.sample_pair_id) == 0:
            raise ValueError(f"No valid samples in {self.cache_path}")

    def set_k_negatives(self, k):
        self.k_negatives = min(k, self.k_max)

    def _get_file(self):
        if self._file is None:
            self._file = h5py.File(self.cache_path, "r")
        return self._file

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = int(self.indices[index])
        handle = self._get_file()
        pair_id = int(self.sample_pair_id[source_index])
        target_idx = int(self.sample_target_idx[source_index])
        neg_pool = self.sample_neg_pool[source_index]
        pair_key = self.pair_keys[pair_id]
        candidates_arr = self.pair_candidates[pair_key].astype(np.float32)
        true_cand = candidates_arr[target_idx]
        k = self.k_negatives
        valid_neg = neg_pool[:k]
        valid_neg = valid_neg[valid_neg >= 0]
        neg_cands = candidates_arr[valid_neg]
        all_cands = np.concatenate([true_cand[None, :], neg_cands], axis=0)
        count = int(handle["count"][source_index])
        sg = int(handle["sg"][source_index])
        r_vector = np.asarray(handle["r_vector"][source_index], dtype=np.float32)
        if self.has_separate_gaussian:
            gauss = np.asarray(handle["gaussian_descriptors"][source_index], dtype=np.float32)
            r_vector = np.concatenate([r_vector, gauss])
        return {
            "r_vector": torch.from_numpy(r_vector),
            "lattice_params": torch.from_numpy(np.asarray(handle["lattice_params"][source_index], dtype=np.float32)),
            "count": torch.tensor(count - 1, dtype=torch.long),
            "sg": torch.tensor(sg - 1, dtype=torch.long),
            "candidates": torch.from_numpy(all_cands),
            "target_position": torch.tensor(0, dtype=torch.long),
        }

    def __del__(self):
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass


def collate_negatives(batch):
    max_n = max(item["candidates"].shape[0] for item in batch)
    batch_size = len(batch)
    candidates = torch.zeros(batch_size, max_n, 27, dtype=torch.float32)
    candidate_mask = torch.zeros(batch_size, max_n, dtype=torch.bool)
    for row, item in enumerate(batch):
        nc = item["candidates"].shape[0]
        candidates[row, :nc] = item["candidates"]
        candidate_mask[row, :nc] = True
    return {
        "r_vector": torch.stack([item["r_vector"] for item in batch]),
        "lattice_params": torch.stack([item["lattice_params"] for item in batch]),
        "count": torch.stack([item["count"] for item in batch]),
        "sg": torch.stack([item["sg"] for item in batch]),
        "candidates": candidates,
        "candidate_mask": candidate_mask,
        "target_position": torch.stack([item["target_position"] for item in batch]),
    }


def negative_sampling_loss(scores, candidate_mask, target_position):
    masked_scores = scores.masked_fill(~candidate_mask, float("-inf"))
    return F.cross_entropy(masked_scores, target_position)


def rank_metrics(scores, candidate_mask, target_position):
    masked_scores = scores.masked_fill(~candidate_mask, float("-inf"))
    order = masked_scores.argsort(dim=1, descending=True)
    ranks = (order == target_position.unsqueeze(1)).nonzero(as_tuple=False)[:, 1] + 1
    return {
        "top1": float((ranks <= 1).float().mean().item()),
        "top3": float((ranks <= 3).float().mean().item()),
        "top5": float((ranks <= 5).float().mean().item()),
        "top10": float((ranks <= 10).float().mean().item()),
        "mrr": float((1.0 / ranks.float()).mean().item()),
        "mean_rank": float(ranks.float().mean().item()),
        "median_rank": float(ranks.float().median().item()),
    }


def run_epoch(model, loader, optimizer, scaler, device, train, amp_enabled):
    model.train(train)
    sums = {}
    total_loss = 0.0
    total_samples = 0
    progress = tqdm(loader, desc="Train" if train else "Val", leave=False,
                    file=sys.stderr, mininterval=10, miniters=50)
    for batch in progress:
        r_vector = batch["r_vector"].to(device, non_blocking=True)
        lattice_params = batch["lattice_params"].to(device, non_blocking=True)
        count = batch["count"].to(device, non_blocking=True)
        sg = batch["sg"].to(device, non_blocking=True)
        candidates = batch["candidates"].to(device, non_blocking=True)
        candidate_mask = batch["candidate_mask"].to(device, non_blocking=True)
        target_position = batch["target_position"].to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            scores = model(r_vector, lattice_params, count, sg, candidates)
            loss = negative_sampling_loss(scores, candidate_mask, target_position)
        if torch.isnan(loss) or torch.isinf(loss):
            if train:
                optimizer.zero_grad(set_to_none=True)
            continue
        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        batch_size = r_vector.shape[0]
        metrics = rank_metrics(scores.detach(), candidate_mask, target_position)
        total_loss += float(loss.detach().float().item()) * batch_size
        total_samples += batch_size
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + value * batch_size
        progress.set_postfix({"loss": f"{loss.item():.4f}", "top1": f"{metrics['top1']:.3f}"})
    return {"loss": total_loss / max(1, total_samples), **{key: value / max(1, total_samples) for key, value in sums.items()}}


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_loss, history, config):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "history": history,
        "config": config,
    }, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Wyckoff candidate ranker with negative sampling")
    root = Path(__file__).parent.parent / "cache"
    parser.add_argument("--train_cache", type=Path, default=root / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--val_cache", type=Path, default=root / "val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--test_cache", type=Path, default=root / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--save_dir", type=Path, default=Path(__file__).parent.parent / "checkpoints_wyckoff_ranker")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--k_lat", type=int, default=200)
    parser.add_argument("--max_atoms", type=int, default=20)
    parser.add_argument("--comp_dim", type=int, default=832, help="Composition descriptor dimension (832 for mattervial)")
    parser.add_argument("--max_candidates", type=int, default=50000)
    parser.add_argument("--enumeration_timeout", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="xtaldist-inv",
                        help="Weights & Biases project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Weights & Biases run name (default: auto-generated)")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--wyckoff_cache_dir", type=Path, default=root,
                        help="Directory to cache Wyckoff negative-sampling results")
    parser.add_argument("--k_max", type=int, default=256,
                        help="Maximum number of negative candidates to cache per sample")
    parser.add_argument("--k_negatives_start", type=int, default=16,
                        help="Starting number of negative candidates per sample")
    parser.add_argument("--k_negatives_schedule", type=int, default=5,
                        help="Double K_negatives every N epochs until k_max")
    parser.add_argument("--early_stop_patience", type=int, default=None,
                        help="stop when the validation loss has not improved for this many epochs (best_model.pt is "
                             "kept); default: run all --epochs (v6 MP-20 stream, reports/v6/STATUS_mp20.md)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Path to checkpoint to resume from")
    return parser.parse_args()


def build_loader(dataset, batch_size, workers, shuffle, pin_memory):
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": pin_memory,
        "collate_fn": collate_negatives,
    }
    if workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
    return DataLoader(**kwargs)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and not args.no_amp
    args.save_dir.mkdir(parents=True, exist_ok=True)
    dataset_args = dict(
        k=args.k, k_lat=args.k_lat, max_atoms=args.max_atoms, comp_dim=args.comp_dim,
        max_candidates=args.max_candidates, timeout=args.enumeration_timeout, limit=args.limit,
        wyckoff_cache_dir=args.wyckoff_cache_dir, k_max=args.k_max,
        k_negatives=args.k_negatives_start, seed=args.seed,
    )
    train_dataset = WyckoffNegativeSamplingDataset(args.train_cache, **dataset_args)
    val_dataset = WyckoffNegativeSamplingDataset(args.val_cache, **dataset_args)
    test_dataset = WyckoffNegativeSamplingDataset(args.test_cache, **dataset_args)
    if not (train_dataset.comp_dim == val_dataset.comp_dim == test_dataset.comp_dim):
        raise ValueError("Composition descriptor dimensions differ across splits")
    if not (train_dataset.gauss_dim == val_dataset.gauss_dim == test_dataset.gauss_dim):
        raise ValueError("Gaussian descriptor dimensions differ across splits")
    model = WyckoffRanker(
        seq_len=args.k,
        k_lat=args.k_lat,
        comp_dim=train_dataset.comp_dim,
        gauss_dim=train_dataset.gauss_dim,
        max_atoms=args.max_atoms,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "device": str(device),
        "amp_enabled": amp_enabled,
        "comp_dim": train_dataset.comp_dim,
        "gauss_dim": train_dataset.gauss_dim,
        "r_dim": train_dataset.r_dim,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        "train_skipped_samples": train_dataset.skipped_samples,
        "val_skipped_samples": val_dataset.skipped_samples,
        "test_skipped_samples": test_dataset.skipped_samples,
    })
    with open(args.save_dir / "config.json", "w") as handle:
        json.dump(config, handle, indent=2)
    history = []
    best_val_loss = float("inf")
    best_path = args.save_dir / "best_model.pt"
    start_epoch = 1

    if args.resume is not None and args.resume.exists():
        print(f"[wyckoff] Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        history = ckpt.get("history", [])
        print(f"[wyckoff] Resumed at epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    use_wandb = wandb is not None and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"wyckoff_{args.save_dir.name}",
            config=config,
            dir=str(args.save_dir),
        )
    def k_at(ep):
        return min(args.k_negatives_start * (2 ** ((ep - 1) // args.k_negatives_schedule)), args.k_max)

    k_loaders = None
    bad_epochs = 0  # epochs since the last validation improvement (early stopping, --early_stop_patience)
    if history:
        last_best = max((i for i, r in enumerate(history) if r["val"]["loss"] <= best_val_loss + 1e-12), default=-1)
        bad_epochs = len(history) - 1 - last_best
    stop_reason = "epoch_cap"
    for epoch in range(start_epoch, args.epochs + 1):
        k_current = k_at(epoch)
        if k_current != k_loaders:
            # Persistent workers hold their own copy of the dataset, so K is set before the
            # loaders (and their workers) are created; rebuilt whenever K changes.
            train_dataset.set_k_negatives(k_current)
            val_dataset.set_k_negatives(k_current)
            train_loader = build_loader(train_dataset, args.batch_size, args.workers, True, device.type == "cuda")
            val_loader = build_loader(val_dataset, args.batch_size, args.workers, False, device.type == "cuda")
            if epoch > 1 and k_at(epoch - 1) != k_current:
                # Losses at different K are not comparable: restart best-model and plateau tracking.
                best_val_loss = float("inf")
                bad_epochs = 0
                scheduler.best = scheduler.mode_worse
                scheduler.num_bad_epochs = 0
            k_loaders = k_current
        print(f"Epoch {epoch}: K_negatives={k_current}")
        train_metrics = run_epoch(model, train_loader, optimizer, scaler, device, True, amp_enabled)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, optimizer, scaler, device, False, amp_enabled)
        scheduler.step(val_metrics["loss"])
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        print(
            f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}, "
            f"val loss={val_metrics['loss']:.4f}, val top1={val_metrics['top1']:.3f}, "
            f"val top5={val_metrics['top5']:.3f}, val MRR={val_metrics['mrr']:.3f}"
        )
        if use_wandb:
            wandb.log({
                "epoch": epoch,
                "k_negatives": k_current,
                "train/loss": train_metrics["loss"],
                "train/top1": train_metrics["top1"],
                "train/top5": train_metrics["top5"],
                "train/mrr": train_metrics["mrr"],
                "val/loss": val_metrics["loss"],
                "val/top1": val_metrics["top1"],
                "val/top5": val_metrics["top5"],
                "val/mrr": val_metrics["mrr"],
                "lr": optimizer.param_groups[0]["lr"],
            })
        if val_metrics["loss"] < best_val_loss:
            bad_epochs = -1
            best_val_loss = val_metrics["loss"]
            save_checkpoint(best_path, model, optimizer, scheduler, scaler, epoch, best_val_loss, history, config)
        if epoch % 5 == 0:
            save_checkpoint(args.save_dir / f"checkpoint_epoch_{epoch}.pt", model, optimizer, scheduler, scaler, epoch, best_val_loss, history, config)
        with open(args.save_dir / "training_history.json", "w") as handle:
            json.dump(history, handle, indent=2)
        last_path = args.save_dir / "last.pt"
        tmp = args.save_dir / "last.pt.tmp"
        save_checkpoint(tmp, model, optimizer, scheduler, scaler, epoch, best_val_loss, history, config)
        tmp.replace(last_path)
        bad_epochs += 1
        if args.early_stop_patience and bad_epochs >= args.early_stop_patience and k_current == args.k_max:
            stop_reason = "early_stop"
            print(f"[wyckoff] early stop at epoch {epoch}: no validation improvement for {bad_epochs} epochs", flush=True)
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if args.early_stop_patience:
        with open(args.save_dir / "stop.json", "w") as handle:
            json.dump({"stop_reason": stop_reason, "last_epoch": history[-1]["epoch"] if history else None,
                       "best_epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
                       "early_stop_patience": args.early_stop_patience, "epoch_cap": args.epochs}, handle, indent=2)
        print(f"[wyckoff] stop: {stop_reason}, best epoch {checkpoint['epoch']}", flush=True)
    test_dataset.set_k_negatives(k_at(args.epochs))
    test_loader = build_loader(test_dataset, args.batch_size, args.workers, False, device.type == "cuda")
    with torch.no_grad():
        test_metrics = run_epoch(model, test_loader, optimizer, scaler, device, False, amp_enabled)
    print(
        f"Test: loss={test_metrics['loss']:.4f}, top1={test_metrics['top1']:.3f}, "
        f"top5={test_metrics['top5']:.3f}, MRR={test_metrics['mrr']:.3f}"
    )
    with open(args.save_dir / "test_metrics.json", "w") as handle:
        json.dump(test_metrics, handle, indent=2)
    if use_wandb:
        wandb.log({
            "test/loss": test_metrics["loss"],
            "test/top1": test_metrics["top1"],
            "test/top5": test_metrics["top5"],
            "test/mrr": test_metrics["mrr"],
        })
        wandb.finish()


if __name__ == "__main__":
    main()
