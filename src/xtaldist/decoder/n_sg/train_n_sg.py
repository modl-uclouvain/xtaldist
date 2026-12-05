#!/usr/bin/env python3
"""Train a standalone atom-count and space-group predictor from cached features."""

import sys as _sys
import sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))

import argparse
import json
import random
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from model import AMDEncoder


class CachedNSGDataset(Dataset):
    def __init__(self, cache_path, k=200, k_lat=200, max_atoms=20, comp_dim=832, limit=None):
        self.cache_path = Path(cache_path)
        self.k = k
        self.k_lat = k_lat
        self.max_atoms = max_atoms
        self._file = None
        with h5py.File(self.cache_path, "r") as handle:
            required = {"r_vector", "lattice_params", "count", "sg"}
            missing = required.difference(handle.keys())
            if missing:
                raise ValueError(f"{self.cache_path} is missing datasets: {sorted(missing)}")
            n = handle["count"].shape[0]
            shapes = {name: handle[name].shape[0] for name in required}
            if len(set(shapes.values())) != 1:
                raise ValueError(f"Inconsistent sample counts in {self.cache_path}: {shapes}")
            r_dim = handle["r_vector"].shape[1]
            expected_min = 2 * k + k_lat + 2
            if r_dim < expected_min:
                raise ValueError(f"r_vector width {r_dim} is too small for k={k}, k_lat={k_lat}")
            # Rows whose featurisation failed are stored as zeros with cached=False.
            valid = handle["cached"][:] if "cached" in handle else np.ones(n, bool)
            valid &= np.isfinite(handle["lattice_params"][:]).all(axis=1)
            self.indices = np.flatnonzero(valid)
            count_values = handle["count"][:][self.indices]
            sg_values = handle["sg"][:][self.indices]
            if np.any((count_values < 1) | (count_values > max_atoms)):
                raise ValueError(f"Count labels outside [1, {max_atoms}] in {self.cache_path}")
            if np.any((sg_values < 1) | (sg_values > 230)):
                raise ValueError(f"Space-group labels outside [1, 230] in {self.cache_path}")
            n = len(self.indices)
            self.n_samples = min(n, limit) if limit is not None else n
            self.r_dim = r_dim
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
            self.count_min = int(count_values[: self.n_samples].min())
            self.count_max = int(count_values[: self.n_samples].max())
            self.unique_sg = int(np.unique(sg_values[: self.n_samples]).size)

    def _get_file(self):
        if self._file is None:
            self._file = h5py.File(self.cache_path, "r")
        return self._file

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        handle = self._get_file()
        index = int(self.indices[index])
        r_vector = np.asarray(handle["r_vector"][index], dtype=np.float32)
        if self.has_separate_gaussian:
            gauss = np.asarray(handle["gaussian_descriptors"][index], dtype=np.float32)
            r_vector = np.concatenate([r_vector, gauss])
        lattice_params = np.asarray(handle["lattice_params"][index], dtype=np.float32)
        count = int(handle["count"][index])
        sg = int(handle["sg"][index])
        return {
            "r_vector": torch.from_numpy(r_vector),
            "lattice_params": torch.from_numpy(lattice_params),
            "count": torch.tensor(count - 1, dtype=torch.long),
            "sg": torch.tensor(sg - 1, dtype=torch.long),
        }

    def __del__(self):
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass


class NSGModel(nn.Module):
    def __init__(self, seq_len=200, k_lat=200, comp_dim=832, gauss_dim=0, max_atoms=20,
                 base_channels=64, num_blocks=4, latent_dim=512, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.k_lat = k_lat
        self.comp_dim = comp_dim
        self.gauss_dim = gauss_dim
        self.max_atoms = max_atoms
        self.encoder = AMDEncoder(
            seq_len=seq_len,
            in_channels=2,
            base_channels=base_channels,
            num_blocks=num_blocks,
            latent_dim=latent_dim,
            dropout=dropout,
        )
        encoder_output_dim = latent_dim * self.encoder.output_len
        self.context_proj = nn.Linear(encoder_output_dim + 6 + comp_dim + gauss_dim, latent_dim)
        self.context_norm = nn.LayerNorm(latent_dim)
        self.context_dropout = nn.Dropout(dropout)
        self.head_count = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, max_atoms),
        )
        self.head_sg = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 230),
        )

    def forward(self, r_vector, lattice_params):
        k = self.seq_len
        geo_shape = r_vector[:, 1:1 + k]
        chem_dists = r_vector[:, 1 + k:1 + 2 * k]
        comp_start = 1 + 2 * k + 1 + self.k_lat
        composition_descriptor = r_vector[:, comp_start:comp_start + self.comp_dim]
        if composition_descriptor.shape[1] != self.comp_dim:
            raise ValueError(
                f"Expected composition descriptor width {self.comp_dim}, "
                f"received {composition_descriptor.shape[1]}"
            )
        encoded = self.encoder(torch.stack([geo_shape, chem_dists], dim=1))
        parts = [encoded, lattice_params, composition_descriptor]
        if self.gauss_dim > 0:
            gauss_start = comp_start + self.comp_dim
            gaussian_descriptors = r_vector[:, gauss_start:gauss_start + self.gauss_dim]
            parts.append(gaussian_descriptors)
        context = torch.cat(parts, dim=1)
        context = self.context_proj(context)
        context = self.context_dropout(F.relu(self.context_norm(context)))
        return {
            "logits_count": self.head_count(context),
            "logits_sg": self.head_sg(context),
        }


def top_k_accuracy(logits, targets, k):
    k = min(k, logits.shape[1])
    predictions = logits.topk(k, dim=1).indices
    return predictions.eq(targets.unsqueeze(1)).any(dim=1).float().mean().item()


def compute_metrics(outputs, targets):
    count_logits = outputs["logits_count"]
    sg_logits = outputs["logits_sg"]
    count_target = targets["count"]
    sg_target = targets["sg"]
    count_pred = count_logits.argmax(dim=1)
    sg_pred = sg_logits.argmax(dim=1)
    return {
        "count_top1": float(count_pred.eq(count_target).float().mean().item()),
        "count_top3": top_k_accuracy(count_logits, count_target, 3),
        "count_top5": top_k_accuracy(count_logits, count_target, 5),
        "count_mae": float((count_pred.float() - count_target.float()).abs().mean().item()),
        "sg_top1": float(sg_pred.eq(sg_target).float().mean().item()),
        "sg_top3": top_k_accuracy(sg_logits, sg_target, 3),
        "sg_top5": top_k_accuracy(sg_logits, sg_target, 5),
    }


def combine_metrics(total, batch_metrics, batch_size):
    for key, value in batch_metrics.items():
        total[key] = total.get(key, 0.0) + value * batch_size
    total["samples"] = total.get("samples", 0) + batch_size


def average_metrics(total):
    samples = max(1, total.pop("samples", 1))
    return {key: value / samples for key, value in total.items()}


ABLATE_LATTICE = False  # set by --ablate_lattice: the 6 recovered lattice parameters are zeroed


def run_epoch(model, loader, optimizer, scaler, device, train, amp_enabled):
    model.train(train)
    metric_sums = {}
    loss_sum = 0.0
    sample_count = 0
    description = "Train" if train else "Val"
    progress = tqdm(loader, desc=description, leave=False,
                    file=sys.stderr, mininterval=10, miniters=50)
    for batch in progress:
        r_vector = batch["r_vector"].to(device, non_blocking=True)
        lattice_params = batch["lattice_params"].to(device, non_blocking=True)
        if ABLATE_LATTICE:
            lattice_params = torch.zeros_like(lattice_params)
        targets = {
            "count": batch["count"].to(device, non_blocking=True),
            "sg": batch["sg"].to(device, non_blocking=True),
        }
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(r_vector, lattice_params)
            count_loss = F.cross_entropy(outputs["logits_count"], targets["count"])
            sg_loss = F.cross_entropy(outputs["logits_sg"], targets["sg"])
            loss = count_loss + sg_loss
        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        batch_size = r_vector.shape[0]
        sample_count += batch_size
        loss_sum += loss.detach().float().item() * batch_size
        combine_metrics(metric_sums, compute_metrics(outputs, targets), batch_size)
        progress.set_postfix({"loss": f"{loss.item():.4f}"})
    metrics = average_metrics(metric_sums)
    metrics["loss"] = loss_sum / max(1, sample_count)
    return metrics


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


def build_loader(dataset, batch_size, workers, shuffle, pin_memory):
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": pin_memory,
    }
    if workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
    return DataLoader(**kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description="Train standalone N/SG predictor")
    root = Path(__file__).parent.parent / "cache"
    parser.add_argument("--train_cache", type=Path, default=root / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--val_cache", type=Path, default=root / "val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--test_cache", type=Path, default=root / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--save_dir", type=Path, default=Path(__file__).parent.parent / "checkpoints_n_sg")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--k_lat", type=int, default=200)
    parser.add_argument("--max_atoms", type=int, default=20)
    parser.add_argument("--comp_dim", type=int, default=832, help="Composition descriptor dimension (832 for mattervial)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--ablate_lattice", action="store_true",
                        help="zero the lattice-parameter input (block ablation; same rows as the full model)")
    parser.add_argument("--wandb_project", type=str, default="xtaldist-inv",
                        help="Weights & Biases project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Weights & Biases run name (default: auto-generated)")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--early_stop_patience", type=int, default=None,
                        help="stop when the validation loss has not improved for this many epochs (best_model.pt is "
                             "kept); default: run all --epochs (v6 MP-20 stream, reports/v6/STATUS_mp20.md)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Path to checkpoint to resume from")
    return parser.parse_args()


def main():
    args = parse_args()
    global ABLATE_LATTICE
    ABLATE_LATTICE = bool(args.ablate_lattice)
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; refusing to train on CPU")
    device = torch.device("cuda")
    amp_enabled = not args.no_amp
    pin_memory = True
    args.save_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = CachedNSGDataset(args.train_cache, args.k, args.k_lat, args.max_atoms, args.comp_dim, args.limit)
    val_dataset = CachedNSGDataset(args.val_cache, args.k, args.k_lat, args.max_atoms, args.comp_dim, args.limit)
    test_dataset = CachedNSGDataset(args.test_cache, args.k, args.k_lat, args.max_atoms, args.comp_dim, args.limit)
    if not (train_dataset.comp_dim == val_dataset.comp_dim == test_dataset.comp_dim):
        raise ValueError("Composition descriptor dimensions differ across splits")
    if not (train_dataset.gauss_dim == val_dataset.gauss_dim == test_dataset.gauss_dim):
        raise ValueError("Gaussian descriptor dimensions differ across splits")

    train_loader = build_loader(train_dataset, args.batch_size, args.workers, True, pin_memory)
    val_loader = build_loader(val_dataset, args.batch_size, args.workers, False, pin_memory)
    test_loader = build_loader(test_dataset, args.batch_size, args.workers, False, pin_memory)

    model = NSGModel(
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
    config = vars(args).copy()
    config.update({
        "device": str(device),
        "amp_enabled": amp_enabled,
        "comp_dim": train_dataset.comp_dim,
        "gauss_dim": train_dataset.gauss_dim,
        "r_dim": train_dataset.r_dim,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
    })
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    with open(args.save_dir / "config.json", "w") as handle:
        json.dump(config, handle, indent=2)

    use_wandb = wandb is not None and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"n_sg_{args.save_dir.name}",
            config=config,
            dir=str(args.save_dir),
        )

    history = []
    best_val_loss = float("inf")
    best_path = args.save_dir / "best_model.pt"
    start_epoch = 1

    if args.resume is not None and args.resume.exists():
        print(f"[n_sg] Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        history = ckpt.get("history", [])
        print(f"[n_sg] Resumed at epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    bad_epochs = 0  # epochs since the last validation improvement (early stopping, --early_stop_patience)
    if history:
        last_best = max((i for i, r in enumerate(history) if r["val"]["loss"] <= best_val_loss + 1e-12), default=-1)
        bad_epochs = len(history) - 1 - last_best
    stop_reason = "epoch_cap"
    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, scaler, device, True, amp_enabled)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, optimizer, scaler, device, False, amp_enabled)
        scheduler.step(val_metrics["loss"])
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)
        print(
            f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}, "
            f"val loss={val_metrics['loss']:.4f}, "
            f"val N@1={val_metrics['count_top1']:.3f}, "
            f"val SG@1={val_metrics['sg_top1']:.3f}, "
            f"val SG@5={val_metrics['sg_top5']:.3f}"
        )
        if use_wandb:
            wandb.log({
                "epoch": epoch,
                "train/loss": train_metrics["loss"],
                "train/count_top1": train_metrics["count_top1"],
                "train/count_top5": train_metrics["count_top5"],
                "train/sg_top1": train_metrics["sg_top1"],
                "train/sg_top5": train_metrics["sg_top5"],
                "val/loss": val_metrics["loss"],
                "val/count_top1": val_metrics["count_top1"],
                "val/count_top5": val_metrics["count_top5"],
                "val/sg_top1": val_metrics["sg_top1"],
                "val/sg_top5": val_metrics["sg_top5"],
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
        if args.early_stop_patience and bad_epochs >= args.early_stop_patience:
            stop_reason = "early_stop"
            print(f"[n_sg] early stop at epoch {epoch}: no validation improvement for {bad_epochs} epochs", flush=True)
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if args.early_stop_patience:
        with open(args.save_dir / "stop.json", "w") as handle:
            json.dump({"stop_reason": stop_reason, "last_epoch": history[-1]["epoch"] if history else None,
                       "best_epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
                       "early_stop_patience": args.early_stop_patience, "epoch_cap": args.epochs}, handle, indent=2)
        print(f"[n_sg] stop: {stop_reason}, best epoch {checkpoint['epoch']}", flush=True)
    with torch.no_grad():
        test_metrics = run_epoch(model, test_loader, optimizer, scaler, device, False, amp_enabled)
    print(
        f"Test: loss={test_metrics['loss']:.4f}, N@1={test_metrics['count_top1']:.3f}, "
        f"N@5={test_metrics['count_top5']:.3f}, SG@1={test_metrics['sg_top1']:.3f}, "
        f"SG@5={test_metrics['sg_top5']:.3f}"
    )
    with open(args.save_dir / "test_metrics.json", "w") as handle:
        json.dump(test_metrics, handle, indent=2)
    if use_wandb:
        wandb.log({
            "test/loss": test_metrics["loss"],
            "test/count_top1": test_metrics["count_top1"],
            "test/count_top5": test_metrics["count_top5"],
            "test/sg_top1": test_metrics["sg_top1"],
            "test/sg_top5": test_metrics["sg_top5"],
        })
        wandb.finish()


if __name__ == "__main__":
    main()
