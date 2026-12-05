#!/usr/bin/env python3
"""Train a standalone transport head for element-to-Wyckoff-site assignment."""

import sys as _sys
import sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import random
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

from transport_model import TransportModel


class CachedTransportDataset(Dataset):
    def __init__(self, cache_path, k=200, k_lat=200, max_atoms=20,
                 num_elements=89, comp_dim=832, limit=None, skip_empty_assignment=True):
        self.cache_path = Path(cache_path)
        self.k = k
        self.k_lat = k_lat
        self.max_atoms = max_atoms
        self.num_elements = num_elements
        self._file = None
        with h5py.File(self.cache_path, "r") as handle:
            required = {
                "r_vector", "lattice_params", "count", "sg",
                "wyckoff_hist", "composition_histogram", "assignment_matrix",
            }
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
            counts = np.asarray(handle["count"][:], dtype=np.int64)
            sgs = np.asarray(handle["sg"][:], dtype=np.int64)
            if np.any((counts < 1) | (counts > max_atoms)):
                raise ValueError(f"Count labels outside [1, {max_atoms}] in {self.cache_path}")
            if np.any((sgs < 1) | (sgs > 230)):
                raise ValueError(f"Space-group labels outside [1, 230] in {self.cache_path}")
            assignment_shape = handle["assignment_matrix"].shape
            if len(assignment_shape) != 3 or assignment_shape[1] != num_elements or assignment_shape[2] != 27:
                raise ValueError(
                    f"assignment_matrix has shape {assignment_shape}, expected (N, {num_elements}, 27)"
                )
            comp_shape = handle["composition_histogram"].shape
            if len(comp_shape) != 2 or comp_shape[1] != num_elements:
                raise ValueError(
                    f"composition_histogram has shape {comp_shape}, expected (N, {num_elements})"
                )
            n_limit = n if limit is None else min(n, limit)
            if skip_empty_assignment:
                assignment_sums = np.asarray(handle["assignment_matrix"][:n_limit]).sum(axis=(1, 2))
                valid = assignment_sums > 1e-8
            else:
                valid = np.ones(n_limit, dtype=bool)
            # lattice_params is NaN where the cell could not be recovered from AMD_lat
            valid &= np.isfinite(handle["lattice_params"][:n_limit]).all(axis=1)
            self.indices = np.flatnonzero(valid).astype(np.int64)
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
            self.total_samples = n
            self.skipped_samples = int(n_limit - len(self.indices))
            if len(self.indices) == 0:
                raise ValueError(f"No valid samples in {self.cache_path}")

    def _get_file(self):
        if self._file is None:
            self._file = h5py.File(self.cache_path, "r")
        return self._file

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = int(self.indices[index])
        handle = self._get_file()
        r_vector = np.asarray(handle["r_vector"][source_index], dtype=np.float32)
        if self.has_separate_gaussian:
            gauss = np.asarray(handle["gaussian_descriptors"][source_index], dtype=np.float32)
            r_vector = np.concatenate([r_vector, gauss])
        lattice_params = np.asarray(handle["lattice_params"][source_index], dtype=np.float32)
        count = int(handle["count"][source_index])
        sg = int(handle["sg"][source_index])
        wyckoff_hist = np.asarray(handle["wyckoff_hist"][source_index], dtype=np.float32)
        composition_histogram = np.asarray(handle["composition_histogram"][source_index], dtype=np.float32)
        assignment_matrix = np.asarray(handle["assignment_matrix"][source_index], dtype=np.float32)
        return {
            "r_vector": torch.from_numpy(r_vector),
            "lattice_params": torch.from_numpy(lattice_params),
            "count": torch.tensor(count - 1, dtype=torch.long),
            "sg": torch.tensor(sg - 1, dtype=torch.long),
            "wyckoff_hist": torch.from_numpy(wyckoff_hist),
            "composition_histogram": torch.from_numpy(composition_histogram),
            "assignment_matrix": torch.from_numpy(assignment_matrix),
        }

    def __del__(self):
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass


def transport_loss(transport_logits, assignment_matrix_true):
    assignment_true_t = assignment_matrix_true.transpose(1, 2)
    row_mass = assignment_true_t.sum(dim=-1)
    active_rows = row_mass > 1e-8
    assignment_probs = assignment_true_t / row_mass.clamp_min(1e-8).unsqueeze(-1)
    log_probs = F.log_softmax(transport_logits, dim=-1)
    per_row_loss = -(assignment_probs * log_probs).sum(dim=-1)
    if active_rows.any():
        return per_row_loss.masked_select(active_rows).mean()
    return per_row_loss.sum() * 0.0


def compute_metrics(transport_logits, transport_matrix, assignment_matrix_true,
                    row_marginals, col_marginals):
    assignment_true_t = assignment_matrix_true.transpose(1, 2)
    row_mass = assignment_true_t.sum(dim=-1)
    active_rows = row_mass > 1e-8

    pred_top1 = transport_logits.argmax(dim=-1)
    true_top1 = assignment_true_t.argmax(dim=-1)
    correct_top1 = (pred_top1 == true_top1) & active_rows
    site_top1_accuracy = correct_top1.float().sum() / active_rows.float().sum().clamp_min(1)

    batch_size = transport_logits.shape[0]
    exact_match = 0
    for b in range(batch_size):
        active_b = active_rows[b]
        if active_b.any() and (correct_top1[b][active_b]).all():
            exact_match += 1
    exact_match_rate = exact_match / batch_size

    partial_match_rates = []
    for b in range(batch_size):
        active_b = active_rows[b]
        if active_b.any():
            partial_match_rates.append(correct_top1[b][active_b].float().mean().item())
    partial_match = np.mean(partial_match_rates) if partial_match_rates else 0.0

    pred_top3 = transport_logits.topk(3, dim=-1).indices
    true_top1_expanded = true_top1.unsqueeze(-1)
    top3_correct = (pred_top3 == true_top1_expanded).any(dim=-1) & active_rows
    top3_accuracy = top3_correct.float().sum() / active_rows.float().sum().clamp_min(1)

    col_marginal_error = (transport_matrix.sum(dim=1) - col_marginals).abs().mean().item()
    row_marginal_error = (transport_matrix.sum(dim=-1) - row_marginals).abs().mean().item()

    return {
        "site_top1_acc": float(site_top1_accuracy.item()),
        "site_top3_acc": float(top3_accuracy.item()),
        "exact_match": float(exact_match_rate),
        "partial_match": float(partial_match),
        "col_marginal_error": col_marginal_error,
        "row_marginal_error": row_marginal_error,
    }


def run_epoch(model, loader, optimizer, scaler, device, train, amp_enabled):
    model.train(train)
    metric_sums = {}
    total_loss = 0.0
    total_samples = 0
    desc = "Train" if train else "Val"
    progress = tqdm(loader, desc=desc, leave=False,
                    file=sys.stderr, mininterval=10, miniters=50)
    for batch in progress:
        r_vector = batch["r_vector"].to(device, non_blocking=True)
        lattice_params = batch["lattice_params"].to(device, non_blocking=True)
        count = batch["count"].to(device, non_blocking=True)
        sg = batch["sg"].to(device, non_blocking=True)
        wyckoff_hist = batch["wyckoff_hist"].to(device, non_blocking=True)
        composition_histogram = batch["composition_histogram"].to(device, non_blocking=True)
        assignment_matrix = batch["assignment_matrix"].to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(r_vector, lattice_params, count, sg, wyckoff_hist, composition_histogram)
            loss = transport_loss(outputs["transport_logits"], assignment_matrix)

        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        batch_size = r_vector.shape[0]
        total_loss += float(loss.detach().float().item()) * batch_size
        total_samples += batch_size
        metrics = compute_metrics(
            outputs["transport_logits"].detach(),
            outputs["transport_matrix"].detach(),
            assignment_matrix,
            outputs["row_marginals"].detach(),
            outputs["col_marginals"].detach(),
        )
        for key, value in metrics.items():
            metric_sums[key] = metric_sums.get(key, 0.0) + value * batch_size
        progress.set_postfix({"loss": f"{loss.item():.4f}", "top1": f"{metrics['site_top1_acc']:.3f}"})

    result = {key: value / max(1, total_samples) for key, value in metric_sums.items()}
    result["loss"] = total_loss / max(1, total_samples)
    return result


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
    parser = argparse.ArgumentParser(description="Train standalone transport head")
    root = Path(__file__).resolve().parent.parent / "cache"
    parser.add_argument("--train_cache", type=Path, default=root / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--val_cache", type=Path, default=root / "val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--test_cache", type=Path, default=root / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--save_dir", type=Path, default=Path(__file__).resolve().parent.parent / "checkpoints_transport")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--k_lat", type=int, default=200)
    parser.add_argument("--max_atoms", type=int, default=20)
    parser.add_argument("--num_elements", type=int, default=89)
    parser.add_argument("--comp_dim", type=int, default=832, help="Composition descriptor dimension (832 for mattervial)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_skip_empty", action="store_true",
                        help="Don't skip samples with empty assignment matrices")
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
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and not args.no_amp
    pin_memory = device.type == "cuda"
    args.save_dir.mkdir(parents=True, exist_ok=True)

    dataset_args = (args.k, args.k_lat, args.max_atoms, args.num_elements, args.comp_dim, args.limit, not args.no_skip_empty)
    train_dataset = CachedTransportDataset(args.train_cache, *dataset_args)
    val_dataset = CachedTransportDataset(args.val_cache, *dataset_args)
    test_dataset = CachedTransportDataset(args.test_cache, *dataset_args)
    if not (train_dataset.comp_dim == val_dataset.comp_dim == test_dataset.comp_dim):
        raise ValueError("Composition descriptor dimensions differ across splits")
    if not (train_dataset.gauss_dim == val_dataset.gauss_dim == test_dataset.gauss_dim):
        raise ValueError("Gaussian descriptor dimensions differ across splits")

    train_loader = build_loader(train_dataset, args.batch_size, args.workers, True, pin_memory)
    val_loader = build_loader(val_dataset, args.batch_size, args.workers, False, pin_memory)
    test_loader = build_loader(test_dataset, args.batch_size, args.workers, False, pin_memory)

    model = TransportModel(
        seq_len=args.k,
        k_lat=args.k_lat,
        comp_dim=train_dataset.comp_dim,
        gauss_dim=train_dataset.gauss_dim,
        max_atoms=args.max_atoms,
        num_elements=args.num_elements,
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
        "train_skipped": train_dataset.skipped_samples,
        "val_skipped": val_dataset.skipped_samples,
        "test_skipped": test_dataset.skipped_samples,
    })
    with open(args.save_dir / "config.json", "w") as handle:
        json.dump(config, handle, indent=2)

    use_wandb = wandb is not None and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"transport_{args.save_dir.name}",
            config=config,
            dir=str(args.save_dir),
        )

    history = []
    best_val_loss = float("inf")
    best_path = args.save_dir / "best_model.pt"
    start_epoch = 1

    if args.resume is not None and args.resume.exists():
        print(f"[transport] Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        history = ckpt.get("history", [])
        print(f"[transport] Resumed at epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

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
            f"val top1={val_metrics['site_top1_acc']:.3f}, "
            f"val exact={val_metrics['exact_match']:.3f}"
        )
        if use_wandb:
            wandb.log({
                "epoch": epoch,
                "train/loss": train_metrics["loss"],
                "train/site_top1_acc": train_metrics["site_top1_acc"],
                "train/site_top3_acc": train_metrics["site_top3_acc"],
                "train/exact_match": train_metrics["exact_match"],
                "val/loss": val_metrics["loss"],
                "val/site_top1_acc": val_metrics["site_top1_acc"],
                "val/site_top3_acc": val_metrics["site_top3_acc"],
                "val/exact_match": val_metrics["exact_match"],
                "lr": optimizer.param_groups[0]["lr"],
            })
        if val_metrics["loss"] < best_val_loss:
            bad_epochs = -1
            best_val_loss = val_metrics["loss"]
            save_checkpoint(best_path, model, optimizer, scheduler, scaler, epoch, best_val_loss, history, config)
        if epoch % 5 == 0:
            save_checkpoint(
                args.save_dir / f"checkpoint_epoch_{epoch}.pt",
                model, optimizer, scheduler, scaler, epoch, best_val_loss, history, config,
            )
        with open(args.save_dir / "training_history.json", "w") as handle:
            json.dump(history, handle, indent=2)
        last_path = args.save_dir / "last.pt"
        tmp = args.save_dir / "last.pt.tmp"
        save_checkpoint(tmp, model, optimizer, scheduler, scaler, epoch, best_val_loss, history, config)
        tmp.replace(last_path)
        bad_epochs += 1
        if args.early_stop_patience and bad_epochs >= args.early_stop_patience:
            stop_reason = "early_stop"
            print(f"[transport] early stop at epoch {epoch}: no validation improvement for {bad_epochs} epochs", flush=True)
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if args.early_stop_patience:
        with open(args.save_dir / "stop.json", "w") as handle:
            json.dump({"stop_reason": stop_reason, "last_epoch": history[-1]["epoch"] if history else None,
                       "best_epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
                       "early_stop_patience": args.early_stop_patience, "epoch_cap": args.epochs}, handle, indent=2)
        print(f"[transport] stop: {stop_reason}, best epoch {checkpoint['epoch']}", flush=True)
    with torch.no_grad():
        test_metrics = run_epoch(model, test_loader, optimizer, scaler, device, False, amp_enabled)
    print(
        f"Test: loss={test_metrics['loss']:.4f}, "
        f"top1={test_metrics['site_top1_acc']:.3f}, "
        f"top3={test_metrics['site_top3_acc']:.3f}, "
        f"exact={test_metrics['exact_match']:.3f}"
    )
    with open(args.save_dir / "test_metrics.json", "w") as handle:
        json.dump(test_metrics, handle, indent=2)
    if use_wandb:
        wandb.log({
            "test/loss": test_metrics["loss"],
            "test/site_top1_acc": test_metrics["site_top1_acc"],
            "test/site_top3_acc": test_metrics["site_top3_acc"],
            "test/exact_match": test_metrics["exact_match"],
        })
        wandb.finish()


if __name__ == "__main__":
    main()
