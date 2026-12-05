"""Train atom-count and space-group predictor from R_CANONICAL features (107-dim).

Same task as train_n_sg.py but uses the 107-dim R_CANONICAL vector (k=50, lc
scale) instead of the 1434-dim R_ext.  Uses an MLP encoder rather than the 1D-conv
AMDEncoder, since the input is flat rather than structured as two AMD sequences.

Comparison purpose: test whether R_CANONICAL (no AMD_geom, no composition block)
carries enough information for the inversion task.

Usage (xtaldist_env, GPU):
  python train_n_sg_canonical.py --no_wandb
  python train_n_sg_canonical.py --save_dir checkpoints_n_sg_canonical --epochs 100
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))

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


class CanonicalNSGDataset(Dataset):
    def __init__(self, cache_path, max_atoms=20, limit=None):
        self.cache_path = Path(cache_path)
        self.max_atoms = max_atoms
        self._file = None
        with h5py.File(self.cache_path, "r") as f:
            for req in ("r_vector", "count", "sg"):
                if req not in f:
                    raise ValueError(f"{self.cache_path} missing '{req}'")
            n = f["count"].shape[0]
            self.r_dim = f["r_vector"].shape[1]
            count_values = f["count"][:]
            sg_values = f["sg"][:]
            if np.any((count_values < 1) | (count_values > max_atoms)):
                raise ValueError(f"Count labels outside [1, {max_atoms}]")
            if np.any((sg_values < 1) | (sg_values > 230)):
                raise ValueError("SG labels outside [1, 230]")
            self.n_samples = min(n, limit) if limit is not None else n

    def _get_file(self):
        if self._file is None:
            self._file = h5py.File(self.cache_path, "r")
        return self._file

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        f = self._get_file()
        r = torch.from_numpy(np.asarray(f["r_vector"][idx], dtype=np.float32))
        count = int(f["count"][idx]) - 1
        sg = int(f["sg"][idx]) - 1
        return {"r_vector": r,
                "count": torch.tensor(count, dtype=torch.long),
                "sg": torch.tensor(sg, dtype=torch.long)}

    def __del__(self):
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass


class CanonicalNSGModel(nn.Module):
    def __init__(self, r_dim=107, max_atoms=20, hidden=512, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(r_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        half = hidden // 2
        self.head_count = nn.Sequential(
            nn.Linear(half, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, max_atoms),
        )
        self.head_sg = nn.Sequential(
            nn.Linear(half, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, 230),
        )

    # Input is R only: the cache's lattice_params are the dataset cell, not derived from R.
    def forward(self, r_vector):
        h = self.encoder(r_vector)
        return {"logits_count": self.head_count(h), "logits_sg": self.head_sg(h)}


def top_k_accuracy(logits, targets, k):
    k = min(k, logits.shape[1])
    return logits.topk(k, dim=1).indices.eq(targets.unsqueeze(1)).any(dim=1).float().mean().item()


def compute_metrics(outputs, targets):
    cl = outputs["logits_count"]
    sl = outputs["logits_sg"]
    ct = targets["count"]
    st = targets["sg"]
    return {
        "count_top1": float(cl.argmax(1).eq(ct).float().mean()),
        "count_top3": top_k_accuracy(cl, ct, 3),
        "count_top5": top_k_accuracy(cl, ct, 5),
        "count_mae":  float((cl.argmax(1).float() - ct.float()).abs().mean()),
        "sg_top1":    float(sl.argmax(1).eq(st).float().mean()),
        "sg_top3":    top_k_accuracy(sl, st, 3),
        "sg_top5":    top_k_accuracy(sl, st, 5),
    }


def run_epoch(model, loader, optimizer, scaler, device, amp_enabled, training):
    model.train(training)
    total = {}
    for batch in loader:
        r = batch["r_vector"].to(device)
        targets = {k: batch[k].to(device) for k in ("count", "sg")}
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            out = model(r)
            loss = (F.cross_entropy(out["logits_count"], targets["count"])
                    + F.cross_entropy(out["logits_sg"], targets["sg"]))
        if training:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        m = compute_metrics(out, targets)
        m["loss"] = loss.item()
        bs = r.shape[0]
        for k, v in m.items():
            total[k] = total.get(k, 0.0) + v * bs
        total["samples"] = total.get("samples", 0) + bs
    n = max(1, total.pop("samples"))
    return {k: v / n for k, v in total.items()}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loader(ds, batch_size, workers, shuffle, pin_memory):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=pin_memory,
                      persistent_workers=(workers > 0))


def parse_args():
    root = Path(__file__).parent.parent / "cache"
    p = argparse.ArgumentParser()
    p.add_argument("--train_cache", type=Path, default=root / "train_r_canonical_k50_cache.h5")
    p.add_argument("--val_cache",   type=Path, default=root / "val_r_canonical_k50_cache.h5")
    p.add_argument("--test_cache",  type=Path, default=root / "test_r_canonical_k50_cache.h5")
    p.add_argument("--save_dir", type=Path, default=Path(__file__).parent / "checkpoints_n_sg_canonical")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--epochs",     type=int, default=100)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout",    type=float, default=0.1)
    p.add_argument("--hidden",     type=int, default=512)
    p.add_argument("--max_atoms",  type=int, default=20)
    p.add_argument("--workers",    type=int, default=4)
    p.add_argument("--limit",      type=int, default=None)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--no_amp",     action="store_true")
    p.add_argument("--no_wandb",   action="store_true")
    p.add_argument("--wandb_project", type=str, default="xtaldist-inv")
    p.add_argument("--wandb_run_name", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; refusing to train on CPU")
    device = torch.device("cuda")
    amp_enabled = not args.no_amp
    args.save_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CanonicalNSGDataset(args.train_cache, args.max_atoms, args.limit)
    val_ds   = CanonicalNSGDataset(args.val_cache,   args.max_atoms, args.limit)
    test_ds  = CanonicalNSGDataset(args.test_cache,  args.max_atoms, args.limit)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")
    print(f"r_dim: {train_ds.r_dim}")

    train_loader = build_loader(train_ds, args.batch_size, args.workers, True,  device.type == "cuda")
    val_loader   = build_loader(val_ds,   args.batch_size, args.workers, False, device.type == "cuda")
    test_loader  = build_loader(test_ds,  args.batch_size, args.workers, False, device.type == "cuda")

    model = CanonicalNSGModel(train_ds.r_dim, args.max_atoms, args.hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    config = vars(args).copy()
    config.update({"device": str(device), "amp_enabled": amp_enabled,
                   "r_dim": train_ds.r_dim, "train_samples": len(train_ds),
                   "val_samples": len(val_ds), "test_samples": len(test_ds)})
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    with open(args.save_dir / "config.json", "w") as fh:
        json.dump(config, fh, indent=2)

    use_wandb = wandb is not None and not args.no_wandb
    if use_wandb:
        wandb.init(project=args.wandb_project,
                   name=args.wandb_run_name or "n_sg_canonical_k50",
                   config=config, dir=str(args.save_dir))

    history = []
    best_val_loss = float("inf")
    start_epoch = 1
    last_path = args.save_dir / "last.pt"
    if last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        scaler.load_state_dict(st["scaler_state_dict"])
        history, best_val_loss, start_epoch = st["history"], st["best_val_loss"], st["epoch"] + 1
        print(f"Resumed from {last_path} at epoch {start_epoch}")
    for epoch in range(start_epoch, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, scaler, device, amp_enabled, True)
        with torch.no_grad():
            vl = run_epoch(model, val_loader, optimizer, scaler, device, amp_enabled, False)
        scheduler.step(vl["loss"])
        history.append({"epoch": epoch, "train": tr, "val": vl})
        print(f"Epoch {epoch:3d}  "
              f"train loss={tr['loss']:.4f} cnt={tr['count_top1']:.4f} sg={tr['sg_top1']:.4f}  "
              f"val loss={vl['loss']:.4f} cnt={vl['count_top1']:.4f} sg={vl['sg_top1']:.4f}")
        if use_wandb:
            wandb.log({"epoch": epoch, **{f"train/{k}": v for k, v in tr.items()},
                       **{f"val/{k}": v for k, v in vl.items()}})
        ckpt = {"epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "val": vl}
        if vl["loss"] < best_val_loss:
            best_val_loss = vl["loss"]
            torch.save(ckpt, args.save_dir / "best_model.pt")
        if epoch % 10 == 0:
            torch.save(ckpt, args.save_dir / f"checkpoint_epoch_{epoch}.pt")
        with open(args.save_dir / "training_history.json", "w") as fh:
            json.dump(history, fh, indent=1)
        torch.save({**ckpt, "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_loss": best_val_loss, "history": history},
                   args.save_dir / "last.pt.tmp")
        (args.save_dir / "last.pt.tmp").replace(last_path)

    model.load_state_dict(torch.load(args.save_dir / "best_model.pt", map_location=device,
                                     weights_only=False)["model_state_dict"])
    with torch.no_grad():
        te = run_epoch(model, test_loader, optimizer, scaler, device, amp_enabled, False)
    print(f"\nTest  cnt={te['count_top1']:.4f} sg={te['sg_top1']:.4f}")
    with open(args.save_dir / "test_results.json", "w") as fh:
        json.dump(te, fh, indent=2)
    if use_wandb:
        wandb.log({f"test/{k}": v for k, v in te.items()})
        wandb.finish()


if __name__ == "__main__":
    main()
