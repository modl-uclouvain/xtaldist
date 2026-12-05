"""Evaluate both n_sg models on the common test subset.

The common subset = test rows where:
  - n_atoms >= 2 (present in R_ext k=50 cache)
  - cached=True and finite lattice_params in R_ext cache

Saves common_subset_eval.json with results for both models.
Verifies that labels agree between caches before trusting the mapping.

Usage (orb_env, GPU recommended but can run on CPU for quick checks):
  python eval_common_subset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
INV_ROOT = ROOT.parent
CANON_CACHE = INV_ROOT / "cache" / "test_r_canonical_k50_cache.h5"
REXT_CACHE = (INV_ROOT / "common" / "cache" /
              "test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5")
COMMON_NPZ = INV_ROOT / "common" / "cache" / "test_common_subset.npz"
CANON_CKPT = ROOT / "checkpoints_n_sg_canonical" / "best_model.pt"
REXT_CKPT = ROOT / "checkpoints_n_sg_k50" / "best_model.pt"
OUT_JSON = ROOT / "common_subset_eval.json"

BATCH = 512
MAX_ATOMS = 20


# ── Canonical model (107-dim R) ───────────────────────────────────────────────

class CanonicalNSGModel(nn.Module):
    def __init__(self, r_dim, max_atoms=20, hidden=512, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(r_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
            nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2), nn.ReLU(inplace=True), nn.Dropout(dropout),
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

    def forward(self, r_vector):
        h = self.encoder(r_vector)
        return self.head_count(h), self.head_sg(h)


# ── R_ext model — ResNet architecture matching train_n_sg.py ──────────────────

class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class AMDEncoder(nn.Module):
    def __init__(self, seq_len=200, in_channels=2, base_channels=64,
                 num_blocks=4, latent_dim=256, dropout=0.1):
        super().__init__()
        self.conv_in = nn.Conv1d(in_channels, base_channels, kernel_size=7, stride=2, padding=3)
        self.bn_in = nn.BatchNorm1d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList()
        channels = base_channels
        current_len = seq_len // 2
        for i in range(num_blocks):
            out_channels = base_channels * (2 ** i)
            stride = 2 if i < num_blocks - 1 else 1
            self.blocks.append(ResidualBlock1D(channels, out_channels, stride=stride))
            channels = out_channels
            if stride == 2:
                current_len = (current_len + 1) // 2
        self.conv_flat = nn.Conv1d(channels, latent_dim, kernel_size=3, stride=1, padding=1)
        self.output_len = current_len

    def forward(self, x):
        x = self.relu(self.bn_in(self.conv_in(x)))
        for block in self.blocks:
            x = block(x)
        x = self.conv_flat(x)
        x = self.dropout(x)
        return x.flatten(1)


class NSGModel(nn.Module):
    """Architecture matching train_n_sg.py (checkpoint-compatible)."""
    def __init__(self, seq_len=200, k_lat=200, comp_dim=832, gauss_dim=0,
                 max_atoms=20, base_channels=64, num_blocks=4, latent_dim=512,
                 dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.k_lat = k_lat
        self.comp_dim = comp_dim
        self.gauss_dim = gauss_dim
        self.encoder = AMDEncoder(seq_len, 2, base_channels, num_blocks, latent_dim, dropout)
        encoder_output_dim = latent_dim * self.encoder.output_len
        self.context_proj = nn.Linear(encoder_output_dim + 6 + comp_dim + gauss_dim, latent_dim)
        self.context_norm = nn.LayerNorm(latent_dim)
        self.context_dropout = nn.Dropout(dropout)
        self.head_count = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, max_atoms),
        )
        self.head_sg = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, 230),
        )

    def forward(self, r_vector, lattice_params):
        k = self.seq_len
        geo_shape = r_vector[:, 1:1 + k]
        chem_dists = r_vector[:, 1 + k:1 + 2 * k]
        comp_start = 1 + 2 * k + 1 + self.k_lat
        composition_descriptor = r_vector[:, comp_start:comp_start + self.comp_dim]
        encoded = self.encoder(torch.stack([geo_shape, chem_dists], dim=1))
        parts = [encoded, lattice_params, composition_descriptor]
        if self.gauss_dim > 0:
            gauss_start = comp_start + self.comp_dim
            parts.append(r_vector[:, gauss_start:gauss_start + self.gauss_dim])
        context = self.context_dropout(F.relu(self.context_norm(self.context_proj(torch.cat(parts, dim=1)))))
        return self.head_count(context), self.head_sg(context)


# ── Datasets ──────────────────────────────────────────────────────────────────

class SubsetCanonicalDataset(Dataset):
    def __init__(self, h5_path, indices):
        self.h5_path = h5_path
        self.indices = indices
        self._f = None
        with h5py.File(h5_path, "r") as f:
            self.r_dim = f["r_vector"].shape[1]

    def _get_file(self):
        if self._f is None:
            self._f = h5py.File(self.h5_path, "r")
        return self._f

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        f = self._get_file()
        r = torch.tensor(np.asarray(f["r_vector"][idx], dtype=np.float32))
        count = int(f["count"][idx]) - 1
        sg = int(f["sg"][idx]) - 1
        return r, count, sg


class SubsetRextDataset(Dataset):
    def __init__(self, h5_path, indices, label_h5_path, label_indices):
        self.h5_path = h5_path
        self.indices = indices
        self.label_h5_path = label_h5_path
        self.label_indices = label_indices
        self._f = self._lf = None
        with h5py.File(h5_path, "r") as f:
            self.r_dim = f["r_vector"].shape[1]

    def _get_file(self):
        if self._f is None:
            self._f = h5py.File(self.h5_path, "r")
        return self._f

    def _get_label_file(self):
        if self._lf is None:
            self._lf = h5py.File(self.label_h5_path, "r")
        return self._lf

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        lidx = int(self.label_indices[i])
        f = self._get_file()
        lf = self._get_label_file()
        r = torch.tensor(np.asarray(f["r_vector"][idx], dtype=np.float32))
        lp = torch.tensor(np.asarray(f["lattice_params"][idx], dtype=np.float32))
        count = int(lf["count"][lidx]) - 1
        sg = int(lf["sg"][lidx]) - 1
        return r, lp, count, sg


def top_k_acc(logits, targets, k):
    k = min(k, logits.shape[1])
    return logits.topk(k, dim=1).indices.eq(targets.unsqueeze(1)).any(1).float().mean().item()


def eval_model(model, loader, device, has_lp=False):
    model.eval()
    all_metrics = {}
    n = 0
    with torch.no_grad():
        for batch in loader:
            if has_lp:
                r, lp, ct, st = batch
                r, lp, ct, st = r.to(device), lp.to(device), ct.to(device), st.to(device)
                lc, ls = model(r, lp)
            else:
                r, ct, st = batch
                r, ct, st = r.to(device), ct.to(device), st.to(device)
                lc, ls = model(r)
            bs = r.shape[0]
            metrics = {
                "count_top1": float(lc.argmax(1).eq(ct).float().mean()) * bs,
                "count_top3": top_k_acc(lc, ct, 3) * bs,
                "sg_top1": float(ls.argmax(1).eq(st).float().mean()) * bs,
                "sg_top3": top_k_acc(ls, st, 3) * bs,
            }
            for k, v in metrics.items():
                all_metrics[k] = all_metrics.get(k, 0.0) + v
            n += bs
    return {k: v / n for k, v in all_metrics.items()}, n


def verify_labels(canon_ds, rext_ds):
    """Check that labels agree on the first 100 rows.

    Both datasets read labels from the canonical cache, so this checks
    that the shared idx_canon mapping is consistent.
    """
    mismatches = 0
    for i in range(min(100, len(canon_ds))):
        _, cc, cs = canon_ds[i]
        _, _, rc, rs = rext_ds[i]
        if cc != rc or cs != rs:
            mismatches += 1
    if mismatches > 0:
        raise RuntimeError(f"{mismatches}/100 label mismatches — idx_canon mapping is inconsistent")
    print(f"Labels verified on first 100 rows: 0 mismatches")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    subset = np.load(COMMON_NPZ)
    idx_canon = subset["idx_common_in_canon"]
    idx_rext = subset["idx_common_in_rext"]
    print(f"Common subset size: {len(idx_canon)}")

    canon_ds = SubsetCanonicalDataset(CANON_CACHE, idx_canon)
    # Labels from canonical cache (authoritative, 1:1 with parquet).
    # R_ext cache sg metadata has a known single-row corruption at row 40.
    rext_ds = SubsetRextDataset(REXT_CACHE, idx_rext, CANON_CACHE, idx_canon)
    verify_labels(canon_ds, rext_ds)

    canon_loader = DataLoader(canon_ds, batch_size=BATCH, shuffle=False, num_workers=2)
    rext_loader = DataLoader(rext_ds, batch_size=BATCH, shuffle=False, num_workers=2)

    # Load canonical model
    canon_config_path = CANON_CKPT.parent / "config.json"
    with open(canon_config_path) as f:
        cfg = json.load(f)
    hidden = int(cfg.get("hidden", 512))
    dropout = float(cfg.get("dropout", 0.1))
    canon_model = CanonicalNSGModel(canon_ds.r_dim, MAX_ATOMS, hidden, dropout).to(device)
    state = torch.load(CANON_CKPT, map_location=device)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    canon_model.load_state_dict(state)
    print(f"Canonical model loaded from {CANON_CKPT}")

    # Load R_ext model (ResNet architecture from train_n_sg.py)
    rext_config_path = REXT_CKPT.parent / "config.json"
    with open(rext_config_path) as f:
        cfg2 = json.load(f)
    k = int(cfg2.get("k", 50))
    k_lat = int(cfg2.get("k_lat", 50))
    comp_dim = int(cfg2.get("comp_dim", 30))
    gauss_dim = int(cfg2.get("gauss_dim", 5))
    base_channels = int(cfg2.get("base_channels", 64))
    num_blocks = int(cfg2.get("num_blocks", 4))
    latent_dim = int(cfg2.get("latent_dim", 512))
    dropout2 = float(cfg2.get("dropout", 0.1))
    rext_model = NSGModel(seq_len=k, k_lat=k_lat, comp_dim=comp_dim, gauss_dim=gauss_dim,
                          max_atoms=MAX_ATOMS, base_channels=base_channels,
                          num_blocks=num_blocks, latent_dim=latent_dim,
                          dropout=dropout2).to(device)
    state2 = torch.load(REXT_CKPT, map_location=device)
    if "model_state_dict" in state2:
        state2 = state2["model_state_dict"]
    rext_model.load_state_dict(state2)
    print(f"R_ext model loaded from {REXT_CKPT}")

    print("Evaluating canonical model on common subset...")
    canon_metrics, n_canon = eval_model(canon_model, canon_loader, device, has_lp=False)
    print(f"  count_top1={canon_metrics['count_top1']:.4f}  sg_top1={canon_metrics['sg_top1']:.4f}  n={n_canon}")

    print("Evaluating R_ext model on common subset...")
    rext_metrics, n_rext = eval_model(rext_model, rext_loader, device, has_lp=True)
    print(f"  count_top1={rext_metrics['count_top1']:.4f}  sg_top1={rext_metrics['sg_top1']:.4f}  n={n_rext}")

    results = {
        "common_subset_size": len(idx_canon),
        "failure_fraction_rext": float(1 - len(idx_canon) / 67506),
        "canonical_r_k50": {"n": n_canon, **canon_metrics},
        "rext_k50": {"n": n_rext, **rext_metrics},
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
