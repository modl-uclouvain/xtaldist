"""N/SG of the k=200 R_ext model (checkpoints_n_sg_v20261117) on the common test subset
(COMPUTE_PLAN_20261121.md I-i), so the three rows of the representation table share one subset.

The common subset (common/cache/test_common_subset.npz, 65,915 rows) is defined on the k=50
R_ext cache; the v20261117 k=200 test cache has the same row order (count and SG labels agree on
all 67,506 rows, pymatgen primitive parameters checked below). Rows of the subset whose k=200
lattice parameters are NaN cannot be evaluated; they are reported separately and counted as
failures in the "all rows" numbers.

Usage (orb_env, GPU):  python eval_common_subset_k200.py  ->  common_subset_eval_k200.json
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from eval_common_subset import NSGModel, SubsetRextDataset, eval_model

ROOT = Path(__file__).resolve().parent
INV = ROOT.parent
K50 = INV / "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
K200 = INV / "cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5"
CANON = INV / "cache/test_r_canonical_k50_cache.h5"
CKPT = ROOT / "checkpoints_n_sg_v20261117" / "best_model.pt"
OUT = ROOT / "common_subset_eval_k200.json"


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub = np.load(INV / "common/cache/test_common_subset.npz")
    idx_rext, idx_canon = sub["idx_common_in_rext"], sub["idx_common_in_canon"]
    with h5py.File(K50, "r") as a, h5py.File(K200, "r") as b:
        for key in ("count", "sg"):
            if not (a[key][:] == b[key][:]).all():
                raise RuntimeError(f"{key} differs between k50 and k200 test caches")
        pa, pb = a["pymatgen_prim_params"][:], b["pymatgen_prim_params"][:]
        both = np.isfinite(pa).all(1) & np.isfinite(pb).all(1)
        if not np.allclose(pa[both], pb[both], atol=1e-4):
            raise RuntimeError("primitive parameters differ: row order not shared")
        lat_ok = np.isfinite(b["lattice_params"][:][idx_rext]).all(1)
    print(f"common subset {len(idx_rext)}; k=200 lattice available {lat_ok.sum()}", flush=True)
    cfg = json.load(open(CKPT.parent / "config.json"))
    model = NSGModel(seq_len=cfg["k"], k_lat=cfg["k_lat"], comp_dim=cfg["comp_dim"],
                     gauss_dim=cfg["gauss_dim"], max_atoms=cfg["max_atoms"],
                     dropout=cfg["dropout"]).to(dev)
    state = torch.load(CKPT, map_location=dev, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    ds = SubsetRextDataset(K200, idx_rext[lat_ok], CANON, idx_canon[lat_ok])
    m, n = eval_model(model, DataLoader(ds, batch_size=512, num_workers=2), dev, has_lp=True)
    frac = n / len(idx_rext)
    out = {"checkpoint": str(CKPT.relative_to(INV)), "epoch": state.get("epoch"),
           "n_common": int(len(idx_rext)), "n_evaluated": int(n),
           "evaluable_rows": {k: float(v) for k, v in m.items()},
           "all_rows_nan_lattice_as_failure": {k: float(v) * frac for k, v in m.items()}}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
