"""Retrieval initialiser for the coordinate fit (training split only).

Index: for every training structure with extracted labels (extract_dataset.py), keyed by (space group, Wyckoff
histogram): its AMD_geom block of R_ext and its free Wyckoff parameters per orbit (first origin frame, first
representative). Query: the N_NB entries with the candidate's space group and Wyckoff histogram nearest in
AMD_geom (L2) to the target, mapped to the candidate's orbit order (same-letter orbits paired in order; the
geometric fit is species-blind).

Uses only R_ext and the candidate under evaluation (the pipeline's own prediction); never test structures.
Build: python retrieval.py  -> ../common/cache/retrieval_index_k50.pkl
(MP-20: python retrieval.py --train-cache <mp20 train cache> --chunks data/mp20_train --index <new path>)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INV = HERE.parent
INDEX = INV / "common" / "cache" / "retrieval_index_k50.pkl"
TRAIN_CACHE = INV / "common" / "cache" / "train_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
N_NB = 8
K = 50


def build(train_cache=TRAIN_CACHE, chunks=HERE / "data" / "train", index_path=INDEX):
    import h5py
    with h5py.File(train_cache, "r") as f:
        sg = f["sg"][:]
        wh = np.rint(f["wyckoff_hist"][:]).astype(np.int16)
        geo = f["r_vector"][:, 1:1 + K].astype(np.float32)
    groups = {}
    for fp in sorted(Path(chunks).glob("chunk_*.pkl")):
        for r in pickle.load(open(fp, "rb")):
            if "error" in r:
                continue
            i = r["row"]
            orbits = [(l, [float(v) for v in f[0]]) for (l, _, _), f in zip(r["orbits"], r["frames"][0])]
            groups.setdefault((int(sg[i]), wh[i].tobytes()), []).append((geo[i], orbits))
    index = {k: (np.stack([g for g, _ in v]), [o for _, o in v]) for k, v in groups.items()}
    assert not Path(index_path).exists(), f"{index_path} exists (never overwritten)"
    pickle.dump(index, open(index_path, "wb"))
    print(f"{sum(len(v[1]) for v in index.values())} structures, {len(index)} (SG, Wyckoff) keys -> {index_path}")


class Retriever:
    def __init__(self, path=INDEX, n_nb=N_NB):
        self.index = pickle.load(open(path, "rb"))
        self.n_nb = n_nb

    def seeds(self, sg, wyckoff_hist, amd_geom_target, orbit_specs):
        """(M, n_free) free-parameter seeds in the order of orbit_specs, M <= n_nb (empty if no match)."""
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        from wyckoff_params import params_for_orbit_specs
        key = (int(sg), np.rint(np.asarray(wyckoff_hist)).astype(np.int16).tobytes())
        if key not in self.index:
            return np.zeros((0, 0))
        geo, orbits = self.index[key]
        d = np.linalg.norm(geo - np.asarray(amd_geom_target[:K], np.float32), axis=1)
        out = []
        for j in np.argsort(d)[:self.n_nb]:
            try:
                out.append(params_for_orbit_specs(orbits[j], orbit_specs))
            except (KeyError, IndexError):
                pass
        return np.array(out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", type=Path, default=TRAIN_CACHE)
    ap.add_argument("--chunks", type=Path, default=HERE / "data" / "train", help="extract_dataset.py output")
    ap.add_argument("--index", type=Path, default=INDEX)
    a = ap.parse_args()
    build(a.train_cache, a.chunks, a.index)
