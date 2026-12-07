"""Retrieval initialiser for the coordinate fit (training split only).

Index: for every training structure with extracted labels (extract_dataset.py), keyed by (space group, Wyckoff
histogram): its AMD_geom block of R_ext and its free Wyckoff parameters per orbit (first origin frame, first
representative). Query: the N_NB entries with the candidate's space group and Wyckoff histogram nearest in
AMD_geom (L2) to the target, mapped to the candidate's orbit order (same-letter orbits paired in order; the
geometric fit is species-blind).

Uses only R_ext and the candidate under evaluation (the pipeline's own prediction); never test structures.
Build: python retrieval.py  -> ../common/cache/retrieval_index_k50.pkl
Safe copy (no pickle): python retrieval.py --to-npz <index.pkl> <index.npz>  (checked equal on reload)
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


def save_npz(index, path):
    """Write the index as flat arrays (.npz, no pickled objects): per entry its key (space group, Wyckoff histogram),
    AMD_geom block and orbits; orbits as Wyckoff letters with offsets into one array of free parameters. Entries keep
    the order of the index (group by group), which fixes the order of tied neighbours."""
    sg, wh, geo, n_orb, letters, n_par, params = [], [], [], [], [], [], []
    for (s, w), (g, orbs) in index.items():
        h = np.frombuffer(w, dtype=np.int16)
        for gi, orb in zip(g, orbs):
            sg.append(s); wh.append(h); geo.append(gi); n_orb.append(len(orb))
            for letter, vals in orb:
                letters.append(letter); n_par.append(len(vals)); params.extend(vals)
    assert not Path(path).exists(), f"{path} exists (never overwritten)"
    np.savez_compressed(path, format_version=np.array(1), sg=np.array(sg, np.int32), wyckoff_hist=np.stack(wh),
                        amd_geom=np.stack(geo).astype(np.float32), n_orbits=np.array(n_orb, np.int32),
                        orbit_letter=np.array(letters, dtype="U4"), n_params=np.array(n_par, np.int32),
                        params=np.array(params, np.float64))


def load_npz(path):
    """Inverse of save_npz: the same dict as the pickled index (keys, entry order, float32 blocks, float params)."""
    z = np.load(path, allow_pickle=False)
    assert int(z["format_version"]) == 1
    sg, wh, geo = z["sg"], z["wyckoff_hist"], z["amd_geom"]
    n_orb, letters, n_par, params = z["n_orbits"], z["orbit_letter"], z["n_params"], z["params"]
    o_end, p_end = np.cumsum(n_orb), np.cumsum(n_par)
    groups, o, p = {}, 0, 0
    for i in range(len(sg)):
        orb = []
        for j in range(o, int(o_end[i])):
            orb.append((str(letters[j]), [float(v) for v in params[p:int(p_end[j])]])); p = int(p_end[j])
        o = int(o_end[i])
        groups.setdefault((int(sg[i]), wh[i].astype(np.int16).tobytes()), []).append((geo[i], orb))
    return {k: (np.stack([g for g, _ in v]), [b for _, b in v]) for k, v in groups.items()}


class Retriever:
    def __init__(self, path=INDEX, n_nb=N_NB):
        # .npz: safe format (save_npz); .pkl: the index of the paper's runs (pickle, trusted local file only)
        self.index = load_npz(path) if str(path).endswith(".npz") else pickle.load(open(path, "rb"))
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
    ap.add_argument("--to-npz", nargs=2, type=Path, metavar=("PKL", "NPZ"), help="convert an index to .npz and verify")
    a = ap.parse_args()
    if a.to_npz:
        src = pickle.load(open(a.to_npz[0], "rb"))
        save_npz(src, a.to_npz[1])
        back = load_npz(a.to_npz[1])
        assert list(back) == list(src), "keys or key order differ"
        for k in src:
            assert np.array_equal(back[k][0], src[k][0]) and back[k][0].dtype == src[k][0].dtype, k
            assert back[k][1] == src[k][1], k
        print(f"{a.to_npz[1]}: {sum(len(v[1]) for v in src.values())} entries, {len(src)} keys, identical on reload")
    else:
        build(a.train_cache, a.chunks, a.index)
