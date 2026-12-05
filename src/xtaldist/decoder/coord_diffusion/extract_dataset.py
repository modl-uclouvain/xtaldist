"""Free-Wyckoff-parameter labels for the coordinate diffusion prior (coord_diffusion/README.md).

For each structure of a split (rows aligned with the k = 50 R_ext cache): space group from the cache, orbits of
the spglib refined (ITA standard) cell, and every equivalent representation of the free parameters:
  frames : origin shifts t in {0, 1/4, 1/2, 3/4}^3 under which every orbit is reproduced with its own letter
  reps   : per orbit and frame, every site of the orbit that matches the database representative expression
           (each gives the same orbit; capped at MAX_REP per orbit)
Training samples one frame and, independently per orbit, one representative.

Output per chunk: data/<split>/chunk_XXXX.pkl, a list of dicts (row, sg, lat, orbits=[(letter, Z, n_free)],
frames=[[array(R_o, n_free) per orbit] per frame]) or (row, error). Resumable per chunk.
Run (orb_env, CPU): python extract_dataset.py --split train --n-jobs 128
"""
from __future__ import annotations

import argparse
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INV = HERE.parent
sys.path[:0] = [str(INV), str(INV / "common"), str(INV / "wyckoff"), str(HERE)]
CACHE = INV / "common" / "cache" / "{split}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
CHUNK = 2000
MAX_REP = 48


def all_reps(sg, letter, coords, ro):
    wp = ro.WYCKOFF_DB.get_wyckoff_position(sg, letter)
    names = wp.free_params
    if not names:
        return np.zeros((1, 0))
    rep = [c.replace(" ", "") for c in wp.algebraic_coordinates[0].split(",")]
    comp = [next((i for i, c in enumerate(rep) if c == n), None) for n in names]
    if None in comp:
        return None
    out = []
    for p in coords:
        vals = {n: float(p[c] % 1.0) for n, c in zip(names, comp)}
        built = np.array(ro.get_wyckoff_seed_coords(sg, letter, vals), float).reshape(-1, 3) % 1.0
        if len(built) != len(coords):
            return None
        d = np.abs(((built[:, None, :] - coords[None, :, :]) + 0.5) % 1.0 - 0.5).max(-1)
        if d.min(1).max() < 2e-3:
            v = np.array([vals[n] for n in names])
            if not out or np.abs(((np.array(out) - v) + .5) % 1 - .5).max(1).min() > 1e-4:
                out.append(v)
            if len(out) >= MAX_REP:
                break
    return np.array(out) if out else None


def one(args):
    row, sg, sdict = args
    import reconstruct_optimize as ro
    from pymatgen.core import Structure
    from wyckoff_params import SHIFTS, _orbits
    try:
        s = Structure.from_dict(sdict)
        ref, orbits = _orbits(s, sg)
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        sym = None
        frames = []
        for t in SHIFTS:
            fr = []
            for letter, c in orbits:
                r = all_reps(sg, letter, (c + t) % 1.0, ro)
                if r is None:
                    break
                fr.append(r.astype(np.float32))
            else:
                frames.append(fr)
        if not frames:
            return {"row": row, "error": "no frame"}
        # orbit species (all sites of an orbit share one species in ordered structures)
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer as SGA
        for tol in (0.01, 0.05, 0.1):
            sga = SGA(s, symprec=tol)
            if sga.get_space_group_number() == sg:
                sym = SGA(sga.get_refined_structure(), symprec=tol).get_symmetrized_structure()
                break
        Z = [g[0].specie.Z for g in sym.equivalent_sites]
        return {"row": row, "sg": sg, "lat": np.array(ref.lattice.parameters, np.float32),
                "orbits": [(l, z, f.shape[1]) for (l, _), z, f in zip(orbits, Z, frames[0])], "frames": frames}
    except Exception as e:
        return {"row": row, "error": str(e)[:100]}


def main():
    import h5py
    import pandas as pd
    from pymatgen.core import Structure
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--parquet", type=Path, help="default data/alex_mp_20/<split>.parquet")
    ap.add_argument("--cache", type=Path, help="R_ext cache aligned with the parquet (default: the Alex-MP-20 k=50 cache)")
    ap.add_argument("--out", type=Path, help="chunk directory (default coord_diffusion/data/<split>)")
    args = ap.parse_args()
    out = args.out or HERE / "data" / args.split
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.parquet or INV / "data" / "alex_mp_20" / f"{args.split}.parquet",
                         columns=["positions", "cell", "atomic_numbers"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    with h5py.File(args.cache or str(CACHE).format(split=args.split), "r") as f:
        sgs = f["sg"][:]
    assert len(sgs) == len(df), (len(sgs), len(df))
    n = args.limit or len(df)
    with ProcessPoolExecutor(args.n_jobs) as ex:
        for c0 in range(0, n, CHUNK):
            fp = out / f"chunk_{c0 // CHUNK:04d}.pkl"
            if fp.exists():
                continue
            rows = range(c0, min(n, c0 + CHUNK))
            jobs = []
            for i in rows:
                x = df.iloc[i]
                s = Structure(np.vstack(x["cell"]).astype(float), [int(z) for z in x["atomic_numbers"]],
                              np.vstack(x["positions"]).astype(float), coords_are_cartesian=True)
                jobs.append((i, int(sgs[i]), s.as_dict()))
            res = list(ex.map(one, jobs, chunksize=8))
            pickle.dump(res, open(str(fp) + ".tmp", "wb"))
            Path(str(fp) + ".tmp").rename(fp)
            ne = sum("error" in r for r in res)
            print(f"{args.split} chunk {c0 // CHUNK}: {len(res)} rows, {ne} errors", flush=True)


if __name__ == "__main__":
    main()
