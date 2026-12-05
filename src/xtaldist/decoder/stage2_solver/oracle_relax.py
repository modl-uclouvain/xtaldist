"""Phase S2a of the solver oracle runs (GPU): symmetric starts and MACE relaxation (DESIGN_solver.md §3, §6.1).

Per (row, config): 32 pyxtal starts (seeds rng(gm_row_id + 5_000_011), as his driver), each relaxed with MACE (FIRE fmax
0.05, at most 60 steps, cell fixed, primitive cell), and the MACE-relaxed true structure (e_true). Configurations:
  S-A1 u252 dec cell, transport species, MACE small     S-A2 u252 true cell, true species, small
  S-A3 u252 dec cell, true species, small               S-A4 u252 dec cell, transport species, MACE-MP-0b3 medium
  S-C0 g304 his pyxtal cell and blueprint (gm_port.relax_faithful), small
  S-C1 g304 true cell, true species, small              S-C2 g304 dec cell, true species, small
Checkpoint: <run>/stage2_solver/relax/<set>/<config>/<row>.json (atomic write by rename); existing files are skipped.

Run (orb_env, GPU): python oracle_relax.py --set u252 --chunk 3 [--configs ...] [--procs 4] [--limit K]
       login-node code-path test only: --allow-cpu --rows R --n-starts 2
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time
import warnings

import adapters as A

warnings.filterwarnings("ignore")
# config: (set, cell, species, MACE model, polish variants)
CONFIGS = {"S-A1": ("u252", "dec", "transport", "small", ("P1g", "Wr")),
           "S-A2": ("u252", "true", "true", "small", ("P1g", "Wr")),
           "S-A3": ("u252", "dec", "true", "small", ("P1g", "Wr")),
           "S-A4": ("u252", "dec", "transport", "medium-0b3", ("Wr",)),
           "S-C0": ("g304", "gm", "gm", "small", ("P1g",)),
           "S-C1": ("g304", "true", "true", "small", ("P1g", "Wr")),
           "S-C2": ("g304", "dec", "true", "small", ("P1g", "Wr"))}
RELAX = A.OUT / "relax"
_CALC = {}
_DEV = {"device": "cuda", "allow_cpu": False}


def calc(model):
    if model not in _CALC:
        import mace_calc
        _CALC[model] = mace_calc.get_calc(model, _DEV["device"], allow_cpu=_DEV["allow_cpu"])
    return _CALC[model]


def _init(device, allow_cpu):
    import torch
    torch.set_num_threads(1)
    _DEV.update(device=device, allow_cpu=allow_cpu)


def e_true_of(gt_prim, c):
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    try:
        at = AseAtomsAdaptor.get_atoms(gt_prim)
        at.calc = c
        FIRE(at, logfile=None).run(fmax=0.05, steps=60)
        return float(at.get_potential_energy()) / len(at)
    except Exception:  # noqa: BLE001  (as his driver)
        return None


def relax_row(task):
    """One (row, config). Writes the checkpoint and returns a one-line summary."""
    import gm_port
    import solver as S
    from pymatgen.core import Structure
    inp, config, n_starts, path = task
    st, cell_src, species_src, model, _ = CONFIGS[config]
    meta = inp["meta"]
    gid = meta["gm_row_id"]
    c = calc(model)
    t0 = time.time()
    rec = {"set": st, "row": meta["row"], "config": config, "gm_row_id": gid, "material_id": meta["material_id"]}
    if config == "S-C0":
        prim = gm_port.db_prim(A.DB, gid)
        res = gm_port.relax_faithful(prim, gid, c, k=n_starts)
        rec.update(sg=res["sg"], cell=res["cell"], species=res["species"], numIons=res["numIons"],
                   sites=res["sites"], e_true=res["e_true"], prim=prim.as_dict(), lattice_source="gm_pyxtal",
                   starts=[{k: v for k, v in s.items() if k != "start"} for s in res["starts"]])
    else:
        si = A.solver_inputs(inp, cell_src, species_src)
        sg, cell = si["sg"], si["cell"]
        rec.update(sg=sg, cell=None if cell is None else cell.tolist(), lattice_source=si["lattice_source"],
                   species=si["species"], species_fallback=si["species_fallback"], starts=[])
        gt_prim = gm_port.standardize(Structure.from_dict(inp["gt"]))
        rec["e_true"] = e_true_of(gt_prim, c)
        import reconstruct_optimize as ro
        if ro.get_free_param_info(sg, si["sspecs"])[2] == 0:
            rec["s2_skipped"] = "n_free0"  # geometry fixed by the space group and the cell (DESIGN §3)
        elif cell is not None:
            seeds = S.seeds_for(gid + gm_port.SEED_OFFSET, n_starts)
            n_prim = S.n_prim_expected(sg, si["sspecs"])
            for sd in seeds:
                s = {"valid": 0, "seed": sd}
                try:
                    xc, order = S.make_start(sg, cell, si["sspecs"], si["species"], sd)
                    if xc is not None:
                        s.update(S.relax_start(xc, order, n_prim, c))
                        s["valid"] = 1
                except Exception as exc:  # noqa: BLE001  (start kept as invalid, reason recorded)
                    s["error"] = repr(exc)[:200]
                rec["starts"].append(s)
    rec["secs_relax"] = round(time.time() - t0, 2)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(path)
    return f"{config} row {meta['row']}: {sum(s['valid'] for s in rec['starts'])}/{len(rec['starts'])} valid, " \
           f"{rec['secs_relax']:.0f} s"


def chunk_rows(inputs, chunk):
    return sorted(r for r, v in inputs.items() if int(v["meta"].get("chunk", -1)) == chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["u252", "g304"])
    ap.add_argument("--chunk", type=int, help="chunk index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--rows", type=int, nargs="+", help="explicit rows instead of a chunk")
    ap.add_argument("--limit", type=int, help="first rows of the chunk only (tests)")
    ap.add_argument("--configs", nargs="+", help="default: every configuration of the set")
    ap.add_argument("--procs", type=int, default=4, help="processes sharing the GPU")
    ap.add_argument("--n-starts", type=int, default=32)
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--tag", default="", help="suffix of the relax directory (tests)")
    ap.add_argument("--allow-cpu", action="store_true", help="login-node code-path test only")
    args = ap.parse_args()
    import torch
    device = "cuda"
    if not torch.cuda.is_available():
        if not args.allow_cpu:
            raise SystemExit("CUDA not available; MACE runs on the GPU (use --allow-cpu only for login-node tests)")
        device = "cpu"
    inputs = pickle.load(open(args.inputs or A.OUT / "rows" / f"{args.set}_inputs.pkl", "rb"))
    chunk = args.chunk if args.chunk is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    rows = args.rows or chunk_rows(inputs, chunk)[:args.limit]
    configs = args.configs or [c for c, v in CONFIGS.items() if v[0] == args.set]
    tasks = []
    for c in configs:
        assert CONFIGS[c][0] == args.set, f"{c} is not a {args.set} configuration"
        d = RELAX / f"{args.set}{args.tag}" / c
        d.mkdir(parents=True, exist_ok=True)
        tasks += [(inputs[r], c, args.n_starts, d / f"{r}.json") for r in rows
                  if not (d / f"{r}.json").exists() and "cache" in inputs[r]
                  and (c == "S-C0" or "cells" in inputs[r])]  # input-error rows: no record, scored as failures
    tasks.sort(key=lambda t: -t[0]["meta"].get("N", 0))
    print(f"{args.set} chunk {chunk}: {len(rows)} rows, {len(tasks)} row-configs to relax on {device} "
          f"with {args.procs} processes", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.procs, initializer=_init, initargs=(device, args.allow_cpu)) as pool:
        for line in pool.imap_unordered(relax_row, tasks):
            print(f"{line} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
