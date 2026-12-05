"""Phase S2b of the solver oracle runs (CPU): residuals, polishes and matching of every relaxed start
(DESIGN_solver.md §3, §7). Reads the S2a checkpoints (oracle_relax.py) and writes one record per (row, config) to
<run>/stage2_solver/oracle/<set>_<config>.jsonl (resumable by (row, config)).

Per valid start:
  rfit_geo   L2 of his geo_R (k 30, k_lat 40) of the relaxed structure against geo_R of the ground truth (his rfit)
  rfit_rext  L2 of AMD_geom(50) of the relaxed structure against the AMD_geom block of R_ext
  match_relax                         the relaxed structure under default / strict, full / framework (ground truth first)
  fp_ok, fp_method                    mapping to our Wyckoff free parameters in the candidate cell (solver.read_fp)
  Wr  {resid_l2, linf, fp, match, chem_match}  our Wyckoff-space polish against R_ext (chem_match: transport species,
                                      decoder chemistry stage with featuriser scoring, as t1_fit)
  P1g {rfit_polish, match, frac}      his polish_motif against geo_R of the ground truth on the relaxed primitive cell
S-C0 additionally keeps his keys (rfit, iso_stage2, rfit_polish, iso; his MATCH with his argument order). Rows with
no free parameter skip the starts (s2_skipped = n_free0) and carry the match of the fixed geometry ("fixed").

Run (orb_env, CPU): python oracle_polish.py --set u252 --chunk 3 --workers 64 [--configs ...] [--rows ...]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time
import warnings
from collections import defaultdict

import numpy as np

import adapters as A
from oracle_relax import CONFIGS, RELAX, chunk_rows

warnings.filterwarnings("ignore")
ORACLE = A.OUT / "oracle"
_GMR = {}
_ED = None


def _init():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import torch
    torch.set_num_threads(1)


def gm_target(key, struct):
    import gm_port
    if key not in _GMR:
        _GMR[key] = gm_port.geo_R(struct)
    return _GMR[key]


def element_dict():
    global _ED
    if _ED is None:
        from alexandria_dataset import load_element_embeddings
        _, _ED = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    return _ED


def r6(x):
    return np.round(np.asarray(x, float), 6).tolist()


def chem_match(si, s, gt):
    import reconstruct_optimize as ro
    from match import match_all
    try:
        cs = ro.optimize_chemistry_exact(s, si["specs"], si["chem_t"], si["comp"], element_dict(), k=50,
                                         transport_matrix=si["tm"], num_elements=A.NEL, featuriser_scoring=True)
        return match_all(gt, cs, keys=("default", "strict"))
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:200]}


def polish_faithful_start(task):
    """S-C0 start (his run_one after MACE, split at the MACE boundary)."""
    import gm_port
    from match import match_all
    from pymatgen.core import Structure
    inp, rec, i = task
    s = dict(rec["starts"][i])
    s.pop("relaxed", None)
    st = rec["starts"][i]
    if not st.get("valid"):
        return i, s
    t0 = time.time()
    prim = Structure.from_dict(rec["prim"])
    gt = Structure.from_dict(inp["gt"])
    relaxed = Structure.from_dict(st["relaxed"])
    try:
        R_T = gm_target(("gm", rec["row"]), prim)
        m = gm_port.match_strict()
        s.update(rfit=float(np.linalg.norm(gm_port.geo_R(relaxed) - R_T)), iso_stage2=int(m.fit(relaxed, prim)))
    except Exception:  # noqa: BLE001  (his update(valid=1, ...) does not happen: the start is invalid)
        s["valid"] = 0
        return i, s
    s["match_relax"] = match_all(gt, relaxed)
    s.update(rfit_polish=None, iso=0)
    try:
        out, polished = gm_port.polish_faithful(relaxed, prim, R_T)
        s.update(rfit_polish=out["rfit_polish"], iso=out["iso"])
        s["P1g"] = {"rfit_polish": out["rfit_polish"], "match": match_all(gt, polished),
                    "frac": r6(polished.frac_coords)}
    except Exception as exc:  # noqa: BLE001  (his driver keeps rfit_polish None, iso 0)
        s["P1g_error"] = repr(exc)[:200]
    s["t_cpu"] = round(time.time() - t0, 2)
    return i, s


def polish_start(task):
    import gm_port
    import reconstruct_optimize as ro
    import solver as S
    from match import match_all
    from pymatgen.core import Structure
    inp, rec, i = task
    config = rec["config"]
    variants = CONFIGS[config][4]
    st = rec["starts"][i]
    s = {k: st.get(k) for k in ("valid", "seed", "e", "dmin", "nsteps", "mode", "error") if k in st}
    if not st.get("valid"):
        return i, s
    t0 = time.time()
    si = A.solver_inputs(inp, CONFIGS[config][1], CONFIGS[config][2])
    gt = Structure.from_dict(inp["gt"])
    relaxed = Structure.from_dict(st["relaxed"])
    cell = np.asarray(rec["cell"], float)
    gmR = gm_target(("ours", rec["row"]), gm_port.standardize(gt))
    s["rfit_geo"] = float(np.linalg.norm(gm_port.geo_R(relaxed) - gmR))
    s["rfit_rext"] = float(np.linalg.norm(S.amd50(relaxed) - si["geom_t"][:S.K]))
    s["match_relax"] = match_all(gt, relaxed)
    fp, method = S.read_fp(si["sg"], cell, si["sspecs"], st["orbit_frac"], relaxed)
    s.update(fp_ok=int(fp is not None), fp_method=method)
    if "Wr" in variants and fp is not None:
        t1 = time.time()
        p, l2, li = S.wr_polish(si["sg"], cell, si["sspecs"], si["geom_t"], fp)
        sw = ro.build_conventional_structure(si["sg"], cell, si["sspecs"], list(p))
        s["Wr"] = {"resid_l2": l2, "linf": li, "fp": r6(p), "match": match_all(gt, sw), "t_s": round(time.time() - t1, 2)}
        if CONFIGS[config][2] == "transport":
            s["Wr"]["chem_match"] = chem_match(si, ro.build_conventional_structure(si["sg"], cell, si["specs"], list(p)), gt)
    if "P1g" in variants:
        t1 = time.time()
        try:
            pol, res = S.p1g_polish(relaxed, gmR)
            s["P1g"] = {"rfit_polish": res, "match": match_all(gt, pol), "frac": r6(pol.frac_coords),
                        "t_s": round(time.time() - t1, 2)}
        except Exception as exc:  # noqa: BLE001
            s["P1g_error"] = repr(exc)[:200]
    s["t_cpu"] = round(time.time() - t0, 2)
    return i, s


def fixed_record(inp, rec):
    """Rows without free parameters: the geometry is fixed by the space group and the cell."""
    import reconstruct_optimize as ro
    from match import match_all
    from pymatgen.core import Structure
    si = A.solver_inputs(inp, CONFIGS[rec["config"]][1], CONFIGS[rec["config"]][2])
    gt = Structure.from_dict(inp["gt"])
    s = ro.build_conventional_structure(si["sg"], np.asarray(rec["cell"], float), si["sspecs"], [])
    out = {"match": match_all(gt, s)}
    if CONFIGS[rec["config"]][2] == "transport":
        out["chem_match"] = chem_match(si, ro.build_conventional_structure(si["sg"], np.asarray(rec["cell"], float),
                                                                        si["specs"], []), gt)
    return out


def run_task(task):
    if task[1]["config"] == "S-C0":
        return polish_faithful_start(task)
    return polish_start(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["u252", "g304"])
    ap.add_argument("--chunk", type=int, help="chunk index (default SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--rows", type=int, nargs="+")
    ap.add_argument("--limit", type=int, help="first rows of the chunk only (tests)")
    ap.add_argument("--configs", nargs="+")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--tag", default="", help="suffix of the relax directory and of the output files (tests)")
    args = ap.parse_args()
    inputs = pickle.load(open(args.inputs or A.OUT / "rows" / f"{args.set}_inputs.pkl", "rb"))
    chunk = args.chunk if args.chunk is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", -1))
    rows = args.rows or chunk_rows(inputs, chunk)[:args.limit]
    configs = args.configs or [c for c, v in CONFIGS.items() if v[0] == args.set]
    ORACLE.mkdir(parents=True, exist_ok=True)
    recs, tasks, missing = {}, [], []
    for c in configs:
        fp = ORACLE / f"{args.set}_{c}{args.tag}.jsonl"
        done = {json.loads(l)["row"] for l in open(fp) if l.strip()} if fp.exists() else set()
        for r in rows:
            if r in done:
                continue
            if c != "S-C0" and "cells" not in inputs[r]:
                continue  # input-error row: not relaxed (oracle_relax.py), scored as a failure by the summary
            p = RELAX / f"{args.set}{args.tag}" / c / f"{r}.json"
            if not p.exists():
                missing.append((c, r))
                continue
            rec = json.loads(p.read_text())
            recs[(c, r)] = rec
            tasks += [(inputs[r], rec, i) for i in range(len(rec["starts"]))]
    if missing:
        raise SystemExit(f"relaxation checkpoints missing for {len(missing)} row-configs, e.g. {missing[:5]}")
    tasks.sort(key=lambda t: -t[1].get("N", t[0]["meta"].get("N", 0)))
    print(f"{args.set} chunk {chunk}: {len(recs)} row-configs, {len(tasks)} starts on {args.workers} workers", flush=True)
    got = defaultdict(dict)
    fhs = {c: open(ORACLE / f"{args.set}_{c}{args.tag}.jsonl", "a") for c in configs}
    t0 = time.time()

    def finish(key):
        c, r = key
        rec = recs[key]
        meta = inputs[r]["meta"]
        out = {k: rec.get(k) for k in ("set", "row", "config", "gm_row_id", "material_id", "sg", "cell",
                                       "lattice_source", "species", "species_fallback", "e_true", "s2_skipped")}
        out.update(split=meta.get("split"), split_row=meta.get("split_row"), origin=meta["origin"], N=meta.get("N"), n_free=meta.get("n_free"), free_dof=meta.get("free_dof"),
                   sg_ok=meta.get("sg_ok"), starts=[got[key][i] for i in range(len(rec["starts"]))])
        if rec.get("s2_skipped") == "n_free0" and rec.get("cell") is not None:
            out["fixed"] = fixed_record(inputs[r], rec)
        out["secs"] = {"relax_gpu": rec.get("secs_relax"),
                       "polish_cpu": round(sum(s.get("t_cpu", 0) for s in out["starts"]), 2)}
        fhs[c].write(json.dumps(out) + "\n")
        fhs[c].flush()
        print(f"{c} row {r} done ({time.time() - t0:.0f} s)", flush=True)

    for key, rec in recs.items():
        if not rec["starts"]:
            finish(key)
    with mp.get_context("spawn").Pool(args.workers, initializer=_init) as pool:
        for (inp, rec, _), (i, s) in zip(tasks, pool.imap(run_task, tasks)):
            key = (rec["config"], rec["row"])
            got[key][i] = s
            if len(got[key]) == len(rec["starts"]):
                finish(key)


if __name__ == "__main__":
    main()
