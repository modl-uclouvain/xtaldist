"""Our coordinate fit on the solver-comparison rows (DESIGN_solver.md §6.1, O-A1..3 and O-C1..2).

Same procedure as heldout/oracle/t1_fit.py --final-cell (d1_fit.fit_all at the decoder budget "wide" and at "x10",
seed 42, every local minimum kept; chemistry with featuriser scoring on the 10 lowest-MSE minima and on every
framework-matching one; the decoder keeps the lowest-MSE minimum), parametrised by the cell (dec or true) and the
species source (transport: transport_true.pkl; true: one-hot transport matrix on the true elements of each Wyckoff
letter with the true composition, DESIGN §4.3). Every match flag is given under both matchers of match.py:
sel_sm / any_sm (default, full, as t1_fit), sel_sm_strict, sel_fw, sel_fw_strict, any_* likewise. O-A1 adds the
true-parameter polish in the decoder cell ("exact", as t1_fit).

Inputs come from rows/<set>_inputs.pkl (rows.py). Output: <run>/stage2_solver/oracle/<set>_<config>_ours.jsonl, one line
per row, resumable by row.

Run (orb_env, CPU): python oracle_ours.py --set u252 --configs O-A1 O-A2 O-A3 --n-jobs 64 [--limit 4] [--tag _test]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import adapters as A

warnings.filterwarnings("ignore")
sys.path.insert(0, str(A.INV / "diagnostics" / "recon_fit"))
CONFIGS = {"O-A1": ("u252", "dec", "transport", True), "O-A2": ("u252", "true", "true", False),
           "O-A3": ("u252", "dec", "true", False), "O-C1": ("g304", "true", "true", False),
           "O-C2": ("g304", "dec", "true", False)}
_ED = None


def element_dict():
    global _ED
    if _ED is None:
        from alexandria_dataset import load_element_embeddings
        _, _ED = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    return _ED


def jsonable(v):
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def species_inputs(inp, species):
    if species == "transport":
        return inp["transport"]["tm"], inp["transport"]["comp"]
    return inp["tm_true"], inp["comp_true"]


def run_row(inp, config):
    import d1_fit as d1
    import eval_pipeline_pruned as ep
    import reconstruct_optimize as ro
    from jax_polish import jax_polish_wyckoff
    from match import matchers
    from pymatgen.core import Structure
    _, cell_src, species, exact = CONFIGS[config]
    meta = inp["meta"]
    gt = Structure.from_dict(inp["gt"])
    M = matchers()
    cr = inp["cache"]
    sg = cr["sg"]
    out = {"set": meta["set"], "row": meta["row"], "split": meta.get("split"), "split_row": meta.get("split_row"),
           "config": config, "material_id": meta["material_id"],
           "origin": meta["origin"], "N": cr["n"], "sg": sg, "n_free": meta.get("n_free"),
           "free_dof": meta.get("free_dof")}
    geom_t, chem_t, _, _ = A.rext_targets(cr["r_vec"])
    lat, src, fit_err = inp["cells"][cell_src]
    out.update(cell=None if lat is None else [float(x) for x in lat], lattice_source=src,
               lattice_fit_error=jsonable(fit_err))
    tm, comp = species_inputs(inp, species)
    orbit_specs = ep.build_orbit_specs(sg, cr["w"], tm, A.NEL)
    _, bounds, n_free = ro.get_free_param_info(sg, orbit_specs)
    out["n_free"] = n_free

    def ev(p, L):
        try:
            s = ro.build_conventional_structure(sg, L, orbit_specs, list(p))
            a = ro.fast_amd_normalized(s.cart_coords, ro.lattice_params_to_cell(L), k=d1.K)
            return float(np.max(np.abs(a - geom_t[:d1.K]))), s
        except Exception:  # noqa: BLE001
            return None, None

    def fit(key, s):
        try:
            return bool(M[key].fit(gt, s))
        except Exception:  # noqa: BLE001
            return False

    def chem_match(s):
        r = {}
        try:
            cs = ro.optimize_chemistry_exact(s, orbit_specs, chem_t, comp, element_dict(), k=d1.K,
                                             transport_matrix=tm, num_elements=A.NEL, featuriser_scoring=True)
            r["chem_loss"] = ep._compute_amd_chem_loss(cs, chem_t, element_dict(), k=d1.K)
            r["sm_match"] = fit("default", cs)
            r["sm_match_strict"] = fit("strict", cs)
        except Exception as exc:  # noqa: BLE001
            r["chem_error"] = str(exc)[:200]
        return r

    if exact:  # true-parameter polish in the decoder cell (t1_fit "exact")
        ex = {}
        try:
            fp_true, lat_true = A.extract_fp(gt, sg, orbit_specs)
            ex["linf_true_at_true_cell"] = ev(fp_true, lat_true)[0]
            if lat is not None:
                ex["linf_true_at_dec_cell"] = ev(fp_true, lat)[0]
                p = fp_true if n_free == 0 else np.asarray(jax_polish_wyckoff(
                    sg, lat, orbit_specs, geom_t, np.asarray(fp_true), bounds, k=d1.K, maxiter=250,
                    wyckoff_db=ro.WYCKOFF_DB))
                linf, s = ev(p, lat)
                ex["polish_linf"] = linf
                if s is not None:
                    ex["polish_fw"] = fit("default_fw", s)
                    ex["polish_fw_strict"] = fit("strict_fw", s)
                    ex |= {"polish_" + k: v for k, v in chem_match(s).items()}
        except Exception as exc:  # noqa: BLE001
            ex["error"] = f"extract: {exc}"[:300]
        out["exact"] = {k: jsonable(v) for k, v in ex.items()}
    if lat is None:
        return out
    for name, (rm, sm_, rc, sc) in d1.SETTINGS.items():
        t0 = time.time()
        mins, _ = d1.fit_all(ro, sg, lat, orbit_specs, geom_t, rm, sm_, rc, sc)
        t_fit = time.time() - t0
        uniq = {}
        for m in sorted(mins, key=lambda m: m["mse"]):
            uniq.setdefault((round(m["linf"], 5), round(m["mse"], 9)), m)
        mins = list(uniq.values())
        for j, m in enumerate(mins):
            s = ro.build_conventional_structure(sg, lat, orbit_specs, list(m["fp"]))
            m["fw_match"] = fit("default_fw", s)
            m["fw_match_strict"] = fit("strict_fw", s)
            if j < d1.N_CHEM or m["fw_match"] or m["fw_match_strict"]:
                m |= chem_match(s)
        sel = mins[0] if mins else {}
        out[name] = {"t_fit_s": t_fit, "t_total_s": time.time() - t0, "n_minima": len(mins),
                     "sel_linf": sel.get("linf"), "sel_mse": sel.get("mse"),
                     "sel_fw": bool(sel.get("fw_match", False)), "sel_fw_strict": bool(sel.get("fw_match_strict", False)),
                     "sel_sm": bool(sel.get("sm_match", False)), "sel_sm_strict": bool(sel.get("sm_match_strict", False)),
                     "any_fw": any(m["fw_match"] for m in mins), "any_fw_strict": any(m["fw_match_strict"] for m in mins),
                     "any_sm": any(bool(m.get("sm_match")) for m in mins),
                     "any_sm_strict": any(bool(m.get("sm_match_strict")) for m in mins),
                     "minima": [{k: jsonable(v) for k, v in m.items() if k != "fp"}
                                | {"fp": list(map(float, m["fp"]))} for m in mins]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["u252", "g304"])
    ap.add_argument("--configs", nargs="+", required=True, choices=list(CONFIGS))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, help="smallest-N rows only (test)")
    ap.add_argument("--rows", type=int, nargs="+")
    ap.add_argument("--inputs", default=None, help="inputs pickle (default rows/<set>_inputs.pkl)")
    ap.add_argument("--tag", default="", help="suffix of the output files (tests)")
    args = ap.parse_args()
    inputs = pickle.load(open(args.inputs or A.OUT / "rows" / f"{args.set}_inputs.pkl", "rb"))
    od = A.OUT / "oracle"
    od.mkdir(parents=True, exist_ok=True)
    keys = sorted(inputs, key=lambda r: (-inputs[r]["meta"].get("N", 0), r))
    if args.rows:
        keys = [r for r in keys if r in args.rows]
    if args.limit:
        keys = keys[-args.limit:]
    jobs = []
    for c in args.configs:
        assert CONFIGS[c][0] == args.set, f"{c} is not a {args.set} configuration"
        fp = od / f"{args.set}_{c}_ours{args.tag}.jsonl"
        done = {json.loads(l)["row"] for l in open(fp) if l.strip()} if fp.exists() else set()
        jobs += [(r, c) for r in keys if r not in done and "cache" in inputs[r] and "cells" in inputs[r]]
    print(f"{len(jobs)} row-configs to run on {args.n_jobs} processes", flush=True)
    fhs = {c: open(od / f"{args.set}_{c}_ours{args.tag}.jsonl", "a") for c in args.configs}
    with ProcessPoolExecutor(args.n_jobs) as ex:
        futs = {ex.submit(run_row, inputs[r], c): (r, c) for r, c in jobs}
        for fut in as_completed(futs):
            r, c = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"set": args.set, "row": r, "config": c, "error": repr(exc)[:300]}
            fhs[c].write(json.dumps(res) + "\n")
            fhs[c].flush()
            print(f"{c} row {r} done", flush=True)


if __name__ == "__main__":
    main()
