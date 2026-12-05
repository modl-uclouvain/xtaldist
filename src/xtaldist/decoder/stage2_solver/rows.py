"""Row sets, inputs and adapter checks of the solver comparison (DESIGN_solver.md §4.1, §4.2, test T2).

Writes, under <run>/stage2_solver/rows/ (run = xtaldist_inv):
  <set>.csv          set, row (key: our test row id for u252, his DB row id for g304), split_row (index into the
                     split's cache and filtered parquet), split, gm_row_id, material_id, origin, N, sg_cache, sg_pyxtal, n_free, free_dof, chunk,
                     dec_cell_source, and the checks (flagged, never dropped): db_match (DB and parquet structures
                     match under the strict matcher), count_ok (standardised primitive count = cache count), sg_ok
                     (pyxtal space group of the DB structure = cache space group), true_rebuild (true free parameters,
                     true cell and true species rebuild the ground truth under the strict matcher), start_ok_<cell>
                     (one pyxtal start per cell, true species, maps back to our free parameters with fp_ok),
                     start_ok_transport (u252: same with the transport species), species_fallback (u252)
  <set>_inputs.pkl   per row: ground truth, cache row, both cells, true species per orbit, one-hot transport matrix,
                     true composition, transport matrix and composition of transport_true.pkl (u252)
Sets: u252 (ht_rows.csv group unseen, test split), g304 (his heldout_cells.csv, split from the DB).
free_dof is his definition (pyxtal, sum of wp.get_dof() over the orbits of the standardised structure), used for his
BINS; n_free is the free-parameter count of our Wyckoff database for the cache histogram (equal unless flagged).

Run (orb_env, CPU): python rows.py [--sets u252 g304] [--limit N] [--n-jobs J]
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sqlite3
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import adapters as A

warnings.filterwarnings("ignore")
ROWS = A.OUT / "rows"
CHUNK = 8
FIELDS = ["set", "row", "split_row", "split", "gm_row_id", "material_id", "origin", "N", "sg_cache", "sg_pyxtal", "n_free",
          "free_dof", "chunk", "dec_cell_source", "db_match", "count_ok", "sg_ok", "true_rebuild", "start_ok_dec",
          "start_ok_true", "start_ok_transport", "species_fallback", "error"]


def db_index():
    """material_id -> (DB id, split), read once from the ASE DB through sqlite (read-only)."""
    c = sqlite3.connect(f"file:{A.DB}?mode=ro", uri=True)
    mid = dict(c.execute("select id, value from text_key_values where key='material_id'").fetchall())
    spl = dict(c.execute("select id, value from text_key_values where key='split'").fetchall())
    return {m: (i, spl.get(i)) for i, m in mid.items()}


def start_ok(sg, cell, specs, species, seed):
    """One pyxtal start (no relaxation) maps back to our free parameters with the fp_ok check."""
    import solver as S
    from pymatgen.core import Structure
    xc, order = S.make_start(sg, cell, specs, species, seed)
    if xc is None:
        return 0
    conv = xc.to_pymatgen()
    orbit_frac = [None] * len(order)
    for a, i in zip(xc.atom_sites, order):
        orbit_frac[i] = np.asarray(a.coords, float) % 1.0
    fp, _ = S.read_fp(sg, cell, specs, orbit_frac, Structure.from_dict(conv.as_dict()))
    return int(fp is not None)


def build_row(job):
    """Inputs and checks of one row. job = (set, row, split, gm_row_id, material_id, gt_dict, transport or None)."""
    import eval_pipeline_pruned as ep
    import gm_port
    import reconstruct_optimize as ro
    import solver as S
    from ase.db import connect
    from match import matchers
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from pyxtal import pyxtal
    st, row, split, gid, mid, gtd, tr = job
    # key of the row in every output: our test-split row id for u252, his DB row id for g304 (rows of different
    # splits can share an index); split_row is the index into the split's cache and filtered parquet
    out = {"set": st, "row": row if st == "u252" else gid, "split_row": row, "split": split, "gm_row_id": gid,
           "material_id": mid,
           "origin": "mp" if mid.startswith("mp-") else "alex"}
    inp = {"gt": gtd}
    try:
        gt = Structure.from_dict(gtd)
        cr = A.cache_row(split, row)
        sg = cr["sg"]
        inp["cache"] = cr
        out.update(N=cr["n"], sg_cache=sg, n_free=A.n_free_of(sg, cr["w"]))
        prim = gm_port.standardize(gt)
        x = pyxtal()
        x.from_seed(prim)
        out.update(sg_pyxtal=x.group.number, free_dof=int(sum(s.wp.get_dof() for s in x.atom_sites)),
                   count_ok=int(len(prim) == cr["n"]))
        if gid is not None:
            with connect(A.DB) as db:
                dbs = AseAtomsAdaptor.get_structure(db.get(id=int(gid)).toatoms())
            out["db_match"] = int(bool(matchers()["strict"].fit(gt, dbs)))
            out["sg_ok"] = int(gm_port.blueprint(gm_port.standardize(dbs))[0] == sg)
        tm1 = A.one_hot_transport(sg, cr["w"], gt)
        specs = ep.build_orbit_specs(sg, cr["w"], tm1, A.NEL)
        sp = A.true_species_for_specs(gt, sg, specs)
        fp, lat_true = A.extract_fp(gt, sg, specs)
        lat_dec, src, fit_err = A.decoder_cell(cr, "unseen" if st == "u252" else None, row)
        inp.update(true_species=sp, tm_true=tm1, comp_true=A.true_comp_counts(gt), fp_true=np.asarray(fp, float),
                   cells={"true": (np.asarray(lat_true, float), "true", None), "dec": (lat_dec, src, fit_err)})
        out["dec_cell_source"] = src
        s = ro.build_conventional_structure(sg, lat_true, A.specs_with_species(specs, sp), list(fp))
        out["true_rebuild"] = int(bool(matchers()["strict"].fit(gt, s)))
        seed = S.seeds_for((gid or row) + gm_port.SEED_OFFSET, 1)[0]
        sspecs = A.specs_with_species(specs, sp)
        out["start_ok_true"] = start_ok(sg, lat_true, sspecs, sp, seed)
        out["start_ok_dec"] = start_ok(sg, lat_dec, sspecs, sp, seed) if lat_dec is not None else 0
        if tr is not None:
            assert tr["sg"] == sg and np.array_equal(np.rint(tr["wyckoff_hist"]), cr["w"]), "transport row mismatch"
            inp["transport"] = {"tm": tr["transport_matrix"], "comp": tr["comp"]}
            tspecs = ep.build_orbit_specs(sg, cr["w"], tr["transport_matrix"], A.NEL)
            tsp, fb = A.orbit_species_for_relax(tspecs, tr["transport_matrix"], tr["comp"])
            out["species_fallback"] = fb
            out["start_ok_transport"] = (start_ok(sg, lat_dec, A.specs_with_species(tspecs, tsp), tsp, seed)
                                         if lat_dec is not None else 0)
    except Exception as exc:  # noqa: BLE001  (flagged in the csv, never dropped)
        out["error"] = repr(exc)[:200]
    return out, inp


def jobs_for(name, limit, only=None):
    import pandas as pd
    idx = db_index()
    if name == "u252":
        ht = pd.read_csv(A.HT)
        ht = ht[ht["group"] == "unseen"].sort_values(["N", "row"])
        rows = [("test", int(r)) for r in ht["row"]]
        tr = pickle.load(open(A.TRANSPORT, "rb"))
    else:
        g = list(csv.DictReader(open(A.G304)))
        rows, tr = [], {}
        for r in g:
            gid = int(r["row_id"])
            mid = r["mp_id"]
            ent = idx.get(mid)
            assert ent is not None and ent[0] == gid, f"his row {gid} {mid} not in the DB index"
            rows.append((ent[1], mid, gid))
    out = []
    for item in rows:
        if only and item[1 if name == "u252" else 2] not in only:
            continue
        if name == "u252":
            split, row = item
            mid = A.material_id(split, row)
            gid = idx.get(mid, (None,))[0]
            out.append((name, row, split, gid, mid, A.gt_dict(split, row), tr[row]))
        else:
            split, mid, gid = item
            df = A._parquet(split)
            hit = np.flatnonzero(df["material_id"].values == mid)
            assert len(hit) == 1, f"{mid}: {len(hit)} parquet rows in {split}"
            row = int(hit[0])
            out.append((name, row, split, gid, mid, A.gt_dict(split, row), None))
    assert len({j[1] if name == "u252" else j[3] for j in out}) == len(out), "duplicate row keys"
    if limit:
        out = sorted(out, key=lambda j: len(j[5]["sites"]))[:limit]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["u252", "g304"])
    ap.add_argument("--limit", type=int, help="smallest rows only (test); writes <set>_test.csv / _test_inputs.pkl")
    ap.add_argument("--rows", type=int, nargs="+", help="only these rows (u252: our row ids; g304: his row_id); test")
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    ROWS.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        jobs = jobs_for(name, args.limit, args.rows)
        if args.n_jobs > 1:
            with ProcessPoolExecutor(args.n_jobs) as ex:
                res = list(ex.map(build_row, jobs, chunksize=2))
        else:
            res = [build_row(j) for j in jobs]
        recs = [r for r, _ in res]
        order = sorted(range(len(recs)), key=lambda i: (recs[i].get("N", 0), recs[i]["row"]))
        nc = int(np.ceil(len(order) / CHUNK))
        for k, i in enumerate(order):
            recs[i]["chunk"] = k % nc
        tag = f"{name}_test" if (args.limit or args.rows) else name
        with open(ROWS / f"{tag}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(recs)
        inputs = {r["row"]: dict(inp, meta=r) for r, inp in res}
        tmp = ROWS / f"{tag}_inputs.pkl.tmp"
        pickle.dump(inputs, open(tmp, "wb"))
        tmp.replace(ROWS / f"{tag}_inputs.pkl")
        n = len(recs)
        print(f"{tag}: {n} rows, {nc} chunks")
        for k in ("db_match", "count_ok", "sg_ok", "true_rebuild", "start_ok_dec", "start_ok_true",
                  "start_ok_transport", "species_fallback"):
            v = [r.get(k) for r in recs if r.get(k) is not None]
            if v:
                print(f"  {k}: {sum(v)}/{len(v)}")
        print(f"  errors: {sum(1 for r in recs if r.get('error'))}; n_free != free_dof: "
              f"{sum(1 for r in recs if r.get('n_free') is not None and r.get('n_free') != r.get('free_dof'))}")
        print(f"  origin mp: {sum(r['origin'] == 'mp' for r in recs)}; dec cell sources: "
              f"{dict(zip(*np.unique([str(r.get('dec_cell_source')) for r in recs], return_counts=True)))}")


if __name__ == "__main__":
    main()
