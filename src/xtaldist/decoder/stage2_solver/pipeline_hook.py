"""Stage-2 solver inside the decoder (eval_pipeline_pruned.py --stage2_solver gm; DESIGN_solver.md §5).

For one candidate (space group, Wyckoff histogram, transport matrix, decoder cell): 32 symmetric starts with one element
per orbit (adapters.orbit_species_for_relax), MACE relaxation on the GPU in the main process, mapping to our Wyckoff
free parameters, our Wyckoff-space polish against the AMD_geom block of R_ext in a spawn pool of CPU workers, and his
R>mace rule (lowest L2 residual, near-ties within 1e-3 broken by the lowest relaxed MACE energy). The selected free
values replace the output of optimize_wyckoff_params; the chemistry pass is unchanged. Fixed before any run: MACE small,
32 starts, Wr polish, R>mace with tie 1e-3, FIRE fmax 0.05 and 60 steps.

Fallbacks (counted by the summary): no free parameter (s2_skipped = n_free0) and no valid start / no mapped start
(fallback = no_valid_start / no_fp) return None and the caller runs optimize_wyckoff_params. An exception is written to
log["error"] (type and last traceback lines) and re-raised, so reconstruct_candidate records a failed candidate.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

import adapters as A
import solver as S

N_STARTS_DEFAULT, SEED_DEFAULT = 32, 5_000_011
_SEEN = set()


def _init_worker():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")


def _polish(task):
    """Wr polish of one start in a worker. Returns (fp, resid_l2, linf, seconds, first call for this shape)."""
    sg, cell, specs, geom_t, fp = task
    shape = (sum(int(o["multiplicity"]) for o in specs), len(fp))
    first = shape not in _SEEN
    _SEEN.add(shape)
    t0 = time.time()
    p, l2, li = S.wr_polish(sg, cell, specs, geom_t, fp)
    return p.tolist(), l2, li, time.time() - t0, first


class Context:
    def __init__(self, args, save_dir):
        import mace_calc
        self.n_starts = int(args.s2_starts)
        self.seed = int(args.s2_seed)
        self.workers = int(args.s2_workers)
        self.calc = mace_calc.get_calc(args.s2_mace_model, args.s2_device)
        self.pool = None
        self._new_pool()
        self.fh = open(save_dir / "s2_starts.jsonl", "a")

    def _new_pool(self):
        if self.workers > 0:
            self.pool = mp.get_context("spawn").Pool(self.workers, initializer=_init_worker)

    def reset(self):
        """After a row timeout: terminate and recreate the pool, release cached GPU memory."""
        import torch
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self._new_pool()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def solve(self, sg, cell, orbit_specs, geom_t, transport_matrix, comp_hist, row, rank, is_true, log):
        try:
            return self._solve(sg, cell, orbit_specs, geom_t, transport_matrix, comp_hist, row, rank, is_true, log)
        except Exception as exc:
            log["error"] = f"{type(exc).__name__}: {exc}"[:200] + " | " + \
                " / ".join(traceback.format_exc().strip().splitlines()[-3:])[:400]
            raise

    def _solve(self, sg, cell, orbit_specs, geom_t, tm, comp, row, rank, is_true, log):
        import reconstruct_optimize as ro
        from pymatgen.core import Structure
        log.update(n_valid=0, n_fp_ok=0, sel_start=None, sel_e=None, sel_resid_l2=None, sel_linf=None, min_linf=None,
                   n_near_tie=0, species_fallback=None, fallback=None, error=None, s2_skipped=None,
                   t_starts_s=0.0, t_mace_s=0.0, t_polish_s=0.0, t_compile_s=0.0)
        if ro.get_free_param_info(int(sg), orbit_specs)[2] == 0:
            log["s2_skipped"] = "n_free0"
            return None
        species, fb = A.orbit_species_for_relax(orbit_specs, tm, comp)
        log["species_fallback"] = fb
        specs = A.specs_with_species(orbit_specs, species)
        cell = np.asarray(cell, float)
        n_prim = S.n_prim_expected(sg, specs)
        starts = []
        for sd in S.seeds_for(self.seed + 1000 * int(row) + int(rank), self.n_starts):
            s = {"valid": 0}
            t0 = time.time()
            xc, order = S.make_start(sg, cell, specs, species, sd)
            log["t_starts_s"] += time.time() - t0
            if xc is not None:
                t0 = time.time()
                r = S.relax_start(xc, order, n_prim, self.calc)
                log["t_mace_s"] += time.time() - t0
                fp, _ = S.read_fp(sg, cell, specs, r["orbit_frac"], Structure.from_dict(r["relaxed"]))
                s.update(valid=1, e=r["e"], dmin=r["dmin"], fp_ok=int(fp is not None),
                         fp=None if fp is None else fp.tolist())
            starts.append(s)
        idx = [i for i, s in enumerate(starts) if s.get("fp_ok")]
        log.update(n_valid=sum(s["valid"] for s in starts), n_fp_ok=len(idx))
        if idx:
            tasks = [(int(sg), cell, specs, geom_t, np.asarray(starts[i]["fp"])) for i in idx]
            t0 = time.time()
            res = self.pool.map_async(_polish, tasks).get(timeout=36000) if self.pool is not None \
                else [_polish(t) for t in tasks]
            log["t_polish_s"] = time.time() - t0
            rest = [r[3] for r in res if not r[4]]
            base = float(np.median(rest)) if rest else 0.0
            log["t_compile_s"] = float(sum(max(0.0, r[3] - base) for r in res if r[4]))
            for i, (p, l2, li, _, _) in zip(idx, res):
                starts[i].update(fp_pol=p, resid_l2=l2, linf=li)
        self.fh.write(json.dumps({"row": int(row), "rank": int(rank), "sg": int(sg), "is_true": bool(is_true),
                                  "species": species, "species_fallback": fb,
                                  "starts": [{k: s.get(k) for k in ("valid", "e", "dmin", "fp_ok", "resid_l2", "linf",
                                                                     "fp_pol")} for s in starts]}) + "\n")
        self.fh.flush()
        if not log["n_valid"]:
            log["fallback"] = "no_valid_start"
            return None
        if not idx:
            log["fallback"] = "no_fp"
            return None
        sel = S.select_r_mace(starts, "resid_l2")
        rmin = min(starts[i]["resid_l2"] for i in idx)
        log.update(sel_start=sel, sel_e=starts[sel]["e"], sel_resid_l2=starts[sel]["resid_l2"],
                   sel_linf=starts[sel]["linf"], min_linf=min(starts[i]["linf"] for i in idx),
                   n_near_tie=sum(1 for i in idx if starts[i]["resid_l2"] <= rmin + S.TIE))
        return list(starts[sel]["fp_pol"])
