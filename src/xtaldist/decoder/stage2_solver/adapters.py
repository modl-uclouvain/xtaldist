"""Ground truth, targets, cells and species per orbit for the stage-2 solver runs (DESIGN_solver.md §4).

Code paths are relative to this file (the inversion directory it sits in); data paths point to the run
directory xtaldist_inv (env XTALDIST_INV), which holds the caches, parquets and decoder states.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INV = HERE.parent
for p in (INV, INV / "common", INV / "wyckoff", INV / "n_sg", INV / "transport", INV / "coord_diffusion", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

RUN = Path(os.environ.get("XTALDIST_INV", "/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv"))
OUT = RUN / "stage2_solver"
CACHE = {s: RUN / "common" / "cache" / f"{s}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
         for s in ("train", "val", "test")}
PARQUET = {s: RUN / "data" / "alex_mp_20" / f"{s}.parquet" for s in ("train", "val", "test")}
DB = RUN.parent / "xtaldist_inv_gm" / "Testing" / "Alex-MP-20_structures.db"
HT = RUN / "eval_sets" / "ht" / "ht_rows.csv"
TRANSPORT = RUN / "heldout" / "oracle" / "transport_true.pkl"
HO_STATE = RUN / "heldout" / "state"
G304 = HERE / "gm_code" / "heldout_cells.csv"
K, KLAT, NEL = 50, 50, 89


# ─── ground truth and cache ────────────────────────────────────────────────

@lru_cache(maxsize=3)
def _parquet(split):
    import pandas as pd
    df = pd.read_parquet(PARQUET[split], columns=["positions", "cell", "atomic_numbers", "material_id"])
    return df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)


def material_id(split, row):
    return str(_parquet(split).iloc[int(row)]["material_id"])


def gt_dict(split, row):
    from pymatgen.core import Structure
    x = _parquet(split).iloc[int(row)]
    return Structure(np.vstack(x["cell"]).astype(float), [int(z) for z in x["atomic_numbers"]],
                     np.vstack(x["positions"]).astype(float), coords_are_cartesian=True).as_dict()


def cache_row(split, row):
    import h5py
    with h5py.File(CACHE[split], "r") as f:
        return {"r_vec": f["r_vector"][int(row)].astype(np.float64), "sg": int(f["sg"][int(row)]),
                "n": int(f["count"][int(row)]), "w": np.rint(f["wyckoff_hist"][int(row)]).astype(np.int32),
                "rec_prim": f["lattice_params"][int(row)].astype(float)}


def rext_targets(r_vec):
    import eval_pipeline_pruned as ep
    geom_t, chem_t, lat_t, prim_vol, _ = ep.extract_amd_targets(r_vec, k=K, k_lat=KLAT)
    return np.asarray(geom_t, float), np.asarray(chem_t, float), np.asarray(lat_t, float), float(prim_vol)


# ─── cells ─────────────────────────────────────────────────────────────────

def final_decoder_cell(rec_prim, sg):
    """Cell rule of the final decoder (copy of heldout/oracle/t1_fit.py final_decoder_cell)."""
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.symmetry.groups import SpaceGroup
    if not np.isfinite(rec_prim).all():
        return None, "none"
    if sg in (1, 2):
        return np.array(Lattice.from_parameters(*rec_prim).get_niggli_reduced_lattice().parameters, float), \
            "recovered_triclinic"
    sgo = SpaceGroup.from_int_number(sg)
    for tol in (0.01, 0.1):
        try:
            sga = SpacegroupAnalyzer(Structure(Lattice.from_parameters(*rec_prim), ["H"], [[0, 0, 0]]), symprec=tol)
            ok = sga.get_crystal_system() == sgo.crystal_system
            if not ok and sgo.crystal_system == "trigonal":
                ok = sga.get_lattice_type() == ("rhombohedral" if sgo.symbol.startswith("R") else "hexagonal")
            if ok:
                return np.array(sga.get_conventional_standard_structure().lattice.parameters, float), \
                    ("recovered" if tol == 0.01 else "recovered_0.1")
        except Exception:  # noqa: BLE001
            pass
    return None, "none"


def decoder_cell(cr, group=None, row=None):
    """Decoder cell for the true space group (t1_fit.py --final-cell rule). group/row set: the cached per-space-group
    fit of the held-out decoder state is used first (u252, r252); otherwise the fit is recomputed (g304)."""
    import pickle
    import eval_pipeline_pruned as ep
    import reconstruct_optimize as ro
    sg = cr["sg"]
    lat, src = final_decoder_cell(cr["rec_prim"], sg)
    fit_err = None
    if lat is None:
        _, _, lat_t, prim_vol = rext_targets(cr["r_vec"])
        st = None
        if group is not None:
            p = HO_STATE / f"{group}_N{cr['n']:02d}" / "state" / f"{row}.pkl"
            st = pickle.load(open(p, "rb")) if p.exists() else None
        if st is not None and sg in st["lattice"]:
            lp, fit_err = st["lattice"][sg]
            src = "fit_cached"
        else:
            lp, fit_err = ep.compute_lattice_amd_error(sg, prim_vol * ro.get_centering_factor(sg), lat_t, k_lat=KLAT)
            src = "fit"
        lat = None if lp is None else np.asarray(lp, float)
        if lat is None:
            src = "none"
    return lat, src, (None if fit_err is None else float(fit_err))


# ─── orbits and species ────────────────────────────────────────────────────

def norm_letter(l):
    return "A" if l == "α" else l


def extract_fp(s, sg, orbit_specs):
    """Free parameters of s in the orbit order of orbit_specs and its ITA conventional lattice
    (same as diagnostics/recon_fit/d3_basin.extract_fp)."""
    from wyckoff_params import params_for_orbit_specs, structure_free_params
    lat, orbits = structure_free_params(s, sg)
    return params_for_orbit_specs(orbits, orbit_specs), lat


def true_orbit_letters_species(gt, sg):
    """[(letter, element)] per orbit, in the order wyckoff_params._orbits lists them (the pairing order of
    params_for_orbit_specs)."""
    from wyckoff_params import _orbits
    ref, orbits = _orbits(gt, sg)
    fr = np.array(ref.frac_coords) % 1.0
    out = []
    for letter, c in orbits:
        d = np.abs(((fr - c[0]) + 0.5) % 1.0 - 0.5).max(1)
        out.append((norm_letter(letter), ref[int(np.argmin(d))].specie.symbol))
    return out


def true_species_for_specs(gt, sg, orbit_specs):
    """True element of each orbit of orbit_specs (same-letter orbits paired in order, as params_for_orbit_specs)."""
    pool = {}
    for letter, el in true_orbit_letters_species(gt, sg):
        pool.setdefault(letter, []).append(el)
    return [pool[norm_letter(o["letter"])].pop(0) for o in orbit_specs]


def element_index():
    from eval_pipeline import ELEMENT_LIST
    return {e: i for i, e in enumerate(ELEMENT_LIST[:NEL])}


def true_comp_counts(gt):
    """Composition (89,) of the primitive cell of gt (atom counts)."""
    ei = element_index()
    prim = gt.get_primitive_structure()
    c = np.zeros(NEL)
    for site in prim:
        c[ei[site.specie.symbol]] += 1
    return c


def one_hot_transport(sg, w, gt):
    """Transport matrix (27, 89) one-hot on the true elements of each Wyckoff letter (uniform when a letter
    carries several elements), DESIGN §4.3."""
    from wyckoff_masks import IDX_TO_WYCKOFF
    ei = element_index()
    by_letter = {}
    for letter, el in true_orbit_letters_species(gt, sg):
        by_letter.setdefault(letter, set()).add(el)
    tm = np.zeros((27, NEL))
    for i in range(27):
        if w[i] > 0:
            els = by_letter.get(norm_letter(IDX_TO_WYCKOFF[i]), set())
            for e in els:
                tm[i, ei[e]] = 1.0 / len(els)
    return tm


def specs_with_species(orbit_specs, species):
    """Copy of orbit_specs with one pure element per orbit (build_conventional_structure uses it)."""
    return [dict(o, composition={e: 1.0}, dominant=e) for o, e in zip(orbit_specs, species)]


def orbit_species_for_relax(orbit_specs, transport_matrix, comp_counts):
    """One element per orbit for the MACE relaxation (DESIGN §4.3). Among the assignments whose per-element atom
    counts equal the composition scaled to the candidate's conventional atom count, the one with the highest
    sum of mult * log p_transport. If none exists, the dominant element per orbit (species_fallback = 1).
    Returns (species list, fallback flag)."""
    from eval_pipeline import ELEMENT_LIST
    dom = [o["dominant"] for o in orbit_specs]
    mults = [int(o["multiplicity"]) for o in orbit_specs]
    m_conv = sum(mults)
    comp = np.asarray(comp_counts, float)
    if comp.sum() <= 0:
        return dom, 1
    scale = m_conv / comp.sum()
    tgt = comp * scale
    if np.any(np.abs(tgt - np.rint(tgt)) > 1e-6):
        return dom, 1
    tgt = np.rint(tgt).astype(int)
    els = [int(i) for i in np.flatnonzero(tgt)]
    logp = []
    for o in orbit_specs:
        row = np.asarray(transport_matrix[o["site_idx"]], float)
        p = row / row.sum() if row.sum() > 1e-12 else np.full(len(row), 1.0 / len(row))
        logp.append([float(np.log(p[e] + 1e-12)) for e in els])
    order = sorted(range(len(orbit_specs)), key=lambda i: -mults[i])
    memo = {}

    def best(j, rem):
        if j == len(order):
            return (0.0, ()) if not any(rem) else (-np.inf, None)
        key = (j, rem)
        if key in memo:
            return memo[key]
        i = order[j]
        res = (-np.inf, None)
        for a, e in enumerate(els):
            if rem[a] >= mults[i]:
                r2 = rem[:a] + (rem[a] - mults[i],) + rem[a + 1:]
                sc, path = best(j + 1, r2)
                if path is not None and sc + mults[i] * logp[i][a] > res[0]:
                    res = (sc + mults[i] * logp[i][a], (a,) + path)
        memo[key] = res
        return res

    sc, path = best(0, tuple(int(tgt[e]) for e in els))
    if path is None:
        return dom, 1
    sp = [None] * len(orbit_specs)
    for j, a in enumerate(path):
        sp[order[j]] = ELEMENT_LIST[els[a]]
    return sp, 0


def pyxtal_blueprint(orbit_specs, species):
    """pyxtal from_random arguments (species, numIons, sites) for one element per orbit, and the orbit index of each
    pyxtal atom site in the order pyxtal creates them (element by element, sites in list order)."""
    by_el, idx = {}, {}
    for i, (o, e) in enumerate(zip(orbit_specs, species)):
        by_el.setdefault(e, []).append(f"{int(o['multiplicity'])}{norm_letter(o['letter'])}")
        idx.setdefault(e, []).append(i)
    sp = list(by_el)
    return sp, [sum(int(l[:-1]) for l in by_el[e]) for e in sp], [by_el[e] for e in sp], [i for e in sp for i in idx[e]]


def n_free_of(sg, w):
    import reconstruct_optimize as ro
    from wyckoff_masks import IDX_TO_WYCKOFF
    return sum(int(w[i]) * len(ro.get_wyckoff_free_params(sg, IDX_TO_WYCKOFF[i])) for i in range(27) if w[i] > 0)


# ─── per-configuration solver inputs (oracle runs) ─────────────────────────

def solver_inputs(inp, cell_src, species_src):
    """Inputs of one oracle row-config for the solver: space group, cell, orbit specs with one element per orbit,
    targets, and the transport matrix / composition of the chemistry stage. inp is one entry of rows/<set>_inputs.pkl."""
    import eval_pipeline_pruned as ep
    cr = inp["cache"]
    sg = cr["sg"]
    geom_t, chem_t, _, _ = rext_targets(cr["r_vec"])
    lat, src, _ = inp["cells"][cell_src]
    if species_src == "transport":
        tm, comp = inp["transport"]["tm"], inp["transport"]["comp"]
        specs = ep.build_orbit_specs(sg, cr["w"], tm, NEL)
        species, fb = orbit_species_for_relax(specs, tm, comp)
    else:
        tm, comp = inp["tm_true"], inp["comp_true"]
        specs = ep.build_orbit_specs(sg, cr["w"], tm, NEL)
        species, fb = list(inp["true_species"]), 0
    return {"sg": sg, "cell": None if lat is None else np.asarray(lat, float), "lattice_source": src,
            "specs": specs, "sspecs": specs_with_species(specs, species), "species": species,
            "species_fallback": fb, "geom_t": geom_t, "chem_t": chem_t, "tm": tm, "comp": comp}
