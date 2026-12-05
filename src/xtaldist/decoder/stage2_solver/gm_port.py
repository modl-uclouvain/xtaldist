"""Functions ported from G.-M. Rignanese's stage-2 solver bundle (received 2026-11-29).

Source files (GM_feedback_29-11/solver_extracted/xtaldist_GM_stage2_solver/Experiments/jax/):
  blueprint_reconstruct.py  _ltype (l. 47-54), geo_R (l. 57-58), blueprint (l. 61-68),
                            blueprint_lattice (l. 71-77), MATCH (l. 40)
  blueprint_ablation.py     run_one (l. 31-87), ported as relax_faithful + polish_faithful
The code is the author's; the only changes are that the vendored package is imported as gm_xtaldist,
the DB path and the MACE calculator are parameters, and run_one is split at the MACE/polish boundary
(relax_faithful on the GPU, polish_faithful on the CPU) with the same per-start operations.
One deviation. pyxtal 1.1.1 ignores the `seed` argument of from_random for atomic crystals (only `random_state` is
passed on to random_crystal), and the free coordinates are drawn from the random generator of the Lattice object passed
in, which from_para creates unseeded. His starts therefore cannot be regenerated from his seeds (checked 2026-12-01:
two calls with the same seed give different coordinates). The same per-start integer is passed as random_state and
seeds the lattice generator, which makes the starts reproducible and leaves their distribution unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

GM_SRC = Path(__file__).resolve().parent / "gm_code" / "src"
if str(GM_SRC) not in sys.path:
    sys.path.insert(0, str(GM_SRC))

KD, KLD = 30, 40          # blueprint_reconstruct.py l. 38
SEED_OFFSET = 5_000_011   # run_heldout.sh (ALLPOL_SEED)
K_STARTS = 32             # blueprint_ablation.py l. 20 (ALLPOL_K)

SYS_RANGE = {"triclinic": (1, 3), "monoclinic": (3, 16), "orthorhombic": (16, 75),
             "tetragonal": (75, 143), "trigonal": (143, 168), "hexagonal": (168, 195),
             "cubic": (195, 231)}


def _ltype(sg):
    for name, (lo, hi) in SYS_RANGE.items():
        if lo <= sg < hi:
            return "hexagonal" if name == "trigonal" else name
    return "triclinic"


def match_strict():
    """His MATCH (blueprint_reconstruct.py l. 40)."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    return StructureMatcher(ltol=0.05, stol=0.1, angle_tol=2, primitive_cell=True, scale=False)


def geo_R(struct):
    from gm_xtaldist import representation_vector
    return representation_vector(struct, k=KD, w_chem=0.0, k_lat=KLD)


def standardize(struct):
    from gm_xtaldist.io import standardize as _std
    return _std(struct)


def blueprint(prim):
    from pyxtal import pyxtal
    x = pyxtal(); x.from_seed(prim)
    by_el = {}
    for site in x.atom_sites:
        by_el.setdefault(str(site.specie), []).append(site.wp.get_label())
    species = list(by_el)
    numIons = [sum(int(l[:-1]) for l in by_el[e]) for e in species]
    return x.group.number, species, numIons, [by_el[e] for e in species]


def blueprint_lattice(prim, sg):
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice as PXLattice
    x = pyxtal(); x.from_seed(prim)
    return PXLattice.from_para(*x.lattice.get_para(degree=True), ltype=_ltype(sg))


def db_prim(db_path, rid):
    """standardize(DB structure), as in run_one (l. 45-46)."""
    from ase.db import connect
    from pymatgen.io.ase import AseAtomsAdaptor
    with connect(db_path) as db:
        return standardize(AseAtomsAdaptor.get_structure(db.get(id=int(rid)).toatoms()))


def relax_faithful(prim, rid, calc, k=K_STARTS, seed_offset=SEED_OFFSET):
    """MACE half of run_one (l. 43-66, 79-85): starts, FIRE relaxation, e, dmin, e_true.
    Returns the per-start records (his keys) with the relaxed primitive structure as a dict."""
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    from pyxtal import pyxtal
    rng = np.random.default_rng(int(rid) + seed_offset)
    sg, species, numIons, site_list = blueprint(prim)
    pxlat = blueprint_lattice(prim, sg)
    starts = []
    for _ in range(k):
        s = {"valid": 0, "e": None, "dmin": None, "nsteps": None, "relaxed": None, "start": None}
        try:
            sd = int(rng.integers(2**31))
            pxlat.random_state = np.random.default_rng(sd)
            xc = pyxtal(); xc.from_random(3, sg, species, numIons, sites=site_list,
                                          lattice=pxlat, seed=sd, random_state=sd)
            if xc.valid:
                candp = xc.to_pymatgen().get_primitive_structure()
                if len(candp) != len(prim):
                    candp = xc.to_pymatgen()
                s["start"] = candp.as_dict()
                at = AseAtomsAdaptor.get_atoms(candp); at.calc = calc
                opt = FIRE(at, logfile=None); opt.run(fmax=0.05, steps=60)
                relaxed = AseAtomsAdaptor.get_structure(at)
                dm = relaxed.distance_matrix; np.fill_diagonal(dm, np.inf)
                s.update(valid=1, e=float(at.get_potential_energy()) / len(at), dmin=float(dm.min()),
                         nsteps=int(opt.nsteps), relaxed=relaxed.as_dict())
        except Exception:  # noqa: BLE001  (his driver keeps the start as invalid)
            pass
        starts.append(s)
    e_true = None
    try:
        at = AseAtomsAdaptor.get_atoms(prim); at.calc = calc
        FIRE(at, logfile=None).run(fmax=0.05, steps=60)
        e_true = float(at.get_potential_energy()) / len(at)
    except Exception:  # noqa: BLE001
        pass
    return {"sg": sg, "species": species, "numIons": numIons, "sites": site_list,
            "cell": list(pxlat.get_para(degree=True)), "starts": starts, "e_true": e_true}


def polish_faithful(relaxed, prim, R_T):
    """Polish half of run_one (l. 67-73): rfit, iso_stage2, polish_motif, iso (his argument order)."""
    import gm_xtaldist.jax as xj
    from pymatgen.core import Lattice, Structure
    xj.enable_x64()
    m = match_strict()
    out = {"rfit": float(np.linalg.norm(geo_R(relaxed) - R_T)), "iso_stage2": int(m.fit(relaxed, prim))}
    cell = np.array(relaxed.lattice.matrix); frac = np.array(relaxed.frac_coords)
    f_pol, res_pos = xj.polish_motif(cell, frac, np.zeros((len(relaxed), 1)), R_T,
                                     k=KD, w_chem=0.0, k_lat=KLD, n_shell=3)
    polished = Structure(Lattice(cell), [x.symbol for x in relaxed.species], f_pol)
    out.update(rfit_polish=float(res_pos), iso=int(m.fit(polished, prim)))
    return out, polished


def start_valid_flags(prim, rid, k=K_STARTS, seed_offset=SEED_OFFSET):
    """Pre-MACE part of run_one: per-start pyxtal validity and start coordinates (T1 port check)."""
    from pyxtal import pyxtal
    rng = np.random.default_rng(int(rid) + seed_offset)
    sg, species, numIons, site_list = blueprint(prim)
    pxlat = blueprint_lattice(prim, sg)
    out = []
    for _ in range(k):
        try:
            sd = int(rng.integers(2**31))
            pxlat.random_state = np.random.default_rng(sd)
            xc = pyxtal(); xc.from_random(3, sg, species, numIons, sites=site_list,
                                          lattice=pxlat, seed=sd, random_state=sd)
            out.append((int(bool(xc.valid)), np.array(xc.to_pymatgen().frac_coords) if xc.valid else None))
        except Exception:  # noqa: BLE001
            out.append((0, None))
    return out
