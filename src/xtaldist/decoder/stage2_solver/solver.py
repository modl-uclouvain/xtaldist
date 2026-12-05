"""Core of the stage-2 solver (DESIGN_solver.md §3): symmetric starts, MACE relaxation, mapping to our Wyckoff free
parameters, polishes and the R>mace selection. Shared by the oracle runs (oracle_relax.py, oracle_polish.py) and the
pipeline hook (pipeline_hook.py).

Mapping of a relaxed start to our free parameters. The start is built by pyxtal in the candidate's conventional cell
and relaxed in its primitive cell. Each conventional site is matched to its primitive image, moved by that image's
displacement, and the free values of every orbit are read in the frame of the candidate cell with the reader of
coord_diffusion/wyckoff_params.py (origin shifts tried as there). The design's extract_fp (spglib refinement) is the
fallback; it fails whenever spglib's standard cell differs from the candidate cell (for example a non-reduced
monoclinic decoder cell), which the direct read avoids. Either result is accepted only if the structure rebuilt with
build_conventional_structure has the AMD_geom(50) of the relaxed structure to L-inf 1e-4 (fp_ok).
"""
from __future__ import annotations

import numpy as np

import adapters as A
import gm_port

FMAX, STEPS, TIE, K = 0.05, 60, 1e-3, 50
FP_TOL = 1e-4


def seeds_for(seed, n):
    """Per-start pyxtal seeds, drawn in order as in his driver (rng(seed).integers(2**31) per start). They are passed to
    pyxtal as random_state, because pyxtal 1.1.1 ignores `seed` for atomic crystals (see gm_port.py)."""
    rng = np.random.default_rng(int(seed))
    return [int(rng.integers(2**31)) for _ in range(n)]


def make_start(sg, cell, orbit_specs, species, seed):
    """One symmetric pyxtal start in the conventional cell `cell` (our orbit order). Returns (xc, orbit_order) or
    (None, None) when pyxtal fails or the start is invalid."""
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice as PXLattice
    sp, num, sites, order = A.pyxtal_blueprint(orbit_specs, species)
    xc = pyxtal()
    try:
        lat = PXLattice.from_para(*[float(x) for x in cell], ltype=gm_port._ltype(int(sg)))
        lat.random_state = np.random.default_rng(int(seed))  # pyxtal draws the free coordinates from it
        xc.from_random(3, int(sg), sp, num, sites=sites, lattice=lat, seed=int(seed), random_state=int(seed))
    except Exception:  # noqa: BLE001  (his driver keeps the start as invalid)
        return None, None
    if not xc.valid or len(xc.atom_sites) != len(orbit_specs):
        return None, None
    for a, i in zip(xc.atom_sites, order):
        o = orbit_specs[i]
        if a.wp.get_label() != f"{int(o['multiplicity'])}{A.norm_letter(o['letter'])}":
            return None, None
    return xc, order


def n_prim_expected(sg, orbit_specs):
    import reconstruct_optimize as ro
    return int(round(sum(int(o["multiplicity"]) for o in orbit_specs) / ro.get_centering_factor(int(sg))))


def relax_start(xc, order, n_prim, calc):
    """MACE relaxation of a pyxtal start in its primitive cell (his fallback to the conventional cell when the
    primitive has the wrong atom count), FIRE fmax 0.05, at most 60 steps, cell fixed. Returns a JSON-able dict with
    e (eV/atom), dmin, nsteps, the relaxed structure (as relaxed, primitive or conventional) and the relaxed
    conventional fractional coordinates of every orbit in our orbit order."""
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    conv = xc.to_pymatgen()
    prim = conv.get_primitive_structure()
    mode = "prim"
    if len(prim) != n_prim:
        prim, mode = conv, "conv"
    at = AseAtomsAdaptor.get_atoms(prim)
    at.calc = calc
    opt = FIRE(at, logfile=None)
    opt.run(fmax=FMAX, steps=STEPS)
    relaxed = AseAtomsAdaptor.get_structure(at)
    dm = relaxed.distance_matrix.copy()
    np.fill_diagonal(dm, np.inf)
    disp = np.asarray(relaxed.cart_coords) - np.asarray(prim.cart_coords)
    g0 = np.asarray(prim.frac_coords)
    orbit_frac = [None] * len(order)
    for a, i in zip(xc.atom_sites, order):
        cart = conv.lattice.get_cartesian_coords(np.asarray(a.coords, float))
        f = prim.lattice.get_fractional_coords(cart)
        d = f[:, None, :] - g0[None, :, :]
        j = np.argmin(np.abs(d - np.rint(d)).max(-1), axis=1)
        orbit_frac[i] = (conv.lattice.get_fractional_coords(cart + disp[j]) % 1.0).tolist()
    return {"e": float(at.get_potential_energy()) / len(at), "dmin": float(dm.min()), "nsteps": int(opt.nsteps),
            "mode": mode, "relaxed": relaxed.as_dict(), "orbit_frac": orbit_frac}


def amd50(struct):
    import reconstruct_optimize as ro
    return ro.fast_amd_normalized(np.asarray(struct.cart_coords), np.asarray(struct.lattice.matrix), k=K)


def read_fp(sg, cell, orbit_specs, orbit_frac, relaxed):
    """Free parameters of the relaxed start in the candidate cell (our orbit order). Returns (fp, method) with
    method "direct", "extract" or None (no accepted mapping; fp_ok = 0)."""
    import reconstruct_optimize as ro
    import wyckoff_params as wp
    a_rel = amd50(relaxed)

    def ok(fp):
        try:
            s = ro.build_conventional_structure(int(sg), cell, orbit_specs, list(fp))
            return bool(np.max(np.abs(amd50(s) - a_rel)) < FP_TOL)
        except Exception:  # noqa: BLE001
            return False

    for t in wp.SHIFTS:
        fp = []
        for o, c in zip(orbit_specs, orbit_frac):
            v = wp._read(int(sg), o["letter"], (np.asarray(c) + t) % 1.0, ro.WYCKOFF_DB, ro.get_wyckoff_seed_coords)
            if v is None:
                break
            fp += list(v)
        else:
            if ok(fp):
                return np.asarray(fp, float), "direct"
    try:
        fp, _ = A.extract_fp(relaxed, int(sg), orbit_specs)
        if ok(fp):
            return np.asarray(fp, float), "extract"
    except Exception:  # noqa: BLE001
        pass
    return None, None


def wr_polish(sg, cell, orbit_specs, geom_t, fp):
    """Our Wyckoff-space JAX polish against the AMD_geom block of R_ext (as in the decoder, maxiter 250).
    Returns (fp_polished, resid_l2, linf)."""
    import reconstruct_optimize as ro
    from jax_polish import jax_polish_wyckoff
    _, bounds, _ = ro.get_free_param_info(int(sg), orbit_specs)
    p = np.asarray(jax_polish_wyckoff(int(sg), cell, orbit_specs, geom_t, np.asarray(fp, float), bounds, k=K,
                                      maxiter=250, wyckoff_db=ro.WYCKOFF_DB))
    d = amd50(ro.build_conventional_structure(int(sg), cell, orbit_specs, list(p))) - np.asarray(geom_t)[:K]
    return p, float(np.linalg.norm(d)), float(np.max(np.abs(d)))


def p1g_polish(relaxed, gmR):
    """His polish (polish_motif on all 3n fractional coordinates of the relaxed primitive cell against geo_R)."""
    import gm_xtaldist.jax as xj
    from pymatgen.core import Lattice, Structure
    xj.enable_x64()
    cell = np.array(relaxed.lattice.matrix)
    f_pol, res = xj.polish_motif(cell, np.array(relaxed.frac_coords), np.zeros((len(relaxed), 1)), gmR,
                                 k=gm_port.KD, w_chem=0.0, k_lat=gm_port.KLD, n_shell=3)
    return Structure(Lattice(cell), [x.symbol for x in relaxed.species], f_pol), float(res)


def select_r_mace(starts, resid_key, tie=TIE):
    """His R>mace rule: lowest polish residual, near-ties (within tie) broken by the lowest relaxed MACE energy.
    starts: list of dicts with "e" and resid_key (None when unavailable). Returns the index or None."""
    ok = [i for i, s in enumerate(starts) if s.get("e") is not None and s.get(resid_key) is not None]
    if not ok:
        return None
    rmin = min(starts[i][resid_key] for i in ok)
    return min((i for i in ok if starts[i][resid_key] <= rmin + tie), key=lambda i: starts[i]["e"])
