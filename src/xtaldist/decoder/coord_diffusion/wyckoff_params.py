"""Free Wyckoff parameters of a structure in the setting of the pipeline's Wyckoff database (ITA standard).

The structure is brought to spglib's refined (ITA standard) cell; orbits come from its symmetrised structure.
For each orbit the free values are read from a site whose coordinates match the database representative
expression and accepted only if the full orbit rebuilt from the database reproduces the site set. If an orbit is
not reproduced, origin shifts t in {0, 1/4, 1/2, 3/4}^3 are tried for the whole structure (equivalent origins
of the conventional cell).
"""
from __future__ import annotations

import itertools

import numpy as np

SHIFTS = [np.zeros(3)] + [np.array(t) for t in itertools.product((0, .25, .5, .75), repeat=3) if any(t)]


def _orbits(s, sg):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    for tol in (0.01, 0.05, 0.1):
        sga = SpacegroupAnalyzer(s, symprec=tol)
        if sga.get_space_group_number() != sg:
            continue
        ref = sga.get_refined_structure()
        sym = SpacegroupAnalyzer(ref, symprec=tol).get_symmetrized_structure()
        return ref, [(w[-1], np.array([x.frac_coords for x in g]) % 1.0)
                     for w, g in zip(sym.wyckoff_symbols, sym.equivalent_sites)]
    raise ValueError("space group not reproduced")


def _read(sg, letter, coords, db, seed_coords):
    wp = db.get_wyckoff_position(sg, letter)
    if wp is None:
        return None
    names = wp.free_params
    rep = [c.replace(" ", "") for c in wp.algebraic_coordinates[0].split(",")]
    comp = {n: next((i for i, c in enumerate(rep) if c == n), None) for n in names}
    if None in comp.values():
        return None
    for p in coords:
        vals = {n: float(p[comp[n]] % 1.0) for n in names}
        built = np.array(seed_coords(sg, letter, vals), float).reshape(-1, 3) % 1.0
        if len(built) != len(coords):
            return None
        d = np.abs(((built[:, None, :] - coords[None, :, :]) + 0.5) % 1.0 - 0.5).max(-1)
        if d.min(1).max() < 2e-3:
            return [vals[n] for n in names]
    return None


def structure_free_params(s, sg):
    """Return (lattice_params, [(letter, [free values in database name order]), ...])."""
    import reconstruct_optimize as ro
    ref, orbits = _orbits(s, sg)
    for t in SHIFTS:
        out = []
        for letter, c in orbits:
            v = _read(sg, letter, (c + t) % 1.0, ro.WYCKOFF_DB, ro.get_wyckoff_seed_coords)
            if v is None:
                break
            out.append((letter, v))
        else:
            return np.array(ref.lattice.parameters, float), out
    raise ValueError("orbits not reproduced under any origin shift")


def params_for_orbit_specs(orbits, orbit_specs):
    """Flat free-parameter vector in the order of the pipeline's orbit_specs (same-letter orbits paired in order)."""
    norm = lambda l: "A" if l == "α" else l  # DB/spglib 'A' == pipeline 'α'
    pool = {}
    for letter, v in orbits:
        pool.setdefault(norm(letter), []).append(list(v))
    fp = []
    for o in orbit_specs:
        fp += pool[norm(o["letter"])].pop(0)
    return np.array(fp)
