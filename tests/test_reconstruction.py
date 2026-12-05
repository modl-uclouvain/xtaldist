"""
Tests for the reconstruction (inversion) pipeline.

The headline test is a full round-trip: Nb3Ir.cif -> reciprocal fingerprint ->
reconstructed pymatgen Structure, asserting the lattice, atomic coordinates and
Nb/Ir chemistry are recovered.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist.reciprocal import compute_fingerprint, metric_tensor
from xtaldist.reconstruction import (
    assign_atomic_numbers,
    lattice_from_metric_tensor,
    metric_tensor_from_dhkl,
    reconstruct_structure,
    solve_atomic_numbers,
)

CIFS = Path(__file__).parent / "cifs"
NB3IR = CIFS / "Nb3Ir.cif"


@pytest.fixture(scope="module")
def nb3ir() -> Structure:
    return Structure.from_file(str(NB3IR))


# ── Phase 1: lattice recovery ─────────────────────────────────────────────────

def test_metric_tensor_roundtrip(nb3ir):
    """G recovered from (hkl, d_hkl) matches the true metric tensor."""
    fp = compute_fingerprint(nb3ir, d_min=1.0)
    G_true = metric_tensor(nb3ir)
    G_rec = metric_tensor_from_dhkl(fp.hkl, fp.d_hkl)
    assert np.allclose(G_rec, G_true, atol=1e-6)


def test_lattice_from_metric_tensor(nb3ir):
    G = metric_tensor(nb3ir)
    lat = lattice_from_metric_tensor(G)
    assert lat.a == pytest.approx(nb3ir.lattice.a, rel=1e-6)
    assert lat.b == pytest.approx(nb3ir.lattice.b, rel=1e-6)
    assert lat.c == pytest.approx(nb3ir.lattice.c, rel=1e-6)
    assert lat.alpha == pytest.approx(90.0, abs=1e-4)
    assert lat.beta == pytest.approx(90.0, abs=1e-4)
    assert lat.gamma == pytest.approx(90.0, abs=1e-4)


# ── Phase 3 helper: chemistry assignment ──────────────────────────────────────

def test_assign_atomic_numbers_recovers_Z():
    """Intensities proportional to Z map back to the correct integer Z."""
    # Ir (77) and Nb (41) intensities scaled by an arbitrary common factor.
    intensities = np.array([7.7, 4.1, 4.1, 4.1, 7.7])
    Z = assign_atomic_numbers(intensities)
    assert list(Z) == [77, 41, 41, 41, 77]


def test_solve_atomic_numbers_exact(nb3ir):
    """
    With the true atomic positions, the linear structure-factor system recovers
    the exact integer Z for every site (Nb=41, Ir=77).
    """
    fp = compute_fingerprint(nb3ir, d_min=1.0)
    Z = solve_atomic_numbers(fp.hkl, fp.F_re, fp.F_im, nb3ir.frac_coords)
    expected = np.array([sp.Z for sp in nb3ir.species])
    assert np.array_equal(Z, expected)


# ── Full round-trip ───────────────────────────────────────────────────────────

def _match_sites(original: Structure, reconstructed: Structure, tol: float = 0.05):
    """
    Greedily match each original site to a reconstructed site by periodic
    fractional distance. Returns the list of (orig_idx, rec_idx) matches.
    """
    matches = []
    used = set()
    for i, site in enumerate(original):
        best_j, best_d = None, np.inf
        for j, rsite in enumerate(reconstructed):
            if j in used:
                continue
            delta = site.frac_coords - rsite.frac_coords
            delta -= np.round(delta)  # minimum image
            d = np.linalg.norm(delta)
            if d < best_d:
                best_d, best_j = d, j
        if best_j is not None and best_d < tol:
            matches.append((i, best_j))
            used.add(best_j)
    return matches


def test_roundtrip_composition(nb3ir):
    """Reconstructed structure has the correct atom count and Nb/Ir chemistry."""
    fp = compute_fingerprint(nb3ir, d_min=1.0)
    rec = reconstruct_structure(fp)

    assert len(rec) == len(nb3ir)
    counts = Counter(sp.symbol for sp in rec.species)
    orig_counts = Counter(sp.symbol for sp in nb3ir.species)
    assert counts == orig_counts  # {'Nb': 6, 'Ir': 2}


def test_roundtrip_lattice(nb3ir):
    fp = compute_fingerprint(nb3ir, d_min=1.0)
    rec = reconstruct_structure(fp)
    assert rec.lattice.a == pytest.approx(nb3ir.lattice.a, rel=1e-4)
    assert rec.lattice.b == pytest.approx(nb3ir.lattice.b, rel=1e-4)
    assert rec.lattice.c == pytest.approx(nb3ir.lattice.c, rel=1e-4)


def test_roundtrip_coordinates_and_elements(nb3ir):
    """Every original atom is recovered at the right position with the right element."""
    fp = compute_fingerprint(nb3ir, d_min=1.0)
    rec = reconstruct_structure(fp)

    matches = _match_sites(nb3ir, rec, tol=0.05)
    assert len(matches) == len(nb3ir), "not all atoms were matched within tolerance"

    for orig_idx, rec_idx in matches:
        assert nb3ir[orig_idx].specie.symbol == rec[rec_idx].specie.symbol
