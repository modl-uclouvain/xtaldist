"""
Tests for the reciprocal-space descriptors (d_hkl and phi_hkl).
"""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist.reciprocal import (
    compute_dhkl,
    compute_fingerprint,
    compute_phihkl,
    metric_tensor,
)

CIFS = Path(__file__).parent / "cifs"
NB3IR = CIFS / "Nb3Ir.cif"


@pytest.fixture(scope="module")
def nb3ir() -> Structure:
    return Structure.from_file(str(NB3IR))


# ── metric tensor ─────────────────────────────────────────────────────────────

def test_metric_tensor_cubic():
    a = 5.0
    s = Structure(Lattice.cubic(a), ["Cu"], [[0, 0, 0]])
    G = metric_tensor(s)
    assert np.allclose(G, (a**2) * np.eye(3))


# ── d_hkl ─────────────────────────────────────────────────────────────────────

def test_dhkl_sorted_descending(nb3ir):
    d_hkl, hkl = compute_dhkl(nb3ir, d_min=1.0)
    assert np.all(np.diff(d_hkl) <= 1e-9)
    assert hkl.shape == (len(d_hkl), 3)


def test_dhkl_above_resolution(nb3ir):
    d_min = 1.0
    d_hkl, _ = compute_dhkl(nb3ir, d_min=d_min)
    assert np.all(d_hkl >= d_min - 1e-9)


def test_dhkl_max_is_lattice_constant(nb3ir):
    """For a primitive cubic cell the largest spacing is d_100 = a."""
    a = nb3ir.lattice.a
    d_hkl, _ = compute_dhkl(nb3ir, d_min=1.0)
    assert d_hkl.max() == pytest.approx(a, rel=1e-6)


def test_dhkl_resolution_monotone(nb3ir):
    """A coarser resolution cutoff keeps a subset of the finer one's planes."""
    d_coarse, _ = compute_dhkl(nb3ir, d_min=2.0)
    d_fine, _ = compute_dhkl(nb3ir, d_min=1.0)
    assert len(d_fine) >= len(d_coarse)


# ── phi_hkl ───────────────────────────────────────────────────────────────────

def test_F000_equals_total_electrons(nb3ir):
    """F(0,0,0) = Σ Z_j (all atoms in phase)."""
    F_re, F_im, _ = compute_phihkl(nb3ir, np.array([[0, 0, 0]]))
    total_Z = sum(sp.Z for sp in nb3ir.species)
    assert F_re[0] == pytest.approx(total_Z)
    assert F_im[0] == pytest.approx(0.0, abs=1e-9)


def test_phihkl_shapes(nb3ir):
    _, hkl = compute_dhkl(nb3ir, d_min=1.5)
    F_re, F_im, phi = compute_phihkl(nb3ir, hkl)
    assert F_re.shape == F_im.shape == phi.shape == (len(hkl),)


def test_centrosymmetric_phases_real(nb3ir):
    """
    Nb3Ir (Pm-3n) has an inversion centre at the origin, so every structure
    factor is real: F_im ≈ 0, and the phase of every *non-negligible* reflection
    collapses to 0 or ±π. (Near-extinct reflections with |F| ≈ 0 have an
    undefined phase and are excluded.)
    """
    _, hkl = compute_dhkl(nb3ir, d_min=1.0)
    F_re, F_im, phi = compute_phihkl(nb3ir, hkl)

    # Imaginary part vanishes for a centrosymmetric structure.
    assert np.allclose(F_im, 0.0, atol=1e-6)

    # Only strong reflections have a well-defined phase.
    magnitude = np.hypot(F_re, F_im)
    strong = magnitude > 1e-3 * magnitude.max()
    near_0 = np.isclose(phi[strong], 0.0, atol=1e-6)
    near_pi = np.isclose(np.abs(phi[strong]), np.pi, atol=1e-6)
    assert np.all(near_0 | near_pi)


# ── fingerprint bundle ────────────────────────────────────────────────────────

def test_fingerprint_consistency(nb3ir):
    fp = compute_fingerprint(nb3ir, d_min=1.0)
    assert fp.hkl.shape[0] == fp.d_hkl.shape[0] == fp.phi.shape[0]
    assert np.allclose(fp.magnitude, np.hypot(fp.F_re, fp.F_im))
    assert np.allclose(fp.F, fp.F_re + 1j * fp.F_im)
