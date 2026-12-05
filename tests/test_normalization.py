"""
Tests for the scale-invariant AMD normalization schemes (a0, Lc).
"""

import warnings

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist import Embedding, FusionMode, calculate_distance, characteristic_length


def make_fcc(symbol: str, a: float) -> Structure:
    lattice = Lattice.cubic(a)
    return Structure(lattice, [symbol] * 4, [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ])


# ── characteristic_length ─────────────────────────────────────────────────────

def test_characteristic_length_cubic():
    """Lc = (V/n)**(1/3); for cubic fcc (4 atoms) V = a^3."""
    a = 3.61
    s = make_fcc("Cu", a)
    expected = (a**3 / 4) ** (1.0 / 3.0)
    assert characteristic_length(s) == pytest.approx(expected)


# ── a0 normalization: scale invariance ────────────────────────────────────────

def test_a0_makes_scaled_fcc_identical():
    """
    Two FCC lattices differing only by a uniform scale have identical *shape*.
    With a0 normalization the geometric AMD is divided by its own first shell,
    so the normalized descriptors coincide and the distance collapses to ~0.
    """
    s1 = make_fcc("Cu", 3.61)
    s2 = make_fcc("Cu", 4.05)

    d_plain = calculate_distance(
        s1, s2, embedding=Embedding.PETTIFOR, w_chem=0.0,
        k=20, standardize_cells=False, normalization=None,
    )["d_total"]
    d_norm = calculate_distance(
        s1, s2, embedding=Embedding.PETTIFOR, w_chem=0.0,
        k=20, standardize_cells=False, normalization="a0",
    )["d_total"]

    assert d_plain > 1e-3
    assert d_norm == pytest.approx(0.0, abs=1e-6)


def test_a0_normalized_first_component_is_one():
    """After a0 normalization the first AMD component equals 1 by construction."""
    s = make_fcc("Al", 4.05)
    res = calculate_distance(
        s, s, embedding=Embedding.PETTIFOR, w_chem=0.0,
        k=20, standardize_cells=False, normalization="a0",
    )
    assert res["amd1"][0] == pytest.approx(1.0)


# ── Lc normalization ──────────────────────────────────────────────────────────

def test_lc_late_fusion_no_warning():
    """Lc on LATE_FUSION separates spatial/chemical, so no warning is emitted."""
    s1 = make_fcc("Cu", 3.61)
    s2 = make_fcc("Ni", 3.52)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any UserWarning becomes an error
        calculate_distance(
            s1, s2, embedding=Embedding.PETTIFOR, w_chem=0.5,
            k=20, standardize_cells=False,
            fusion_mode=FusionMode.LATE_FUSION, normalization="Lc",
        )


def test_lc_early_fusion_augmented_warns():
    """Lc on an augmented EARLY_FUSION space (w_chem>0) must warn."""
    s1 = make_fcc("Cu", 3.61)
    s2 = make_fcc("Ni", 3.52)
    with pytest.warns(UserWarning, match="mixes physical and abstract units"):
        calculate_distance(
            s1, s2, embedding=Embedding.PETTIFOR, w_chem=0.5,
            k=20, standardize_cells=False,
            fusion_mode=FusionMode.EARLY_FUSION, normalization="Lc",
        )


def test_lc_early_fusion_pure_geometry_no_warning():
    """Lc on a pure-geometry EARLY_FUSION space (w_chem=0) is consistent → no warning."""
    s1 = make_fcc("Cu", 3.61)
    s2 = make_fcc("Ni", 3.52)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calculate_distance(
            s1, s2, embedding=Embedding.PETTIFOR, w_chem=0.0,
            k=20, standardize_cells=False,
            fusion_mode=FusionMode.EARLY_FUSION, normalization="Lc",
        )


def test_lc_cross_term_warns():
    """Lc on CROSS_TERM (always augmented) must warn when w_chem>0."""
    s1 = make_fcc("Cu", 3.61)
    s2 = make_fcc("Ni", 3.52)
    with pytest.warns(UserWarning, match="mixes physical and abstract units"):
        calculate_distance(
            s1, s2, embedding=Embedding.PETTIFOR, w_chem=0.5,
            k=20, standardize_cells=False,
            fusion_mode=FusionMode.CROSS_TERM, normalization="Lc",
        )


# ── validation ────────────────────────────────────────────────────────────────

def test_invalid_normalization_raises():
    s = make_fcc("Cu", 3.61)
    with pytest.raises(ValueError, match="normalization must be one of"):
        calculate_distance(
            s, s, embedding=Embedding.PETTIFOR,
            standardize_cells=False, normalization="bogus",
        )
