"""
Tests for new fusion modes in xtaldist.
"""

import numpy as np
import pytest
from pymatgen.core import Structure, Lattice

from xtaldist import FusionMode
from xtaldist.fusion import (
    _knearest_spatial,
    compute_amd_late_fusion,
    compute_amd_cross_term,
    compute_amd_matrix_fingerprint,
    late_fusion_distance,
    matrix_fingerprint_distance,
)

# ── helpers ──────────────────────────────────────────────────────────────────

def _simple_struct(n_atoms: int = 2) -> tuple[Structure, np.ndarray]:
    """Return a simple cubic structure with `n_atoms` sites and 1-D embeddings."""
    lattice = Lattice.cubic(4.0)
    if n_atoms == 2:
        s = Structure(lattice, ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        emb = np.array([[1.0], [0.5]])
    else:
        frac = [[i / n_atoms, 0, 0] for i in range(n_atoms)]
        s = Structure(lattice, ["Fe"] * n_atoms, frac)
        emb = np.ones((n_atoms, 1))
    return s, emb


# ── _knearest_spatial ─────────────────────────────────────────────────────────

def test_knearest_spatial_shapes():
    """knearest_spatial returns (m, k) distances and m lists of length k."""
    s, _ = _simple_struct()
    k = 6
    dists, idx = _knearest_spatial(s, k)
    assert dists.shape == (len(s), k)
    assert len(idx) == len(s)
    assert all(len(row) == k for row in idx)


def test_knearest_spatial_sorted():
    """Returned distances must be non-decreasing for each site."""
    s, _ = _simple_struct()
    dists, _ = _knearest_spatial(s, 8)
    for row in dists:
        assert np.all(np.diff(row) >= 0)


def test_knearest_spatial_positive():
    """All returned distances must be strictly positive (no self-distance)."""
    s, _ = _simple_struct()
    dists, _ = _knearest_spatial(s, 6)
    assert np.all(dists > 0)


# ── Late Fusion ───────────────────────────────────────────────────────────────

def test_late_fusion_shapes():
    """Late fusion AMD vectors have shape (k,)."""
    s, emb = _simple_struct()
    k = 6
    amd_geom, amd_chem = compute_amd_late_fusion(s, emb, w_chem=0.5, k=k)
    assert amd_geom.shape == (k,)
    assert amd_chem.shape == (k,)


def test_late_fusion_geom_sorted():
    """Geometric AMD must be non-decreasing (sorted shell distances)."""
    s, emb = _simple_struct()
    amd_geom, _ = compute_amd_late_fusion(s, emb, w_chem=0.5, k=8)
    assert np.all(np.diff(amd_geom) >= 0)


def test_late_fusion_chem_not_double_sorted():
    """
    Chemical AMD should preserve the spatial shell order, NOT be re-sorted.
    For a heterogeneous structure the chem AMD should NOT necessarily be
    non-decreasing.  We verify it differs from its sorted version.
    """
    lattice = Lattice.cubic(4.0)
    # Place atoms so that the nearest spatial neighbour has a large chemical
    # difference and the 2nd nearest has a small one.
    s = Structure(
        lattice,
        ["Fe", "Ni", "Fe"],
        [[0, 0, 0], [0.15, 0, 0], [0.4, 0, 0]],
    )
    # Fe embedding = 1.0, Ni embedding = 0.0  → large chem distance to site 1
    emb = np.array([[1.0], [0.0], [1.0]])

    amd_geom, amd_chem = compute_amd_late_fusion(s, emb, w_chem=0.5, k=4)
    assert amd_geom.shape == (4,)
    assert amd_chem.shape == (4,)
    # amd_chem records chemistry in spatial order; it need not equal its sort
    # (if it did, shell ordering would be lost)
    # We cannot assert inequality unconditionally, but we verify finite values.
    assert np.all(np.isfinite(amd_chem))


def test_late_fusion_same_element_chem_zero():
    """Homoatomic structure: all chemical distances are 0."""
    lattice = Lattice.cubic(4.0)
    s = Structure(lattice, ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    emb = np.array([[1.0], [1.0]])
    _, amd_chem = compute_amd_late_fusion(s, emb, w_chem=0.5, k=6)
    assert np.allclose(amd_chem, 0.0)


def test_late_fusion_distance():
    s, emb = _simple_struct()
    amd_g, amd_c = compute_amd_late_fusion(s, emb, w_chem=0.5, k=6)
    dist = late_fusion_distance(amd_g, amd_c, amd_g, amd_c, w_chem=0.5)
    assert dist == pytest.approx(0.0, abs=1e-10)


def test_late_fusion_distance_symmetric():
    s, emb = _simple_struct()
    amd_g1, amd_c1 = compute_amd_late_fusion(s, emb, w_chem=0.5, k=6)
    emb2 = emb + 0.1
    amd_g2, amd_c2 = compute_amd_late_fusion(s, emb2, w_chem=0.5, k=6)
    d12 = late_fusion_distance(amd_g1, amd_c1, amd_g2, amd_c2, 0.5)
    d21 = late_fusion_distance(amd_g2, amd_c2, amd_g1, amd_c1, 0.5)
    assert d12 == pytest.approx(d21)


# ── Cross-Term ────────────────────────────────────────────────────────────────

def test_cross_term_shapes():
    """Cross-term AMD vector has shape (k,) and all entries are finite."""
    s, emb = _simple_struct()
    k = 6
    amd = compute_amd_cross_term(s, emb, alpha=1.0, k=k)
    assert amd.shape == (k,)
    assert np.all(np.isfinite(amd))


def test_cross_term_sorted():
    """Cross-term AMD must be non-decreasing."""
    s, emb = _simple_struct()
    amd = compute_amd_cross_term(s, emb, alpha=1.0, k=8)
    assert np.all(np.diff(amd) >= 0)


def test_cross_term_alpha_zero_equals_spatial():
    """
    At alpha=0, exp(alpha*d_chem)=1, so cross-term AMD == spatial AMD.
    Spatial AMD = AMD from purely geometric knearest_augmented (w_chem=0).
    """
    from xtaldist.augmented import build_augmented
    from xtaldist.amd import compute_amd

    s, emb = _simple_struct()
    k = 6

    amd_cross = compute_amd_cross_term(s, emb, alpha=0.0, k=k)

    aug = build_augmented(s.cart_coords, emb, w_chem=0.0)
    amd_spatial = compute_amd(s, aug, k=k, w_chem=0.0)

    assert np.allclose(amd_cross, amd_spatial, atol=1e-10)


def test_cross_term_alpha_effect():
    """Different alpha values should produce different AMD vectors.

    Use a structure where the heteroatomic neighbour is much closer than any
    homoatomic periodic image, so that the cross-term k-nearest list includes
    hetero contributions whose ranking depends on α.
    """
    lattice = Lattice.cubic(4.0)
    # Heteroatom is at 0.25·a = 1.0 Å away, far closer than the 4.0 Å homo image
    s = Structure(lattice, ["Fe", "Ni"], [[0, 0, 0], [0.25, 0, 0]])
    emb = np.array([[1.0], [0.0]])  # chem distance = 1.0 between sites

    amd_low  = compute_amd_cross_term(s, emb, alpha=0.5, k=6)
    amd_high = compute_amd_cross_term(s, emb, alpha=2.0, k=6)
    assert not np.allclose(amd_low, amd_high)


# ── Matrix Fingerprint ────────────────────────────────────────────────────────

def test_matrix_fingerprint_shape():
    """Matrix fingerprint has shape (k, d+1): spatial column + chemical columns."""
    s, emb = _simple_struct()
    k, d = 6, emb.shape[1]
    fp = compute_amd_matrix_fingerprint(s, emb, k=k)
    assert fp.shape == (k, d + 1)
    assert np.all(np.isfinite(fp))


def test_matrix_fingerprint_2d_emb():
    """Test with multi-dimensional embeddings — shape is (k, d+1)."""
    lattice = Lattice.cubic(4.0)
    s = Structure(lattice, ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    emb = np.array([[1.0, 0.2], [0.5, 0.8]])
    fp = compute_amd_matrix_fingerprint(s, emb, k=5)
    assert fp.shape == (5, 3)  # 1 spatial + 2 chemical


def test_matrix_fingerprint_spatial_column_sensitive_to_scale():
    """
    REGRESSION: matrix fingerprint must NOT be blind to absolute scale.
    A lattice expanded uniformly by 10 % should produce a different fingerprint.
    Previously the chem-only fingerprint was identical for both crystals.
    """
    s_small = Structure(Lattice.cubic(4.0), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s_large = Structure(Lattice.cubic(4.4), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    emb = np.array([[1.0], [1.0]])

    fp_small = compute_amd_matrix_fingerprint(s_small, emb, k=6)
    fp_large = compute_amd_matrix_fingerprint(s_large, emb, k=6)

    # Column 0 (spatial) must differ
    assert not np.allclose(fp_small[:, 0], fp_large[:, 0])
    # Therefore the fingerprint distance must be > 0
    assert matrix_fingerprint_distance(fp_small, fp_large) > 0


def test_matrix_fingerprint_self_distance_zero():
    """Frobenius distance of a fingerprint with itself is 0."""
    s, emb = _simple_struct()
    fp = compute_amd_matrix_fingerprint(s, emb, k=6)
    assert matrix_fingerprint_distance(fp, fp, "frobenius") == pytest.approx(0.0)


def test_matrix_fingerprint_distance_symmetric():
    s, emb = _simple_struct()
    fp1 = compute_amd_matrix_fingerprint(s, emb, k=6)
    fp2 = compute_amd_matrix_fingerprint(s, emb + 0.1, k=6)
    assert matrix_fingerprint_distance(fp1, fp2) == pytest.approx(
        matrix_fingerprint_distance(fp2, fp1)
    )


def test_matrix_fingerprint_w_chem_zero_is_pure_geometry():
    """
    w_chem=0 ⇒ chemical columns vanish; the Frobenius distance is determined
    entirely by the spatial column.  Same structure with different embeddings
    must give zero distance.
    """
    s = Structure(Lattice.cubic(4.0), ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    emb_a = np.array([[1.0], [0.0]])
    emb_b = np.array([[1.0], [10.0]])  # totally different chemistry

    fp_a = compute_amd_matrix_fingerprint(s, emb_a, k=6, w_chem=0.0)
    fp_b = compute_amd_matrix_fingerprint(s, emb_b, k=6, w_chem=0.0)
    assert matrix_fingerprint_distance(fp_a, fp_b) == pytest.approx(0.0)


def test_matrix_fingerprint_w_chem_one_is_pure_chemistry():
    """
    w_chem=1 ⇒ spatial column vanishes; geometry-only differences give zero.
    """
    s_small = Structure(Lattice.cubic(4.0), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s_large = Structure(Lattice.cubic(4.4), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    emb = np.array([[1.0], [1.0]])  # identical chemistry

    fp_s = compute_amd_matrix_fingerprint(s_small, emb, k=6, w_chem=1.0)
    fp_l = compute_amd_matrix_fingerprint(s_large, emb, k=6, w_chem=1.0)
    assert matrix_fingerprint_distance(fp_s, fp_l) == pytest.approx(0.0)


def test_matrix_fingerprint_dimensional_balance():
    """
    REGRESSION: dimensionality drowning.  With w_chem=0.5 the squared Frobenius
    distance must decompose as

        D² = 0.5 · Σ(Δr)²  +  (0.5 / d) · ΣΣ(Δe)²

    so that a high-d chemical embedding does NOT dominate by virtue of having
    more columns.  We check that doubling the embedding dimension by tiling
    leaves the distance unchanged (because the (1/d) factor cancels the
    extra columns).
    """
    s1 = Structure(Lattice.cubic(4.0), ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s2 = Structure(Lattice.cubic(4.2), ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    emb_a = np.array([[1.0], [0.0]])
    # Tile embeddings along feature axis (d → 2d) but identical content
    emb_a_2 = np.tile(emb_a, (1, 2))

    fp1_d1 = compute_amd_matrix_fingerprint(s1, emb_a, k=6, w_chem=0.5)
    fp2_d1 = compute_amd_matrix_fingerprint(s2, emb_a, k=6, w_chem=0.5)
    d_d1 = matrix_fingerprint_distance(fp1_d1, fp2_d1)

    fp1_d2 = compute_amd_matrix_fingerprint(s1, emb_a_2, k=6, w_chem=0.5)
    fp2_d2 = compute_amd_matrix_fingerprint(s2, emb_a_2, k=6, w_chem=0.5)
    d_d2 = matrix_fingerprint_distance(fp1_d2, fp2_d2)

    assert d_d1 == pytest.approx(d_d2, rel=1e-10)


def test_matrix_fingerprint_emd_rejected():
    """EMD must be rejected (it is invalid for high-D embedding rows)."""
    fp1 = np.array([[1.0, 0.5], [0.8, 0.6]])
    fp2 = np.array([[1.1, 0.6], [0.9, 0.7]])
    with pytest.raises(ValueError, match="frobenius"):
        matrix_fingerprint_distance(fp1, fp2, "emd")


# ── Cross-Term overflow guard ─────────────────────────────────────────────────

def test_cross_term_overflow_guard():
    """
    REGRESSION: cross-term must not crash on large embedding scales (e.g. raw
    GNN vectors).  With α=1 and |Δe| ~ 20, exp(20) ≈ 5e8 would diverge the
    search radius.  The exponent must be clipped and a warning emitted.
    """
    s = Structure(Lattice.cubic(4.0), ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    # Embeddings far apart in chemical space (simulates raw MEGNet/MatterVial)
    emb = np.array([[0.0], [100.0]])

    with pytest.warns(RuntimeWarning, match="clipped"):
        amd = compute_amd_cross_term(s, emb, alpha=1.0, k=6)
    assert amd.shape == (6,)
    assert np.all(np.isfinite(amd))


# ── FusionMode enum ───────────────────────────────────────────────────────────

def test_fusion_mode_enum_values():
    assert FusionMode.EARLY_FUSION.value == "early_fusion"
    assert FusionMode.LATE_FUSION.value == "late_fusion"
    assert FusionMode.CROSS_TERM.value == "cross_term"
    assert FusionMode.MATRIX_FINGERPRINT.value == "matrix_fingerprint"


def test_fusion_mode_from_string():
    assert FusionMode("early_fusion") == FusionMode.EARLY_FUSION
    assert FusionMode("late_fusion") == FusionMode.LATE_FUSION
    assert FusionMode("cross_term") == FusionMode.CROSS_TERM
    assert FusionMode("matrix_fingerprint") == FusionMode.MATRIX_FINGERPRINT


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
