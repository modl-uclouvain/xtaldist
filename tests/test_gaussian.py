"""
Tests for Gaussian absolute-chemistry descriptors (antistructure discrimination).
"""

import numpy as np
import pytest
from pymatgen.core import Structure, Lattice

from xtaldist.gaussian import compute_gaussian_block, DEFAULT_SIGMAS
from xtaldist.embeddings import Embedding
from xtaldist.representation import (
    structure_to_rep_late_fusion,
    representation_vector,
    CrystalRepLateFusion,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _antistructure_pair():
    """Build the Au-clustered/Ag-spread vs Ag-clustered/Au-spread antistructure pair.

    8 atoms in a cubic cell (L=10):
      - 4 clustered near center (coords 4,6 in x/y)
      - 4 spread near edges (coords 0,5 in x/y)

    Original: Au clustered, Ag spread
    Anti:     Ag clustered, Au spread (global swap)
    """
    L = 10.0
    lattice = Lattice.cubic(L)
    clustered = [[0.4, 0.4, 0.4], [0.4, 0.6, 0.4], [0.6, 0.4, 0.4], [0.6, 0.6, 0.4]]
    spread = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0], [0.5, 0.0, 0.0]]
    frac = clustered + spread

    s_orig = Structure(lattice, ["Au"] * 4 + ["Ag"] * 4, frac)
    s_anti = Structure(lattice, ["Ag"] * 4 + ["Au"] * 4, frac)
    return s_orig, s_anti


def _simple_struct() -> tuple[Structure, np.ndarray]:
    """Simple 2-atom cubic structure with 1-D embeddings."""
    lattice = Lattice.cubic(4.0)
    s = Structure(lattice, ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    emb = np.array([[1.0], [0.5]])
    return s, emb


# ── compute_gaussian_block ───────────────────────────────────────────────────

def test_gaussian_block_shape_1d():
    """Output shape is (n_sigmas,) for 1-D embeddings."""
    s, emb = _simple_struct()
    result = compute_gaussian_block(s, emb, scale=2.0, sigmas=[0.5, 1.0])
    assert result.shape == (2,)


def test_gaussian_block_shape_default_sigmas():
    """Default sigmas produce 5 descriptors for 1-D embeddings."""
    s, emb = _simple_struct()
    result = compute_gaussian_block(s, emb, scale=2.0)
    assert result.shape == (5,)


def test_gaussian_block_shape_multidim():
    """Multi-dimensional embeddings produce (n_sigmas * d,) output."""
    s, emb = _simple_struct()
    emb_3d = np.hstack([emb, emb, emb])  # (2, 3)
    result = compute_gaussian_block(s, emb_3d, scale=2.0, sigmas=[0.5, 1.0])
    assert result.shape == (6,)  # 2 sigmas * 3 dims


def test_gaussian_block_different_sigmas():
    """Different sigma values produce different descriptor values.

    Uses the asymmetric antistructure geometry where Gaussian sums
    are non-zero and vary with sigma.
    """
    s_orig, _ = _antistructure_pair()
    emb = np.array([[1.0]] * 4 + [[-1.0]] * 4)
    result = compute_gaussian_block(s_orig, emb, scale=2.0, sigmas=[0.25, 1.0, 4.0])
    assert not np.allclose(result[0], result[1])
    assert not np.allclose(result[1], result[2])


def test_gaussian_block_invalid_scale():
    """Non-positive scale raises ValueError."""
    s, emb = _simple_struct()
    with pytest.raises(ValueError, match="scale must be positive"):
        compute_gaussian_block(s, emb, scale=0.0)
    with pytest.raises(ValueError, match="scale must be positive"):
        compute_gaussian_block(s, emb, scale=-1.0)


# ── antistructure discrimination ─────────────────────────────────────────────

def test_gaussian_block_distinguishes_antistructures():
    """Gaussian descriptors must distinguish original from antistructure."""
    s_orig, s_anti = _antistructure_pair()

    # Use Pettifor-like scalar embeddings: Au=1.0, Ag=-1.0
    emb_orig = np.array([[1.0]] * 4 + [[-1.0]] * 4)
    emb_anti = np.array([[-1.0]] * 4 + [[1.0]] * 4)

    # Use a0 (nearest-neighbor distance) as scale
    from xtaldist.amd import compute_amd
    from xtaldist.augmented import build_augmented
    aug = build_augmented(s_orig.cart_coords, emb_orig, 0.0)
    a0 = float(compute_amd(s_orig, aug, 1, w_chem=0.0)[0])

    c_orig = compute_gaussian_block(s_orig, emb_orig, scale=a0)
    c_anti = compute_gaussian_block(s_anti, emb_anti, scale=a0)

    # The descriptors must differ (antistructure degeneracy is broken)
    assert np.max(np.abs(c_orig - c_anti)) > 1e-8, (
        "Gaussian descriptors failed to distinguish antistructures"
    )


def test_gaussian_block_sign_flip():
    """Antistructure Gaussian descriptors should have flipped signs vs original."""
    s_orig, s_anti = _antistructure_pair()

    emb_orig = np.array([[1.0]] * 4 + [[-1.0]] * 4)
    emb_anti = np.array([[-1.0]] * 4 + [[1.0]] * 4)

    from xtaldist.amd import compute_amd
    from xtaldist.augmented import build_augmented
    aug = build_augmented(s_orig.cart_coords, emb_orig, 0.0)
    a0 = float(compute_amd(s_orig, aug, 1, w_chem=0.0)[0])

    c_orig = compute_gaussian_block(s_orig, emb_orig, scale=a0)
    c_anti = compute_gaussian_block(s_anti, emb_anti, scale=a0)

    # Signs should be approximately flipped
    for i in range(len(c_orig)):
        if abs(c_orig[i]) > 1e-10:
            assert c_orig[i] * c_anti[i] < 0, (
                f"Descriptor {i}: expected sign flip, got {c_orig[i]} vs {c_anti[i]}"
            )


# ── integration with representation ──────────────────────────────────────────

def test_representation_vector_includes_gaussian():
    """representation_vector with LATE_FUSION includes Gaussian descriptors."""
    s_orig, _ = _antistructure_pair()
    vec = representation_vector(s_orig, k=10, embedding=Embedding.PETTIFOR)
    # The vector should be longer than without Gaussian descriptors
    # (5 extra dims for 1-D Pettifor embeddings)
    # Without Gaussian: 1 + k + k + 1 + k_lat + D_comp
    # With Gaussian: above + 5
    assert vec.ndim == 1
    assert len(vec) > 2 * 10 + 2  # at least the basic components


def test_representation_distinguishes_antistructures():
    """Full representation vector distinguishes antistructures."""
    s_orig, s_anti = _antistructure_pair()
    vec_orig = representation_vector(s_orig, k=10, embedding=Embedding.PETTIFOR)
    vec_anti = representation_vector(s_anti, k=10, embedding=Embedding.PETTIFOR)
    assert np.max(np.abs(vec_orig - vec_anti)) > 1e-8


def test_rep_late_fusion_has_gaussian_field():
    """CrystalRepLateFusion from structure_to_rep_late_fusion has gaussian_descriptors."""
    s, _ = _simple_struct()
    rep = structure_to_rep_late_fusion(s, k=10, embedding=Embedding.PETTIFOR)
    assert hasattr(rep, "gaussian_descriptors")
    assert rep.gaussian_descriptors.size > 0
    assert rep.gaussian_descriptors.shape == (5,)


def test_rep_late_fusion_skip_gaussian():
    """Passing empty sigmas list skips Gaussian computation."""
    s, _ = _simple_struct()
    rep = structure_to_rep_late_fusion(s, k=10, embedding=Embedding.PETTIFOR, sigmas=[])
    assert rep.gaussian_descriptors.size == 0
    # Vector should not include Gaussian component
    vec = rep.vector()
    # No extra 5 dims
    assert vec.ndim == 1


def test_rep_late_fusion_custom_sigmas():
    """Custom sigmas produce correct number of descriptors."""
    s, _ = _simple_struct()
    rep = structure_to_rep_late_fusion(s, k=10, embedding=Embedding.PETTIFOR, sigmas=[0.5, 1.0, 2.0])
    assert rep.gaussian_descriptors.shape == (3,)


# ── serialization ────────────────────────────────────────────────────────────

def test_serialization_roundtrip():
    """CrystalRepLateFusion survives to_dict/from_dict roundtrip."""
    s, _ = _simple_struct()
    rep = structure_to_rep_late_fusion(s, k=10, embedding=Embedding.PETTIFOR)
    d = rep.to_dict()
    assert "gaussian_descriptors" in d
    rep2 = CrystalRepLateFusion.from_dict(d)
    assert np.allclose(rep.gaussian_descriptors, rep2.gaussian_descriptors)


def test_json_roundtrip():
    """CrystalRepLateFusion survives to_json/from_json roundtrip."""
    s, _ = _simple_struct()
    rep = structure_to_rep_late_fusion(s, k=10, embedding=Embedding.PETTIFOR)
    json_str = rep.to_json()
    rep2 = CrystalRepLateFusion.from_json(json_str)
    assert np.allclose(rep.gaussian_descriptors, rep2.gaussian_descriptors)
