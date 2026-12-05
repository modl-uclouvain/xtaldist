import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist.amd import amd_distance, compute_amd
from xtaldist.augmented import build_augmented
from xtaldist.embeddings import Embedding, load_embeddings
from xtaldist.io import structure_site_embeddings


def make_fcc(symbol: str, a: float) -> Structure:
    lattice = Lattice.cubic(a)
    return Structure(lattice, [symbol] * 4, [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ])


def make_bcc(symbol: str, a: float) -> Structure:
    lattice = Lattice.cubic(a)
    return Structure(lattice, [symbol] * 2, [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
    ])


@pytest.fixture(scope="module")
def sub_emb():
    return load_embeddings(Embedding.SUBSTITUTION)


@pytest.fixture(scope="module")
def petti_emb():
    return load_embeddings(Embedding.PETTIFOR)


# ── identity ────────────────────────────────────────────────────────────────

def test_identical_structures_zero_distance(sub_emb):
    s = make_fcc("Cu", 3.61)
    site_emb = structure_site_embeddings(s, sub_emb)
    aug = build_augmented(s.cart_coords, site_emb, w_chem=0.5)
    amd = compute_amd(s, aug, k=20)
    assert amd_distance(amd, amd) == 0.0


# ── structural sensitivity ───────────────────────────────────────────────────

def test_different_lattice_nonzero_distance(sub_emb):
    """Same element, same topology but different lattice constant → nonzero distance."""
    s1 = make_fcc("Cu", 3.61)
    s2 = make_fcc("Cu", 4.05)  # hypothetical stretched Cu
    for s in (s1, s2):
        site_emb = structure_site_embeddings(s, sub_emb)
        aug = build_augmented(s.cart_coords, site_emb, w_chem=0.0)  # w_chem=0 → pure structural
        setattr(s, "_aug", aug)
    amd1 = compute_amd(s1, s1._aug, k=20)
    amd2 = compute_amd(s2, s2._aug, k=20)
    assert amd_distance(amd1, amd2) > 0.0


# ── chemical sensitivity ─────────────────────────────────────────────────────

def test_different_elements_nonzero_distance(sub_emb):
    """
    Chemical sensitivity requires different elements to appear in each other's
    neighborhoods. Use rock-salt NaCl vs KCl (same geometry, different cation).
    In monatomic structures all delta_e = 0 so the AMD is purely spatial.
    """
    def rocksalt(cation: str, a: float) -> Structure:
        lattice = Lattice.cubic(a)
        return Structure(lattice, [cation, "Cl"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])

    s_nacl = rocksalt("Na", 5.64)
    s_kcl  = rocksalt("K",  5.64)  # same geometry, different cation
    amds = []
    for s in (s_nacl, s_kcl):
        site_emb = structure_site_embeddings(s, sub_emb)
        aug = build_augmented(s.cart_coords, site_emb, w_chem=0.5)
        amds.append(compute_amd(s, aug, k=20))
    assert amd_distance(amds[0], amds[1]) > 0.0


def test_w_chem_zero_ignores_chemistry(sub_emb):
    """With w_chem=0, two structures with identical geometry but different elements are identical."""
    s_cu = make_fcc("Cu", 3.61)
    s_ni = make_fcc("Ni", 3.61)
    amds = []
    for s in (s_cu, s_ni):
        site_emb = structure_site_embeddings(s, sub_emb)
        aug = build_augmented(s.cart_coords, site_emb, w_chem=0.0)
        amds.append(compute_amd(s, aug, k=20))
    assert amd_distance(amds[0], amds[1]) == pytest.approx(0.0, abs=1e-10)


# ── AMD vector shape ─────────────────────────────────────────────────────────

def test_amd_shape(sub_emb):
    s = make_bcc("Fe", 2.87)
    site_emb = structure_site_embeddings(s, sub_emb)
    aug = build_augmented(s.cart_coords, site_emb, w_chem=0.5)
    amd = compute_amd(s, aug, k=50)
    assert amd.shape == (50,)


# ── AMD is non-decreasing ────────────────────────────────────────────────────

def test_amd_nondecreasing(sub_emb):
    """AMD components must be non-decreasing (ordered shell distances)."""
    s = make_fcc("Al", 4.05)
    site_emb = structure_site_embeddings(s, sub_emb)
    aug = build_augmented(s.cart_coords, site_emb, w_chem=0.5)
    amd = compute_amd(s, aug, k=30)
    assert np.all(np.diff(amd) >= -1e-10)


# ── Pettifor embedding ────────────────────────────────────────────────────────

def test_pettifor_distance_nonzero(petti_emb):
    """Even with 1D Pettifor embedding, chemically distinct structures are separated."""
    s_li = make_bcc("Li", 3.51)
    s_w  = make_bcc("W", 3.16)
    amds = []
    for s in (s_li, s_w):
        site_emb = structure_site_embeddings(s, petti_emb)
        aug = build_augmented(s.cart_coords, site_emb, w_chem=0.5)
        amds.append(compute_amd(s, aug, k=20))
    assert amd_distance(amds[0], amds[1]) > 0.0
