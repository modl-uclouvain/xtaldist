"""
Tests for chemical AMD sorting modes (off, unrestricted, fixed_cell) in
structure_to_rep_late_fusion.
"""

import warnings

import numpy as np
import pytest
from pymatgen.core import Structure, Lattice

from xtaldist.embeddings import Embedding
from xtaldist.representation import (
    structure_to_rep_late_fusion,
    representation_vector,
    RepFormat,
    _chem_amd_fixed_cell,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _nacl(a: float = 5.0) -> Structure:
    """Rock-salt NaCl in a cubic cell."""
    return Structure(
        Lattice.cubic(a), ["Na", "Cl"],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )


def _multi_species() -> Structure:
    """A 4-atom multi-species structure for chemical AMD tests."""
    return Structure(
        Lattice.cubic(6.0), ["Na", "Cl", "K", "F"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
    )


def _strained(s: Structure, eps: float = 0.02) -> Structure:
    """Apply a small isotropic strain to a structure."""
    new_lattice = s.lattice.matrix * (1 + eps)
    return Structure(
        Lattice(new_lattice), s.species,
        s.frac_coords, coords_are_cartesian=False,
    )


def _displaced(s: Structure, delta: float = 0.01) -> Structure:
    """Apply a small displacement to all atoms."""
    coords = s.cart_coords.copy()
    coords += np.array([delta, 0, 0])
    return Structure(
        s.lattice, s.species, coords, coords_are_cartesian=True,
    )


# ── fixed_cell invariance tests ──────────────────────────────────────────────

class TestFixedCellInvariance:
    """fixed_cell mode must be invariant to geometry changes (E9/E10)."""

    def test_strain_invariance(self):
        """Chemical AMD unchanged under isotropic strain."""
        s = _multi_species()
        s_strained = _strained(s, eps=0.05)
        k = 20
        rep0 = structure_to_rep_late_fusion(
            s, k=k, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        rep1 = structure_to_rep_late_fusion(
            s_strained, k=k, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        assert np.allclose(rep0.chem_embedding_dists,
                           rep1.chem_embedding_dists, atol=1e-10)

    def test_displacement_invariance(self):
        """Chemical AMD unchanged under atomic displacement."""
        s = _multi_species()
        s_disp = _displaced(s, delta=0.02)
        k = 20
        rep0 = structure_to_rep_late_fusion(
            s, k=k, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        rep1 = structure_to_rep_late_fusion(
            s_disp, k=k, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        assert np.allclose(rep0.chem_embedding_dists,
                           rep1.chem_embedding_dists, atol=1e-10)

    def test_shear_invariance(self):
        """Chemical AMD unchanged under shear strain."""
        s = _multi_species()
        matrix = s.lattice.matrix.copy()
        matrix[0, 1] += 0.3  # shear
        s_sheared = Structure(
            Lattice(matrix), s.species,
            s.frac_coords, coords_are_cartesian=False,
        )
        k = 20
        rep0 = structure_to_rep_late_fusion(
            s, k=k, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        rep1 = structure_to_rep_late_fusion(
            s_sheared, k=k, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        assert np.allclose(rep0.chem_embedding_dists,
                           rep1.chem_embedding_dists, atol=1e-10)


# ── chem_sort_mode dispatch tests ────────────────────────────────────────────

class TestChemSortMode:
    """Verify chem_sort_mode dispatches correctly."""

    def test_off_default(self):
        """Default mode is 'off' (spatial order)."""
        s = _multi_species()
        rep_default = structure_to_rep_late_fusion(s, k=10, sigmas=[])
        rep_off = structure_to_rep_late_fusion(
            s, k=10, chem_sort_mode="off", sigmas=[])
        assert np.allclose(rep_default.chem_embedding_dists,
                           rep_off.chem_embedding_dists)

    def test_unrestricted_matches_deprecated_flag(self):
        """chem_sort_mode='unrestricted' matches chem_sort_by_embedding=True."""
        s = _multi_species()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            rep_old = structure_to_rep_late_fusion(
                s, k=10, chem_sort_by_embedding=True, sigmas=[])
        rep_new = structure_to_rep_late_fusion(
            s, k=10, chem_sort_mode="unrestricted", sigmas=[])
        assert np.allclose(rep_old.chem_embedding_dists,
                           rep_new.chem_embedding_dists)

    def test_fixed_cell_differs_from_off(self):
        """fixed_cell produces different chem AMD than spatial order."""
        s = _multi_species()
        rep_off = structure_to_rep_late_fusion(
            s, k=10, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="off", sigmas=[])
        rep_fc = structure_to_rep_late_fusion(
            s, k=10, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        assert not np.allclose(rep_off.chem_embedding_dists,
                               rep_fc.chem_embedding_dists)

    def test_invalid_mode_raises(self):
        """Invalid chem_sort_mode raises ValueError."""
        s = _nacl()
        with pytest.raises(ValueError, match="chem_sort_mode"):
            structure_to_rep_late_fusion(
                s, k=10, chem_sort_mode="bogus", sigmas=[])


# ── backward compatibility tests ─────────────────────────────────────────────

class TestBackwardCompat:
    """chem_sort_by_embedding must still work with deprecation warning."""

    def test_deprecation_warning(self):
        s = _nacl()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rep = structure_to_rep_late_fusion(
                s, k=10, chem_sort_by_embedding=True, sigmas=[])
            # Filter to only our own DeprecationWarning (ignore scipy etc.)
            our_warnings = [x for x in w
                            if issubclass(x.category, DeprecationWarning)
                            and "chem_sort_mode" in str(x.message)]
            assert len(our_warnings) == 1
            assert issubclass(our_warnings[0].category, DeprecationWarning)
            assert "chem_sort_mode" in str(our_warnings[0].message)


# ── representation_vector tests ──────────────────────────────────────────────

class TestRepresentationVector:
    """representation_vector supports new format."""

    def test_fixed_cell_format(self):
        """LATE_FUSION_FIXED_CELL format produces valid vector."""
        s = _multi_species()
        vec = representation_vector(
            s, k=10, format=RepFormat.LATE_FUSION_FIXED_CELL, sigmas=[])
        assert vec.ndim == 1
        assert vec.size > 0

    def test_chem_sorted_still_works(self):
        """LATE_FUSION_CHEM_SORTED format still works."""
        s = _multi_species()
        vec = representation_vector(
            s, k=10, format=RepFormat.LATE_FUSION_CHEM_SORTED, sigmas=[])
        assert vec.ndim == 1


# ── _chem_amd_fixed_cell unit tests ──────────────────────────────────────────

class TestChemAmdFixedCell:
    """Direct tests for _chem_amd_fixed_cell function."""

    def test_output_shape(self):
        """Output has shape (k,)."""
        s = _multi_species()
        site_emb = np.random.default_rng(42).standard_normal((4, 8))
        result = _chem_amd_fixed_cell(s, site_emb, k=20)
        assert result.shape == (20,)

    def test_k_larger_than_atoms(self):
        """When k > m-1, output is repeated to length k."""
        s = _nacl()  # 2 atoms, m-1 = 1
        site_emb = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = _chem_amd_fixed_cell(s, site_emb, k=5)
        assert result.shape == (5,)
        # All distances are the same (only 1 neighbor)
        assert np.allclose(result, result[0])

    def test_single_atom_structure(self):
        """Single-atom structure produces zero distances."""
        s = Structure(Lattice.cubic(5.0), ["Na"], [[0, 0, 0]])
        site_emb = np.array([[1.0, 0.0]])
        result = _chem_amd_fixed_cell(s, site_emb, k=5)
        assert result.shape == (5,)
        assert np.allclose(result, 0.0)


# ── supercell-safety tests ───────────────────────────────────────────────────

class TestSupercellSafety:
    """Composition descriptor and fixed_cell chem AMD must be supercell-safe."""

    def test_composition_supercell_invariant(self):
        """Composition descriptor is identical for primitive and supercell."""
        s = _nacl()
        s_sc = s * (2, 2, 2)
        rep0 = structure_to_rep_late_fusion(
            s, k=20, embedding=Embedding.MATTERVIAL, sigmas=[])
        rep_sc = structure_to_rep_late_fusion(
            s_sc, k=20, embedding=Embedding.MATTERVIAL, sigmas=[])
        assert np.allclose(rep0.composition_descriptor,
                           rep_sc.composition_descriptor, rtol=1e-6)

    def test_composition_supercell_invariant_multi(self):
        """Composition descriptor is identical for multi-species primitive vs supercell."""
        s = _multi_species()
        s_sc = s * (2, 2, 2)
        rep0 = structure_to_rep_late_fusion(
            s, k=20, embedding=Embedding.MATTERVIAL, sigmas=[])
        rep_sc = structure_to_rep_late_fusion(
            s_sc, k=20, embedding=Embedding.MATTERVIAL, sigmas=[])
        assert np.allclose(rep0.composition_descriptor,
                           rep_sc.composition_descriptor, rtol=1e-6)

    def test_fixed_cell_chem_supercell_invariant(self):
        """fixed_cell chem AMD is identical for primitive and supercell."""
        s = _nacl()
        s_sc = s * (2, 2, 2)
        rep0 = structure_to_rep_late_fusion(
            s, k=20, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        rep_sc = structure_to_rep_late_fusion(
            s_sc, k=20, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        assert np.allclose(rep0.chem_embedding_dists,
                           rep_sc.chem_embedding_dists, atol=1e-10)

    def test_fixed_cell_chem_supercell_invariant_multi(self):
        """fixed_cell chem AMD is identical for multi-species primitive vs supercell."""
        s = _multi_species()
        s_sc = s * (2, 2, 2)
        rep0 = structure_to_rep_late_fusion(
            s, k=20, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        rep_sc = structure_to_rep_late_fusion(
            s_sc, k=20, embedding=Embedding.MATTERVIAL,
            chem_sort_mode="fixed_cell", sigmas=[])
        assert np.allclose(rep0.chem_embedding_dists,
                           rep_sc.chem_embedding_dists, atol=1e-10)

    def test_full_vector_supercell_invariant(self):
        """Full representation vector is supercell-safe with fixed_cell mode."""
        s = _nacl()
        s_sc = s * (2, 2, 2)
        vec0 = representation_vector(
            s, k=20, embedding=Embedding.MATTERVIAL,
            format=RepFormat.LATE_FUSION_FIXED_CELL, sigmas=[])
        vec_sc = representation_vector(
            s_sc, k=20, embedding=Embedding.MATTERVIAL,
            format=RepFormat.LATE_FUSION_FIXED_CELL, sigmas=[])
        # All blocks should be supercell-safe now
        assert np.allclose(vec0, vec_sc, rtol=1e-4, atol=1e-6)

    def test_reduce_to_primitive_nacl(self):
        """reduce_to_primitive correctly reduces NaCl conventional to primitive."""
        from xtaldist.lattice import reduce_to_primitive
        # NaCl conventional cell (8 atoms) with correct rock-salt positions:
        # Na at FCC positions, Cl at shifted FCC positions
        s = Structure(
            Lattice.cubic(5.0),
            ["Na", "Cl", "Na", "Cl", "Na", "Cl", "Na", "Cl"],
            [[0, 0, 0],       [0.5, 0.5, 0.5],
             [0, 0.5, 0.5],   [0.5, 0, 0],
             [0.5, 0, 0.5],   [0, 0.5, 0],
             [0.5, 0.5, 0],   [0, 0, 0.5]],
        )
        cell = np.array(s.lattice.matrix, float)
        frac = np.array(s.frac_coords, float)
        species = [str(sp) for sp in s.species]
        prim_frac, prim_cell, prim_species, mult = reduce_to_primitive(
            cell, frac, species)
        assert len(prim_species) == 2  # NaCl primitive has 2 atoms
        assert mult == pytest.approx(4.0, rel=0.1)
        assert set(prim_species) == {"Na", "Cl"}
