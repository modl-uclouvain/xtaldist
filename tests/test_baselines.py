"""Smoke tests for xtaldist.baselines module.

Tests that:
1. The package imports without optional deps installed.
2. The registry lists all expected baselines.
3. Lazy loading raises helpful ImportError for missing deps.
4. Baselines that only need core deps (geometric_amd, random) work.
5. Baselines with dscribe work if dscribe is installed (skipped otherwise).
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure


@pytest.fixture
def simple_structure():
    """A simple NaCl rocksalt structure."""
    lat = Lattice.cubic(5.64)
    return Structure(lat, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


@pytest.fixture
def disordered_structure():
    """A disordered Na0.5K0.5Cl structure."""
    lat = Lattice.cubic(5.64)
    return Structure(
        lat, [{"Na": 0.5, "K": 0.5}, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


class TestRegistry:
    def test_baseline_names(self):
        from xtaldist.baselines import BASELINE_NAMES

        expected = {
            "soap", "soap_geo", "soap_mu1nu1", "soap_mu2",
            "soap_mu2_z", "soap_crossover",
            "coulomb_matrix", "coulomb_matrix_sorted",
            "xrd_pattern", "geometric_amd", "random",
            "roost_mpgap", "roost_oqmd", "orb",
        }
        assert expected.issubset(set(BASELINE_NAMES))

    def test_unknown_baseline_raises(self):
        from xtaldist.baselines import get_baseline

        with pytest.raises(ValueError, match="Unknown baseline"):
            get_baseline("nonexistent")


class TestNoDepsBaselines:
    """Baselines that only need numpy/pymatgen (always available)."""

    def test_geometric_amd(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("geometric_amd", k=10)
        blocks = rep.blocks(simple_structure)
        assert "amd" in blocks
        assert "total" in blocks
        assert blocks["amd"].shape == (10,)
        assert np.all(np.isfinite(blocks["amd"]))
        assert np.allclose(blocks["amd"], blocks["total"])

    def test_random_null(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("random", k=10)
        blocks = rep.blocks(simple_structure)
        assert "total" in blocks
        assert blocks["total"].ndim == 1
        # Deterministic: same structure -> same vector
        blocks2 = rep.blocks(simple_structure)
        assert np.allclose(blocks["total"], blocks2["total"])

    def test_random_null_different_structures(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("random", k=10)
        lat = Lattice.cubic(4.0)
        other = Structure(lat, ["Si"], [[0, 0, 0]])
        b1 = rep.blocks(simple_structure)
        b2 = rep.blocks(other)
        assert not np.allclose(b1["total"], b2["total"])

    def test_compute_features_batch(self, simple_structure):
        from xtaldist.baselines import get_baseline

        lat = Lattice.cubic(4.0)
        s2 = Structure(lat, ["Si"], [[0, 0, 0]])
        rep = get_baseline("random", k=10)
        feats = rep.compute_features([simple_structure, s2])
        assert feats.shape[0] == 2
        assert feats.ndim == 2


class TestDscribeBaselines:
    """Baselines requiring dscribe. Skipped if not installed."""

    @pytest.fixture(autouse=True)
    def _check_dscribe(self):
        pytest.importorskip("dscribe")

    def test_soap_blocks(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("soap", k=40, lmax=6)
        blocks = rep.blocks(simple_structure)
        assert "soap" in blocks
        assert "total" in blocks
        assert blocks["soap"].ndim == 1
        assert np.all(np.isfinite(blocks["soap"]))

    def test_soap_geo(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("soap_geo", k=40, lmax=6)
        blocks = rep.blocks(simple_structure)
        assert blocks["soap"].ndim == 1

    def test_soap_mu2(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("soap_mu2", k=40, lmax=6)
        blocks = rep.blocks(simple_structure)
        # mu2 is element-agnostic: 252 dims
        assert blocks["soap"].shape[0] == 252

    def test_coulomb_eigen(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("coulomb_matrix", k=40, n_atoms_max=20)
        blocks = rep.blocks(simple_structure)
        assert "coulomb" in blocks
        assert blocks["coulomb"].shape[0] == 20

    def test_coulomb_sorted(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("coulomb_matrix_sorted", k=40, n_atoms_max=20)
        blocks = rep.blocks(simple_structure)
        assert blocks["coulomb"].shape[0] == 400  # 20^2

    def test_soap_disordered(self, disordered_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("soap", k=40, lmax=6)
        blocks = rep.blocks(disordered_structure)
        assert np.all(np.isfinite(blocks["soap"]))

    def test_soap_batch_function(self, simple_structure):
        from xtaldist.baselines.soap import compute_soap_average_features

        feats = compute_soap_average_features(
            [simple_structure], lmax=6
        )
        assert feats.shape[0] == 1
        assert np.all(np.isfinite(feats[0]))

    def test_coulomb_batch_function(self, simple_structure):
        from xtaldist.baselines.coulomb import compute_coulomb_eigen_features

        feats = compute_coulomb_eigen_features(
            [simple_structure], n_atoms_max=20
        )
        assert feats.shape == (1, 20)


class TestXrdBaseline:
    """XRD baseline uses pymatgen (always available)."""

    def test_xrd_blocks(self, simple_structure):
        from xtaldist.baselines import get_baseline

        rep = get_baseline("xrd_pattern", k=40, n_bins=100)
        blocks = rep.blocks(simple_structure)
        assert "xrd" in blocks
        assert blocks["xrd"].shape[0] == 100

    def test_xrd_batch(self, simple_structure):
        from xtaldist.baselines.xrd import compute_xrd_profiles

        profiles = compute_xrd_profiles(
            [simple_structure], n_bins=100
        )
        assert profiles.shape == (1, 100)


class TestLazyLoading:
    """Test that the package doesn't crash without optional deps."""

    def test_import_xtaldist(self):
        import xtaldist
        assert hasattr(xtaldist, "baselines")

    def test_baselines_module_accessible(self):
        from xtaldist.baselines import BASELINE_NAMES
        assert len(BASELINE_NAMES) > 0
