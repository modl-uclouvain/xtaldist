"""
Tests for low-dimensional projection of AMD distance matrices.
All tests that require scikit-learn are skipped automatically when it is absent.
"""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Structure

sklearn = pytest.importorskip("sklearn", reason="scikit-learn not installed")

from xtaldist import Embedding, project, project_from_matrix
from xtaldist.amd import amd_distance
from xtaldist.augmented import build_augmented
from xtaldist.embeddings import load_embeddings
from xtaldist.io import standardize, structure_site_embeddings
from xtaldist.projection import compute_amd

CIFS = Path(__file__).parent / "cifs"

PATHS = {
    "PbTiO3_c":  CIFS / "PbTiO3" / "mp-19845.cif",
    "PbTiO3_t":  CIFS / "PbTiO3" / "mp-20459.cif",
    "PbZrO3_c":  CIFS / "PbZrO3" / "mp-1068577.cif",
    "PbZrO3_o":  CIFS / "PbZrO3" / "mp-20337.cif",
    "SrTiO3_c":  CIFS / "SrTiO3" / "mp-5229.cif",
    "SrTiO3_t":  CIFS / "SrTiO3" / "mp-4651.cif",
}
LABELS = list(PATHS)


@pytest.fixture(scope="module")
def perovskites():
    return [Structure.from_file(str(p)) for p in PATHS.values()]


@pytest.fixture(scope="module")
def precomputed(perovskites):
    """Return (D, amds) computed once for the whole module."""
    emb = load_embeddings(Embedding.SUBSTITUTION)
    structs = [standardize(s) for s in perovskites]
    amds = np.stack([
        compute_amd(
            s,
            build_augmented(s.cart_coords, structure_site_embeddings(s, emb), 0.5),
            k=50,
            w_chem=0.5,
        )
        for s in structs
    ])
    n = len(structs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = amd_distance(amds[i], amds[j])
            D[i, j] = D[j, i] = d
    return D, amds


# ── output shape ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method", ["mds", "pca"])
@pytest.mark.parametrize("n_components", [2, 3])
def test_output_shape(perovskites, method, n_components):
    coords, D, amds = project(
        perovskites,
        n_components=n_components,
        method=method,
        k=50,
    )
    n = len(perovskites)
    assert coords.shape == (n, n_components), f"{method} {n_components}D: wrong shape"
    assert D.shape == (n, n)
    if method == "pca":
        assert amds is not None
        assert amds.shape[0] == n
        assert amds.ndim == 2  # PCA features must be 2-D (flattened)
    else:
        assert amds is None  # only PCA materialises the feature matrix


# ── fusion modes wired through project() ─────────────────────────────────────

from xtaldist.fusion import FusionMode  # noqa: E402


@pytest.mark.parametrize("fusion_mode", [
    FusionMode.EARLY_FUSION,
    FusionMode.LATE_FUSION,
    FusionMode.CROSS_TERM,
    FusionMode.MATRIX_FINGERPRINT,
])
def test_project_mds_runs_for_all_fusion_modes(perovskites, fusion_mode):
    """
    REGRESSION: project() previously hardcoded Early Fusion and silently ignored
    fusion_mode.  Now it must route through core.distance_matrix and yield a
    valid distance matrix for every mode.
    """
    coords, D, amds = project(
        perovskites,
        method="mds",
        n_components=2,
        fusion_mode=fusion_mode,
        k=20,
    )
    n = len(perovskites)
    assert coords.shape == (n, 2)
    assert D.shape == (n, n)
    assert np.allclose(D, D.T)
    assert np.all(np.diag(D) == 0.0)
    assert np.all(D >= 0.0)
    assert amds is None


@pytest.mark.parametrize("fusion_mode", [
    FusionMode.EARLY_FUSION,
    FusionMode.LATE_FUSION,
    FusionMode.CROSS_TERM,
    FusionMode.MATRIX_FINGERPRINT,
])
def test_project_pca_features_are_2d_for_all_fusion_modes(perovskites, fusion_mode):
    """
    REGRESSION: PCA used to crash on Late Fusion (tuple) and Matrix Fingerprint
    (3-D stack) representations.  Features must be flattened to 2-D before PCA.
    """
    coords, D, amds = project(
        perovskites,
        method="pca",
        n_components=2,
        fusion_mode=fusion_mode,
        k=20,
    )
    n = len(perovskites)
    assert coords.shape == (n, 2)
    assert amds is not None and amds.ndim == 2
    assert amds.shape[0] == n


def test_pca_pre_scaled_skips_standardscaler():
    """
    REGRESSION: StandardScaler trap.  When pre_scaled=True, _pca must not
    apply per-column standardisation, otherwise the w_chem balancing is lost.

    PCA is a linear projection, so passing 2·X must yield 2·coords (up to a
    per-component sign flip).  StandardScaler would absorb the factor 2,
    breaking the linear relation — so this catches a regression cleanly.
    """
    from xtaldist.projection import _pca
    rng = np.random.default_rng(42)
    X = rng.standard_normal((10, 5))

    coords1 = _pca(X, n_components=2, pre_scaled=True)
    coords2 = _pca(2.0 * X, n_components=2, pre_scaled=True)
    # Up to per-component sign flip, coords2 ≈ 2 · coords1
    assert np.allclose(np.abs(coords2), np.abs(2.0 * coords1), atol=1e-8)

    # Sanity check: with the standard path, the factor 2 IS absorbed
    coords1_std = _pca(X, n_components=2, pre_scaled=False)
    coords2_std = _pca(2.0 * X, n_components=2, pre_scaled=False)
    assert np.allclose(np.abs(coords2_std), np.abs(coords1_std), atol=1e-8)


def test_pca_matrix_fingerprint_pure_geometry_path(perovskites):
    """
    REGRESSION: with w_chem=0.0, MATRIX_FINGERPRINT chemical columns are zero;
    StandardScaler would divide by zero std (NaN/inf).  With the pre_scaled
    path enabled, PCA must run cleanly and produce finite coordinates.
    """
    from xtaldist.fusion import FusionMode as FM
    coords, D, amds = project(
        perovskites,
        method="pca",
        n_components=2,
        fusion_mode=FM.MATRIX_FINGERPRINT,
        w_chem=0.0,
        k=20,
    )
    assert np.all(np.isfinite(coords))
    assert np.all(np.isfinite(amds))


def test_project_fusion_mode_actually_changes_distances(perovskites):
    """
    REGRESSION: silent-trap test.  Different fusion modes must yield different
    distance matrices on a non-trivial set; otherwise ``fusion_mode`` is being
    ignored.
    """
    _, D_early, _ = project(perovskites, method="mds", fusion_mode=FusionMode.EARLY_FUSION, k=20)
    _, D_cross, _ = project(perovskites, method="mds", fusion_mode=FusionMode.CROSS_TERM, k=20, alpha=1.0)
    assert not np.allclose(D_early, D_cross)


# ── distance matrix properties ────────────────────────────────────────────────

def test_distance_matrix_symmetric(precomputed):
    D, _ = precomputed
    assert np.allclose(D, D.T)


def test_distance_matrix_zero_diagonal(precomputed):
    D, _ = precomputed
    assert np.all(np.diag(D) == 0.0)


def test_distance_matrix_nonnegative(precomputed):
    D, _ = precomputed
    assert np.all(D >= 0.0)


# ── project_from_matrix ───────────────────────────────────────────────────────

@pytest.mark.parametrize("method", ["mds", "pca"])
def test_project_from_matrix_shape(precomputed, method):
    D, amds = precomputed
    coords = project_from_matrix(D, amds, n_components=2, method=method)
    assert coords.shape == (D.shape[0], 2)


def test_pca_requires_amds(precomputed):
    D, _ = precomputed
    with pytest.raises(ValueError, match="amds"):
        project_from_matrix(D, amds=None, method="pca")


def test_unknown_method_raises(precomputed):
    D, amds = precomputed
    with pytest.raises(ValueError, match="method"):
        project_from_matrix(D, amds, method="foo")


# ── determinism ───────────────────────────────────────────────────────────────

def test_mds_deterministic(precomputed):
    D, amds = precomputed
    c1 = project_from_matrix(D, amds, method="mds", random_state=0)
    c2 = project_from_matrix(D, amds, method="mds", random_state=0)
    assert np.allclose(c1, c2)


def test_pca_deterministic(precomputed):
    D, amds = precomputed
    c1 = project_from_matrix(D, amds, method="pca")
    c2 = project_from_matrix(D, amds, method="pca")
    assert np.allclose(c1, c2)


# ── ordering preserved in 2D ──────────────────────────────────────────────────

def test_mds_preserves_neighbourhood(precomputed, capsys):
    """
    After MDS projection, the nearest neighbour of each point in 2D should be
    among the top-2 nearest neighbours in the original distance matrix.  Exact
    NN rank-1 preservation is too strict for a 6-point set where the AMD L∞
    metric is non-Euclidean and several pairs have near-tied distances.
    """
    D, amds = precomputed
    coords = project_from_matrix(D, amds, method="mds", random_state=42)

    n = D.shape[0]
    failures = 0
    for i in range(n):
        D_row = D[i].copy(); D_row[i] = np.inf
        top2_orig = set(np.argsort(D_row)[:2])
        dists_2d = np.linalg.norm(coords - coords[i], axis=1)
        dists_2d[i] = np.inf
        nn_proj = int(np.argmin(dists_2d))
        if nn_proj not in top2_orig:
            failures += 1

    with capsys.disabled():
        print(f"\n2D MDS coordinates:")
        for label, coord in zip(LABELS, coords):
            print(f"  {label:<12} ({coord[0]:+.4f}, {coord[1]:+.4f})")
        print(f"Top-2 NN failures: {failures}/{n}")

    assert failures == 0, f"{failures} points have a 2D NN outside their top-2 original neighbours"
