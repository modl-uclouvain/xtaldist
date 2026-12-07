"""Learned element spaces (doi:10.24435/materialscloud:jg-04) as xtaldist embeddings.

DESIGN_element_spaces.md section 5 item 3. Tests 4-6 use the b15 featuriser of
benchmarks/novelty_distance (ndutils) and benchmarks/element_spaces/b15g_element_spaces.py.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist.embeddings import Embedding, load_embeddings, load_gm_element_space
from xtaldist.embeddings import _DATA as _XTALDIST_DATA


def _xtaldist_data_dir():
    return _XTALDIST_DATA

REPO = Path(__file__).resolve().parents[1]
GM_DIR = _xtaldist_data_dir() / "gm_element_spaces"  # package data (wheel) or the checkout's data/
CIFS = [REPO / "tests" / "cifs" / p for p in ("SrTiO3/mp-4651.cif", "PbTiO3/mp-20459.cif", "Nb3Ir.cif")]
ROUTES = {"net": "structural_network", "comp": "composition"}


@pytest.fixture(scope="module")
def structures():
    return [Structure.from_file(p) for p in CIFS]


@pytest.fixture(scope="module")
def b15g():
    sys.path.insert(0, str(REPO / "benchmarks" / "element_spaces"))
    return pytest.importorskip(
        "b15g_element_spaces",
        reason="benchmark integration helper is distributed in xtaldist_SupportData",
    )


def test_element_set():
    gm = load_embeddings(Embedding.GM_ELEMENT_SPACE, route="net", dim=8)
    mv = load_embeddings(Embedding.MATTERVIAL)
    assert len(gm) == 86
    assert set(mv) - set(gm) == {"He", "Ne", "Ar"}
    assert set(gm) <= set(mv)


@pytest.mark.parametrize("route", ["net", "comp"])
@pytest.mark.parametrize("dim", [4, 8, 12])
def test_orthonormal(route, dim):
    emb = load_gm_element_space(route=route, dim=dim)
    U = np.stack([emb[s] for s in sorted(emb)])
    assert U.shape == (86, dim)
    assert np.abs(U.T @ U - np.eye(dim)).max() < 1e-6


@pytest.mark.parametrize("dim", [4, 8, 12])
def test_well_determined_flags(dim):
    with open(GM_DIR / ROUTES["net"] / f"86el_Nel{dim}.csv") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["element"] for r in rows if float(r["well_determined"]) == 0) == ["Kr", "Xe"]


def test_centring():
    raw = load_gm_element_space(route="net", dim=8)
    cen = load_gm_element_space(route="net", dim=8, centre=True)
    mean = np.mean([v for s, v in cen.items() if s not in ("Kr", "Xe")], axis=0)
    assert np.abs(mean).max() < 1e-12
    d = raw["Fe"] - raw["O"]
    assert np.allclose(cen["Fe"] - cen["O"], d)


def test_rotation_invariance(structures):
    """Early-fused R and the late-fused AMD_chem block depend only on the span of U."""
    sys.path.insert(0, str(REPO / "benchmarks" / "novelty_distance"))
    rf = pytest.importorskip(
        "ndutils.rfeatures",
        reason="benchmark integration helper is distributed in xtaldist_SupportData",
    )
    from xtaldist.fusion import compute_amd_late_fusion
    from xtaldist.io import structure_site_embeddings
    U = load_gm_element_space(route="net", dim=8)
    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((8, 8)))
    UQ = {s: v @ Q for s, v in U.items()}
    for s in structures:
        a = rf.f_r_vector(rf.r_descriptor(s, U, k=50, w_chem=0.5, scale="lc"))
        b = rf.f_r_vector(rf.r_descriptor(s, UQ, k=50, w_chem=0.5, scale="lc"))
        assert np.abs(a - b).max() < 1e-10
        ca = compute_amd_late_fusion(s, structure_site_embeddings(s, U), 0.0, k=40)[1]
        cb = compute_amd_late_fusion(s, structure_site_embeddings(s, UQ), 0.0, k=40)[1]
        assert np.abs(ca - cb).max() < 1e-10


def test_missing_element_gives_nan_row(b15g):
    he = Structure(Lattice.cubic(4.0), ["He", "Na"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    na_cl = Structure(Lattice.cubic(4.0), ["Cl", "Na"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    for form in ("G8", "G8c", "C8", "RX8", "RX8c"):
        X = b15g.featurise_list(form, [he, na_cl], n_jobs=1)
        assert not np.isfinite(X[0]).all() and np.isfinite(X[1]).all(), form


def test_generic_late_fusion_reproduces_rext(structures, b15g):
    """The RX rows differ from F9 only through the element vectors."""
    from xtaldist import structure_to_rext
    sys.path.insert(0, str(REPO / "benchmarks" / "novelty_distance"))
    rf = pytest.importorskip(
        "ndutils.rfeatures",
        reason="benchmark integration helper is distributed in xtaldist_SupportData",
    )
    for s in structures:
        v = np.asarray(structure_to_rext(s, k=40, with_metadata=False).vector(), float)
        aug = rf.build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
        v[-5:] = rf.gauss_feature(s, float(rf.compute_amd(s, aug, 1, w_chem=0.0)[0]))
        w = b15g.late_vector(s, Embedding.MATTERVIAL_PCA, {"pca_dim": 15, "descriptor": "global_mean"},
                             Embedding.MATTERVIAL_NMF, {"nmf_dim": 30, "descriptor": "global_mean"})
        assert v.shape == w.shape and np.array_equal(v, w)
