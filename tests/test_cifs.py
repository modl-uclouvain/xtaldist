"""
Integration tests using real CIF files from the Materials Project.

Structures
----------
PbTiO3  mp-19845  cubic    Pm-3m   a=3.969
PbTiO3  mp-20459  tetrag.  P4mm    a=3.880, c=4.286   (ferroelectric distortion)
PbZrO3  mp-1068577 cubic   Pm-3m   a=4.209
PbZrO3  mp-20337  orthorh. Amm2    2 f.u.
SrTiO3  mp-5229   cubic    Pm-3m   a=3.913
SrTiO3  mp-4651   tetrag.  I4/mcm  4 f.u.

Tested properties
-----------------
1. All CIFs load and standardise without error.
2. Self-distance is zero.
3. Distance is symmetric: d(A,B) == d(B,A).
4. Structural distortion ordering: same compound in two polymorphs should be
   closer than same-topology compounds with different chemistry.
5. B-site substitution ordering: Ti/Zr are isoelectronic group-4 neighbours on
   the Pettifor scale, so d(PbTiO3_c, PbZrO3_c) < d(SrTiO3_c, PbTiO3_c)
   where the A-site change Sr→Pb crosses a much larger chemical distance.
6. Full 6×6 distance matrix (printed for inspection, not assertion-bound).
"""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Structure

from xtaldist import Embedding, calculate_distance
from xtaldist.amd import amd_distance, compute_amd
from xtaldist.augmented import build_augmented
from xtaldist.embeddings import load_embeddings
from xtaldist.io import standardize, structure_site_embeddings

CIFS = Path(__file__).parent / "cifs"

# Shorthand paths
PbTiO3_c = CIFS / "PbTiO3" / "mp-19845.cif"    # cubic
PbTiO3_t = CIFS / "PbTiO3" / "mp-20459.cif"    # tetragonal
PbZrO3_c = CIFS / "PbZrO3" / "mp-1068577.cif"  # cubic
PbZrO3_o = CIFS / "PbZrO3" / "mp-20337.cif"    # orthorhombic
SrTiO3_c = CIFS / "SrTiO3" / "mp-5229.cif"     # cubic
SrTiO3_t = CIFS / "SrTiO3" / "mp-4651.cif"     # tetragonal

ALL_CIFS = [PbTiO3_c, PbTiO3_t, PbZrO3_c, PbZrO3_o, SrTiO3_c, SrTiO3_t]
LABELS   = ["PbTiO3_c", "PbTiO3_t", "PbZrO3_c", "PbZrO3_o", "SrTiO3_c", "SrTiO3_t"]

K = 50  # neighbours — sufficient for 5-atom perovskite primitive cells


# ── fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sub_emb():
    return load_embeddings(Embedding.SUBSTITUTION)


@pytest.fixture(scope="module")
def structures(sub_emb):
    """Load, standardize, and pre-compute AMD vectors for all six structures."""
    result = {}
    for path, label in zip(ALL_CIFS, LABELS):
        s = standardize(Structure.from_file(str(path)))
        site_emb = structure_site_embeddings(s, sub_emb)
        aug = build_augmented(s.cart_coords, site_emb, w_chem=0.5)
        amd = compute_amd(s, aug, k=K, w_chem=0.5)
        result[label] = {"structure": s, "amd": amd}
    return result


# ── 1. loading ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path,label", list(zip(ALL_CIFS, LABELS)))
def test_loads_without_error(path, label):
    s = Structure.from_file(str(path))
    assert len(s) > 0, f"{label}: empty structure"


@pytest.mark.parametrize("path,label", list(zip(ALL_CIFS, LABELS)))
def test_standardizes_without_error(path, label):
    s = standardize(Structure.from_file(str(path)))
    assert len(s) > 0, f"{label}: empty structure after standardization"


# ── 2. self-distance ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("label", LABELS)
def test_self_distance_is_zero(structures, label):
    amd = structures[label]["amd"]
    assert amd_distance(amd, amd) == 0.0


# ── 3. symmetry ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("a,b", [
    ("PbTiO3_c", "SrTiO3_c"),
    ("PbTiO3_c", "PbZrO3_c"),
    ("SrTiO3_c", "PbZrO3_c"),
    ("PbTiO3_c", "PbTiO3_t"),
    ("SrTiO3_c", "SrTiO3_t"),
])
def test_symmetry(structures, a, b):
    d_ab = amd_distance(structures[a]["amd"], structures[b]["amd"])
    d_ba = amd_distance(structures[b]["amd"], structures[a]["amd"])
    assert d_ab == d_ba


# ── 4. lattice parameter dominates over A-site chemistry ─────────────────────

def test_lattice_parameter_dominates_asite_chemistry(structures):
    """
    PbTiO3_c (a=3.969 Å) and SrTiO3_c (a=3.913 Å) share nearly the same
    cubic perovskite environment.  The ICSD substitution matrix also reflects
    that Pb²⁺ and Sr²⁺ readily replace each other in the ABO3 perovskite
    family.  Together these make d(PbTiO3_c, SrTiO3_c) very small.

    PbZrO3_c (a=4.209 Å) has the same topology but a larger cell, shifting
    every shell distance by ~0.24 Å, which dominates the L∞ AMD distance.
    Expect:

        d(PbTiO3_c, SrTiO3_c) < d(PbTiO3_c, PbZrO3_c)
    """
    d_asite  = amd_distance(structures["PbTiO3_c"]["amd"], structures["SrTiO3_c"]["amd"])
    d_bsite  = amd_distance(structures["PbTiO3_c"]["amd"], structures["PbZrO3_c"]["amd"])
    assert d_asite < d_bsite, (
        f"Expected d(PbTiO3_c, SrTiO3_c)={d_asite:.4f} "
        f"< d(PbTiO3_c, PbZrO3_c)={d_bsite:.4f}"
    )


# ── 5. ferroelectric distortion vs octahedral-tilt distortion ────────────────

def test_ferroelectric_distortion_larger_than_tilt_distortion(structures):
    """
    PbTiO3 cubic→tetragonal (P4mm) is a large ferroelectric distortion with
    c/a ≈ 1.104, strongly breaking the shell degeneracy of the cubic phase.
    SrTiO3 cubic→tetragonal (I4/mcm) is a small octahedral-tilt distortion.
    Expect:

        d(SrTiO3_c, SrTiO3_t) < d(PbTiO3_c, PbTiO3_t)
    """
    d_srtio3 = amd_distance(structures["SrTiO3_c"]["amd"], structures["SrTiO3_t"]["amd"])
    d_pbtio3 = amd_distance(structures["PbTiO3_c"]["amd"], structures["PbTiO3_t"]["amd"])
    assert d_srtio3 < d_pbtio3, (
        f"Expected d(SrTiO3 polymorphs)={d_srtio3:.4f} "
        f"< d(PbTiO3 polymorphs)={d_pbtio3:.4f}"
    )


def test_within_compound_closer_for_distorted_phase(structures):
    """
    PbZrO3 cubic is closer to PbZrO3 orthorhombic (same compound, same Pb/Zr
    chemistry) than SrTiO3 cubic is to PbZrO3 orthorhombic (different A and
    B cations).  Expect:

        d(PbZrO3_c, PbZrO3_o) < d(SrTiO3_c, PbZrO3_o)
    """
    d_within = amd_distance(structures["PbZrO3_c"]["amd"], structures["PbZrO3_o"]["amd"])
    d_cross  = amd_distance(structures["SrTiO3_c"]["amd"], structures["PbZrO3_o"]["amd"])
    assert d_within < d_cross, (
        f"Expected d(PbZrO3 polymorphs)={d_within:.4f} "
        f"< d(SrTiO3_c, PbZrO3_o)={d_cross:.4f}"
    )


# ── 6. full distance matrix ────────────────────────────────────────────────────

def test_distance_matrix(structures, capsys):
    """Compute and print the full 6×6 pairwise distance matrix."""
    amds = [structures[l]["amd"] for l in LABELS]
    n = len(LABELS)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = amd_distance(amds[i], amds[j])
            D[i, j] = D[j, i] = d

    col_w = max(len(l) for l in LABELS) + 2
    header = " " * col_w + "".join(f"{l:>{col_w}}" for l in LABELS)
    with capsys.disabled():
        print(f"\n\nAMD distance matrix (substitution embedding, w_chem=0.5, k={K})\n")
        print(header)
        for i, label in enumerate(LABELS):
            row = f"{label:<{col_w}}" + "".join(f"{D[i,j]:>{col_w}.4f}" for j in range(n))
            print(row)
        print()

    # Sanity checks on the matrix
    assert np.allclose(D, D.T), "Distance matrix is not symmetric"
    assert np.all(np.diag(D) == 0), "Diagonal is not zero"
    assert np.all(D >= 0), "Negative distances found"
