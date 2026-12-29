"""
Cross-check against the reference AMD implementation.

At chemical weight 0 the augmented AMD is the geometric AMD of Widdowson et al.
(MATCH 2022), so ``compute_amd`` must agree with ``amd.AMD`` from the
``average-minimum-distance`` package (1.6.1, the version used for the paper's
AMD/PDD baselines) to rounding error.

The package is an optional test dependency (license CC BY-NC-SA 4.0: used here,
not vendored); the test is skipped when it is not installed.
"""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented

amd = pytest.importorskip("amd", reason="average-minimum-distance not installed")

CIFS = sorted((Path(__file__).parent / "cifs").glob("**/*.cif"))


def _random_cells(n=3, seed=0):
    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(n):
        lat = Lattice.from_parameters(*rng.uniform(3, 7, 3), *rng.uniform(70, 110, 3))
        cells.append(Structure(lat, ["Si"] * 5, rng.random((5, 3))))
    return cells


CASES = [(p.name, Structure.from_file(p)) for p in CIFS] + [
    (f"random_{i}", s) for i, s in enumerate(_random_cells())
]


def _ours(s, k):
    aug = build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
    return compute_amd(s, aug, k=k, w_chem=0.0)


def _reference(s, k):
    ps = amd.PeriodicSet(
        motif=s.cart_coords,
        cell=s.lattice.matrix,
        types=np.array([sp.Z for sp in s.species]),
    )
    return amd.AMD(ps, k)


@pytest.mark.parametrize("k", [20, 100])
@pytest.mark.parametrize("name,structure", CASES, ids=[c[0] for c in CASES])
def test_geometric_amd_matches_reference(name, structure, k):
    np.testing.assert_allclose(_ours(structure, k), _reference(structure, k), rtol=1e-10, atol=1e-12)
