import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist.lattice import primitive_lattice


def _supercell(noise: float, seed: int = 0) -> tuple[Structure, float]:
    prim = Structure(Lattice.from_parameters(4.1, 5.3, 6.2, 80, 95, 100),
                     ["Sr", "Ti", "O", "O", "O"],
                     [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.1],
                      [0.5, 0.1, 0.5], [0.2, 0.5, 0.5]])
    sc = prim.copy()
    sc.make_supercell([2, 2, 1])
    rng = np.random.default_rng(seed)
    coords = sc.cart_coords + rng.normal(0, noise, (len(sc), 3))
    return (Structure(sc.lattice, sc.species, coords, coords_are_cartesian=True),
            prim.volume)


def _recover(s: Structure, tol: float = 1e-4) -> np.ndarray:
    return primitive_lattice(s.lattice.matrix, s.frac_coords,
                             [sp.symbol for sp in s.species], tol=tol)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("noise", [0.0, 1e-7, 1e-6, 1e-5])
def test_noise_below_tolerance_collapses_to_primitive(noise, seed):
    s, v_prim = _supercell(noise, seed)
    cell = _recover(s)
    assert cell.shape == (3, 3)
    assert abs(np.linalg.det(cell)) == pytest.approx(v_prim, rel=1e-3)


@pytest.mark.parametrize("noise", [1e-2, 0.1])
def test_noise_above_tolerance_keeps_supercell(noise):
    s, _ = _supercell(noise)
    cell = _recover(s)
    assert cell.shape == (3, 3)
    assert abs(np.linalg.det(cell)) == pytest.approx(s.volume, rel=1e-6)
