import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from xtaldist.embeddings import Embedding, load_embeddings
from xtaldist.io import site_embedding, structure_site_embeddings


def make_rocksalt():
    """NaCl rock-salt structure."""
    lattice = Lattice.cubic(5.64)
    return Structure(
        lattice,
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )


def make_disordered():
    """Two-site structure with partial occupancy on one site: (Li0.7 Na0.3)Cl."""
    from pymatgen.core import DummySpecies
    from pymatgen.core.composition import Composition

    lattice = Lattice.cubic(5.0)
    species = [{"Li": 0.7, "Na": 0.3}, "Cl"]
    return Structure(lattice, species, [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])


@pytest.fixture(scope="module")
def sub_emb():
    return load_embeddings(Embedding.SUBSTITUTION)


def test_ordered_site_embedding(sub_emb):
    s = make_rocksalt()
    v_na = site_embedding(s[0], sub_emb)
    assert v_na.shape == (98,)
    assert np.allclose(v_na, sub_emb["Na"])


def test_disordered_site_embedding(sub_emb):
    s = make_disordered()
    v = site_embedding(s[0], sub_emb)
    raw = 0.7 * sub_emb["Li"] + 0.3 * sub_emb["Na"]
    expected = raw / np.linalg.norm(raw)
    assert np.allclose(v, expected)


def test_structure_embeddings_shape(sub_emb):
    s = make_rocksalt()
    embs = structure_site_embeddings(s, sub_emb)
    assert embs.shape == (2, 98)
