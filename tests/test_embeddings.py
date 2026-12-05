import numpy as np
import pytest
from xtaldist.embeddings import Embedding, load_embeddings


@pytest.fixture(scope="module", params=[Embedding.PETTIFOR, Embedding.SUBSTITUTION])
def emb(request):
    return load_embeddings(request.param)


def test_common_elements_present(emb):
    for sym in ("H", "Li", "C", "O", "Si", "Fe", "Cu"):
        assert sym in emb, f"{sym} missing from embedding"


def test_vectors_finite(emb):
    for sym, vec in emb.items():
        assert np.all(np.isfinite(vec)), f"Non-finite values for {sym}"


def test_pettifor_dimension():
    emb = load_embeddings(Embedding.PETTIFOR)
    assert emb["H"].shape == (1,)


def test_pettifor_range():
    emb = load_embeddings(Embedding.PETTIFOR)
    vals = np.array([v[0] for v in emb.values()])
    assert vals.min() >= 0.0
    assert vals.max() <= 1.0


def test_substitution_dimension():
    emb = load_embeddings(Embedding.SUBSTITUTION)
    assert emb["Fe"].shape == (98,)


def test_substitution_unit_sphere():
    emb = load_embeddings(Embedding.SUBSTITUTION)
    for sym, vec in emb.items():
        norm = np.linalg.norm(vec)
        if norm > 0:
            assert abs(norm - 1.0) < 1e-6, f"{sym}: norm={norm:.6f}"


def test_caching_returns_same_object():
    emb1 = load_embeddings(Embedding.PETTIFOR)
    emb2 = load_embeddings(Embedding.PETTIFOR)
    assert emb1 is emb2
