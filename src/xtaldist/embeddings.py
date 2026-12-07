"""
Elemental embedding loaders.

Each loader returns a dict mapping element symbol -> 1D numpy array.
The embedding dimension d depends on the choice:
  PETTIFOR     d=1   (modified Pettifor number, normalised to [0, 1])
  SUBSTITUTION d=98  (ICSD co-occurrence matrix, rows on the unit sphere)
  MATTERVIAL   d=varies (GNN latent space from pretrained MEGNet)
  MATTERVIAL_PCA d=pca_dim (PCA reduction of the MatterVial-style h5 embeddings)
  GM_ELEMENT_SPACE d=dim (learned element spaces, doi:10.24435/materialscloud:jg-04)
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
import json
import warnings
from typing import Optional, Tuple
import numpy as np

# Element tables: inside the installed package (wheel, public repository) or, in the development checkout, the
# repository's data/ directory. Only one of the two exists in a given layout.
_PKG_DATA = Path(__file__).parent / "data"
_DATA = _PKG_DATA if _PKG_DATA.is_dir() else Path(__file__).parent.parent.parent / "data"
DATA_DIR = _DATA  # public: directory of the element tables (global_mean_embeddings.h5, mod_petti.json, ...)


class Embedding(Enum):
    PETTIFOR = "pettifor"
    SUBSTITUTION = "substitution"
    MATTERVIAL = "mattervial"
    MATTERVIAL_PCA = "mattervial_pca"
    SUBSTITUTION_PCA = "substitution_pca"
    MATTERVIAL_JL = "mattervial_jl"
    SUBSTITUTION_JL = "substitution_jl"
    MATTERVIAL_NMF = "mattervial_nmf"
    SUBSTITUTION_NMF = "substitution_nmf"
    GM_ELEMENT_SPACE = "gm_element_space"


def load_embeddings(embedding: Embedding, **kwargs) -> dict[str, np.ndarray]:
    if embedding is Embedding.PETTIFOR:
        return _pettifor()
    if embedding is Embedding.SUBSTITUTION:
        return _substitution()
    if embedding is Embedding.MATTERVIAL:
        return _mattervial_h5(**kwargs)
    if embedding is Embedding.MATTERVIAL_PCA:
        return load_pca_embeddings(**kwargs)
    if embedding is Embedding.SUBSTITUTION_PCA:
        return _substitution_pca(**kwargs)
    if embedding is Embedding.MATTERVIAL_JL:
        return load_jl_embeddings(**kwargs)
    if embedding is Embedding.SUBSTITUTION_JL:
        return _substitution_jl(**kwargs)
    if embedding is Embedding.MATTERVIAL_NMF:
        return load_nmf_embeddings(**kwargs)
    if embedding is Embedding.SUBSTITUTION_NMF:
        return _substitution_nmf(**kwargs)
    if embedding is Embedding.GM_ELEMENT_SPACE:
        return load_gm_element_space(**kwargs)
    raise ValueError(f"Unknown embedding: {embedding}")


@lru_cache(maxsize=32)
def load_jl_embeddings(
    h5_path: Optional[Path] = None,
    jl_dim: int = 50,
    descriptor: str = "global_mean",
    seed: int = 42,
    sparse: bool = False,
    return_projection: bool = False,
) -> dict[str, np.ndarray] | Tuple[dict[str, np.ndarray], np.ndarray]:
    """Load high-dimensional element embeddings and project them with a
    Johnson-Lindenstrauss random projection.

    Unlike PCA (which maximises variance retention), a JL projection
    approximately preserves *all pairwise distances* between element vectors,
    which is what matters for composition separability and nearest-neighbour
    retrieval.

    The projection matrix G is drawn once (fixed ``seed``) and cached so
    that repeated calls with the same parameters return identical results.

    Parameters
    ----------
    h5_path : Path, optional
        Path to the h5 file with element embeddings. If None, defaults to
        ``xtaldist/data/{descriptor}_embeddings.h5`` (package data).
    jl_dim : int
        Target dimension after random projection. Default is 50.
    descriptor : str
        Which descriptor set to use.
    seed : int
        Random seed for the projection matrix.
    sparse : bool
        If True, use the Achlioptas sparse projection (entries in
        {-1, 0, +1} with probabilities {1/6, 2/3, 1/6}) instead of
        Gaussian.  Faster and equally distance-preserving.
    return_projection : bool
        If True, also return the (D, jl_dim) projection matrix.

    Returns
    -------
    element_dict : dict[str, np.ndarray]
        Mapping from element symbol to a 1D numpy array of length ``jl_dim``.
    projection : np.ndarray, optional
        The (D, jl_dim) projection matrix, returned when
        ``return_projection`` is True.
    """
    emb_dict = _mattervial_h5(h5_path=h5_path, descriptor=descriptor)
    symbols = sorted(emb_dict.keys())
    E = np.stack([emb_dict[s] for s in symbols], axis=0)  # (89, D)
    D = E.shape[1]

    if jl_dim >= D:
        raise ValueError(
            f"jl_dim ({jl_dim}) must be < embedding dimension ({D})"
        )

    rng = np.random.default_rng(seed)
    if sparse:
        # Achlioptas sparse projection: entries in {-1, 0, +1}
        G = rng.choice([-1.0, 0.0, 1.0], size=(D, jl_dim),
                       p=[1/6, 2/3, 1/6])
        G *= np.sqrt(3.0 / jl_dim)
    else:
        G = rng.standard_normal((D, jl_dim)) / np.sqrt(jl_dim)

    projected = E @ G  # (89, jl_dim)
    element_dict = {s: projected[i] for i, s in enumerate(symbols)}

    if return_projection:
        return element_dict, G
    return element_dict


@lru_cache(maxsize=32)
def load_nmf_embeddings(
    h5_path: Optional[Path] = None,
    nmf_dim: int = 15,
    descriptor: str = "global_mean",
    return_nmf: bool = False,
) -> dict[str, np.ndarray] | Tuple[dict[str, np.ndarray], object]:
    """Load high-dimensional element embeddings and project them with NMF.

    Non-negative Matrix Factorization decomposes the shifted embedding matrix
    V (89, D) into W (89, k) x H (k, D) with all entries non-negative.
    Since count vectors are non-negative, NMF's additive parts-based
    representation can be more natural for composition recovery than PCA.

    The raw embeddings are shifted to be non-negative before factorization
    (subtract global minimum).  The shift is subtracted back after projection
    so that the returned vectors are centred similarly to the originals.

    Parameters
    ----------
    h5_path : Path, optional
        Path to the h5 file with element embeddings.
    nmf_dim : int
        Target dimension (number of NMF components).
    descriptor : str
        Which descriptor set to use.
    return_nmf : bool
        If True, also return the fitted NMF object.

    Returns
    -------
    element_dict : dict[str, np.ndarray]
        Mapping from element symbol to a 1D numpy array of length ``nmf_dim``.
    nmf : sklearn.decomposition.NMF, optional
        Only returned when ``return_nmf`` is True.
    """
    emb_dict = _mattervial_h5(h5_path=h5_path, descriptor=descriptor)
    symbols = sorted(emb_dict.keys())
    E = np.stack([emb_dict[s] for s in symbols], axis=0)  # (89, D)
    D = E.shape[1]

    if nmf_dim >= D:
        raise ValueError(
            f"nmf_dim ({nmf_dim}) must be < embedding dimension ({D})"
        )

    # Shift to non-negative (NMF requirement)
    shift = E.min()
    E_nonneg = E - shift  # all entries >= 0

    from sklearn.decomposition import NMF

    nmf = NMF(n_components=nmf_dim, init="nndsvda", solver="mu",
              random_state=42, max_iter=5000, tol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = nmf.fit_transform(E_nonneg)  # (89, nmf_dim)

    element_dict = {s: W[i] for i, s in enumerate(symbols)}

    if return_nmf:
        return element_dict, nmf
    return element_dict


@lru_cache(maxsize=32)
def load_pca_embeddings(
    h5_path: Optional[Path] = None,
    pca_dim: int = 15,
    descriptor: str = "global_mean",
    return_pca: bool = False,
) -> dict[str, np.ndarray] | Tuple[dict[str, np.ndarray], object]:
    """Load high-dimensional element embeddings and project them with PCA.

    This is a PCA adapter for the MatterVial-style element embeddings stored in
    the package data directory. It mirrors the behaviour of ``load_element_embeddings`` in
    xtaldist_inv but lives in the XTALDIST package so it can be reused by all
    callers (including xtaldist_inv).

    Parameters
    ----------
    h5_path : Path, optional
        Path to the h5 file with element embeddings. If None, defaults to
        ``xtaldist/data/{descriptor}_embeddings.h5`` (package data).
    pca_dim : int
        Target dimension after PCA reduction. Default is 15.
    descriptor : str
        Which descriptor set to use: ``global_mean``, ``global_std``,
        ``hull_mean`` or ``hull_std``. Only used when ``h5_path`` is None.
    return_pca : bool
        If True, also return the fitted PCA object for later use.

    Returns
    -------
    element_dict : dict[str, np.ndarray]
        Mapping from element symbol to a 1D numpy array of length ``pca_dim``.
    pca : sklearn.decomposition.PCA, optional
        Only returned when ``return_pca`` is True.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "MatterVial PCA embeddings require h5py. "
            "Install with: pip install h5py"
        ) from exc

    if h5_path is None:
        h5_path = _DATA / f"{descriptor}_embeddings.h5"

    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"Embedding file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        elements = [e.decode("utf-8") for e in f["metadata"]["elements"][:]]
        embeddings_matrix = np.array([f["elements"][elem][:] for elem in elements])

    from sklearn.decomposition import PCA

    if embeddings_matrix.shape[1] < pca_dim:
        raise ValueError(
            f"pca_dim ({pca_dim}) exceeds embedding dimension ({embeddings_matrix.shape[1]})"
        )

    pca = PCA(n_components=pca_dim, random_state=42)
    reduced_embeddings = pca.fit_transform(embeddings_matrix)

    element_dict = {elem: reduced_embeddings[i] for i, elem in enumerate(elements)}

    if return_pca:
        return element_dict, pca
    return element_dict


@lru_cache(maxsize=1)
def _mattervial_h5(
    h5_path: Optional[Path] = None,
    descriptor: str = "global_mean",
) -> dict[str, np.ndarray]:
    """Load full MatterVial embeddings from an h5 file without PCA.

    Parameters
    ----------
    h5_path : Path, optional
        Path to the h5 file with element embeddings. If None, defaults to
        ``xtaldist/data/{descriptor}_embeddings.h5`` (package data).
    descriptor : str
        Which descriptor set to use: ``global_mean``, ``global_std``,
        ``hull_mean`` or ``hull_std``. Only used when ``h5_path`` is None.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("MatterVial h5 embeddings require h5py.") from exc

    if h5_path is None:
        h5_path = _DATA / f"{descriptor}_embeddings.h5"

    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"Embedding file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        elements = [e.decode("utf-8") for e in f["metadata"]["elements"][:]]
        embeddings_matrix = np.array([f["elements"][elem][:] for elem in elements])

    return {elem: embeddings_matrix[i] for i, elem in enumerate(elements)}


GM_UNDETERMINED = ("Kr", "Xe")
_GM_ROUTES = {"net": "structural_network", "comp": "composition"}


@lru_cache(maxsize=32)
def load_gm_element_space(route: str = "net", dim: int = 8,
                          centre: bool = False) -> dict[str, np.ndarray]:
    """Learned element spaces of Rignanese (Materials Cloud, doi:10.24435/materialscloud:jg-04,
    CC BY 4.0), copied to ``data/gm_element_spaces/``.

    Parameters
    ----------
    route : str
        ``"net"`` for the orthonormal matrix U learned with the per-atom network on PBE
        formation energy (N = 10^5, seed 0), ``"comp"`` for the vectors Z of the degree-3
        composition model.
    dim : int
        Number of columns (a file ``86el_Nel{dim}.csv`` must exist for the route).
    centre : bool
        If True, subtract the mean over the 84 well-determined elements (all except Kr and Xe).

    The rows are returned as delivered otherwise. The dictionary holds exactly the 86 archive
    elements (Z = 1-94 without He, Ne, Ar, Po, At, Rn, Fr, Ra), so any other symbol raises
    KeyError downstream.
    """
    import csv

    path = _DATA / "gm_element_spaces" / _GM_ROUTES[route] / f"86el_Nel{dim}.csv"
    with open(path) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    cols = [i for i, c in enumerate(header) if c[0] in "uz" and c[1:].isdigit()]
    out = {r[0]: np.array([float(r[i]) for i in cols], dtype=np.float64) for r in rows[1:]}
    if centre:
        mean = np.mean([v for s, v in out.items() if s not in GM_UNDETERMINED], axis=0)
        out = {s: v - mean for s, v in out.items()}
    return out


@lru_cache(maxsize=1)
def _pettifor() -> dict[str, np.ndarray]:
    with open(_DATA / "mod_petti.json") as f:
        raw: dict[str, float] = json.load(f)
    # Exclude isotope labels that are not chemical element symbols
    valid = {k: v for k, v in raw.items() if k not in ("D", "T")}
    max_val = float(max(valid.values()))
    return {sym: np.array([val / max_val], dtype=np.float64) for sym, val in valid.items()}


@lru_cache(maxsize=1)
def _substitution() -> dict[str, np.ndarray]:
    from ase.atom import Atom

    dat = np.loadtxt(_DATA / "substitution.dat")[1:99, 1:99]
    counts = np.loadtxt(_DATA / "substitution.dat.element_count")[1:99]

    # Restore diagonal (self-substitution counts were separated)
    dat += counts * np.eye(dat.shape[0])

    # L2-normalise rows
    norms = np.linalg.norm(dat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    dat /= norms

    # Compensate for ICSD off-diagonal underestimation
    dat = dat**0.5
    norms = np.linalg.norm(dat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    dat /= norms

    # Elements in rows are ordered by atomic number 1..98
    return {Atom(i).symbol: dat[i - 1] for i in range(1, 99)}


@lru_cache(maxsize=8)
def _substitution_pca(
    pca_dim: int = 15, return_pca: bool = False
) -> dict[str, np.ndarray] | Tuple[dict[str, np.ndarray], object]:
    """PCA-reduced ICSD substitution embeddings.

    The raw substitution vectors are 98-dimensional. This helper stacks them,
    fits a PCA reducer to the requested dimension, and returns the reduced
    element dictionary. The result is deterministic for a given ``pca_dim``.

    Parameters
    ----------
    pca_dim : int
        Target dimension after PCA reduction.
    return_pca : bool
        If True, also return the fitted PCA object.
    """
    raw = _substitution()
    symbols = sorted(raw.keys())
    embeddings_matrix = np.stack([raw[s] for s in symbols], axis=0)

    if embeddings_matrix.shape[1] < pca_dim:
        raise ValueError(
            f"pca_dim ({pca_dim}) exceeds substitution embedding dimension "
            f"({embeddings_matrix.shape[1]})"
        )

    from sklearn.decomposition import PCA

    pca = PCA(n_components=pca_dim, random_state=42)
    reduced_embeddings = pca.fit_transform(embeddings_matrix)
    element_dict = {s: reduced_embeddings[i] for i, s in enumerate(symbols)}
    if return_pca:
        return element_dict, pca
    return element_dict


@lru_cache(maxsize=8)
def _substitution_nmf(
    nmf_dim: int = 15,
    return_nmf: bool = False,
) -> dict[str, np.ndarray] | Tuple[dict[str, np.ndarray], object]:
    """NMF projection of ICSD substitution embeddings.

    The substitution vectors are already non-negative (co-occurrence counts,
    L2-normalised), so no shift is needed.

    Parameters
    ----------
    nmf_dim : int
        Target dimension (number of NMF components).
    return_nmf : bool
        If True, also return the fitted NMF object.
    """
    raw = _substitution()
    symbols = sorted(raw.keys())
    E = np.stack([raw[s] for s in symbols], axis=0)  # (98, 98)
    D = E.shape[1]

    if nmf_dim >= D:
        raise ValueError(
            f"nmf_dim ({nmf_dim}) must be < substitution dimension ({D})"
        )

    from sklearn.decomposition import NMF

    nmf = NMF(n_components=nmf_dim, init="nndsvda", random_state=42,
              max_iter=5000, tol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = nmf.fit_transform(E)  # (98, nmf_dim)

    element_dict = {s: W[i] for i, s in enumerate(symbols)}

    if return_nmf:
        return element_dict, nmf
    return element_dict


@lru_cache(maxsize=8)
def _substitution_jl(
    jl_dim: int = 50,
    seed: int = 42,
    sparse: bool = False,
    return_projection: bool = False,
) -> dict[str, np.ndarray] | Tuple[dict[str, np.ndarray], np.ndarray]:
    """JL random projection of ICSD substitution embeddings.

    Same Johnson-Lindenstrauss projection as ``load_jl_embeddings`` but
    applied to the 98-dimensional substitution co-occurrence vectors.

    Parameters
    ----------
    jl_dim : int
        Target dimension after random projection.
    seed : int
        Random seed for the projection matrix.
    sparse : bool
        If True, use Achlioptas sparse projection.
    return_projection : bool
        If True, also return the (D, jl_dim) projection matrix.
    """
    raw = _substitution()
    symbols = sorted(raw.keys())
    E = np.stack([raw[s] for s in symbols], axis=0)  # (98, 98)
    D = E.shape[1]

    if jl_dim >= D:
        raise ValueError(
            f"jl_dim ({jl_dim}) must be < substitution dimension ({D})"
        )

    rng = np.random.default_rng(seed)
    if sparse:
        G = rng.choice([-1.0, 0.0, 1.0], size=(D, jl_dim),
                       p=[1/6, 2/3, 1/6])
        G *= np.sqrt(3.0 / jl_dim)
    else:
        G = rng.standard_normal((D, jl_dim)) / np.sqrt(jl_dim)

    projected = E @ G
    element_dict = {s: projected[i] for i, s in enumerate(symbols)}

    if return_projection:
        return element_dict, G
    return element_dict


def _mattervial(descriptor: str = "l-MM_v1") -> dict[str, np.ndarray]:
    """
    Extract per-element embeddings from a pretrained MEGNet model via MatterVial.
    Requires `pip install mattervial`.

    The embedding of each element is taken from a single-atom structure so that
    the result is purely elemental (no structural context). This is an approximation:
    MatterVial models are trained on full structures and the single-atom latent vector
    carries limited chemical information on its own. Prefer SUBSTITUTION for most uses.
    """
    try:
        from mattervial import DescriptorMEGNetFeaturizer
    except ImportError as exc:
        raise ImportError("MatterVial embedding requires `pip install mattervial`") from exc

    from pymatgen.core import Structure, Lattice
    import pandas as pd

    featurizer = DescriptorMEGNetFeaturizer(base_descriptor=descriptor)

    # Build a minimal cubic structure for each element (a=5Å, one atom)
    symbols = [
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu",
    ]
    lattice = Lattice.cubic(5.0)
    structures = pd.Series(
        [Structure(lattice, [sym], [[0, 0, 0]]) for sym in symbols]
    )
    features = featurizer.get_features(structures)
    return {sym: features[i] for i, sym in enumerate(symbols)}
