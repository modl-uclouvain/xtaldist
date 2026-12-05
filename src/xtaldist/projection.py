"""
Low-dimensional projection of crystal structures via their AMD distance matrix.

Two entry points:

  project(structures, ...)
      Computes AMD vectors internally, then projects.  One-stop call.

  project_from_matrix(D, amds, ...)
      Works from a precomputed distance matrix (and optionally AMD vectors).
      Use this when you already have D from distance_matrix().

Methods
-------
mds   SMACOF MDS on the distance matrix.  Minimises stress directly without
      assuming the distances are Euclidean — the right choice for L∞ AMD.
pca   PCA on the AMD vectors.  Fast and axis-aligned, but ignores the
      non-Euclidean nature of the metric.
tsne  t-SNE on the distance matrix.  Good for cluster visualisation on larger
      sets (n ≳ 30); less meaningful for very small sets.
umap  UMAP on the distance matrix.  Requires `pip install umap-learn`.
      Best for large sets (n ≳ 50) where global structure matters.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymatgen.core import Structure

from .amd import compute_amd
from .augmented import build_augmented
from .core import distance_matrix
from .embeddings import Embedding, load_embeddings
from .fusion import (
    FusionMode,
    compute_amd_cross_term,
    compute_amd_late_fusion,
    compute_amd_matrix_fingerprint,
)
from .io import standardize, structure_site_embeddings

_METHODS = ("mds", "pca", "tsne", "umap")


def _build_pca_features(
    structures: list[Structure],
    *,
    embedding: Embedding,
    w_chem: float,
    k: int,
    standardize_cells: bool,
    fusion_mode: FusionMode,
    alpha: float,
) -> np.ndarray:
    """
    Build a 2-D feature matrix (n, n_features) suitable for PCA.

    Each fusion mode produces a different per-structure representation; we
    flatten them to 1-D so that ``StandardScaler``/``PCA`` accept them.

    Note: for MATRIX_FINGERPRINT the columns of the per-structure matrix are
    pre-scaled inside ``compute_amd_matrix_fingerprint`` according to ``w_chem``;
    flattening preserves that scaling, so PCA on the flattened vectors is
    consistent with the Frobenius distance used everywhere else.
    """
    emb_dict = load_embeddings(embedding)
    structs = [standardize(s) if standardize_cells else s for s in structures]

    features: list[np.ndarray] = []
    for s in structs:
        site_emb = structure_site_embeddings(s, emb_dict)

        if fusion_mode == FusionMode.EARLY_FUSION:
            aug = build_augmented(s.cart_coords, site_emb, w_chem)
            feat = compute_amd(s, aug, k, w_chem=w_chem)
        elif fusion_mode == FusionMode.LATE_FUSION:
            geom, chem = compute_amd_late_fusion(s, site_emb, w_chem, k)
            # Match the late-fusion distance: ‖((1-w)·Δgeom, w·Δchem)‖_∞
            # By scaling each component, plain Euclidean PCA respects w_chem.
            feat = np.concatenate([(1.0 - w_chem) * geom, w_chem * chem])
        elif fusion_mode == FusionMode.CROSS_TERM:
            feat = compute_amd_cross_term(s, site_emb, alpha, k)
        elif fusion_mode == FusionMode.MATRIX_FINGERPRINT:
            mat = compute_amd_matrix_fingerprint(s, site_emb, k, w_chem=w_chem)
            feat = mat.ravel()
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")
        features.append(feat)

    return np.stack(features)


def _is_prescaled(fusion_mode: FusionMode) -> bool:
    """
    Return True when the per-structure feature vector is already balanced by
    ``w_chem`` (Late Fusion, Matrix Fingerprint).  In that case PCA must NOT
    apply ``StandardScaler``, which would equalise per-column variances and
    silently undo the weighting.
    """
    return fusion_mode in (FusionMode.LATE_FUSION, FusionMode.MATRIX_FINGERPRINT)


def project(
    structures: list[Structure],
    *,
    n_components: int = 2,
    method: str = "mds",
    embedding: Embedding = Embedding.SUBSTITUTION,
    w_chem: float = 0.5,
    k: int = 100,
    standardize_cells: bool = True,
    fusion_mode: FusionMode = FusionMode.EARLY_FUSION,
    alpha: float = 1.0,
    matrix_distance: str = "frobenius",
    random_state: int = 42,
    **method_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Project a list of structures into a low-dimensional space.

    Parameters
    ----------
    structures       : list of pymatgen Structure objects
    n_components     : target dimensionality (2 or 3)
    method           : "mds" | "pca" | "tsne" | "umap"
    embedding        : elemental embedding to use
    w_chem           : chemical weight ∈ [0, 1]; 0 → pure spatial, 1 → pure chemical
    k                : number of AMD neighbours
    standardize_cells: reduce to primitive standard cell before computing AMD
    fusion_mode      : FusionMode enum (default: EARLY_FUSION)
    alpha            : interaction strength for CROSS_TERM mode
    matrix_distance  : metric for MATRIX_FINGERPRINT mode (only "frobenius")
    random_state     : seed for stochastic methods (mds, tsne, umap)
    **method_kwargs  : passed through to the underlying sklearn / umap call

    Returns
    -------
    coords : (n, n_components) projected coordinates
    D      : (n, n) pairwise distance matrix (consistent with ``fusion_mode``)
    amds   : (n, n_features) flattened representations — only filled when
             ``method='pca'``, otherwise ``None``
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")

    # Single source of truth — distances always go through core.distance_matrix
    D = distance_matrix(
        structures,
        embedding=embedding,
        w_chem=w_chem,
        k=k,
        standardize_cells=standardize_cells,
        fusion_mode=fusion_mode,
        alpha=alpha,
        matrix_distance=matrix_distance,
    )

    # PCA needs explicit (and 2-D) feature vectors; build them only when needed
    amds: np.ndarray | None = None
    if method == "pca":
        amds = _build_pca_features(
            structures,
            embedding=embedding,
            w_chem=w_chem,
            k=k,
            standardize_cells=standardize_cells,
            fusion_mode=fusion_mode,
            alpha=alpha,
        )

    coords = project_from_matrix(
        D, amds,
        n_components=n_components,
        method=method,
        random_state=random_state,
        pre_scaled=_is_prescaled(fusion_mode),
        **method_kwargs,
    )
    return coords, D, amds


def project_from_matrix(
    D: np.ndarray,
    amds: np.ndarray | None = None,
    *,
    n_components: int = 2,
    method: str = "mds",
    random_state: int = 42,
    pre_scaled: bool = False,
    **method_kwargs: Any,
) -> np.ndarray:
    """
    Project a precomputed distance matrix into a low-dimensional space.

    Parameters
    ----------
    D            : (n, n) symmetric distance matrix
    amds         : (n, k) AMD vectors — required only for method="pca"
    n_components : target dimensionality (2 or 3)
    method       : "mds" | "pca" | "tsne" | "umap"
    random_state : seed for stochastic methods
    **method_kwargs : passed to the underlying estimator

    Returns
    -------
    coords : (n, n_components) array of projected coordinates
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")

    if method == "mds":
        return _mds(D, n_components, random_state, **method_kwargs)
    if method == "pca":
        if amds is None:
            raise ValueError("method='pca' requires the amds array")
        return _pca(amds, n_components, pre_scaled=pre_scaled, **method_kwargs)
    if method == "tsne":
        return _tsne(D, n_components, random_state, **method_kwargs)
    if method == "umap":
        return _umap(D, n_components, random_state, **method_kwargs)


def _mds(D: np.ndarray, n_components: int, random_state: int, **kw) -> np.ndarray:
    from sklearn.manifold import MDS
    from sklearn import __version__ as _skv
    from packaging.version import Version

    # sklearn ≥ 1.10 renames dissimilarity → metric; init default changed too
    if Version(_skv) >= Version("1.10"):
        dissimilarity_key = "metric"
    else:
        dissimilarity_key = "dissimilarity"

    defaults = dict(max_iter=1000, n_init=4, normalized_stress="auto")
    defaults.update(kw)
    mds = MDS(
        n_components=n_components,
        random_state=random_state,
        **{dissimilarity_key: "precomputed"},
        **defaults,
    )
    return mds.fit_transform(D)


def _pca(amds: np.ndarray, n_components: int, *, pre_scaled: bool = False, **kw) -> np.ndarray:
    """
    Run PCA on a 2-D feature matrix.

    Parameters
    ----------
    amds        : (n, n_features) feature array
    pre_scaled  : if True, the columns are already balanced by ``w_chem``
                  (Late Fusion / Matrix Fingerprint).  ``StandardScaler`` is
                  skipped because it would equalise per-column variances and
                  silently undo the weighting.  For Early Fusion / Cross-Term
                  the AMD shells naturally span very different scales, so
                  standardisation is still applied.
    """
    from sklearn.decomposition import PCA

    if pre_scaled:
        X = amds
    else:
        from sklearn.preprocessing import StandardScaler
        X = StandardScaler().fit_transform(amds)
    return PCA(n_components=n_components, **kw).fit_transform(X)


def _tsne(D: np.ndarray, n_components: int, random_state: int, **kw) -> np.ndarray:
    from sklearn.manifold import TSNE

    # t-SNE perplexity must be < n; use a safe default
    n = D.shape[0]
    defaults = dict(perplexity=min(5, n - 1), max_iter=1000)
    defaults.update(kw)
    tsne = TSNE(
        n_components=n_components,
        metric="precomputed",
        random_state=random_state,
        **defaults,
    )
    return tsne.fit_transform(D)


def _umap(D: np.ndarray, n_components: int, random_state: int, **kw) -> np.ndarray:
    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "method='umap' requires umap-learn: pip install umap-learn"
        ) from exc

    defaults = dict(n_neighbors=min(15, D.shape[0] - 1), min_dist=0.1)
    defaults.update(kw)
    reducer = umap.UMAP(
        n_components=n_components,
        metric="precomputed",
        random_state=random_state,
        **defaults,
    )
    return reducer.fit_transform(D)
