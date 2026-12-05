"""
XTALDIST Evaluation Module

Utilities for evaluating embedding quality and computing distance matrices.

Optional dependencies (install with `pip install xtaldist[evaluation]`):
    - matplotlib: For plotting
    - seaborn: For statistical visualization
    - h5py: For HDF5 file handling
    - umap-learn: For dimensionality reduction visualization

Usage:
    from xtaldist.evaluation import distance_utils, local_metrics
    # Or import specific functions:
    from xtaldist.evaluation.distance_utils import compute_xtaldist_distance_matrix
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

# Core utilities (always available)
from . import distance_utils
from . import local_metrics

# Optional utilities (require additional dependencies)
_umap_utils = None
_umap_available = False

def _get_umap_utils():
    """Lazy loader for umap_utils - imports only when needed."""
    global _umap_utils, _umap_available
    if _umap_utils is None and not _umap_available:
        try:
            from . import umap_utils
            _umap_utils = umap_utils
            _umap_available = True
        except ImportError as e:
            logger.warning(
                "umap_utils requires optional dependencies. "
                "Install with: pip install xtaldist[evaluation] "
                f"(missing: {e.name})"
            )
            _umap_available = False
    return _umap_utils

# Expose modules
__all__ = [
    "distance_utils",
    "local_metrics",
    "umap_utils",
]

# Property for lazy loading umap_utils
class _LazyUmapUtils:
    """Lazy wrapper for umap_utils module."""
    
    def __getattr__(self, name: str):
        mod = _get_umap_utils()
        if mod is None:
            raise ImportError(
                "umap_utils requires optional dependencies. "
                "Install with: pip install xtaldist[evaluation]"
            )
        return getattr(mod, name)
    
    def __dir__(self):
        mod = _get_umap_utils()
        if mod is None:
            return []
        return dir(mod)

umap_utils = _LazyUmapUtils()

# Convenience imports for commonly used functions
try:
    from .distance_utils import (
        compute_xtaldist_distance_matrix,
        compute_xtaldist_dynamic_distance_matrix,
        compute_chamfer_distance_matrix,
        compute_euclidean_distance_matrix,
    )
    __all__.extend([
        "compute_xtaldist_distance_matrix",
        "compute_xtaldist_dynamic_distance_matrix",
        "compute_chamfer_distance_matrix",
        "compute_euclidean_distance_matrix",
    ])
except ImportError as e:
    logger.debug(f"Could not import distance_utils functions: {e}")

try:
    from .local_metrics import (
        knn_regression_error,
        neighborhood_variance,
        hubness_skewness,
        cluster_purity,
        morans_i,
        global_monotonicity,
    )
    __all__.extend([
        "knn_regression_error",
        "neighborhood_variance",
        "hubness_skewness",
        "cluster_purity",
        "morans_i",
        "global_monotonicity",
    ])
except ImportError as e:
    logger.debug(f"Could not import local_metrics functions: {e}")


def check_evaluation_deps() -> dict[str, bool]:
    """Check which evaluation dependencies are available.
    
    Returns:
        Dictionary mapping dependency name to availability status.
    """
    deps = {
        "matplotlib": False,
        "seaborn": False,
        "h5py": False,
        "umap-learn": False,
    }
    
    for dep in deps:
        try:
            __import__(dep.replace("-", "_"))
            deps[dep] = True
        except ImportError:
            pass
    
    return deps
