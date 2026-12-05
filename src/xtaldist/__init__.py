from .core import calculate_distance, characteristic_length, distance_matrix
from .presets import R_CANONICAL, RConfig
from .embeddings import Embedding, load_embeddings, load_pca_embeddings
from .fusion import FusionMode
from .gaussian import DEFAULT_SIGMAS, compute_gaussian_block
from .inversion import Observables, compute_observables, reconstruct_phaseless
from .lattice import (
    d_hkl_spacings,
    lattice_amd,
    lattice_amd_primitive,
    primitive_lattice,
    recover_lattice,
    recover_lattice_from_rep,
    reciprocal_amd,
)
from .projection import project, project_from_matrix
from .reciprocal import (
    ReciprocalFingerprint,
    compute_dhkl,
    compute_fingerprint,
    compute_phihkl,
)
from .reconstruction import (
    reconstruct_density,
    reconstruct_structure,
    solve_atomic_numbers,
    voronoi_electron_counts,
)
from .representation import (
    CrystalRep,
    CrystalRepLateFusion,
    build_rep_from_amds,
    representation_vector,
    structure_to_rep,
    structure_to_rep_late_fusion,
    structure_to_rext,
)

__all__ = [
    "calculate_distance",
    "characteristic_length",
    "distance_matrix",
    "Embedding",
    "load_embeddings",
    "load_pca_embeddings",
    "FusionMode",
    "lattice_amd",
    "lattice_amd_primitive",
    "primitive_lattice",
    "reciprocal_amd",
    "d_hkl_spacings",
    "recover_lattice",
    "recover_lattice_from_rep",
    "project",
    "project_from_matrix",
    "ReciprocalFingerprint",
    "compute_dhkl",
    "compute_phihkl",
    "compute_fingerprint",
    "reconstruct_density",
    "reconstruct_structure",
    "solve_atomic_numbers",
    "voronoi_electron_counts",
    "Observables",
    "compute_observables",
    "reconstruct_phaseless",
    "CrystalRep",
    "CrystalRepLateFusion",
    "structure_to_rep",
    "structure_to_rep_late_fusion",
    "structure_to_rext",
    "representation_vector",
    "build_rep_from_amds",
    "compute_gaussian_block",
    "DEFAULT_SIGMAS",
]

# Lazy loading for evaluation module (requires optional dependencies)
_evaluation_module = None

def _get_evaluation():
    """Lazy loader for evaluation module."""
    global _evaluation_module
    if _evaluation_module is None:
        try:
            from . import evaluation as _eval
            _evaluation_module = _eval
        except ImportError:
            pass
    return _evaluation_module


class _LazyEvaluation:
    """Lazy wrapper for evaluation module."""
    
    def __getattr__(self, name: str):
        mod = _get_evaluation()
        if mod is None:
            raise ImportError(
                "The evaluation module requires optional dependencies. "
                "Install with: pip install xtaldist[evaluation]"
            )
        return getattr(mod, name)
    
    def __dir__(self):
        mod = _get_evaluation()
        if mod is None:
            return []
        return dir(mod)
    
    def __repr__(self):
        return "<module 'xtaldist.evaluation' (lazy-loaded)>"


# Expose evaluation module for: from xtaldist import evaluation
evaluation = _LazyEvaluation()
__all__.append("evaluation")


# Lazy loading for baselines module (requires optional dependencies)
_baselines_module = None

def _get_baselines():
    """Lazy loader for baselines module."""
    global _baselines_module
    if _baselines_module is None:
        try:
            from . import baselines as _bl
            _baselines_module = _bl
        except ImportError:
            pass
    return _baselines_module


class _LazyBaselines:
    """Lazy wrapper for baselines module."""

    def __getattr__(self, name: str):
        mod = _get_baselines()
        if mod is None:
            raise ImportError(
                "The baselines module requires optional dependencies. "
                "Install with: pip install xtaldist[baselines]"
            )
        return getattr(mod, name)

    def __dir__(self):
        mod = _get_baselines()
        if mod is None:
            return []
        return dir(mod)

    def __repr__(self):
        return "<module 'xtaldist.baselines' (lazy-loaded)>"


# Expose baselines module for: from xtaldist import baselines
baselines = _LazyBaselines()
__all__.append("baselines")
