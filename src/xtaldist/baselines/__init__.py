"""XTALDIST Baselines Module

Baseline descriptor representations for comparison with XTALDIST.

Available baselines:
    SOAP (6 variants): soap, soap_geo, soap_mu1nu1, soap_mu2,
                       soap_mu2_z, soap_crossover
    Coulomb Matrix:    coulomb_matrix, coulomb_matrix_sorted
    XRD pattern:       xrd_pattern
    Geometric AMD:     geometric_amd
    Random null:       random
    Learned:           roost_mpgap, roost_oqmd, orb

Optional dependencies (install with ``pip install xtaldist[baselines]``):
    - dscribe: SOAP and Coulomb Matrix
    - mattervial: Roost
    - orb-models, torch: ORB

Usage:
    from xtaldist.baselines import get_baseline
    rep = get_baseline("soap", k=40)
    blocks = rep.blocks(structure)  # {"soap": array, "total": array}

    # Batch mode:
    from xtaldist.baselines.soap import compute_soap_average_features
    features = compute_soap_average_features(structures)
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Registry: name -> (module_path, class_name, default_kwargs)
_REGISTRY: dict[str, tuple[str, str, dict[str, Any]]] = {
    "soap": (
        "xtaldist.baselines.soap", "SoapRep",
        {"chemistry": True, "compression": "off"},
    ),
    "soap_geo": (
        "xtaldist.baselines.soap", "SoapRep",
        {"chemistry": False, "compression": "off"},
    ),
    "soap_mu1nu1": (
        "xtaldist.baselines.soap", "SoapRep",
        {"chemistry": True, "compression": "mu1nu1"},
    ),
    "soap_mu2": (
        "xtaldist.baselines.soap", "SoapRep",
        {"chemistry": True, "compression": "mu2"},
    ),
    "soap_mu2_z": (
        "xtaldist.baselines.soap", "SoapRep",
        {"chemistry": True, "compression": "mu2_z"},
    ),
    "soap_crossover": (
        "xtaldist.baselines.soap", "SoapRep",
        {"chemistry": True, "compression": "crossover"},
    ),
    "coulomb_matrix": (
        "xtaldist.baselines.coulomb", "CoulombMatrixRep",
        {"permutation": "eigenspectrum"},
    ),
    "coulomb_matrix_sorted": (
        "xtaldist.baselines.coulomb", "CoulombMatrixRep",
        {"permutation": "sorted_l2"},
    ),
    "xrd_pattern": (
        "xtaldist.baselines.xrd", "XrdRep",
        {},
    ),
    "geometric_amd": (
        "xtaldist.baselines.geometric", "GeometricAmdRep",
        {},
    ),
    "random": (
        "xtaldist.baselines.random_null", "RandomNullRep",
        {},
    ),
    "roost_mpgap": (
        "xtaldist.baselines.learned", "RoostRep",
        {"model_type": "mpgap"},
    ),
    "roost_oqmd": (
        "xtaldist.baselines.learned", "RoostRep",
        {"model_type": "oqmd_eform"},
    ),
    "orb": (
        "xtaldist.baselines.learned", "OrbRep",
        {},
    ),
}

BASELINE_NAMES = list(_REGISTRY)

_CACHE: dict[tuple, Any] = {}


def get_baseline(name: str, **kwargs) -> Any:
    """Lazy factory for baseline representations.

    Imports the submodule only when the baseline is requested.
    Raises ImportError with a helpful message if the optional dependency
    is missing.

    Args:
        name: Baseline name (see ``BASELINE_NAMES``).
        **kwargs: Passed to the baseline constructor.  Default kwargs
            from the registry are merged with user-provided kwargs
            (user kwargs take precedence).

    Returns:
        A ``BaseBaselineRep`` instance (cached per unique (name, kwargs)).
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown baseline '{name}'. Choices: {BASELINE_NAMES}"
        )

    module_path, class_name, default_kwargs = _REGISTRY[name]
    merged = {**default_kwargs, **kwargs}
    key = (name, frozenset(sorted(merged.items())))
    if key not in _CACHE:
        import importlib

        try:
            module = importlib.import_module(module_path)
        except ImportError as e:
            raise ImportError(
                f"Baseline '{name}' requires optional dependencies. "
                f"Install with: pip install xtaldist[baselines] "
                f"(missing: {e.name})"
            ) from e

        cls = getattr(module, class_name)
        _CACHE[key] = cls(**merged)
    return _CACHE[key]


def compute_features(name: str, structures, **kwargs) -> "np.ndarray":
    """Batch convenience: get_baseline(name, **kwargs).compute_features(structures)."""
    return get_baseline(name, **kwargs).compute_features(structures)


__all__ = [
    "get_baseline",
    "compute_features",
    "BASELINE_NAMES",
    "BaseBaselineRep",
]
