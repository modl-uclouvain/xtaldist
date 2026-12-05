"""XRD-pattern baseline (pymatgen).

Simulates powder XRD patterns with pymatgen's XRDCalculator, resamples
each pattern's intensities onto a common 2-theta grid (Gaussian-broadened),
and returns fixed-size intensity vectors.

No extra dependencies beyond pymatgen and scipy (already in core deps).
"""

from __future__ import annotations

import logging

import numpy as np

from ._base import BaseBaselineRep

logger = logging.getLogger(__name__)

DEFAULT_TWO_THETA_RANGE = (5.0, 90.0)
DEFAULT_N_BINS = 900
DEFAULT_PEAK_WIDTH = 0.15


def _pattern_to_grid(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    grid: np.ndarray,
    peak_width: float,
) -> np.ndarray:
    """Gaussian-broaden discrete (2theta, intensity) peaks onto a fixed grid."""
    profile = np.zeros_like(grid)
    for t, i in zip(two_theta, intensity):
        profile += i * np.exp(-0.5 * ((grid - t) / peak_width) ** 2)
    norm = np.linalg.norm(profile)
    if norm > 0:
        profile /= norm
    return profile


class XrdRep(BaseBaselineRep):
    """XRD pattern profile baseline.

    Blocks returned:
        xrd   : Gaussian-broadened intensity profile on a fixed 2-theta grid
        total : same vector
    """

    name = "xrd_pattern"

    def __init__(
        self,
        k: int = 40,
        two_theta_range: tuple[float, float] = DEFAULT_TWO_THETA_RANGE,
        n_bins: int = DEFAULT_N_BINS,
        peak_width: float = DEFAULT_PEAK_WIDTH,
        wavelength: str = "CuKa",
        **_unused,
    ):
        self.k = k
        self.two_theta_range = two_theta_range
        self.n_bins = n_bins
        self.peak_width = peak_width
        self.wavelength = wavelength
        self._grid = np.linspace(
            two_theta_range[0], two_theta_range[1], n_bins
        )

    def blocks(self, structure) -> dict[str, np.ndarray]:
        from pymatgen.analysis.diffraction.xrd import XRDCalculator

        calc = XRDCalculator(wavelength=self.wavelength)
        try:
            pattern = calc.get_pattern(
                structure, two_theta_range=self.two_theta_range
            )
            profile = _pattern_to_grid(
                np.asarray(pattern.x),
                np.asarray(pattern.y),
                self._grid,
                self.peak_width,
            )
        except Exception as e:
            logger.debug(f"XRD failed for structure: {e}")
            profile = np.full(self.n_bins, np.nan, dtype=np.float64)

        return {"xrd": profile, "total": profile}


# ---------------------------------------------------------------------------
# Batch convenience functions (for KNN evaluation pipelines)
# ---------------------------------------------------------------------------

def compute_xrd_profiles(
    structures,
    two_theta_range: tuple[float, float] = DEFAULT_TWO_THETA_RANGE,
    n_bins: int = DEFAULT_N_BINS,
    peak_width: float = DEFAULT_PEAK_WIDTH,
    wavelength: str = "CuKa",
) -> np.ndarray:
    """Simulate and grid-resample XRD patterns for each structure.

    Returns:
        (n_structures, n_bins) array of L2-normalised, Gaussian-broadened
        intensity profiles. Rows for structures whose pattern computation
        failed are filled with NaN.
    """
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    calc = XRDCalculator(wavelength=wavelength)
    grid = np.linspace(two_theta_range[0], two_theta_range[1], n_bins)

    n = len(structures)
    profiles = np.full((n, n_bins), np.nan, dtype=np.float64)

    logger.info(
        f"Simulating XRD patterns for {n} structures "
        f"(2theta={two_theta_range}, n_bins={n_bins}, "
        f"peak_width={peak_width})..."
    )

    n_failed = 0
    for i, s in enumerate(structures):
        try:
            pattern = calc.get_pattern(s, two_theta_range=two_theta_range)
            profiles[i] = _pattern_to_grid(
                np.asarray(pattern.x),
                np.asarray(pattern.y),
                grid,
                peak_width,
            )
        except Exception as e:
            n_failed += 1
            logger.debug(f"XRD failed for structure {i}: {e}")

    if n_failed:
        logger.warning(
            f"XRD pattern simulation failed for {n_failed}/{n} structures "
            f"(rows left as NaN)"
        )

    return profiles


def compute_xrd_distance_matrix(
    structures,
    two_theta_range: tuple[float, float] = DEFAULT_TWO_THETA_RANGE,
    n_bins: int = DEFAULT_N_BINS,
    peak_width: float = DEFAULT_PEAK_WIDTH,
    metric: str = "cosine",
) -> np.ndarray:
    """Pairwise distance matrix between simulated XRD profiles."""
    from scipy.spatial.distance import pdist, squareform

    profiles = compute_xrd_profiles(
        structures, two_theta_range, n_bins, peak_width
    )
    valid_mask = ~np.isnan(profiles).any(axis=1)

    n = len(structures)
    dist_matrix = np.full((n, n), np.nan, dtype=np.float64)

    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) >= 2:
        sub_dist = squareform(pdist(profiles[valid_idx], metric=metric))
        dist_matrix[np.ix_(valid_idx, valid_idx)] = sub_dist

    return dist_matrix
