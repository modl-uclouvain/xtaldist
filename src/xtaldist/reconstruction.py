"""
Reconstruction (inversion) pipeline.

Given a reciprocal-space fingerprint (d_hkl, phi_hkl, and the structure-factor
magnitudes), rebuild the 3D atomic coordinates and chemical identities of a
crystal structure.

Three phases:

  Phase 1 — Lattice box
      Map the (h,k,l) ↔ d_hkl relation back to the metric tensor G via least
      squares, extract the cell parameters (a,b,c,α,β,γ), and build a Cartesian
      lattice in a standard orientation (a ∥ x) to remove rotational ambiguity.

  Phase 2 — Electron density
      Place the complex structure factors F_hkl = |F| · exp(iφ) on a 3D
      reciprocal grid and Fourier-transform to a real-space electron-density map.

  Phase 3 — Coordinates & chemistry
      Peak-find the density to locate atoms; the integrated peak intensity is
      proportional to the electron count Z, which is rounded to the nearest
      integer and mapped to an element.
"""

from __future__ import annotations

import numpy as np
from pymatgen.core import Element, Lattice, Structure
from scipy.ndimage import maximum_filter

from .reciprocal import ReciprocalFingerprint


# ── Phase 1: lattice box ──────────────────────────────────────────────────────

def metric_tensor_from_dhkl(hkl: np.ndarray, d_hkl: np.ndarray) -> np.ndarray:
    """
    Recover the real-space metric tensor G from the (h,k,l) ↔ d_hkl relation.

    Each plane obeys the quadratic form
        1/d² = (h k l) · G⁻¹ · (h k l)ᵀ
             = g11·h² + g22·k² + g33·l² + 2 g12·hk + 2 g13·hl + 2 g23·kl,
    where g_ij are the six independent entries of G⁻¹.  Stacking all planes
    gives an over-determined linear system solved by least squares; inverting
    the recovered G⁻¹ yields G.

    Parameters
    ----------
    hkl   : (N, 3) integer Miller indices
    d_hkl : (N,) interplanar spacings

    Returns
    -------
    G : (3, 3) real-space metric tensor
    """
    h = hkl[:, 0].astype(np.float64)
    k = hkl[:, 1].astype(np.float64)
    l = hkl[:, 2].astype(np.float64)

    # Design matrix for [g11, g22, g33, g12, g13, g23]
    A = np.column_stack([h * h, k * k, l * l, 2 * h * k, 2 * h * l, 2 * k * l])
    rhs = 1.0 / np.asarray(d_hkl, dtype=np.float64) ** 2

    coeffs, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    g11, g22, g33, g12, g13, g23 = coeffs
    G_inv = np.array([
        [g11, g12, g13],
        [g12, g22, g23],
        [g13, g23, g33],
    ])
    return np.linalg.inv(G_inv)


def lattice_from_metric_tensor(G: np.ndarray) -> Lattice:
    """
    Build a pymatgen Lattice (standard orientation, a ∥ x) from a metric tensor.

    Cell parameters follow from
        a = √G₁₁, b = √G₂₂, c = √G₃₃,
        cos α = G₂₃/(b c), cos β = G₁₃/(a c), cos γ = G₁₂/(a b).
    """
    if np.any(np.diag(G) <= 0):
        raise ValueError(
            "Recovered metric tensor has non-positive diagonals. "
            "This usually means d_min is too large to provide enough reflections."
        )
    a = float(np.sqrt(G[0, 0]))
    b = float(np.sqrt(G[1, 1]))
    c = float(np.sqrt(G[2, 2]))
    alpha = float(np.degrees(np.arccos(np.clip(G[1, 2] / (b * c), -1.0, 1.0))))
    beta = float(np.degrees(np.arccos(np.clip(G[0, 2] / (a * c), -1.0, 1.0))))
    gamma = float(np.degrees(np.arccos(np.clip(G[0, 1] / (a * b), -1.0, 1.0))))
    return Lattice.from_parameters(a, b, c, alpha, beta, gamma)


# ── Phase 2: electron density ─────────────────────────────────────────────────

def _round_up_multiple(n: int, base: int = 4) -> int:
    """Smallest multiple of ``base`` that is >= n."""
    return int(np.ceil(n / base) * base)


def _grid_shape(hkl: np.ndarray, oversample: int, min_grid: int) -> tuple[int, int, int]:
    """
    Per-axis FFT grid size large enough to hold all Miller indices.

    Sizes are rounded up to a multiple of 4 so that common special positions
    (coordinates at halves and quarters) fall exactly on grid points, giving
    sharp, well-localised density peaks rather than interpolated ones.
    """
    hmax = np.abs(hkl).max(axis=0)
    shape = []
    for hm in hmax:
        n = (2 * int(hm) + 1) * oversample
        n = max(n, min_grid)
        shape.append(_round_up_multiple(n, 4))
    return tuple(shape)


def reconstruct_density(
    fingerprint: ReciprocalFingerprint,
    *,
    oversample: int = 2,
    min_grid: int = 24,
    f000: float | None = None,
) -> np.ndarray:
    """
    Reconstruct a real-space electron-density map from the fingerprint.

    The complex structure factors F_hkl = |F|·exp(iφ) are placed on a 3D
    reciprocal grid at index (h mod N, k mod N, l mod N) and transformed with a
    forward FFT, which places density maxima exactly at the atomic fractional
    coordinates (peaks at x = r_j).

    Parameters
    ----------
    fingerprint : ReciprocalFingerprint (provides hkl, phi and |F|)
    oversample  : grid-density multiplier above the Nyquist bound (sharper peaks)
    min_grid    : minimum grid size per axis
    f000        : optional DC term (total electrons ΣZ). Only shifts the density
                  baseline uniformly; not required for peak finding.

    Returns
    -------
    rho : (Nx, Ny, Nz) real electron-density grid
    """
    hkl = fingerprint.hkl
    F = fingerprint.magnitude * np.exp(1j * fingerprint.phi)

    nx, ny, nz = _grid_shape(hkl, oversample, min_grid)
    grid = np.zeros((nx, ny, nz), dtype=np.complex128)

    h = hkl[:, 0] % nx
    k = hkl[:, 1] % ny
    l = hkl[:, 2] % nz
    grid[h, k, l] = F

    if f000 is not None:
        grid[0, 0, 0] = f000

    # Forward FFT places peaks at x = r_j (atomic fractional coordinates).
    rho = np.real(np.fft.fftn(grid))
    return rho


# ── Phase 3: coordinates & chemistry ──────────────────────────────────────────

def _min_image_frac(delta: np.ndarray) -> np.ndarray:
    """Wrap fractional displacements into [-0.5, 0.5) (periodic minimum image)."""
    return delta - np.round(delta)


def _cluster_peaks(
    frac_coords: np.ndarray,
    heights: np.ndarray,
    min_separation: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Greedily merge peaks closer than ``min_separation`` (fractional, PBC-aware).

    Peaks are processed in descending height; each surviving peak suppresses any
    lower neighbour within the separation radius. This collapses plateaus and
    Fourier ripples into a single representative maximum per atom.
    """
    order = np.argsort(-heights)
    kept_coords: list[np.ndarray] = []
    kept_heights: list[float] = []
    for i in order:
        fc = frac_coords[i]
        if any(
            np.linalg.norm(_min_image_frac(fc - kc)) < min_separation
            for kc in kept_coords
        ):
            continue
        kept_coords.append(fc)
        kept_heights.append(heights[i])
    return np.array(kept_coords), np.array(kept_heights)


def find_peaks(
    rho: np.ndarray,
    *,
    threshold: float = 0.2,
    footprint: int = 3,
    min_separation: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Locate local maxima of the density map (periodic boundaries).

    Parameters
    ----------
    rho            : (Nx, Ny, Nz) density grid
    threshold      : keep peaks with rho > threshold · rho.max()
    footprint      : size of the maximum_filter neighborhood
    min_separation : merge peaks closer than this fractional distance (PBC)

    Returns
    -------
    frac_coords : (P, 3) fractional coordinates of the peaks
    heights     : (P,) density value at each peak
    """
    local_max = maximum_filter(rho, size=footprint, mode="wrap")
    is_peak = (rho == local_max) & (rho > threshold * rho.max())
    idx = np.argwhere(is_peak)

    shape = np.array(rho.shape, dtype=np.float64)
    frac_coords = idx / shape
    heights = rho[is_peak]

    if min_separation > 0 and len(frac_coords) > 1:
        frac_coords, heights = _cluster_peaks(frac_coords, heights, min_separation)
    return frac_coords, heights


def _integrated_intensity(
    rho: np.ndarray,
    peak_idx: np.ndarray,
    window: int = 1,
) -> np.ndarray:
    """Sum the density in a small periodic window around each peak index."""
    nx, ny, nz = rho.shape
    intensities = np.empty(len(peak_idx))
    offs = range(-window, window + 1)
    for p, (i, j, kk) in enumerate(peak_idx):
        total = 0.0
        for di in offs:
            for dj in offs:
                for dk in offs:
                    total += rho[(i + di) % nx, (j + dj) % ny, (kk + dk) % nz]
        intensities[p] = total
    return intensities


def voronoi_electron_counts(
    rho_nodc: np.ndarray,
    peak_frac: np.ndarray,
    f000: float,
) -> np.ndarray:
    """
    Integrate the electron density over each atom's Voronoi basin.

    Every grid voxel is assigned to its nearest peak (periodic minimum image);
    the density is summed per basin and the (omitted) DC term is added back
    analytically. Because ``rho_nodc`` is the DC-free density, adding the
    constant baseline f000/N_voxels to every voxel restores the true electron
    density whose integral equals ΣZ. Per-basin sums therefore converge to the
    individual atomic numbers Z_j (electrons are conserved: Σ counts = f000).

    Parameters
    ----------
    rho_nodc  : (Nx, Ny, Nz) DC-free density grid (computed with f000=None)
    peak_frac : (P, 3) fractional coordinates of the located peaks
    f000      : total electron count ΣZ = F(0,0,0)

    Returns
    -------
    electrons : (P,) integrated electron count per peak (≈ Z_j)
    """
    nx, ny, nz = rho_nodc.shape
    n_vox = nx * ny * nz

    ii, jj, kk = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
    )
    coords = np.stack([ii / nx, jj / ny, kk / nz], axis=-1).reshape(-1, 3)  # (n_vox, 3)

    # Periodic minimum-image distance from each voxel to each peak.
    delta = coords[:, None, :] - peak_frac[None, :, :]
    delta -= np.round(delta)
    dist2 = np.einsum("vpd,vpd->vp", delta, delta)
    nearest = dist2.argmin(axis=1)  # (n_vox,)

    rho_flat = rho_nodc.reshape(-1)
    P = len(peak_frac)
    sums = np.zeros(P)
    counts = np.zeros(P)
    np.add.at(sums, nearest, rho_flat)
    np.add.at(counts, nearest, 1.0)

    # electrons_j = (Σ rho_nodc + f000 · |basin|) / N_voxels
    electrons = (sums + f000 * counts) / n_vox
    return electrons


def solve_atomic_numbers(
    hkl: np.ndarray,
    F_re: np.ndarray,
    F_im: np.ndarray,
    frac_coords: np.ndarray,
) -> np.ndarray:
    """
    Recover integer atomic numbers Z by solving the structure-factor equations.

    Once the atomic positions r_j are known (from the density peaks), the
    structure-factor relation is *linear* in the per-atom scattering factors:

        F_hkl = Σ_j Z_j · exp(2πi (h x_j + k y_j + l z_j)).

    Stacking all measured reflections gives an over-determined linear system
    M · Z = F with M[n, j] = exp(2πi hkl_n · r_j). Solving it by least squares
    (splitting real/imaginary parts to enforce real Z) inverts the forward model
    exactly — there is no Fourier-truncation leakage or basin-volume bias — and
    rounding yields the integer atomic numbers.

    Parameters
    ----------
    hkl         : (N, 3) Miller indices of the measured reflections
    F_re, F_im  : (N,) real / imaginary parts of the measured structure factors
    frac_coords : (P, 3) reconstructed atomic fractional coordinates

    Returns
    -------
    Z : (P,) integer atomic numbers (one per site, in frac_coords order)
    """
    from .inversion import _sf_matrix

    M = _sf_matrix(hkl, frac_coords)
    # Real system: [Re M; Im M] · Z = [Re F; Im F]  (Z constrained real)
    A = np.vstack([M.real, M.imag])
    b = np.concatenate([F_re, F_im])
    Z_float, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.rint(Z_float).astype(int)


def assign_atomic_numbers(intensities: np.ndarray) -> np.ndarray:
    """
    Map peak intensities (∝ electron count) to integer atomic numbers Z.

    Because the structure factors were built with f_j = Z_j, every peak
    intensity equals Z_j times a common (unknown) proportionality constant.
    We recover that constant by assuming the tallest peak corresponds to some
    integer Z and choosing the scale that makes *all* intensities closest to
    integers (minimum total rounding residual). This is element-agnostic and
    needs no prior knowledge of the chemistry.

    Returns
    -------
    Z : (P,) integer atomic numbers
    """
    intensities = np.asarray(intensities, dtype=np.float64)
    i_max = intensities.max()
    if i_max <= 0:
        raise ValueError("All peak intensities are non-positive; cannot assign Z")

    best_err = np.inf
    best_Z = None
    # The tallest peak maps to integer atomic number z_top ∈ [1, 100].
    for z_top in range(1, 101):
        scale = z_top / i_max
        Z_float = intensities * scale
        Z_round = np.round(Z_float)
        if np.any(Z_round < 1):
            continue
        err = float(np.sum((Z_float - Z_round) ** 2))
        if err < best_err:
            best_err = err
            best_Z = Z_round.astype(int)
    if best_Z is None:
        raise ValueError("Failed to fit integer atomic numbers to peak intensities")
    return best_Z


def reconstruct_structure(
    fingerprint: ReciprocalFingerprint,
    *,
    oversample: int = 2,
    min_grid: int = 24,
    threshold: float = 0.3,
    footprint: int = 3,
    min_separation: float = 0.15,
    window: int = 1,
    f000: float | None = None,
) -> Structure:
    """
    Full inversion pipeline: fingerprint → pymatgen Structure.

    Phase 1 recovers the lattice, Phase 2 the electron density, Phase 3 the
    atomic coordinates and chemistry.

    Parameters
    ----------
    fingerprint : ReciprocalFingerprint to invert
    oversample, min_grid : control the FFT density-grid resolution (Phase 2)
    threshold, footprint : peak-finding controls (Phase 3)
    window      : half-width of the integration box used only by the relative
                  peak-intensity fallback chemistry assignment
    f000        : optional total-electron DC term (unused for chemistry; kept
                  for callers that want an absolute-baseline density elsewhere)

    Returns
    -------
    Structure : reconstructed pymatgen Structure
    """
    # Phase 1 — lattice
    G = metric_tensor_from_dhkl(fingerprint.hkl, fingerprint.d_hkl)
    lattice = lattice_from_metric_tensor(G)

    # Phase 2 — DC-free density (clean local maxima for peak finding)
    rho = reconstruct_density(
        fingerprint, oversample=oversample, min_grid=min_grid, f000=None
    )

    # Phase 3 — coordinates
    frac_coords, _heights = find_peaks(
        rho, threshold=threshold, footprint=footprint, min_separation=min_separation
    )

    # Phase 3 — chemistry. With the positions fixed, the structure-factor
    # equations are linear in Z, so solve the over-determined system exactly.
    Z = solve_atomic_numbers(
        fingerprint.hkl, fingerprint.F_re, fingerprint.F_im, frac_coords
    )
    Z = np.clip(Z, 1, None)

    species = [Element.from_Z(int(z)) for z in Z]
    return Structure(lattice, species, frac_coords)
