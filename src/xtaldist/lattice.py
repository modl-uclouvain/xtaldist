"""
Bare-lattice descriptors and spglib-free primitive-lattice recovery.

These are pure-numpy geometric utilities operating directly on a cell matrix
(rows are lattice vectors), independent of the augmented-space AMD machinery in
``amd`` / ``augmented``:

  * ``lattice_amd``            : the harmonic series d, 2d, 3d, ... of sorted
                                 lattice-vector lengths (AMD of a single-atom
                                 crystal in the given cell).
  * ``reciprocal_amd`` / ``d_hkl_*`` : the reciprocal-lattice dual and the
                                 lattice-plane spacings (XRD convention).
  * ``primitive_lattice``      : recover the primitive lattice of a (possibly
                                 super-) cell using only linear algebra and a
                                 well-conditioned coincidence tolerance -- no
                                 symmetry detection / spglib thresholds.
  * ``lattice_amd_primitive``  : supercell-safe lattice AMD (recover primitive
                                 cell first, then take its lattice AMD).
  * ``recover_lattice`` / ``recover_lattice_from_rep`` : recover a cell from the
                                 lattice AMD fingerprint.
"""

from __future__ import annotations

import itertools
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "lattice_amd",
    "reciprocal_cell",
    "reciprocal_amd",
    "d_hkl_from_reciprocal_amd",
    "d_hkl_spacings",
    "primitive_lattice",
    "lattice_amd_primitive",
    "reduce_to_primitive",
    "recover_lattice",
    "recover_lattice_from_rep",
    "InsufficientSpectrumError",
]


# ----------------------------------------------------------------------
# Bare-lattice AMD (harmonic series of lattice-vector lengths)
# ----------------------------------------------------------------------

def _shortest_lattice_lengths(cell: np.ndarray, k: int) -> np.ndarray:
    """Sorted lengths of the k shortest nonzero lattice vectors of ``cell``.

    Expands integer image shells until the k-th length is stable between two
    consecutive shells (guaranteeing convergence)."""
    cell = np.asarray(cell, float)
    n_shell = 2
    prev = None
    while True:
        rng = np.arange(-n_shell, n_shell + 1)
        combos = np.array(np.meshgrid(rng, rng, rng)).T.reshape(-1, 3)
        vecs = combos @ cell
        d = np.sqrt(np.sum(vecs ** 2, axis=1))
        d = d[d > 1e-10]  # remove the zero vector
        d.sort()
        if len(d) >= k:
            row = d[:k]
            if prev is not None and np.allclose(row, prev):
                return row
            prev = row
        n_shell += 1
        if n_shell > 30:
            raise RuntimeError("Lattice-vector search did not converge; "
                               "reduce k or check the cell.")


def lattice_amd(cell: np.ndarray, k: int = 100) -> np.ndarray:
    """AMD of the bare lattice: sorted lengths of the k shortest nonzero
    lattice vectors. Contains the harmonic series d, 2d, 3d, ... for each
    primitive direction. Equivalently, the AMD of a crystal with a single
    atom at the origin of this cell."""
    return _shortest_lattice_lengths(cell, k)


def reciprocal_cell(cell: np.ndarray) -> np.ndarray:
    """Reciprocal cell (rows are the reciprocal lattice vectors a*, b*, c*),
    using the crystallographic 2*pi convention."""
    return 2 * np.pi * np.linalg.inv(np.asarray(cell, float)).T


def reciprocal_amd(cell: np.ndarray, k: int = 50) -> np.ndarray:
    """AMD of the *reciprocal* lattice: sorted lengths |g| of the k
    shortest nonzero reciprocal lattice vectors g = h a* + k b* + l c*.

    This is the exact dual of ``lattice_amd`` and is a genuine AMD object,
    so all AMD-based tooling (distances, harmonic detection) applies to it
    identically. The lattice-plane spacings are the simple transform
    d_hkl = 2*pi / |g| (see ``d_hkl_from_reciprocal_amd``)."""
    return lattice_amd(reciprocal_cell(cell), k=k)


def d_hkl_from_reciprocal_amd(amd_rec: np.ndarray) -> np.ndarray:
    """Convert a reciprocal-lattice AMD (sorted |g|, ascending) into
    lattice-plane spacings d_hkl (sorted descending, XRD convention)."""
    return 2 * np.pi / np.asarray(amd_rec, float)


def d_hkl_spacings(cell: np.ndarray, n: int = 50) -> np.ndarray:
    """The n largest lattice-plane spacings d_hkl (sorted decreasing).

    Convenience wrapper: computes the reciprocal-lattice AMD and applies
    d_hkl = 2*pi / |g|. Systematic extinctions from lattice centring are
    a property of non-primitive settings; whatever cell is provided is
    used as given."""
    return d_hkl_from_reciprocal_amd(reciprocal_amd(cell, k=n))


# ----------------------------------------------------------------------
# Primitive lattice recovery (spglib-free, LLL-based)
# ----------------------------------------------------------------------

def _lll_reduce(basis: np.ndarray, delta: float = 0.75) -> np.ndarray:
    """Lenstra-Lenstra-Lovasz reduction of a real 3x3 basis (rows are
    basis vectors). Pure-numpy implementation. Returns a reduced basis
    spanning the same lattice, with short, near-orthogonal rows."""
    B = np.array(basis, dtype=float)
    n = B.shape[0]

    def gram_schmidt(B):
        Bs = np.zeros_like(B)
        mu = np.zeros((n, n))
        for i in range(n):
            Bs[i] = B[i]
            for j in range(i):
                mu[i, j] = np.dot(B[i], Bs[j]) / np.dot(Bs[j], Bs[j])
                Bs[i] = Bs[i] - mu[i, j] * Bs[j]
        return Bs, mu

    Bs, mu = gram_schmidt(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                B[k] = B[k] - round(mu[k, j]) * B[j]
                Bs, mu = gram_schmidt(B)
        if np.dot(Bs[k], Bs[k]) >= (delta - mu[k, k - 1] ** 2) * np.dot(
                Bs[k - 1], Bs[k - 1]):
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            Bs, mu = gram_schmidt(B)
            k = max(k - 1, 1)
    return B


def _lll_reduce_rectangular(gens: np.ndarray, min_norm: float = 1e-8) -> np.ndarray:
    """Reduce a set of >=3 generating vectors (rows) of a rank-3 lattice
    to a short basis. Works by repeatedly LLL-reducing 3-subsets is
    overkill; instead we use a simple integer-free approach: orthogonal
    projection deflation combined with pairwise size reduction."""
    V = np.array(gens, float)
    # remove near-duplicates / zeros
    V = V[np.linalg.norm(V, axis=1) > min_norm]
    # Greedy shortest-vector style reduction
    changed = True
    while changed:
        changed = False
        V = V[np.linalg.norm(V, axis=1) > min_norm]
        V = V[np.argsort(np.linalg.norm(V, axis=1))]
        for i in range(len(V)):
            for j in range(len(V)):
                if i == j:
                    continue
                vj2 = np.dot(V[j], V[j])
                if vj2 < max(min_norm ** 2, 1e-12):
                    continue
                c = round(np.dot(V[i], V[j]) / vj2)
                if c != 0:
                    newvi = V[i] - c * V[j]
                    if np.linalg.norm(newvi) < np.linalg.norm(V[i]) - 1e-10:
                        V[i] = newvi
                        changed = True
    return V[np.linalg.norm(V, axis=1) > min_norm]


def _select_primitive(reduced: np.ndarray, target_vol: float,
                      tol: float) -> np.ndarray:
    """From a reduced generating set, pick 3 independent vectors whose
    parallelepiped volume matches ``target_vol`` (the primitive volume)."""
    order = np.argsort(np.linalg.norm(reduced, axis=1))
    R = reduced[order]
    m = len(R)
    best = None
    for a in range(m):
        for b in range(a + 1, m):
            for c in range(b + 1, m):
                M = R[[a, b, c]]
                vol = abs(np.linalg.det(M))
                if vol < tol:
                    continue
                if abs(vol - target_vol) < tol * max(1.0, target_vol):
                    # prefer the most orthogonal / shortest such triple
                    score = np.sum(np.linalg.norm(M, axis=1))
                    if best is None or score < best[0]:
                        best = (score, M.copy())
    if best is None:
        # fall back: first 3 independent vectors
        chosen = []
        for v in R:
            if len(chosen) == 0:
                chosen.append(v)
            else:
                mat = np.array(chosen + [v])
                if np.linalg.matrix_rank(mat, tol=tol) > len(chosen):
                    chosen.append(v)
            if len(chosen) == 3:
                break
        return np.array(chosen)
    return best[1]


def primitive_lattice(
    cell: np.ndarray,
    frac_coords: np.ndarray,
    species: Sequence[str],
    tol: float = 1e-4,
) -> np.ndarray:
    """Recover the primitive lattice of a (possibly super-) cell, using
    only linear algebra -- no symmetry detection / spglib.

    The primitive lattice is generated by the original cell vectors
    together with every difference vector between atoms of the *same*
    species (such a difference vector is a lattice translation iff it maps
    the structure onto itself). We collect candidate translations, keep
    those that are genuine symmetry translations of the whole structure,
    add the cell vectors, and LLL-reduce the resulting generating set to
    a primitive basis.

    This is deterministic and continuous; it uses a numerical tolerance
    ``tol`` only to test whether a mapped structure coincides with the
    original (a mild, well-conditioned comparison, unlike spglib's
    symmetry thresholds)."""
    cell = np.asarray(cell, float)
    frac = np.mod(np.asarray(frac_coords, float), 1.0)
    species = list(species)
    n = len(frac)

    # candidate translations: ALL same-species fractional differences.
    # Using only differences to atom 0 misses translations in conventional
    # cells (e.g. FCC (0.5,0.5,0) is a Na-Na difference but not from atom 0).
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            if species[i] == species[j]:
                cand.append(frac[j] - frac[i])

    def is_symmetry_translation(t):
        shifted = np.mod(frac + t, 1.0)
        # match each shifted atom to an original atom of same species
        for i in range(n):
            diff = np.mod(shifted[i] - frac + 0.5, 1.0) - 0.5
            dist = np.linalg.norm(diff @ cell, axis=1)
            hits = np.where(dist < tol)[0]
            if not any(species[j] == species[i] for j in hits):
                return False
        return True

    # Distinct symmetry translations modulo the cell. Each translation is
    # found once per atom pair it maps, and those copies differ by the
    # coordinate noise, so copies within 2*tol are merged.
    good = []
    for t in cand:
        if not is_symmetry_translation(t):
            continue
        d = np.mod(t - np.array(good).reshape(-1, 3) + 0.5, 1.0) - 0.5
        if not (np.linalg.norm(d @ cell, axis=1) < 2 * tol).any():
            good.append(t)

    # generating set (in cartesian): symmetry translations + cell vectors
    gens = [t @ cell for t in good if np.linalg.norm(t @ cell) > tol]
    gens.extend(list(cell))
    gens = np.array(gens)

    # Reduce to a 3-D basis: pick the lattice spanned by all generators.
    # Use the fact that the primitive cell volume = supercell volume / N,
    # where N = number of symmetry translations (incl. identity).
    # ``good`` never contains the identity (candidates exclude the zero
    # difference), so the count includes it explicitly. For all-unique
    # species cells ``good`` is empty: N=1 gives target_vol = |cell| and
    # the input cell is itself the primitive.
    n_trans = len(good) + 1
    target_vol = abs(np.linalg.det(cell)) / n_trans

    # Build an integer combination basis via LLL on the generator set:
    # stack generators, LLL-reduce, take the 3 shortest independent rows.
    # Translations that agree within tol reduce to residuals shorter than tol.
    reduced = _lll_reduce_rectangular(gens, min_norm=len(gens) * tol)
    # select 3 linearly independent shortest vectors matching target volume
    prim = _select_primitive(reduced, target_vol, tol)
    return prim


def lattice_amd_primitive(
    cell: np.ndarray,
    frac_coords: np.ndarray,
    species: Sequence[str],
    k: int = 100,
    tol: float = 1e-4,
) -> np.ndarray:
    """Supercell-safe lattice AMD: recover the primitive lattice first
    (spglib-free, via ``primitive_lattice``), then take its AMD. Because
    the primitive lattice is identical for a crystal and any supercell of
    it, this descriptor is supercell-safe."""
    prim = primitive_lattice(cell, frac_coords, species, tol=tol)
    return lattice_amd(prim, k=k)


def reduce_to_primitive(
    cell: np.ndarray,
    frac_coords: np.ndarray,
    species: Sequence[str],
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Reduce a (possibly super-) cell to its primitive cell contents.

    Uses the same symmetry-translation logic as ``primitive_lattice`` to
    find lattice translations that map the structure onto itself, then
    groups atoms into equivalence classes (atoms related by a symmetry
    translation are the same atom in different primitive cells).  One
    representative per class is kept.

    Parameters
    ----------
    cell        : (3, 3) cell matrix (rows are lattice vectors)
    frac_coords : (n, 3) fractional coordinates
    species     : (n,) element symbols
    tol         : numerical tolerance for coincidence

    Returns
    -------
    prim_frac  : (n_prim, 3) fractional coordinates in the primitive cell
    prim_cell  : (3, 3) primitive cell matrix
    prim_species : (n_prim,) element symbols
    multiplicity : float, number of primitive cells in the original cell
    """
    cell = np.asarray(cell, float)
    frac = np.mod(np.asarray(frac_coords, float), 1.0)
    species = list(species)
    n = len(frac)

    # Find symmetry translations.
    # Consider ALL same-species difference vectors as candidates, not just
    # those from atom 0 — conventional cells (e.g. FCC NaCl) have translations
    # like (0.5,0.5,0) that are differences between non-origin same-species atoms.
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            if species[i] == species[j]:
                cand.append(frac[j] - frac[i])

    def is_symmetry_translation(t):
        shifted = np.mod(frac + t, 1.0)
        for i in range(n):
            diff = np.mod(shifted[i] - frac + 0.5, 1.0) - 0.5
            dist = np.linalg.norm(diff @ cell, axis=1)
            hits = np.where(dist < tol)[0]
            if not any(species[j] == species[i] for j in hits):
                return False
        return True

    # Distinct symmetry translations modulo the cell, counted as in
    # ``primitive_lattice``: each translation is found once per atom pair it
    # maps, so copies within 2*tol are merged, and the identity (never a
    # candidate) is added to the count.
    translations = []
    for t in cand:
        if not is_symmetry_translation(t):
            continue
        d = np.mod(t - np.array(translations).reshape(-1, 3) + 0.5, 1.0) - 0.5
        if not (np.linalg.norm(d @ cell, axis=1) < 2 * tol).any():
            translations.append(t)
    n_trans = len(translations) + 1

    # Recover primitive lattice
    gens = [t @ cell for t in translations if np.linalg.norm(t @ cell) > tol]
    gens.extend(list(cell))
    gens = np.array(gens)
    target_vol = abs(np.linalg.det(cell)) / n_trans
    reduced = _lll_reduce_rectangular(gens, min_norm=len(gens) * tol)
    prim_cell = _select_primitive(reduced, target_vol, tol)
    # _select_primitive's fallback can return a cell of the wrong volume (near-duplicate translations of a slightly
    # distorted cell, e.g. MP-20 mp-504723 at tol 1e-4: volume 0, and the neighbour search then exhausts memory).
    # Same volume criterion as _select_primitive; callers fall back to pymatgen's primitive cell on ValueError.
    vol = abs(np.linalg.det(prim_cell))
    if abs(vol - target_vol) >= tol * max(1.0, target_vol):
        raise ValueError(f"primitive cell volume {vol:.6g} != {target_vol:.6g}")

    # Group atoms into equivalence classes under the translation group
    # Two atoms i, j are equivalent iff there exists a translation t
    # such that frac[i] ≡ frac[j] + t (mod 1) and species[i] == species[j]
    assigned = [False] * n
    prim_indices = []
    for i in range(n):
        if assigned[i]:
            continue
        prim_indices.append(i)
        assigned[i] = True
        for t in translations:
            shifted = np.mod(frac[i] - t, 1.0)
            for j in range(n):
                if assigned[j]:
                    continue
                if species[j] != species[i]:
                    continue
                diff = np.mod(shifted - frac[j] + 0.5, 1.0) - 0.5
                if np.linalg.norm(diff @ cell) < tol:
                    assigned[j] = True

    # Express the kept atoms in the primitive cell basis
    prim_cell_inv = np.linalg.inv(prim_cell)
    prim_frac = []
    prim_species = []
    for i in prim_indices:
        cart = frac[i] @ cell
        pf = np.mod(cart @ prim_cell_inv, 1.0)
        prim_frac.append(pf)
        prim_species.append(species[i])

    multiplicity = abs(np.linalg.det(cell)) / max(abs(np.linalg.det(prim_cell)), 1e-12)
    return np.array(prim_frac), prim_cell, prim_species, multiplicity


class InsufficientSpectrumError(Exception):
    """Raised when the AMD spectrum is too small for combinatorial seeding.

    For highly anisotropic lattices, the k shortest lattice vectors may not
    include the cross-terms (|a+-c|, |b+-c|) needed to find off-diagonal
    Gram entries. Increasing k and recomputing the AMD resolves this."""


# ----------------------------------------------------------------------
# Lattice recovery from the AMD length spectrum (Schiemann-complete)
# ----------------------------------------------------------------------
# Recover a cell whose lattice AMD matches a target spectrum. By Schiemann's
# theorem the length spectrum determines the lattice uniquely in 3D. We
# reconstruct the Gram matrix G directly (squared lengths are values of
# Q(n) = n^T G n): the smallest is |a|^2, and each off-diagonal follows from the
# parallelogram law |u +- v|^2 = |u|^2 + |v|^2 +- 2 u.v (the pair in the spectrum
# summing to 2(|u|^2+|v|^2)). Candidates are verified against the full spectrum
# and, with diverse random seeds, polished by L-BFGS-B. Pure numpy/scipy, so it
# runs in any environment (no JAX). This is Stage 1 of a two-stage decode.


def _lat_lengths(cell: np.ndarray, k: int, shell: int) -> np.ndarray:
    """Sorted lengths of the k shortest nonzero lattice vectors.

    Auto-expands the integer image shell until the k-th length is stable
    between consecutive shells, ensuring correctness for anisotropic
    cells where e.g. (0,0,5) can be shorter than (4,4,4).  Starts from
    ``shell`` as a minimum and expands up to ``shell + 6`` if needed."""
    cell = np.asarray(cell, float)
    s = shell
    prev = None
    while True:
        r = np.arange(-s, s + 1)
        combos = np.array(np.meshgrid(r, r, r)).T.reshape(-1, 3)
        d = np.sort(np.linalg.norm(combos @ cell, axis=1))
        d = d[d > 1e-9]
        if len(d) >= k:
            row = d[:k]
            if prev is not None and np.allclose(row, prev):
                return row
            prev = row
        s += 1
        if s > shell + 6:
            return d[:k] if len(d) >= k else d


def _cell_from_params(p):
    return np.array([[p[0], 0.0, 0.0], [p[1], p[2], 0.0], [p[3], p[4], p[5]]])


def _params_from_cell(C):
    return np.array([C[0, 0], C[1, 0], C[1, 1], C[2, 0], C[2, 1], C[2, 2]])


def _in_spectrum(T, w, tol):
    i = np.searchsorted(T, w)
    for j in (i - 1, i):
        if 0 <= j < len(T) and abs(T[j] - w) < tol:
            return True
    return False


def _cross_terms(T, sa, sb, tol):
    tot = 2 * (sa + sb)
    gmax = 0.5 * min(sa, sb) + tol
    gs = {0.0} if _in_spectrum(T, sa + sb, tol) else set()
    for v in T:
        if v > tot + tol:
            break
        if _in_spectrum(T, tot - v, tol):
            g = 0.5 * (v - (sa + sb))
            if abs(g) <= gmax:
                gs.add(round(g, 8))
    return sorted(gs)


def _enum_shortest(C: np.ndarray, k: int):
    """Exact k shortest nonzero vectors of the lattice with basis rows ``C``.

    LLL-reduces the basis, bounds each integer coordinate by r / height (the
    perpendicular distance between lattice planes), and grows r until at least k
    vectors lie inside it. Returns ``(lengths, N)`` with ``N`` the integer
    coordinates in the basis ``C`` (``lengths = |N @ C|``, sorted ascending).
    Unlike a fixed ``n_shell`` cube, this stays exact for elongated or skewed
    cells."""
    C = np.asarray(C, float)
    B = _lll_reduce(C)
    U = np.rint(B @ np.linalg.inv(C))
    vol = abs(np.linalg.det(B))
    h = np.array([vol / np.linalg.norm(np.cross(B[(i + 1) % 3], B[(i + 2) % 3]))
                  for i in range(3)])
    r = 1.05 * np.max(np.linalg.norm(B, axis=1))
    for _ in range(40):
        nb = np.floor(r / h).astype(int)
        if np.prod(2 * nb + 1) > 4_000_000:
            raise RuntimeError("lattice enumeration too large; degenerate cell")
        g = [np.arange(-n, n + 1) for n in nb]
        M = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        M = M[np.any(M != 0, axis=1)]
        L = np.linalg.norm(M @ B, axis=1)
        inside = L <= r
        if inside.sum() >= k:
            o = np.argsort(L[inside], kind="stable")[:k]
            return L[inside][o], (M[inside][o] @ U)
        r *= 1.5
    raise RuntimeError("lattice enumeration did not converge")


def _spectrum_residual(C: np.ndarray, la: np.ndarray) -> float:
    return float(np.linalg.norm(_enum_shortest(C, len(la))[0] - la))


def _polish(C0, la, volume=None, n_outer=30):
    """Least-squares fit of a lower-triangular cell to the length spectrum.

    Alternates (i) assigning integer vectors: the exact k shortest of the current
    cell, sorted, matched to the sorted targets, and (ii) a smooth least-squares
    fit of the cell parameters with that assignment held fixed (analytic
    Jacobian). Optionally adds a volume residual (det C)^(1/3) - V^(1/3), which
    is what pins the cell when the spectrum alone does not (a basis vector
    longer than every entry of ``la``)."""
    from scipy.optimize import least_squares

    k = len(la)
    vs = None if volume is None else float(volume) ** (1.0 / 3.0)
    C0 = np.linalg.cholesky(C0 @ C0.T)   # canonical lower-triangular, positive diag
    p = _params_from_cell(C0)
    best = (C0, _spectrum_residual(C0, la))
    seen = set()
    idx = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    for _ in range(n_outer):
        C = _cell_from_params(p)
        try:
            _, N = _enum_shortest(C, k)
        except (RuntimeError, np.linalg.LinAlgError):
            break
        key = N.astype(np.int64).tobytes()
        if key in seen:
            break
        seen.add(key)

        def fun(q, N=N):
            Cq = _cell_from_params(q)
            r = np.linalg.norm(N @ Cq, axis=1) - la
            if vs is not None:
                r = np.append(r, np.cbrt(q[0] * q[2] * q[5]) - vs)
            return r

        def jac(q, N=N):
            Cq = _cell_from_params(q)
            V = N @ Cq
            Ln = np.maximum(np.linalg.norm(V, axis=1), 1e-12)
            J = np.stack([N[:, i] * V[:, j] / Ln for i, j in idx], 1)
            if vs is not None:
                d = q[0] * q[2] * q[5]
                c = np.cbrt(d) / (3 * d) if d != 0 else 0.0
                row = np.zeros(6)
                row[0], row[2], row[5] = c * q[2] * q[5], c * q[0] * q[5], c * q[0] * q[2]
                J = np.vstack([J, row])
            return J

        sol = least_squares(fun, p, jac=jac, method="lm", xtol=1e-15, ftol=1e-15,
                            gtol=1e-15, max_nfev=400)
        p = sol.x
        Cn = _cell_from_params(p)
        if abs(np.linalg.det(Cn)) < 1e-10:
            break
        Cn = np.linalg.cholesky(Cn @ Cn.T)
        p = _params_from_cell(Cn)
        err = _spectrum_residual(Cn, la)
        if volume is not None:
            err = float(np.hypot(err, np.cbrt(abs(np.linalg.det(Cn))) - vs))
        if err < best[1]:
            best = (Cn, err)
        if err < 1e-12:
            break
    return best


def _multiset_minus(T, S, tol):
    """Remove the multiset ``S`` from sorted ``T`` (values matched within a
    tolerance that grows with the value, since harmonics accumulate error)."""
    used = np.zeros(len(T), bool)
    for s in np.sort(S):
        t = tol * max(1.0, s / T[0])
        i = np.searchsorted(T, s - t)
        while i < len(T) and T[i] <= s + t:
            if not used[i]:
                used[i] = True
                break
            i += 1
    return T[~used]


def _plane_spectrum(s1, s2, g12, tmax):
    """Squared lengths (with multiplicity) of the 2-D lattice (s1, s2, g12) up to tmax."""
    G = np.array([[s1, g12], [g12, s2]])
    area = np.sqrt(max(np.linalg.det(G), 1e-300))
    n1 = int(np.ceil(np.sqrt(tmax * s2) / area)) + 1
    n2 = int(np.ceil(np.sqrt(tmax * s1) / area)) + 1
    i, j = np.meshgrid(np.arange(-n1, n1 + 1), np.arange(-n2, n2 + 1), indexing="ij")
    q = s1 * i ** 2 + 2 * g12 * i * j + s2 * j ** 2
    q = q[(i != 0) | (j != 0)]
    return np.sort(q[q <= tmax])


def _successive_minima_grams(T, tol, volume=None, n_alt=2, n_grid=9):
    """Gram-matrix seeds built from the successive minima read off the spectrum.

    In 3-D the successive minima form a basis, so: s1 = shortest length^2;
    s2 = shortest one that is not a harmonic m^2 s1; s3 = shortest one left after
    removing the whole spectrum of the (s1, s2, g12) plane. Off-diagonals come from
    the parallelogram law (``_cross_terms``). When a cross term is absent from the
    truncated spectrum, or s3 itself lies beyond it (an elongated cell), the
    missing values are scanned on a grid within the reduction bounds and, if
    ``volume`` is known, the height is fixed by it."""
    s1 = T[0]
    tmax = T[-1]
    out = []
    # remove the line +-m a (two entries per harmonic) as a multiset, so a second
    # vector of the same length as a (|a| = |b|) is kept as a candidate for s2
    harm = np.repeat([m * m * s1 for m in range(1, int(np.sqrt(tmax / s1)) + 2)], 2)
    rest2 = _multiset_minus(T, harm, tol)
    s2c = list(np.unique(np.round(rest2, 10))[:n_alt])

    def offd(sa, sb):
        g = _cross_terms(T, sa, sb, tol)
        if g:
            return g
        lim = 0.5 * min(sa, sb)
        return list(np.linspace(-lim, lim, n_grid))

    def offd3(sa, sb):
        # c-row terms: |c +- a| may fall beyond the truncated spectrum, so also take
        # one-sided values g = (sa + sb - |c - a|^2) / 2 and a coarse grid
        lim = 0.5 * min(sa, sb)
        g = set(_cross_terms(T, sa, sb, tol))
        for v in T:
            gv = 0.5 * (sa + sb - v)
            if abs(gv) <= lim + tol:
                g.add(round(gv, 8))
                g.add(round(-gv, 8))
        g.update(np.round(np.linspace(-lim, lim, 5), 8))
        return sorted(g)

    for s2 in s2c:
        for g12 in offd(s1, s2):
            if s1 * s2 - g12 * g12 <= 0:
                continue
            rest = _multiset_minus(T, _plane_spectrum(s1, s2, g12, tmax + tol), tol)
            area2 = s1 * s2 - g12 * g12
            if len(rest) == 0:
                # third vector beyond the spectrum: only the volume can fix it
                h2 = (volume ** 2 / area2) if volume is not None else 1.21 * tmax
                s3c = [None]
            else:
                s3c = list(np.unique(np.round(rest, 10))[:n_alt])
            for s3 in s3c:
                if s3 is None:
                    # c perpendicular to the (a, b) plane, height from the volume
                    G = np.array([[s1, g12, 0.0], [g12, s2, 0.0], [0.0, 0.0, h2]])
                    out.append(G)
                    continue
                for g13 in offd3(s1, s3):
                    for g23 in offd3(s2, s3):
                        G = np.array([[s1, g12, g13], [g12, s2, g23], [g13, g23, s3]])
                        if np.linalg.eigvalsh(G)[0] > 0:
                            out.append(G)
    return out


def recover_lattice(
    amd_lat,
    *,
    n_shell: int = 4,
    tol_rel: float = 3e-3,
    n_random: int = 40,
    seed: int = 0,
    volume: Optional[float] = None,
    max_comb_seeds: int = 200,
    time_budget: float | None = None,
    k_loss: int | None = None,
) -> tuple[np.ndarray, float]:
    """Recover a lower-triangular cell whose lattice AMD matches ``amd_lat``.

    ``amd_lat`` is the sorted list of shortest lattice-vector lengths (for
    example the lattice block of ``R``, or ``AMD_lat_norm`` = AMD_lat / V^(1/3)).
    Returns ``(cell, residual)`` with ``residual = || lattice_amd(cell) - amd_lat ||``
    computed by exact enumeration (~0 on success).

    Algorithm: (1) deterministic Gram seeds from the successive minima read off
    the spectrum (``_successive_minima_grams``); (2) each seed polished by a
    least-squares fit with exact, adaptively enumerated integer assignments
    (``_polish``); (3) only if the best residual exceeds 1e-4, ``n_random``
    random multi-starts, each polished the same way.

    ``volume``: the cell volume, if known. Pass ``volume=1.0`` for a
    V^(1/3)-normalized spectrum such as ``AMD_lat_norm``. It is needed when a
    reduced basis vector is longer than every entry of ``amd_lat`` (elongated
    cells with few out-of-plane vectors in the first k): the spectrum then fits
    a whole family of cells and only the volume selects the true height. The
    in-plane offset of such a vector is not determined by the truncated spectrum
    at all; the perpendicular choice is returned. Without ``volume`` the residual
    is still ~0 but the returned height is arbitrary.

    ``n_shell``, ``max_comb_seeds`` and ``k_loss`` are kept for backward
    compatibility and are no longer used: enumeration is exact and adaptive.
    ``time_budget`` (seconds) is checked between random multi-starts.
    Pure numpy/scipy (no JAX).

    Ported 2026-12-07 from G.-M. Rignanese's revision of 2026-12-06
    (``GM_feedback/06_11_2026``); the previous seeding capped the combinatorial
    search at ``max_comb_seeds`` candidates and missed the third basis vector of
    elongated cells."""
    import time as _time
    t_start = _time.time()
    la = np.sort(np.asarray(amd_lat, float))
    k = len(la)
    T = la ** 2
    tol = tol_rel * T[0]
    vol_ok = volume is not None

    def score(C):
        r = _spectrum_residual(C, la)
        if vol_ok:
            r = float(np.hypot(r, np.cbrt(abs(np.linalg.det(C))) - np.cbrt(volume)))
        return r

    cands = []
    for G in _successive_minima_grams(T, tol, volume):
        try:
            C = np.linalg.cholesky(G)
            cands.append((score(C), C))
        except (np.linalg.LinAlgError, RuntimeError):
            continue
    cands.sort(key=lambda x: x[0])

    best = None

    def consider(C0):
        nonlocal best
        try:
            C, err = _polish(C0, la, volume)
        except (np.linalg.LinAlgError, RuntimeError, ValueError):
            return
        if best is None or err < best[1]:
            best = (C, err)

    for _, C0 in cands[:12]:
        consider(C0)
        if best is not None and best[1] < 1e-10:
            break

    if best is None or best[1] > 1e-4:
        rng = np.random.default_rng(seed)
        a0 = la[0]
        for _ in range(n_random):
            scale = a0 * rng.uniform(0.03, 1.0)
            d = a0 * (0.9 + np.abs(rng.normal(0, 0.5, 3)))
            o = rng.normal(0, scale, 3)
            consider(_cell_from_params(np.array([d[0], o[0], d[1], o[1], o[2], d[2]])))
            if best is not None and best[1] < 1e-10:
                break
            if time_budget is not None and _time.time() - t_start > time_budget:
                break
    if best is None:
        raise InsufficientSpectrumError(f"No cell could be fitted to the k={k} spectrum.")
    C, _ = best
    return C, _spectrum_residual(C, la)


def recover_lattice_from_rep(R, k: int, **kwargs) -> tuple[np.ndarray, float]:
    """Recover the cell from a full representation vector.
    ``R = [scale_crystal, crystal_shape(k), scale_lattice, lattice_shape(k_lat)]``;
    the lattice AMD is ``scale_lattice * lattice_shape``."""
    R = np.asarray(R, float)
    return recover_lattice(R[k + 1] * R[k + 2:], **kwargs)
