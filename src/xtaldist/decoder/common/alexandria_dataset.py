"""
PyTorch Dataset for Alexandria crystal structures.

This dataset loads structures from alexandria parquet files and computes
the required features for training the Discrete Profiler:
- AMD geometric embeddings (late fusion from xtaldist)
- Recovered primitive lattice parameters
- Space group
- Wyckoff histogram
- Chemical embeddings
"""

import os
import torch
import numpy as np
import pandas as pd
import json
import h5py
from pathlib import Path
from typing import Optional, Tuple, List
from torch.utils.data import Dataset
import sys
import multiprocessing as mp
from sklearn.decomposition import PCA
from tqdm import tqdm

# Disable HDF5 internal file locking — incompatible with GPFS multi-process access
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

# Add parent directory to path for imports
# Main XTALDIST package (late-fusion AMD computation, embeddings, io)
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "xtaldist-dev" / "src"))

try:
    from pymatgen.core import Structure, Lattice
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    PYMATGEN_AVAILABLE = True
except ImportError:
    PYMATGEN_AVAILABLE = False
    print("Warning: pymatgen not available")

try:
    from xtaldist.fusion import compute_amd_late_fusion
    from xtaldist.embeddings import load_embeddings, Embedding
    from xtaldist.io import structure_site_embeddings
    from xtaldist.representation import structure_to_rep_late_fusion
    _XTALDIST_AVAILABLE = True
except ImportError as exc:
    _XTALDIST_AVAILABLE = False
    print(f"Warning: xtaldist not available: {exc}")

from lattice_recovery import compute_amd_lattice, recover_lattice_from_amd, lattice_params_from_cell


try:
    from wyckoff_database_real import get_real_wyckoff_database
    WYCKOFF_DB_AVAILABLE = True
except ImportError:
    WYCKOFF_DB_AVAILABLE = False
    print("Warning: wyckoff database not available")

NMF_COMP_DIM = 30  # paper: NMF-30 composition block


def load_element_embeddings(
    h5_path: Optional[str] = None,
    pca_dim: int = 3,
    embedding: str = "mattervial_pca",
) -> Tuple[PCA, dict]:
    """
    Load element embeddings and compute PCA reduction when requested.

    This is a thin wrapper around ``xtaldist.embeddings.load_embeddings``
    so the embedding logic lives in XTALDIST and xtaldist_inv only consumes it.

    Args:
        h5_path: Path to the MatterVial-style h5 file. Only used when
            ``embedding`` is ``mattervial`` or ``mattervial_pca``. Defaults to
            the XTALDIST global_mean_embeddings.h5 file.
        pca_dim: Target dimension after PCA reduction.
        embedding: Which embedding to load. Choices: ``mattervial``,
            ``mattervial_pca``, ``substitution``, ``substitution_pca``.

    Returns:
        (pca_reducer, element_dict): PCA object and dict mapping element -> reduced embedding.
            For ``substitution`` or ``mattervial`` the PCA object is None.
    """
    from xtaldist.embeddings import load_embeddings, Embedding

    embedding_kwargs = {}
    if embedding in ("mattervial", "mattervial_pca", "mattervial_nmf"):
        if h5_path is not None:
            embedding_kwargs["h5_path"] = Path(h5_path)
    if embedding in ("mattervial_pca", "substitution_pca"):
        embedding_kwargs["pca_dim"] = pca_dim
    if embedding in ("mattervial_nmf", "substitution_nmf"):
        embedding_kwargs["nmf_dim"] = NMF_COMP_DIM

    emb = Embedding(embedding)
    element_dict = load_embeddings(emb, **embedding_kwargs)

    if embedding in ("substitution", "mattervial"):
        return None, element_dict

    # Retrieve the fitted reducer (PCA or NMF) for dimensionality-reduced embeddings.
    if embedding in ("mattervial_nmf", "substitution_nmf"):
        _, reducer = load_embeddings(emb, return_nmf=True, **embedding_kwargs)
    else:
        _, reducer = load_embeddings(emb, return_pca=True, **embedding_kwargs)
    return reducer, element_dict


def compute_r_vector_and_components(
    structure: Structure,
    element_dict: dict,
    k: int = 200,
    k_lat: int = 200,
    embedding: Embedding = Embedding.MATTERVIAL_PCA,
    embedding_composition: Embedding = Embedding.MATTERVIAL,
    pca_dim: Optional[int] = None,
    h5_path: Optional[str] = None,
    comp_element_dict: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the full R vector from XTALDIST and extract the components.

    Parameters
    ----------
    element_dict : dict
        Ignored by the XTALDIST representation itself but kept for API
        symmetry. The actual embedding is selected via ``embedding``.
    embedding : Embedding
        XTALDIST embedding type for chemical AMD. Should match the one used to build
        ``element_dict``.
    embedding_composition : Embedding
        XTALDIST embedding type for composition descriptor (default: MATTERVIAL 832-D).

    Uses ``xtaldist.representation.structure_to_rep_late_fusion`` to compute the
    standardized R vector, then extracts:
    - amd_geom: geo_shape (already normalized by lc_geo)
    - amd_chem: chem_embedding_dists (spatially ordered from late-fusion)
    - amd_lat: lat_shape (already normalized by lc_lat)
    - lattice_params: recovered from lc_lat and lat_shape
    - pymatgen_prim_params: pymatgen primitive cell parameters (for comparison)
    - r_vector: the full R vector for storage (includes composition descriptor
      and Gaussian antistructure descriptors)

    Returns:
        (r_vector, amd_geom, amd_chem, amd_lat, lattice_params, pymatgen_prim_params):
        - r_vector: (2k + k_lat + 2 + D + G) full R vector where D is composition
          embedding dim and G is Gaussian descriptor dim (5 * d_emb by default)
        - amd_geom: (k,) geometric AMD (normalized)
        - amd_chem: (k,) chemical AMD (spatially ordered)
        - amd_lat: (k_lat,) lattice AMD (normalized)
        - lattice_params: (6,) [a, b, c, alpha, beta, gamma] of the recovered cell
        - pymatgen_prim_params: (6,) pymatgen primitive cell parameters
    """
    if not _XTALDIST_AVAILABLE:
        raise ImportError("xtaldist is required for compute_r_vector_and_components")

    # Normalize embedding to an Embedding enum (workers may receive a string)
    if isinstance(embedding, str):
        embedding = Embedding(embedding)
    if isinstance(embedding_composition, str):
        embedding_composition = Embedding(embedding_composition)

    # NOTE (verified 2026-11-28, do not re-investigate): embedding_kwargs below is built but NEVER passed to
    # structure_to_rep_late_fusion, so pca_dim has no effect on r_vector / amd_chem. The chemical AMD block of
    # R_ext therefore uses the xtaldist default, PCA-15 MatterVial (as stated in the paper). Recomputing test
    # rows 0, 100, 5000, 20000 of the k=50 cache with PCA-15 reproduces amd_chem to <= 6e-8; PCA-40 differs by
    # 0.04-0.21. The "pca_d40" in cache file names refers only to chem_emb (per-site 40-d PCA MatterVial target,
    # chem_dim=40, from element_dict), which the decoder's learned stages use. See common/cache/README.md.
    # Build the kwargs that structure_to_rep_late_fusion will forward to
    # load_embeddings so the R vector uses the same embedding as the target.
    # IMPORTANT: Do NOT pass pca_dim for full embeddings to avoid XTALDIST errors
    embedding_kwargs = {}
    if embedding in (Embedding.MATTERVIAL, Embedding.MATTERVIAL_PCA):
        embedding_kwargs["h5_path"] = h5_path
    # Only pass pca_dim for PCA embeddings
    if embedding == Embedding.MATTERVIAL_PCA:
        embedding_kwargs["pca_dim"] = pca_dim
    if embedding == Embedding.SUBSTITUTION_PCA:
        embedding_kwargs["pca_dim"] = pca_dim

    # For composition embedding, only pass h5_path - never pass pca_dim for full embeddings
    if embedding_composition in (Embedding.MATTERVIAL, Embedding.MATTERVIAL_PCA):
        embedding_kwargs["h5_path"] = h5_path
    # Never pass pca_dim for full composition embeddings
    if embedding_composition == Embedding.MATTERVIAL_PCA:
        embedding_kwargs["pca_dim"] = pca_dim

    # Compute pymatgen primitive cell for comparison
    if PYMATGEN_AVAILABLE:
        try:
            sga = SpacegroupAnalyzer(structure, symprec=0.1)
            pymatgen_prim = sga.get_primitive_standard_structure()
            pymatgen_prim_params = lattice_params_from_cell(pymatgen_prim.lattice.matrix)
        except Exception:
            # Fallback to conventional cell if primitive fails
            pymatgen_prim_params = lattice_params_from_cell(structure.lattice.matrix)
    else:
        pymatgen_prim_params = lattice_params_from_cell(structure.lattice.matrix)

    # Compute the R vector using XTALDIST WITHOUT composition descriptor
    # We'll manually add it to avoid XTALDIST embedding issues
    # Temporarily remove embedding_kwargs to debug the pca_dim issue
    comp_kwargs = ({"nmf_dim": NMF_COMP_DIM}
                   if embedding_composition in (Embedding.MATTERVIAL_NMF, Embedding.SUBSTITUTION_NMF)
                   else {})
    rep = structure_to_rep_late_fusion(
        structure,
        k=k,
        k_lat=k_lat,
        embedding=embedding,
        embedding_composition=embedding_composition,
        embedding_composition_kwargs=comp_kwargs,
        geo_multiplicity_average=True,
        with_metadata=False,
        chem_sort_by_embedding=False,  # Spatial order (correct for basin hopping)
    )

    # Extract components from the R representation
    # XTALDIST already includes composition descriptor in the R vector
    r_vector = rep.vector()
    amd_geom = rep.geo_shape  # Already normalized by lc_geo
    amd_chem = rep.chem_embedding_dists  # Spatially ordered
    amd_lat = rep.lat_shape  # Already normalized by lc_lat

    # Recover lattice parameters from the lattice part of R
    # Reconstruct the primitive lattice from lc_lat and lat_shape
    # k_lat=50 truncates the lattice spectrum, so recovery fails (no seed) or
    # converges to a wrong cell for ~2.4% of anisotropic cells; keep the row
    # and mark the recovered parameters as NaN.
    # 2026-12-07: the primitive volume is part of R (lc_lat = V^(1/3)) and is
    # passed to the revised recover_lattice, which needs it when the third
    # basis vector lies beyond the k_lat lengths (elongated cells).
    from lattice_recovery import recover_lattice_from_amd
    from xtaldist.lattice import InsufficientSpectrumError
    target = rep.lc_lat * amd_lat
    try:
        recovered_cell, residual = recover_lattice_from_amd(target, volume=rep.lc_lat ** 3)
        ok = residual < 1e-3 * target[0]
    except InsufficientSpectrumError:
        ok = False
    lattice_params = (lattice_params_from_cell(recovered_cell) if ok
                      else np.full(6, np.nan, dtype=np.float32))

    return r_vector, amd_geom, amd_chem, amd_lat, lattice_params, pymatgen_prim_params


def get_lattice_params_from_amd(amd_lat: np.ndarray) -> np.ndarray:
    """
    Recover primitive cell parameters from the lattice AMD fingerprint.

    Args:
        amd_lat: (k_lat,) lattice AMD vector

    Returns:
        (6,) array [a, b, c, alpha, beta, gamma] of the recovered primitive cell
    """
    recovered_cell, _ = recover_lattice_from_amd(amd_lat)
    return lattice_params_from_cell(recovered_cell)


def get_wyckoff_and_chemistry_targets(
    structure: Structure,
    element_dict: dict,
    chem_dim: int = 3
) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Extracts the exact true Wyckoff histogram and assigns the PCA-reduced
    chemical embeddings to the correct Wyckoff slots (0 through 26).
    Also computes occupation fractions per Wyckoff site.

    Uses PyMatGen's symmetry dataset to get the actual Wyckoff letters,
    avoiding the multiplicity collision bug.

    Args:
        structure: pymatgen Structure
        element_dict: Dictionary mapping element symbols to PCA-reduced embeddings
        chem_dim: Dimension of chemical embeddings

    Returns:
        (hist, site_chem, sg, occupation): (27,) histogram, (27, chem_dim) chemical embeddings,
        space group number, and (27,) occupation fractions
    """
    hist = np.zeros(27, dtype=np.float32)
    site_chem = np.zeros((27, chem_dim), dtype=np.float32)
    occupation = np.zeros(27, dtype=np.float32)
    sg = 1  # Default fallback

    if not PYMATGEN_AVAILABLE:
        return hist, site_chem, sg, occupation

    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
        symm_data = analyzer.get_symmetry_dataset()

        if symm_data is None:
            return hist, site_chem, sg, occupation

        # Get SG from the same source as Wyckoff letters for consistency
        sg = analyzer.get_space_group_number()

        # PyMatGen gives us exactly which atom belongs to which Wyckoff letter!
        wyckoff_letters = symm_data.wyckoffs
        equivalent_atoms = symm_data.equivalent_atoms

        # Track which distinct orbits we've already counted to avoid double-counting
        # Also track atoms per orbit for occupation calculation
        counted_orbits = set()
        orbit_atom_counts = {}  # orbit_id -> number of atoms

        # First pass: count atoms per orbit
        for letter, orbit_id in zip(wyckoff_letters, equivalent_atoms):
            orbit_atom_counts[orbit_id] = orbit_atom_counts.get(orbit_id, 0) + 1

        # Second pass: compute histogram, chemistry, and occupation
        for i, (letter, orbit_id) in enumerate(zip(wyckoff_letters, equivalent_atoms)):
            if orbit_id in counted_orbits:
                continue

            counted_orbits.add(orbit_id)

            # Map 'a' -> 0, 'b' -> 1, ..., 'z' -> 25, 'α' -> 26
            if letter == 'α':
                letter_idx = 26
            else:
                letter_idx = ord(letter) - ord('a')

            # Clamp to valid range
            letter_idx = max(0, min(26, letter_idx))

            # 1. Update the Wyckoff Histogram (orbit count)
            hist[letter_idx] += 1

            # 2. Extract the actual element sitting on this specific Wyckoff site
            element_str = str(structure[i].specie)
            pca_vector = element_dict.get(element_str, np.zeros(chem_dim))

            # Assign the PCA chemistry directly to that Wyckoff slot
            site_chem[letter_idx] = pca_vector

            # 3. Compute occupation fraction: atoms_on_orbit / primitive_multiplicity
            # Using primitive multiplicities to match the primitive cell representation
            if WYCKOFF_DB_AVAILABLE:
                wyckoff_db = get_real_wyckoff_database()
                mult = wyckoff_db.get_primitive_multiplicity(sg, letter)
                atoms_on_orbit = orbit_atom_counts[orbit_id]
                occupation[letter_idx] = atoms_on_orbit / mult
            else:
                occupation[letter_idx] = 1.0  # Assume full occupation if DB unavailable

        return hist, site_chem, sg, occupation

    except Exception as e:
        print(f"Warning: Could not compute Wyckoff/chemistry targets: {e}")
        return hist, site_chem, sg, occupation


def get_composition_histogram_and_assignment_matrix(
    structure: Structure,
    element_to_idx: dict,
    wyckoff_hist: np.ndarray,
    occupation: np.ndarray,
    sg: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the 89-D composition histogram and the true (89, 27) assignment matrix.

    The composition histogram counts atoms per element across the entire structure.
    The assignment matrix M[e, s] represents how many atoms of element e are assigned
    to Wyckoff site s, satisfying:
    - sum_e M[e, s] = wyckoff_hist[s] * occupation[s] * mult[s] (site atom counts)
    - sum_s M[e, s] = composition_histogram[e] (element counts)

    Args:
        structure: pymatgen Structure
        element_to_idx: dict mapping element symbol to index (0-88)
        wyckoff_hist: (27,) Wyckoff histogram from get_wyckoff_and_chemistry_targets
        occupation: (27,) occupation fractions from get_wyckoff_and_chemistry_targets
        sg: space group number

    Returns:
        (composition_histogram, assignment_matrix):
        - composition_histogram: (89,) array of atom counts per element
        - assignment_matrix: (89, 27) array of atom counts per (element, site)
    """
    composition_histogram = np.zeros(89, dtype=np.float32)
    assignment_matrix = np.zeros((89, 27), dtype=np.float32)

    if not PYMATGEN_AVAILABLE:
        return composition_histogram, assignment_matrix

    try:
        # Count all elemental occupancies for the composition histogram.
        for site in structure:
            for element_str, amount in site.species.get_el_amt_dict().items():
                if element_str in element_to_idx:
                    element_idx = element_to_idx[element_str]
                    composition_histogram[element_idx] += float(amount)

        # Build the assignment matrix from every actual structure site.  The
        # matrix is aggregated by Wyckoff letter, so multiple distinct orbits
        # sharing a letter are accumulated rather than overwritten.
        analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
        symm_data = analyzer.get_symmetry_dataset()

        if symm_data is None or len(symm_data.wyckoffs) != len(structure):
            return composition_histogram, assignment_matrix

        wyckoff_letters = symm_data.wyckoffs
        for site, letter in zip(structure, wyckoff_letters):
            if letter == 'α':
                letter_idx = 26
            else:
                letter_idx = ord(letter) - ord('a')
            letter_idx = max(0, min(26, letter_idx))

            # Add all species on the site. This preserves disordered-site
            # occupancies and makes assignment column sums equal atom counts.
            for element_str, amount in site.species.get_el_amt_dict().items():
                if element_str in element_to_idx:
                    element_idx = element_to_idx[element_str]
                    assignment_matrix[element_idx, letter_idx] += float(amount)

        # Assignment targets must have the same global elemental marginals as
        # the composition histogram. Keep the target empty if the symmetry
        # analysis could not produce a consistent mapping.
        if not np.allclose(assignment_matrix.sum(axis=1), composition_histogram, atol=1e-4):
            print("Warning: assignment matrix elemental marginals do not match composition histogram")
            assignment_matrix.fill(0.0)

        return composition_histogram, assignment_matrix

    except Exception as e:
        print(f"Warning: Could not compute composition/assignment targets: {e}")
        return composition_histogram, assignment_matrix


# Per-worker state for parallel cache building (set once per worker via initializer,
# avoiding re-pickling the element_dict for every task)
_WORKER_STATE = {}


def _worker_init(element_dict, k, k_lat, chem_dim, pca_dim, embedding, embedding_composition, h5_path, element_to_idx, comp_element_dict):
    """Initializer run once per worker process."""
    _WORKER_STATE['element_dict'] = element_dict
    _WORKER_STATE['k'] = k
    _WORKER_STATE['k_lat'] = k_lat
    _WORKER_STATE['chem_dim'] = chem_dim
    _WORKER_STATE['pca_dim'] = pca_dim
    _WORKER_STATE['embedding'] = embedding
    _WORKER_STATE['embedding_composition'] = embedding_composition
    _WORKER_STATE['h5_path'] = h5_path
    _WORKER_STATE['element_to_idx'] = element_to_idx
    _WORKER_STATE['comp_element_dict'] = comp_element_dict


def _compute_features_worker(task):
    """Compute all features for one structure. Returns a tuple keyed by idx.

    On success: (idx, r_vector, amd_geom, amd_chem, amd_lat, lattice_params, pymatgen_prim_params, wyckoff_hist, chem_emb, occupation, sg, count, composition_histogram, assignment_matrix)
    On failure: (idx, None, error_message)
    """
    idx, cell_raw, positions_raw, atomic_numbers_raw = task
    try:
        cell = np.array([list(v) for v in cell_raw], dtype=float)
        positions = np.array([list(v) for v in positions_raw], dtype=float)
        atomic_numbers = np.array(atomic_numbers_raw, dtype=int)
        structure = Structure(
            lattice=Lattice(cell),
            species=atomic_numbers,
            coords=positions,
            coords_are_cartesian=True
        )
        r_vector, amd_geom, amd_chem, amd_lat, lattice_params, pymatgen_prim_params = compute_r_vector_and_components(
            structure,
            element_dict=_WORKER_STATE['element_dict'],
            k=_WORKER_STATE['k'],
            k_lat=_WORKER_STATE['k_lat'],
            embedding=_WORKER_STATE['embedding'],
            embedding_composition=_WORKER_STATE['embedding_composition'],
            pca_dim=_WORKER_STATE['pca_dim'],
            h5_path=_WORKER_STATE['h5_path'],
            comp_element_dict=_WORKER_STATE['comp_element_dict'],
        )
        count = len(structure)
        wyckoff_hist, chem_emb, sg, occupation = get_wyckoff_and_chemistry_targets(
            structure, _WORKER_STATE['element_dict'], chem_dim=_WORKER_STATE['chem_dim']
        )
        composition_histogram, assignment_matrix = get_composition_histogram_and_assignment_matrix(
            structure,
            _WORKER_STATE['element_to_idx'],
            wyckoff_hist,
            occupation,
            sg
        )
        return (
            idx,
            r_vector.astype(np.float32),
            amd_geom.astype(np.float32), amd_chem.astype(np.float32),
            amd_lat.astype(np.float32), lattice_params.astype(np.float32),
            pymatgen_prim_params.astype(np.float32),
            wyckoff_hist.astype(np.float32), chem_emb.astype(np.float32),
            occupation.astype(np.float32), int(sg), int(count),
            composition_histogram.astype(np.float32), assignment_matrix.astype(np.float32)
        )
    except Exception as e:
        return (idx, None, str(e))


class AlexandriaDataset(Dataset):
    """
    PyTorch Dataset for Alexandria crystal structures.
    """
    
    def __init__(
        self,
        parquet_path: str,
        n_samples: Optional[int] = None,
        k: int = 200,
        k_lat: int = 200,
        chem_dim: int = 40,
        pca_dim: Optional[int] = None,
        embedding: str = "mattervial_pca",
        embedding_composition: str = "mattervial",
        embedding_h5_path: Optional[str] = None,
        n_workers: Optional[int] = None,
        cache_suffix: str = ""
    ):
        """
        Initialize the dataset.

        Args:
            parquet_path: Path to alexandria parquet file
            n_samples: Maximum number of samples to load (None for all)
            k: Number of neighbors for crystal AMD computation
            k_lat: Number of neighbors for lattice AMD computation
            chem_dim: Dimension of the chemical embedding target (also used as
                PCA dimension when ``pca_dim`` is not provided).
            pca_dim: PCA dimension for PCA-reduced embeddings. Defaults to
                ``chem_dim``. For full embeddings (``mattervial``,
                ``substitution``) this is ignored.
            embedding: Which element embedding to use for chemical AMD: ``mattervial``,
                ``mattervial_pca``, ``substitution``, or ``substitution_pca``.
            embedding_composition: Which element embedding to use for composition descriptor
                (default: ``mattervial`` 832-D).
            embedding_h5_path: Path to MatterVial-style h5 file. Only used for
                ``mattervial`` and ``mattervial_pca``. Defaults to XTALDIST
                global_mean embeddings.
        """
        self.parquet_path = Path(parquet_path)
        self.k = k
        self.k_lat = k_lat
        self.chem_dim = chem_dim
        self.pca_dim = pca_dim if pca_dim is not None else chem_dim
        self.embedding = embedding
        self.embedding_composition = embedding_composition
        self.embedding_h5_path = embedding_h5_path
        if n_workers is not None:
            self.n_workers = n_workers
        else:
            # Respect SLURM/cgroup CPU allocation rather than total node CPUs
            try:
                self.n_workers = len(os.sched_getaffinity(0))
            except AttributeError:
                self.n_workers = os.cpu_count()

        # Load parquet file (Alex-MP-20 format: positions, cell, atomic_numbers, material_id)
        print(f"Loading parquet file: {parquet_path}")
        self.df = pd.read_parquet(
            self.parquet_path,
            columns=["positions", "cell", "atomic_numbers", "material_id"]
        )

        # Filter by site count (Alex-MP-20 already caps at 20, but enforce min=2)
        self.df = self.df[self.df["atomic_numbers"].apply(len) >= 2]

        # Subsample if requested
        if n_samples is not None and n_samples < len(self.df):
            self.df = self.df.sample(n=n_samples, random_state=42)

        self.df = self.df.reset_index(drop=True)
        print(f"Loaded {len(self.df)} structures")

        # Load element embeddings with PCA reduction
        self.pca_reducer, self.element_dict = load_element_embeddings(
            h5_path=embedding_h5_path,
            pca_dim=self.pca_dim,
            embedding=embedding,
        )

        # Load composition embeddings just to get the dimension
        _, comp_element_dict = load_element_embeddings(embedding_h5_path, pca_dim=None, embedding=str(embedding_composition))
        self.comp_dim = next(iter(comp_element_dict.values())).shape[0]
        self.comp_element_dict = comp_element_dict

        # Build element_to_idx mapping for 89 elements (standard periodic table)
        # Using a fixed ordering: H, He, Li, Be, B, C, N, O, F, Ne, Na, Mg, Al, Si, P, S, Cl, Ar,
        # K, Ca, Sc, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Ga, Ge, As, Se, Br, Kr, Rb, Sr, Y, Zr,
        # Nb, Mo, Tc, Ru, Rh, Pd, Ag, Cd, In, Sn, Sb, Te, I, Xe, Cs, Ba, La, Ce, Pr, Nd, Pm,
        # Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb, Lu, Hf, Ta, W, Re, Os, Ir, Pt, Au, Hg, Tl, Pb, Bi, Po, At, Rn
        self.element_list = [
            'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
            'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
            'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
            'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
            'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
            'In', 'Sn', 'Sb', 'Te', 'I', 'Xe',
            'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy',
            'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt',
            'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn'
        ]
        self.element_to_idx = {elem: idx for idx, elem in enumerate(self.element_list)}

        # Get composition embedding dimension
        self.comp_dim = next(iter(self.comp_element_dict.values())).shape[0]

        # Disk-based cache for all precomputed features and targets
        # Saved in a 'cache/' subdirectory next to the dataset code, not next to the parquet
        parquet_stem = self.parquet_path.stem
        suffix = f"_n{n_samples}" if n_samples is not None else "_full"
        cache_dir = Path(__file__).parent.parent / "cache"
        cache_dir.mkdir(exist_ok=True)
        emb_tag = f"{self.embedding}_d{self.chem_dim}_k{self.k}_klat{self.k_lat}_comp{self.embedding_composition}"
        self.cache_path = cache_dir / f"{parquet_stem}{suffix}_{emb_tag}{cache_suffix}_cache.h5"
        self._build_cache()
    
    def __len__(self) -> int:
        return len(self.df)
    
    def _build_cache(self):
        """Build or load the disk-based h5 cache for all features and targets.

        Pre-populates the entire cache in the main process (parallelized across
        n_workers CPUs) before DataLoader workers are forked. Workers then only
        read from the cache (never write), avoiding HDF5 file locking issues on GPFS.
        """
        n = len(self.df)

        # Check if valid cache already exists
        if self.cache_path.exists():
            with h5py.File(self.cache_path, 'r') as f:
                if (f['sg'].shape[0] == n
                    and f['chem_emb'].shape[2] == self.chem_dim
                    and f['amd_geom'].shape[1] == self.k
                    and f['amd_lat'].shape[1] == self.k_lat
                    and 'lattice_params' in f
                    and 'occupation' in f
                    and 'r_vector' in f
                    and 'pymatgen_prim_params' in f
                    and 'composition_histogram' in f
                    and 'assignment_matrix' in f):
                    cached_flags = f['cached'][:].copy()
                    cached_count = int(cached_flags.sum())
                    if cached_count == n:
                        print(f"Cache fully populated: {self.cache_path} ({n}/{n} entries)")
                        return
                    else:
                        print(f"Cache partially populated ({cached_count}/{n}), completing...")
                else:
                    cached_flags = None
                    print(f"Cache dimensions mismatch or missing new fields, rebuilding...")
            # File is now closed — safe to open in write mode
            if cached_flags is not None:
                missing = [i for i in range(n) if not cached_flags[i]]
                self._populate_indices(missing, initial=int(cached_flags.sum()), total=n)
                return

        # Create fresh cache and populate all entries
        print(f"Building target cache at {self.cache_path} using {self.n_workers} workers...")

        # Compute actual R vector size from first sample to handle XTALDIST composition embedding
        # This avoids dimension mismatches
        first_task = [(0, self.df.iloc[0]["cell"], self.df.iloc[0]["positions"], self.df.iloc[0]["atomic_numbers"])]
        _worker_init(self.element_dict, self.k, self.k_lat, self.chem_dim, self.pca_dim, self.embedding, self.embedding_composition, self.embedding_h5_path, self.element_to_idx, self.comp_element_dict)
        result = _compute_features_worker(first_task[0])
        if result[1] is not None:
            r_vector_len = result[1].shape[0]
            print(f"Detected R vector dimension from first sample: {r_vector_len}")
        else:
            # Fallback to calculated size (includes Gaussian descriptors)
            # Gaussian dim = len(DEFAULT_SIGMAS) * embedding_dim = 5 * pca_dim for PCA embeddings
            gauss_dim = 5 * self.pca_dim if self.pca_dim else 5
            r_vector_len = 2 * self.k + self.k_lat + 2 + self.comp_dim + gauss_dim
            print(f"Using calculated R vector dimension: {r_vector_len}")
        with h5py.File(self.cache_path, 'w') as f:
            f.create_dataset('r_vector', shape=(n, r_vector_len), dtype='float32', fillvalue=0)
            f.create_dataset('amd_geom', shape=(n, self.k), dtype='float32', fillvalue=0)
            f.create_dataset('amd_chem', shape=(n, self.k), dtype='float32', fillvalue=0)
            f.create_dataset('amd_lat', shape=(n, self.k_lat), dtype='float32', fillvalue=0)
            f.create_dataset('lattice_params', shape=(n, 6), dtype='float32', fillvalue=0)
            f.create_dataset('pymatgen_prim_params', shape=(n, 6), dtype='float32', fillvalue=0)
            f.create_dataset('wyckoff_hist', shape=(n, 27), dtype='float32', fillvalue=0)
            f.create_dataset('chem_emb', shape=(n, 27, self.chem_dim), dtype='float32', fillvalue=0)
            f.create_dataset('occupation', shape=(n, 27), dtype='float32', fillvalue=0)
            f.create_dataset('sg', shape=(n,), dtype='int32', fillvalue=0)
            f.create_dataset('count', shape=(n,), dtype='int32', fillvalue=0)
            f.create_dataset('composition_histogram', shape=(n, 89), dtype='float32', fillvalue=0)
            f.create_dataset('assignment_matrix', shape=(n, 89, 27), dtype='float32', fillvalue=0)
            f.create_dataset('cached', shape=(n,), dtype='bool', fillvalue=False)

        self._populate_indices(list(range(n)), initial=0, total=n)
        print(f"Cache fully populated for {n} structures")
    
    def _populate_indices(self, indices, initial: int, total: int):
        """Compute features for the given indices in parallel and write to the h5 cache.
        
        Computation is distributed across n_workers processes. Results are written
        to the cache from the main process in batches (single open handle), avoiding
        per-item file open/close overhead and concurrent-write locking on GPFS.
        """
        if not indices:
            return
        
        # Build lightweight tasks (raw arrays only — cheap to pickle)
        tasks = (
            (idx, self.df.iat[idx, self.df.columns.get_loc('cell')],
             self.df.iat[idx, self.df.columns.get_loc('positions')],
             self.df.iat[idx, self.df.columns.get_loc('atomic_numbers')])
            for idx in indices
        )
        
        write_batch = []
        batch_size = 512  # flush to disk every N completed structures
        
        def _flush(batch, h5f):
            for r in batch:
                if r[1] is None:
                    print(f"Error building structure {r[0]}: {r[2]}")
                    continue
                idx, r_vector, amd_geom, amd_chem, amd_lat, lattice_params, pymatgen_prim_params, wyck, chem, occupation, sg, count, comp_hist, assign_mat = r
                h5f['r_vector'][idx] = r_vector
                h5f['amd_geom'][idx] = amd_geom
                h5f['amd_chem'][idx] = amd_chem
                h5f['amd_lat'][idx] = amd_lat
                h5f['lattice_params'][idx] = lattice_params
                h5f['pymatgen_prim_params'][idx] = pymatgen_prim_params
                h5f['wyckoff_hist'][idx] = wyck
                h5f['chem_emb'][idx] = chem
                h5f['occupation'][idx] = occupation
                h5f['sg'][idx] = sg
                h5f['count'][idx] = count
                h5f['composition_histogram'][idx] = comp_hist
                h5f['assignment_matrix'][idx] = assign_mat
                h5f['cached'][idx] = True

        init_args = (self.element_dict, self.k, self.k_lat, self.chem_dim, self.pca_dim, self.embedding, self.embedding_composition, self.embedding_h5_path, self.element_to_idx, self.comp_element_dict)
        with mp.Pool(
            processes=self.n_workers,
            initializer=_worker_init,
            initargs=init_args
        ) as pool, h5py.File(self.cache_path, 'a') as h5f:
            pbar = tqdm(total=total, initial=initial, desc="Building cache")
            for result in pool.imap_unordered(_compute_features_worker, tasks, chunksize=8):
                write_batch.append(result)
                pbar.update(1)
                if len(write_batch) >= batch_size:
                    _flush(write_batch, h5f)
                    h5f.flush()
                    write_batch = []
            if write_batch:
                _flush(write_batch, h5f)
                h5f.flush()
            pbar.close()
    
    def _compute_and_cache_idx(self, idx: int):
        """Compute features for a single structure and save to cache."""
        row = self.df.iloc[idx]
        try:
            cell = np.array([list(v) for v in row["cell"]], dtype=float)
            positions = np.array([list(v) for v in row["positions"]], dtype=float)
            atomic_numbers = np.array(row["atomic_numbers"], dtype=int)
            lattice = Lattice(cell)
            structure = Structure(
                lattice=lattice,
                species=atomic_numbers,
                coords=positions,
                coords_are_cartesian=True
            )
        except Exception as e:
            print(f"Error building structure {idx}: {e}")
            return

        r_vector, amd_geom, amd_chem, amd_lat, lattice_params, pymatgen_prim_params = compute_r_vector_and_components(
            structure,
            element_dict=self.element_dict,
            k=self.k,
            k_lat=self.k_lat,
            embedding=self.embedding,
            embedding_composition=self.embedding_composition,
            pca_dim=self.pca_dim,
            h5_path=self.embedding_h5_path,
        )
        count = len(structure)
        wyckoff_hist, chem_emb, sg, occupation = get_wyckoff_and_chemistry_targets(
            structure, self.element_dict, chem_dim=self.chem_dim
        )
        composition_histogram, assignment_matrix = get_composition_histogram_and_assignment_matrix(
            structure,
            self.element_to_idx,
            wyckoff_hist,
            occupation,
            sg
        )

        with h5py.File(self.cache_path, 'a') as f:
            f['r_vector'][idx] = r_vector.astype(np.float32)
            f['amd_geom'][idx] = amd_geom.astype(np.float32)
            f['amd_chem'][idx] = amd_chem.astype(np.float32)
            f['amd_lat'][idx] = amd_lat.astype(np.float32)
            f['lattice_params'][idx] = lattice_params.astype(np.float32)
            f['pymatgen_prim_params'][idx] = pymatgen_prim_params.astype(np.float32)
            f['wyckoff_hist'][idx] = wyckoff_hist.astype(np.float32)
            f['chem_emb'][idx] = chem_emb.astype(np.float32)
            f['occupation'][idx] = occupation.astype(np.float32)
            f['sg'][idx] = sg
            f['count'][idx] = count
            f['composition_histogram'][idx] = composition_histogram.astype(np.float32)
            f['assignment_matrix'][idx] = assignment_matrix.astype(np.float32)
            f['cached'][idx] = True
    
    def __getitem__(self, idx: int) -> dict:
        """
        Get a single sample.

        Returns:
            Dictionary containing:
                - r_vector: (2k + k_lat + 2 + D + G,) full R vector from XTALDIST
                  (D = composition embedding dim, G = Gaussian descriptor dim)
                - amd_geom: (k,) geometric AMD (normalized)
                - amd_chem: (k,) chemical AMD (spatially ordered)
                - amd_lat: (k_lat,) lattice AMD (normalized)
                - lattice_params: (6,) recovered lattice parameters [a, b, c, alpha, beta, gamma]
                - pymatgen_prim_params: (6,) pymatgen primitive cell parameters
                - count: scalar (number of atoms)
                - sg: scalar (space group number)
                - wyckoff_hist: (27,) Wyckoff histogram
                - occupation: (27,) occupation fractions per Wyckoff site
                - chem_emb: (embedding_dim,) chemical embedding
                - composition_histogram: (89,) composition histogram
                - assignment_matrix: (89, 27) true assignment matrix
        """
        # Read from pre-populated cache (workers only read, never write)
        with h5py.File(self.cache_path, 'r') as f:
            if not f['cached'][idx]:
                raise RuntimeError(f"Cache entry {idx} not populated. Cache build may have failed.")
            return {
                'r_vector': f['r_vector'][idx].astype(np.float32),
                'amd_geom': f['amd_geom'][idx].astype(np.float32),
                'amd_chem': f['amd_chem'][idx].astype(np.float32),
                'amd_lat': f['amd_lat'][idx].astype(np.float32),
                'lattice_params': f['lattice_params'][idx].astype(np.float32),
                'pymatgen_prim_params': f['pymatgen_prim_params'][idx].astype(np.float32),
                'count': int(f['count'][idx]),
                'sg': int(f['sg'][idx]),
                'wyckoff_hist': f['wyckoff_hist'][idx].astype(np.float32),
                'occupation': f['occupation'][idx].astype(np.float32),
                'chem_emb': f['chem_emb'][idx].astype(np.float32),
                'composition_histogram': f['composition_histogram'][idx].astype(np.float32),
                'assignment_matrix': f['assignment_matrix'][idx].astype(np.float32)
            }


def collate_fn(batch: List[dict]) -> dict:
    """
    Collate function for DataLoader.

    Args:
        batch: List of sample dictionaries

    Returns:
        Batched dictionary with torch tensors
    """
    r_vector = torch.stack([torch.from_numpy(s['r_vector']) for s in batch])
    lattice_params = torch.stack([torch.from_numpy(s['lattice_params']) for s in batch])
    count = torch.tensor([s['count'] for s in batch], dtype=torch.long)
    sg = torch.tensor([s['sg'] for s in batch], dtype=torch.long)
    wyckoff_hist = torch.stack([torch.from_numpy(s['wyckoff_hist']) for s in batch])
    occupation = torch.stack([torch.from_numpy(s['occupation']) for s in batch])
    chem_emb = torch.stack([torch.from_numpy(s['chem_emb']) for s in batch])
    composition_histogram = torch.stack([torch.from_numpy(s['composition_histogram']) for s in batch])
    assignment_matrix = torch.stack([torch.from_numpy(s['assignment_matrix']) for s in batch])

    return {
        'r_vector': r_vector,
        'lattice_params': lattice_params,
        'count': count,
        'sg': sg,
        'wyckoff_hist': wyckoff_hist,
        'occupation': occupation,
        'chem_emb': chem_emb,
        'composition_histogram': composition_histogram,
        'assignment_matrix': assignment_matrix
    }


if __name__ == "__main__":
    # Test the dataset on a small sample
    parquet_path = str(Path(__file__).parent / "data" / "alex_mp_20" / "val.parquet")
    from xtaldist.embeddings import DATA_DIR
    embedding_h5_path = str(DATA_DIR / "global_mean_embeddings.h5")

    dataset = AlexandriaDataset(
        parquet_path,
        n_samples=10,
        k=200,
        k_lat=200,
        chem_dim=40,
        embedding="mattervial_pca",
        embedding_h5_path=embedding_h5_path,
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Get a sample
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    for key, val in sample.items():
        print(f"  {key}: shape {val.shape if hasattr(val, 'shape') else type(val)}")
    
    # Test DataLoader
    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn, shuffle=True)
    
    print(f"\nDataLoader batches: {len(dataloader)}")
    batch = next(iter(dataloader))
    print(f"Batch keys: {batch.keys()}")
    for key, val in batch.items():
        print(f"  {key}: shape {val.shape}")
