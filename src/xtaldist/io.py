"""
CIF ingestion and site-level embedding projection.
All structure handling is done through pymatgen.
"""

from pathlib import Path
from typing import Union
import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def load_structure(cif_path: Union[str, Path]) -> Structure:
    parser = CifParser(str(cif_path), occupancy_tolerance=1.0)
    structures = parser.parse_structures(primitive=False)
    if not structures:
        raise ValueError(f"No structure found in {cif_path}")
    return structures[0]


def standardize(structure: Structure) -> Structure:
    """Reduce to the primitive standard cell to remove cell-choice ambiguity."""
    sga = SpacegroupAnalyzer(structure)
    return sga.get_primitive_standard_structure()


def site_embedding(site, embeddings: dict[str, np.ndarray]) -> np.ndarray:
    """
    Occupancy-weighted elemental embedding for a (possibly disordered) site.
    For a site with {'Li': 0.7, 'Na': 0.3} the result is 0.7·e_Li + 0.3·e_Na,
    re-normalised to unit length so mixed sites are comparable to pure sites
    when chemical distances are computed.
    """
    vec: Union[np.ndarray, None] = None
    for sp, occ in site.species.items():
        e = embeddings[sp.symbol]
        vec = occ * e if vec is None else vec + occ * e
    if vec is None:
        raise ValueError(f"Site has no species: {site}")
    norm = np.linalg.norm(vec)
    # Unit-normalisation rescales mixed-site averages for comparability in
    # chemical distances, but for a 1-D embedding it reduces to sign(vec),
    # which would collapse every positive scalar embedding (e.g. the
    # modified-Pettifor scale) to +1 and zero out all downstream chemical
    # terms.  Skip it for d=1.
    if norm > 0 and vec.shape[0] > 1:
        return vec / norm
    return vec


def structure_site_embeddings(
    structure: Structure, embeddings: dict[str, np.ndarray]
) -> np.ndarray:
    """Returns (m, d) array of per-site embedding vectors."""
    return np.stack([site_embedding(s, embeddings) for s in structure])
