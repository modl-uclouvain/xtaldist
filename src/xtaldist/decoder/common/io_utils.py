"""
CIF ingestion and site-level embedding projection.

All structure handling is done through pymatgen.
"""

from __future__ import annotations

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
    For a site with {'Li': 0.7, 'Na': 0.3} the result is 0.7*e_Li + 0.3*e_Na.
    """
    composition = site.species
    # get_el_amt_dict returns {element_symbol: amount} with string keys and floats
    items = composition.get_el_amt_dict()
    if not items:
        raise ValueError(f"Site has no species: {site}")

    # Use the first embedding to get the target dtype and shape
    first_e = np.asarray(next(iter(embeddings.values())), dtype=float)
    vec = np.zeros_like(first_e, dtype=float)
    for symbol, occ in items.items():
        e = np.asarray(embeddings[symbol], dtype=float)
        vec += float(occ) * e
    return vec


def structure_site_embeddings(
    structure: Structure, embeddings: dict[str, np.ndarray]
) -> np.ndarray:
    """Returns (m, d) array of per-site embedding vectors."""
    return np.stack([site_embedding(s, embeddings) for s in structure])
