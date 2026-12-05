"""
Real Wyckoff Database Implementation using the 'wyckoff' PyPI package.

This module extracts exact algebraic Wyckoff positions from the standard database,
allowing the deterministic optimizer to evaluate exact symmetry coordinates on the fly.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import sys
import re
from pathlib import Path

try:
    # The local xtaldist_inv/wyckoff/ directory can shadow the pip-installed
    # 'wyckoff' package.  Temporarily prepend site-packages to sys.path so
    # the real package is imported, then restore the original path.
    import site as _site
    _saved_path = sys.path[:]
    for _sp in _site.getsitepackages() + [_site.getusersitepackages()]:
        if (Path(_sp) / "wyckoff").is_dir():
            sys.path.insert(0, _sp)
            break
    import wyckoff
    sys.path = _saved_path
    WYCKOFF_PKG_AVAILABLE = True
except ImportError:
    try:
        sys.path = _saved_path
    except NameError:
        pass
    WYCKOFF_PKG_AVAILABLE = False
    print("⚠️ CRITICAL ERROR: The 'wyckoff' package is not installed.")
    print("Please run: pip install wyckoff")
    sys.exit(1)


@dataclass
class WyckoffPosition:
    """Data class for a single Wyckoff position."""
    letter: str
    multiplicity: int
    algebraic_coordinates: List[str]  # e.g., ["x, y, z", "-x, -y, z+1/2"]
    free_params: List[str]  # e.g., ['x', 'y']


class RealWyckoffDatabase:
    """
    Real Wyckoff database wrapper.
    """
    
    def __init__(self, **kwargs):
        """Initializes the database from the standard 'wyckoff' library."""
        if not WYCKOFF_PKG_AVAILABLE:
            raise RuntimeError("Please run 'pip install wyckoff' to use the real database.")
            
        # Load the raw dictionary from the wyckoff package
        self.raw_db = wyckoff.WyckoffDatabase().data
        
        self.wyckoff_letters = list("abcdefghijklmnopqrstuvwxyzα")
        self.letter_to_idx = {letter: idx for idx, letter in enumerate(self.wyckoff_letters)}
        self.idx_to_letter = {idx: letter for letter, idx in self.letter_to_idx.items()}
        
        self.wyckoff_data: Dict[int, Dict[str, WyckoffPosition]] = {}
        self.mask_tensor: Optional[torch.Tensor] = None
        
        self._build_database()
        
    def _build_database(self):
        """Builds the internal mapped dictionary and identifies free parameters."""
        for sg_num in range(1, 231):
            sg_str = str(sg_num)
            
            # The wyckoff package might not have data for some SGs without specific variations.
            # Standard indexing usually grabs the default variation.
            try:
                sg_obj = self.raw_db[sg_str]
            except KeyError:
                continue
                
            w_dict = {}
            for wp in sg_obj.wyckoff_positions:
                letter = wp.letter
                mult = wp.multiplicity
                
                alg_coords = []
                free_params = set()
                
                # Parse algebraic arrays into clean strings
                for pos in wp.positions:
                    if isinstance(pos, list):
                        coord_str = ", ".join(str(p) for p in pos)
                    else:
                        coord_str = str(pos)
                        
                    alg_coords.append(coord_str)
                    
                    if 'x' in coord_str: free_params.add('x')
                    if 'y' in coord_str: free_params.add('y')
                    if 'z' in coord_str: free_params.add('z')
                    
                w_dict[letter] = WyckoffPosition(
                    letter=letter,
                    multiplicity=mult,
                    algebraic_coordinates=alg_coords,
                    free_params=sorted(list(free_params))
                )
                
            self.wyckoff_data[sg_num] = w_dict
            
        self._build_mask_tensor()
    
    def _build_mask_tensor(self):
        """Build the binary mask tensor for all space groups."""
        masks = []
        for sg_num in range(1, 231):
            mask = torch.zeros(27, dtype=torch.float32)
            if sg_num in self.wyckoff_data:
                for letter in self.wyckoff_data[sg_num].keys():
                    idx = self.letter_to_idx.get(letter)
                    if idx is not None:
                        mask[idx] = 1.0
            masks.append(mask)
        
        self.mask_tensor = torch.stack(masks)  # (230, 27)
    
    def get_mask(self, sg: int) -> torch.Tensor:
        return self.mask_tensor[sg - 1].clone()
    
    def get_multiplicity(self, sg: int, letter: str) -> int:
        if sg not in self.wyckoff_data or letter not in self.wyckoff_data[sg]:
            return 1
        return self.wyckoff_data[sg][letter].multiplicity
    
    def get_space_group_symbol(self, sg: int) -> str:
        """Get the space group symbol (Hermann-Mauguin notation) from the space group number."""
        sg_str = str(sg)
        if sg_str not in self.raw_db:
            return "P1"  # Default fallback
        # The wyckoff package's SpaceGroup object has the symbol as a string attribute
        # Try different possible attribute names
        sg_obj = self.raw_db[sg_str]
        if hasattr(sg_obj, 'symbol'):
            return sg_obj.symbol
        elif hasattr(sg_obj, 'short_name'):
            return sg_obj.short_name
        elif hasattr(sg_obj, 'hermann_mauguin'):
            return sg_obj.hermann_mauguin
        else:
            # Fallback: use str() representation which usually contains the symbol
            return str(sg_obj).split()[-1] if str(sg_obj) else "P1"
    
    # Hardcoded centering factors for all 230 space groups (standard ITA settings)
    # Maps SG number -> Z (lattice points per conventional cell)
    _CENTERING_Z = {
        # Z=2 (I, C, A, B centered)
        5, 8, 9, 12, 15,                         # monoclinic C
        20, 21, 23, 24,                          # orthorhombic C/I
        35, 36, 37, 38, 39, 40, 41,              # orthorhombic C/A
        44, 45, 46,                              # orthorhombic I
        63, 64, 65, 66, 67, 68,                  # orthorhombic C
        71, 72, 73, 74,                          # orthorhombic I
        79, 80, 82, 87, 88,                      # tetragonal I
        97, 98,                                  # tetragonal I
        107, 108, 109, 110,                      # tetragonal I
        119, 120, 121, 122,                      # tetragonal I
        139, 140, 141, 142,                      # tetragonal I
        197, 199, 204, 206,                      # cubic I
        211, 214, 217, 220, 229, 230,            # cubic I
    }
    _CENTERING_R = {
        146, 148, 155, 160, 161, 166, 167,       # trigonal R
    }
    _CENTERING_F = {
        22, 42, 43, 69, 70,                      # orthorhombic F
        196, 202, 203, 209, 210,                 # cubic F
        216, 219, 225, 226, 227, 228,            # cubic F
    }

    def get_centering_factor(self, sg: int) -> int:
        """
        Get the centering factor Z for a space group.
        Uses hardcoded mapping based on standard International Tables settings.
        """
        if sg in self._CENTERING_F:
            return 4
        if sg in self._CENTERING_R:
            return 3
        if sg in self._CENTERING_Z:
            return 2
        return 1
    
    def get_primitive_multiplicity(self, sg: int, letter: str) -> float:
        """
        Get the primitive cell multiplicity for a Wyckoff site.
        Divides the conventional multiplicity by the centering factor Z.
        """
        conv_mult = self.get_multiplicity(sg, letter)
        z = self.get_centering_factor(sg)
        return conv_mult / z
    
    def get_wyckoff_position(self, sg: int, letter: str) -> Optional[WyckoffPosition]:
        if sg not in self.wyckoff_data:
            return None
        return self.wyckoff_data[sg].get(letter)
    
    def get_active_sites(self, wyckoff_hist: torch.Tensor, mask: torch.Tensor) -> List[int]:
        active = (wyckoff_hist > 0) & (mask > 0)
        return torch.where(active)[0].tolist()

    def get_site_coordinates(
        self,
        sg: int,
        letter: str,
        free_params: Optional[Dict[str, float]] = None
    ) -> List[Tuple[float, float, float]]:
        """
        Evaluates the exact mathematical algebraic Wyckoff strings dynamically.
        """
        wyckoff_pos = self.get_wyckoff_position(sg, letter)
        if wyckoff_pos is None:
            return [(0.0, 0.0, 0.0)]
        
        if free_params is None:
            free_params = {}
            
        # We assign slightly asymmetric noise (0.123, 0.234, 0.345) instead of 0.5.
        # If we use 0.5, PyMatGen might collapse general positions into special positions 
        # and fail the SpacegroupAnalyzer test.
        env = {
            'x': free_params.get('x', 0.123),
            'y': free_params.get('y', 0.234),
            'z': free_params.get('z', 0.345)
        }
        
        evaluated_coords = []
        for coord_string in wyckoff_pos.algebraic_coordinates:
            try:
                parts = [p.strip() for p in coord_string.split(',')]
                
                val_xyz = []
                for p in parts:
                    # Fix implicit multiplication formatting if needed (e.g. '2x' -> '2*x')
                    clean_p = re.sub(r'(\d)([xyz])', r'\1*\2', p)
                    
                    # Safely evaluate mathematical expressions like '-x+1/2'
                    val = eval(clean_p, {"__builtins__": None}, env) % 1.0
                    val_xyz.append(val)
                
                evaluated_coords.append((val_xyz[0], val_xyz[1], val_xyz[2]))
                
            except Exception as e:
                print(f"Failed to parse algebraic coordinate '{coord_string}': {e}")
                evaluated_coords.append((0.0, 0.0, 0.0))
                
        return evaluated_coords


# Global database instance
_real_wyckoff_db = None

def get_real_wyckoff_database(**kwargs) -> RealWyckoffDatabase:
    """Get the global real Wyckoff database instance (kwargs ignored, included for backward compatibility)."""
    global _real_wyckoff_db
    if _real_wyckoff_db is None:
        _real_wyckoff_db = RealWyckoffDatabase()
    return _real_wyckoff_db


if __name__ == "__main__":
    db = get_real_wyckoff_database()
    
    print("Mask tensor shape:", db.mask_tensor.shape)
    
    # Test Space Group 225 (Fd-3m)
    print(f"\nEvaluating SG 225 (Fd-3m), Site 'e'...")
    wp_e = db.get_wyckoff_position(225, 'e')
    print(f"Multiplicity: {wp_e.multiplicity}")
    print(f"Free Params: {wp_e.free_params}")
    print(f"Algebraic Rule: {wp_e.algebraic_coordinates[0]}")
    
    coords = db.get_site_coordinates(225, 'e', free_params={'x': 0.123})
    print(f"Generated {len(coords)} coordinates. First 3:")
    for c in coords[:3]:
        print(f"  [{c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}]")
