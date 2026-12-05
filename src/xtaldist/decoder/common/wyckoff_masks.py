"""
Wyckoff Letter Index Mapping

This module provides the letter↔index mapping for Wyckoff positions.
The actual Wyckoff database functionality (masks, multiplicities, coordinates)
is provided by wyckoff_database_real.py which uses the 'wyckoff' PyPI package.

Wyckoff letter mapping:
- a=0, b=1, c=2, d=3, e=4, f=5, g=6, h=7, i=8, j=9, k=10, l=11, m=12
- n=13, o=14, p=15, q=16, r=17, s=18, t=19, u=20, v=21, w=22, x=23, y=24, z=25
- alpha=26
"""

from typing import Dict


# Wyckoff letter to index mapping
WYCKOFF_LETTERS = list("abcdefghijklmnopqrstuvwxyzα")
WYCKOFF_TO_IDX = {letter: idx for idx, letter in enumerate(WYCKOFF_LETTERS)}
IDX_TO_WYCKOFF = {idx: letter for letter, idx in WYCKOFF_TO_IDX.items()}


if __name__ == "__main__":
    # Test the mapping
    print("Wyckoff letter mapping:")
    print(WYCKOFF_TO_IDX)
    print("\nIndex to Wyckoff letter mapping:")
    print(IDX_TO_WYCKOFF)
