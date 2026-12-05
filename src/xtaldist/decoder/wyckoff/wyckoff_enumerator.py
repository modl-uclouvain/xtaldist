#!/usr/bin/env python3
"""Enumerate valid primitive-cell Wyckoff orbit distributions."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF


@dataclass(frozen=True)
class EnumerationResult:
    candidates: np.ndarray
    space_group: int
    atom_count: int
    active_indices: tuple
    primitive_multiplicities: tuple
    truncated: bool
    elapsed_seconds: float

    @property
    def num_candidates(self):
        return int(self.candidates.shape[0])


def _integer_multiplicity(value, sg, letter):
    rounded = int(round(float(value)))
    if rounded < 1 or not np.isclose(float(value), rounded, atol=1e-8, rtol=0.0):
        raise ValueError(
            f"Primitive multiplicity for SG {sg}, Wyckoff {letter} is not a positive integer: {value}"
        )
    return rounded


def enumerate_wyckoff_candidates(atom_count, space_group, max_candidates=None, timeout=None, database=None):
    atom_count = int(atom_count)
    space_group = int(space_group)
    if atom_count < 1:
        raise ValueError(f"atom_count must be positive, received {atom_count}")
    if not 1 <= space_group <= 230:
        raise ValueError(f"space_group must be in [1, 230], received {space_group}")
    if max_candidates is not None and max_candidates < 1:
        raise ValueError("max_candidates must be positive when provided")
    database = database or get_real_wyckoff_database()
    mask = database.get_mask(space_group).numpy().astype(bool)
    active_indices = np.flatnonzero(mask).tolist()
    if not active_indices:
        raise ValueError(f"No Wyckoff positions are available for space group {space_group}")

    multiplicities = {}
    for index in active_indices:
        letter = IDX_TO_WYCKOFF[index]
        multiplicities[index] = _integer_multiplicity(
            database.get_primitive_multiplicity(space_group, letter), space_group, letter
        )
    active_indices.sort(key=lambda index: (-multiplicities[index], index))
    start = time.monotonic()
    candidates = []
    truncated = False
    current = np.zeros(27, dtype=np.int32)

    def recurse(position, remaining):
        nonlocal truncated
        if timeout is not None and time.monotonic() - start > timeout:
            truncated = True
            return
        if max_candidates is not None and len(candidates) >= max_candidates:
            truncated = True
            return
        if position == len(active_indices):
            if remaining == 0:
                candidates.append(current.copy())
            return
        index = active_indices[position]
        multiplicity = multiplicities[index]
        max_orbits = remaining // multiplicity
        for orbit_count in range(max_orbits, -1, -1):
            current[index] = orbit_count
            recurse(position + 1, remaining - orbit_count * multiplicity)
            if truncated:
                return
        current[index] = 0

    recurse(0, atom_count)
    if candidates:
        matrix = np.unique(np.stack(candidates, axis=0), axis=0)
        order = np.lexsort(matrix[:, ::-1].T)
        matrix = matrix[order]
    else:
        matrix = np.empty((0, 27), dtype=np.int32)
    elapsed = time.monotonic() - start
    return EnumerationResult(
        candidates=matrix,
        space_group=space_group,
        atom_count=atom_count,
        active_indices=tuple(sorted(active_indices)),
        primitive_multiplicities=tuple(multiplicities[index] for index in sorted(active_indices)),
        truncated=truncated,
        elapsed_seconds=elapsed,
    )


def validate_candidates(result, database=None):
    database = database or get_real_wyckoff_database()
    mask = database.get_mask(result.space_group).numpy().astype(bool)
    multiplicities = np.zeros(27, dtype=np.int32)
    for index in np.flatnonzero(mask):
        letter = IDX_TO_WYCKOFF[int(index)]
        multiplicities[index] = _integer_multiplicity(
            database.get_primitive_multiplicity(result.space_group, letter),
            result.space_group,
            letter,
        )
    if result.candidates.ndim != 2 or result.candidates.shape[1] != 27:
        return False
    if np.any(result.candidates < 0) or np.any(result.candidates[:, ~mask] != 0):
        return False
    if np.any(result.candidates @ multiplicities != result.atom_count):
        return False
    if len(np.unique(result.candidates, axis=0)) != result.num_candidates:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Enumerate valid Wyckoff orbit distributions")
    parser.add_argument("--n", type=int, required=True, dest="atom_count")
    parser.add_argument("--sg", type=int, required=True, dest="space_group")
    parser.add_argument("--max_candidates", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = enumerate_wyckoff_candidates(
        args.atom_count,
        args.space_group,
        max_candidates=args.max_candidates,
        timeout=args.timeout,
    )
    if not validate_candidates(result):
        raise RuntimeError("Enumerator returned an invalid candidate set")
    payload = {
        "space_group": result.space_group,
        "atom_count": result.atom_count,
        "num_candidates": result.num_candidates,
        "active_indices": list(result.active_indices),
        "primitive_multiplicities": list(result.primitive_multiplicities),
        "truncated": result.truncated,
        "elapsed_seconds": result.elapsed_seconds,
        "candidates": result.candidates.tolist(),
    }
    text = json.dumps(payload, indent=2)
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
