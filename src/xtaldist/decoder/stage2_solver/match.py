"""Matchers of the solver comparison. The ground truth is always the first argument.

default  ours: StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True), ltol 0.2, stol 0.3, angle 5
strict   his MATCH: StructureMatcher(ltol=0.05, stol=0.1, angle_tol=2, primitive_cell=True, scale=False),
         attempt_supercell False
Each has a full variant (species compared) and a framework variant (species ignored).
"""
from __future__ import annotations

_M = None


def matchers():
    global _M
    if _M is None:
        from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
        d = dict(primitive_cell=True, scale=False, attempt_supercell=True)
        s = dict(ltol=0.05, stol=0.1, angle_tol=2, primitive_cell=True, scale=False)
        _M = {"default": StructureMatcher(**d), "strict": StructureMatcher(**s),
              "default_fw": StructureMatcher(**d, comparator=FrameworkComparator()),
              "strict_fw": StructureMatcher(**s, comparator=FrameworkComparator())}
    return _M


def match_all(gt, s, keys=("default", "strict", "default_fw", "strict_fw")):
    out = {}
    for k in keys:
        try:
            out[k] = int(bool(matchers()[k].fit(gt, s))) if s is not None else 0
        except Exception:  # noqa: BLE001
            out[k] = 0
    return out
