"""MACE-MP calculator from the cached checkpoints (no download on compute nodes), float64.

Replaces CALC of mace_motif_solver.py (his bundle), which builds mace_mp(model="small", device="cpu") at import.
Model calls run on the GPU; device "cpu" is refused unless allow_cpu=True (login-node import test only).
"""
from __future__ import annotations

from pathlib import Path

MODELS = {"small": Path.home() / ".cache/mace/20231210mace128L0_energy_epoch249model",
          "medium-0b3": Path.home() / ".cache/mace/macemp0b3mediummodel"}


def get_calc(model="small", device="cuda", allow_cpu=False):
    import torch
    if device == "cpu" and not allow_cpu:
        raise RuntimeError("MACE on CPU refused (model calls run on the GPU); pass allow_cpu for import tests")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for MACE")
    path = MODELS[model]
    if not path.exists():
        raise FileNotFoundError(path)
    from mace.calculators import mace_mp
    return mace_mp(model=str(path), device=device, default_dtype="float64")
