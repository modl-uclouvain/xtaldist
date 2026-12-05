"""Learned baseline representations (Roost, ORB).

These require heavy optional dependencies:
- RoostRep: ``mattervial`` package
- OrbRep: ``orb-models``, ``torch``, ``ase`` (orb_env conda env)

All imports are lazy — the module loads without these packages installed.
Install with: ``pip install xtaldist[baselines-learned]``.
"""

from __future__ import annotations

import logging

import numpy as np

from ._base import (
    BaseBaselineRep,
    has_fractional_occupancy,
    stochastic_discretize,
    structure_seed,
)

logger = logging.getLogger(__name__)


class RoostRep(BaseBaselineRep):
    """Composition-only GNN baseline (Roost, via MatterVial).

    Fractional-occupancy (disordered) structures are supported natively:
    get_RoostFeatures converts Structure -> Composition, and pymatgen
    Composition handles non-integer amounts.

    supports_batch = True because get_features reloads the model checkpoint
    on every call — batching a whole pair into one call makes the overhead
    smaller.
    """

    supports_batch = True

    def __init__(self, model_type: str = "mpgap", **_unused):
        from mattervial.featurizers.composition import RoostModelFeaturizer

        self.name = f"roost_{model_type}"
        self._model_type = model_type
        self._featurizer = RoostModelFeaturizer(model_type=model_type)
        logger.info(f"RoostRep({model_type}) initialized in this worker")

    def blocks_batch(self, structures) -> list[dict[str, np.ndarray]]:
        import pandas as pd

        n = len(structures)
        series = pd.Series(
            [s.composition.formula for s in structures],
            index=[str(i) for i in range(n)],
        )
        df = self._featurizer.get_features(series)
        feat_cols = [c for c in df.columns if c.startswith("ROOST_")]
        if not feat_cols:
            raise RuntimeError("Roost returned no ROOST_* feature columns")
        if "material_id" in df.columns:
            df = df.set_index("material_id")
        df = df.reindex([str(i) for i in range(n)])
        if df[feat_cols].isna().any().any():
            raise RuntimeError("Roost features missing for some structures")
        mat = df[feat_cols].to_numpy(dtype=float)
        return [{"roost": mat[i]} for i in range(n)]

    def blocks(self, structure) -> dict[str, np.ndarray]:
        return self.blocks_batch([structure])[0]


# ---------------------------------------------------------------------------
# ORB v3 with soft (occupancy-weighted) atom embeddings for disordered sites
# ---------------------------------------------------------------------------

N_ELEMENTS = 118


def _orb_load_model(device: str = "cpu", precision: str = "float32-high"):
    """Load pretrained ORB v3 and patch featurize_nodes for soft embeddings."""
    import torch
    from orb_models.forcefield import pretrained

    orbff = pretrained.orb_v3_conservative_inf_omat(
        device=torch.device(device), precision=precision, compile=False
    )
    gns = orbff.model

    W = gns.atom_emb.embeddings.weight

    def featurize_nodes_soft(batch):
        one_hot = batch.node_features["atomic_numbers_embedding"]
        atomic_embedding = one_hot.to(W.dtype) @ W[:N_ELEMENTS]
        feature_names = [
            k for k in gns.node_feature_names if k != "feat"
        ]
        return torch.cat(
            [atomic_embedding,
             *[batch.node_features[k] for k in feature_names]],
            dim=-1,
        )

    gns.featurize_nodes = featurize_nodes_soft
    return orbff


def _orb_soft_onehot(structure, dtype=np.float32) -> np.ndarray:
    """(n_sites, 118) occupancy-weighted soft one-hot."""
    n = len(structure)
    S = np.zeros((n, N_ELEMENTS), dtype=dtype)
    for i, site in enumerate(structure):
        for el, occ in site.species.items():
            S[i, el.Z] += float(occ)
    return S


def _orb_structure_to_graph(structure, orbff):
    """pymatgen Structure (possibly disordered) -> ORB AtomGraphs."""
    import torch
    from ase import Atoms
    from orb_models.forcefield import atomic_system

    numbers = np.array(
        [
            max(site.species.items(), key=lambda kv: kv[1])[0].Z
            for site in structure
        ],
        dtype=int,
    )
    atoms = Atoms(
        numbers=numbers,
        positions=np.asarray(structure.cart_coords),
        cell=np.asarray(structure.lattice.matrix),
        pbc=True,
    )
    atoms.info["node_features"] = {
        "atomic_numbers_embedding": torch.from_numpy(
            _orb_soft_onehot(structure)
        )
    }
    return atomic_system.ase_atoms_to_atom_graphs(
        atoms, orbff.system_config, device=None
    )


def _orb_embedding(structure, orbff) -> np.ndarray:
    """Mean-pooled node embeddings from atom_emb + encoder + each GNN stack."""
    import torch

    gns = orbff.model
    W = gns.atom_emb.embeddings.weight

    graph = _orb_structure_to_graph(structure, orbff)

    pooled = {}
    hooks = []

    def make_hook(name):
        def hook(module, args, output):
            if isinstance(output, torch.Tensor) and output.numel() > 0:
                pooled[name] = output.detach().mean(dim=0).cpu().numpy()
        return hook

    hooks.append(
        gns._encoder._node_fn.mlp.register_forward_hook(
            make_hook("encoder")
        )
    )
    for i, stack in enumerate(gns.gnn_stacks):
        hooks.append(
            stack._node_mlp.mlp.register_forward_hook(make_hook(f"gnn_{i}"))
        )
    try:
        with torch.no_grad():
            gns(graph)
    finally:
        for h in hooks:
            h.remove()

    S = torch.from_numpy(_orb_soft_onehot(structure)).to(W.dtype)
    init = (S @ W[:N_ELEMENTS]).mean(dim=0).cpu().numpy()

    parts = [init, pooled["encoder"]] + [
        pooled[f"gnn_{i}"] for i in range(len(gns.gnn_stacks))
    ]
    return np.concatenate(parts)


class OrbRep(BaseBaselineRep):
    """Structural GNN baseline: ORB v3 with soft atom embeddings.

    Requires the orb_env conda env (orb-models, torch, ase).
    """

    name = "orb"

    def __init__(self, k: int = 40, **_unused):
        self._orbff = _orb_load_model(device="cpu")
        logger.info("OrbRep initialized in this worker")

    def blocks(self, structure) -> dict[str, np.ndarray]:
        return {"orb": _orb_embedding(structure, self._orbff)}
