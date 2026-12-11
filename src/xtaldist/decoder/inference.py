"""User-facing inference interface for the reference crystal decoder.

This module wraps the research pipeline in a small API.  It deliberately keeps
the numerical stages in ``eval_pipeline``/``eval_pipeline_pruned`` rather than
rewriting them, so the inference path remains close to the implementation used
for the paper.  The public API removes the evaluation-only requirements for a
ground-truth cache/parquet row.

The retrieval initialiser is optional.  Because the current retrieval index is
a pickle, it is disabled unless explicitly requested; the long-term public
format should be a safe, versioned table/array format rather than pickle.
"""

from __future__ import annotations

import contextlib
import io
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pymatgen.core import Lattice, Structure

from .artifacts import DecoderArtifacts, artifacts_present, download_artifacts


def rext_length(k: int, k_lat: int, comp_dim: int, gauss_dim: int) -> int:
    """Flat length of the late-fusion ``R_ext`` vector layout."""
    return 1 + 2 * k + 1 + k_lat + comp_dim + gauss_dim


class DecoderInferenceError(RuntimeError):
    """Raised when decoder inference cannot proceed."""


class LatticeRecoveryError(DecoderInferenceError):
    """Raised when the primitive lattice cannot be recovered from AMD_lat."""


@dataclass(frozen=True)
class DecoderConfig:
    """Numerical configuration for single-structure decoder inference.

    Defaults follow the final k = 50 research configuration where practical.
    ``top_k_reconstruct`` can be reduced for quicker interactive use.
    """

    top_n: int = 5
    top_sg: int = 5
    lattice_threshold: float = 0.05
    max_adaptive_threshold: float = 0.15
    wyckoff_base: int = 30
    wyckoff_multiplier: int = 10
    wyckoff_max: int = 300
    wyckoff_temp: float = 1.0
    top_k_reconstruct: int = 25
    top_k_chemistry: int = 2
    geom_early_stop: float = 0.06
    coarse_reject_threshold: float = 0.3
    lattice_fixes: bool = True
    cell_check_either: bool = True
    composition_source: str = "recovered"  # "recovered" or "input"
    lattice_source: str = "recovered"  # "recovered" (paper) or "fit"
    wide_search: bool = True
    exact_stop: float | None = 1e-3
    extend_k: int = 5
    extend_exact_only: bool = True
    chem_scorer: str = "featuriser"  # "featuriser" (paper) or "solver"
    force_jax_polish_first: bool = True
    verbose: bool = False


@dataclass
class PreparedRext:
    vector: np.ndarray
    lattice_params: np.ndarray
    structure: Structure | None = None
    lattice_residual: float | None = None
    input_composition_histogram: np.ndarray | None = None
    lattice_params_source: str = "recovered"


@dataclass
class DecodeCandidate:
    rank: int
    n: int
    sg: int
    joint_score: float
    structure: Structure | None
    amd_geom_error: float
    amd_chem_loss: float = float("inf")
    free_values: list[float] | None = None
    lattice_params: np.ndarray | None = None
    cell_source: str = "fit"


@dataclass
class DecodeResult:
    structure: Structure | None
    best_candidate: DecodeCandidate | None
    candidates: list[DecodeCandidate]
    predicted_n: np.ndarray
    predicted_sg: np.ndarray
    n_probabilities: np.ndarray
    sg_probabilities: np.ndarray
    composition_histogram: np.ndarray
    prepared_input: PreparedRext
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.structure is not None


class CrystalDecoder:
    """Inference interface for the trained k = 50 ``R_ext`` decoder.

    Parameters
    ----------
    artifact_root : path-like, optional
        Root of the unpacked decoder artefact bundle.  If omitted,
        ``XTALDIST_DECODER_HOME`` and then ``~/.cache/xtaldist/decoder-k50``
        are used.
    device : str, optional
        Torch device.  Defaults to CUDA when available, otherwise CPU.
    verify_checksums : bool
        Verify SHA-256 checksums of the three model weights before loading.
    config : DecoderConfig, optional
        Numerical inference configuration.
    use_retrieval : bool
        Seed the coordinate fit with the free Wyckoff parameters of the nearest
        training structures (the paper's retrieval configuration).  Requires the
        retrieval index of the artefact bundle (``retrieval/retrieval_index_k50.npz``).
    """

    def __init__(
        self,
        artifact_root: str | Path | None = None,
        *,
        artifacts: DecoderArtifacts | None = None,
        device: str | None = None,
        verify_checksums: bool = True,
        config: DecoderConfig | None = None,
        use_retrieval: bool = False,
    ) -> None:
        self.config = config or DecoderConfig()
        if self.config.composition_source not in {"recovered", "input"}:
            raise ValueError("composition_source must be 'recovered' or 'input'")
        if self.config.lattice_source not in {"fit", "recovered"}:
            raise ValueError("lattice_source must be 'fit' or 'recovered'")
        if self.config.top_n < 1 or self.config.top_sg < 1:
            raise ValueError("top_n and top_sg must be positive")
        if self.config.chem_scorer not in {"featuriser", "solver"}:
            raise ValueError("chem_scorer must be 'featuriser' or 'solver'")
        self.artifacts = artifacts or DecoderArtifacts.from_root(
            artifact_root,
            verify_checksums=verify_checksums,
            include_retrieval=use_retrieval,
        )
        self.requested_device = device
        self.use_retrieval = use_retrieval
        self._loaded = False
        self._torch = None
        self._ep = None
        self._epp = None
        self._nsg_model = None
        self._wyckoff_model = None
        self._transport_model = None
        self._nsg_config: dict[str, Any] = {}
        self._transport_config: dict[str, Any] = {}
        self._element_dict = None
        self._comp_element_dict = None
        self._comp_recovery = None
        self._retriever = None
        self.device = None

    @classmethod
    def from_pretrained(
        cls, artifact_root: str | Path | None = None, *, download: bool = True, **kwargs
    ) -> "CrystalDecoder":
        """Construct a decoder from the pretrained artefacts.

        If the weights are not found under ``artifact_root`` (default
        ``XTALDIST_DECODER_HOME``, then ``~/.cache/xtaldist/decoder-k50``) and
        ``download`` is true, the bundle is downloaded from Zenodo and unpacked there.
        """
        if download and kwargs.get("artifacts") is None and not artifacts_present(artifact_root):
            download_artifacts(artifact_root)
        return cls(artifact_root, **kwargs)

    # ------------------------------------------------------------------
    # Loading and input preparation
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        try:
            import torch
        except ImportError as exc:
            raise DecoderInferenceError(
                "torch is required for decoder inference; install xtaldist with the 'decoder' extra"
            ) from exc

        # The research implementation uses flat sibling-module imports.  Register
        # the decoder directory and alias the package module before importing the
        # pruned pipeline so both import styles resolve to the same module object.
        decoder_dir = str(Path(__file__).resolve().parent)
        if decoder_dir not in sys.path:
            sys.path.insert(0, decoder_dir)
        from . import eval_pipeline as ep
        sys.modules.setdefault("eval_pipeline", ep)
        from . import eval_pipeline_pruned as epp

        self._torch = torch
        self._ep = ep
        self._epp = epp
        epp.LATTICE_FIXES = self.config.lattice_fixes
        epp.CELL_CHECK_EITHER = self.config.cell_check_either

        if self.requested_device is not None:
            device = torch.device(self.requested_device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self._nsg_model, self._nsg_config = ep.load_nsg_model(self.artifacts.nsg_checkpoint, device)
        self._wyckoff_model, wyckoff_config = ep.load_wyckoff_model(self.artifacts.wyckoff_checkpoint, device)
        self._transport_model, self._transport_config = ep.load_transport_model(
            self.artifacts.transport_checkpoint, device
        )

        for name, cfg in (("wyckoff", wyckoff_config), ("transport", self._transport_config)):
            for key in ("k", "k_lat", "comp_dim", "gauss_dim"):
                if int(cfg.get(key, self._nsg_config.get(key, -1))) != int(self._nsg_config.get(key, -2)):
                    raise DecoderInferenceError(
                        f"Inconsistent {name} model configuration for {key}: "
                        f"{cfg.get(key)} != {self._nsg_config.get(key)}"
                    )

        from xtaldist.embeddings import Embedding, load_embeddings

        # Chemistry optimisation uses the same PCA-15 MatterVial space as AMD_chem.
        self._element_dict = load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=15)
        # The k=50 composition block is MatterVial NMF-30.
        self._comp_element_dict = load_embeddings(Embedding.MATTERVIAL_NMF, nmf_dim=30)

        from composition_recovery import CompositionRecovery

        num_elements = int(self._transport_config.get("num_elements", 89))
        self._comp_recovery = CompositionRecovery(
            self._comp_element_dict, ep.ELEMENT_LIST[:num_elements]
        )

        if self.use_retrieval:
            if self.artifacts.retrieval_index is None:
                raise DecoderInferenceError("use_retrieval=True but no retrieval index artefact was provided")
            sys.path.insert(0, str(Path(__file__).resolve().parent / "coord_diffusion"))
            from retrieval import Retriever

            self._retriever = Retriever(self.artifacts.retrieval_index, n_nb=8)

        self._loaded = True

    @property
    def model_dimensions(self) -> dict[str, int]:
        self._ensure_loaded()
        dims = {
            "k": int(self._nsg_config.get("k", 50)),
            "k_lat": int(self._nsg_config.get("k_lat", 50)),
            "comp_dim": int(self._nsg_config.get("comp_dim", 30)),
            "gauss_dim": int(self._nsg_config.get("gauss_dim", 5)),
        }
        dims["r_dim"] = rext_length(
            dims["k"], dims["k_lat"], dims["comp_dim"], dims["gauss_dim"]
        )
        configured = int(self._nsg_config.get("r_dim", dims["r_dim"]))
        if configured != dims["r_dim"]:
            raise DecoderInferenceError(
                f"Checkpoint layout inconsistency: r_dim={configured} but dimensions imply {dims['r_dim']}"
            )
        return dims

    def prepare_structure(self, structure: Structure) -> PreparedRext:
        """Compute the paper k = 50 ``R_ext`` input for a pymatgen structure."""
        self._ensure_loaded()
        dims = self.model_dimensions
        from xtaldist.representation import structure_to_rext

        rep = structure_to_rext(structure, k=dims["k"], with_metadata=False)
        vector = rep.vector().astype(np.float32)
        comp = self._structure_composition_histogram(structure)
        return self.prepare_vector(vector, structure=structure, input_composition_histogram=comp)

    def prepare_vector(
        self,
        vector: Iterable[float],
        *,
        precomputed_recovered_lattice_params: Iterable[float] | None = None,
        structure: Structure | None = None,
        input_composition_histogram: np.ndarray | None = None,
    ) -> PreparedRext:
        """Validate a flat ``R_ext`` vector and recover its lattice input.

        ``precomputed_recovered_lattice_params`` is only for exact compatibility
        with cache rows whose lattice recovery was already performed. It must not
        be ground-truth lattice parameters.
        """
        self._ensure_loaded()
        dims = self.model_dimensions
        vec = np.asarray(vector, dtype=np.float32)
        expected = rext_length(dims["k"], dims["k_lat"], dims["comp_dim"], dims["gauss_dim"])
        if vec.ndim != 1 or vec.size != expected:
            raise ValueError(
                f"Expected a 1D R_ext vector of length {expected} for the k=50 decoder; "
                f"got shape {vec.shape}"
            )
        if precomputed_recovered_lattice_params is None:
            lp, residual = self._recover_lattice_params(vec)
            lattice_source = "recovered"
        else:
            lp = np.asarray(precomputed_recovered_lattice_params, dtype=np.float32)
            residual = None
            lattice_source = "precomputed_recovered"
        if lp.shape != (6,) or not np.isfinite(lp).all():
            raise LatticeRecoveryError(
                "Decoder inference requires finite recovered primitive lattice parameters "
                "[a, b, c, alpha, beta, gamma]."
            )
        return PreparedRext(
            vector=vec,
            lattice_params=lp,
            structure=structure,
            lattice_residual=residual,
            input_composition_histogram=input_composition_histogram,
            lattice_params_source=lattice_source,
        )

    def _recover_lattice_params(self, vector: np.ndarray) -> tuple[np.ndarray, float]:
        dims = self.model_dimensions
        k, k_lat = dims["k"], dims["k_lat"]
        lc_lat = float(vector[1 + 2 * k])
        amd_lat = vector[1 + 2 * k + 1 : 1 + 2 * k + 1 + k_lat].astype(np.float64)
        target = lc_lat * amd_lat
        try:
            from xtaldist.lattice import recover_lattice
            from xtaldist.decoder.common.lattice_recovery import lattice_params_from_cell

            # the primitive volume is part of R (lc_lat = V^(1/3)); the revised recover_lattice needs it when the
            # third basis vector lies beyond the k_lat lengths (elongated cells), as in the paper's runs
            cell, residual = recover_lattice(target, volume=lc_lat ** 3)
            if not np.isfinite(residual) or residual >= 1e-3 * float(target[0]):
                raise LatticeRecoveryError(
                    f"Lattice recovery residual {residual:.6g} is too large for decoder inference"
                )
            return lattice_params_from_cell(cell).astype(np.float32), float(residual)
        except LatticeRecoveryError:
            raise
        except Exception as exc:
            raise LatticeRecoveryError(f"Could not recover primitive lattice from R_ext: {exc}") from exc

    def _structure_composition_histogram(self, structure: Structure) -> np.ndarray:
        self._ensure_loaded()
        ep = self._ep
        num_elements = int(self._transport_config.get("num_elements", 89))
        hist = np.zeros(num_elements, dtype=np.float32)
        index = {el: i for i, el in enumerate(ep.ELEMENT_LIST[:num_elements])}
        for site in structure:
            symbol = site.specie.symbol if len(site.species) == 1 else str(max(site.species, key=site.species.get))
            if symbol in index:
                hist[index[symbol]] += float(site.species.get(symbol, 1.0))
        return hist

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def decode(self, obj: Structure | Iterable[float], **kwargs: Any) -> DecodeResult:
        """Decode a pymatgen structure or a flat ``R_ext`` vector.

        Passing a structure is primarily a round-trip/validation convenience:
        the structure is first encoded into ``R_ext`` and the decoder does not
        use its atomic positions as ground truth.  Composition is recovered
        from the composition block by default; set ``composition_source='input'``
        in :class:`DecoderConfig` only for diagnostic/oracle experiments.
        """
        if isinstance(obj, Structure):
            prepared = self.prepare_structure(obj)
        else:
            prepared = self.prepare_vector(obj, **kwargs)
        return self.decode_prepared(prepared)

    def decode_prepared(self, prepared: PreparedRext) -> DecodeResult:
        self._ensure_loaded()
        torch = self._torch
        ep = self._ep
        epp = self._epp
        cfg = self.config
        dims = self.model_dimensions
        device = self.device
        t0 = time.time()

        r_vec = torch.from_numpy(prepared.vector).unsqueeze(0).to(device)
        lat = torch.from_numpy(prepared.lattice_params).unsqueeze(0).to(device)

        class_top_k = max(cfg.top_n, cfg.top_sg)
        all_top_n, all_top_sg, nsg_outputs = ep.phase1_nsg(
            self._nsg_model, r_vec, lat, device, top_k=class_top_k
        )
        top_n = all_top_n[: cfg.top_n]
        top_sg = all_top_sg[: cfg.top_sg]
        nsg_outputs = dict(nsg_outputs)
        nsg_outputs["n_probs"] = nsg_outputs["n_probs"][: cfg.top_n]
        nsg_outputs["sg_probs"] = nsg_outputs["sg_probs"][: cfg.top_sg]
        nsg_outputs["top_n"] = top_n
        nsg_outputs["top_sg"] = top_sg

        k, k_lat, comp_dim = dims["k"], dims["k_lat"], dims["comp_dim"]
        amd_geom_target, amd_chem_target, amd_lat_target, prim_vol, _ = epp.extract_amd_targets(
            prepared.vector, k=k, k_lat=k_lat
        )
        comp_start = 1 + 2 * k + 1 + k_lat
        comp_block = prepared.vector[comp_start : comp_start + comp_dim]

        if cfg.composition_source == "input" and prepared.input_composition_histogram is not None:
            comp_hist = prepared.input_composition_histogram.astype(np.float32)
        else:
            comp_hist = self._comp_recovery.counts(comp_block, int(top_n[0]))
        comp = torch.from_numpy(comp_hist).unsqueeze(0).to(device)

        # Lattice fit/prune once per unique predicted SG.
        sg_lattice_cache: dict[int, tuple[np.ndarray | None, float]] = {}
        unique_sgs = sorted(set(int(s) for s in top_sg))
        for sg_val in unique_sgs:
            if cfg.lattice_fixes and sg_val in (1, 2):
                sg_lattice_cache[sg_val] = self._triclinic_recovered_fit(
                    prepared.lattice_params, amd_lat_target, k_lat
                )
                continue
            centering = epp.get_centering_factor(sg_val)
            conv_volume = prim_vol * centering
            sg_lattice_cache[sg_val] = epp.compute_lattice_amd_error(
                sg_val, conv_volume, amd_lat_target, k_lat=k_lat
            )

        surviving_pairs = self._surviving_pairs(top_n, top_sg, sg_lattice_cache)
        if not surviving_pairs:
            return DecodeResult(
                structure=None,
                best_candidate=None,
                candidates=[],
                predicted_n=top_n,
                predicted_sg=top_sg,
                n_probabilities=nsg_outputs["n_probs"],
                sg_probabilities=nsg_outputs["sg_probs"],
                composition_histogram=comp_hist,
                prepared_input=prepared,
                metadata={"failure": "no surviving (N, SG) pairs", "elapsed_s": time.time() - t0},
            )

        candidates, pair_stats = epp.phase2_wyckoff_pruned(
            self._wyckoff_model, r_vec, lat, surviving_pairs, device
        )
        if not candidates:
            return DecodeResult(
                structure=None,
                best_candidate=None,
                candidates=[],
                predicted_n=top_n,
                predicted_sg=top_sg,
                n_probabilities=nsg_outputs["n_probs"],
                sg_probabilities=nsg_outputs["sg_probs"],
                composition_histogram=comp_hist,
                prepared_input=prepared,
                metadata={"failure": "no Wyckoff candidates", "pair_stats": pair_stats,
                          "elapsed_s": time.time() - t0},
            )

        transport_results = ep.phase3_transport(
            self._transport_model, r_vec, lat, comp, candidates, device, batch_size=64
        )
        joint_scores = epp.compute_calibrated_joint_scores(
            candidates, transport_results, nsg_outputs, cfg.wyckoff_temp
        )
        joint_order = np.argsort(joint_scores)[::-1]

        num_elements = int(self._transport_config.get("num_elements", 89))
        geom_results: list[DecodeCandidate] = []
        best_geom_error = float("inf")
        max_rank = min(cfg.top_k_reconstruct, len(joint_order))
        search = ({"force_polish": True, "n_random_mult": 4, "n_restarts_mult": 3}
                  if cfg.wide_search else {})
        ext_limit = None
        trigger_rank = None

        for rank in range(max_rank):
            if ext_limit is not None and rank >= ext_limit:
                break
            ci = int(joint_order[rank])
            cand = candidates[ci]
            tres = transport_results[ci]
            pair_lat_params = sg_lattice_cache.get(int(cand["sg"]), (None, None))[0]
            cell_source = "fit"
            recovered = self._recovered_conventional(prepared.lattice_params, int(cand["sg"]))
            if cfg.lattice_source == "recovered" and recovered is not None:
                pair_lat_params = recovered
                cell_source = "recovered"
            if pair_lat_params is None:
                geom_results.append(
                    DecodeCandidate(rank + 1, int(cand["n"]), int(cand["sg"]), float(joint_scores[ci]),
                                    None, float("inf"), lattice_params=None, cell_source=cell_source)
                )
                continue

            seed_fn = self._seed_fn(cand, amd_geom_target)
            final_struct, free_values, amd_geom_error, _ = self._reconstruct_candidate(
                int(cand["sg"]), cand["wyckoff_hist"], tres["transport_matrix"],
                pair_lat_params, amd_geom_target, num_elements, k=k,
                amd_chem_target=None, element_dict=None, comp_hist=None,
                verbose=cfg.verbose, rank=rank + 1, run_chemistry=False,
                coarse_threshold=cfg.coarse_reject_threshold,
                force_jax_polish=(cfg.force_jax_polish_first and rank == 0),
                search=search,
                seed_fn=seed_fn,
            )
            result = DecodeCandidate(
                rank=rank + 1,
                n=int(cand["n"]),
                sg=int(cand["sg"]),
                joint_score=float(joint_scores[ci]),
                structure=final_struct,
                amd_geom_error=float(amd_geom_error),
                free_values=None if free_values is None else list(map(float, free_values)),
                lattice_params=pair_lat_params,
                cell_source=cell_source,
            )
            result._cand = cand  # internal handoff to the chemistry phase
            result._tres = tres
            geom_results.append(result)
            best_geom_error = min(best_geom_error, result.amd_geom_error)
            if cfg.exact_stop is not None:
                if result.amd_geom_error < cfg.exact_stop:
                    break
                if result.amd_geom_error < cfg.geom_early_stop and ext_limit is None:
                    trigger_rank = rank + 1
                    ext_limit = rank + 1 + cfg.extend_k
                if rank >= 9 and best_geom_error > 0.15:
                    break
                continue
            if result.amd_geom_error < cfg.geom_early_stop:
                break
            if rank >= 9 and best_geom_error > 0.15:
                break

        if cfg.extend_exact_only and cfg.exact_stop is not None and trigger_rank is not None:
            geom_results = [
                gr for gr in geom_results
                if gr.rank <= trigger_rank or gr.amd_geom_error < cfg.exact_stop
            ]

        # Exact chemistry on the best geometries.
        chem_ranks = {
            gr.rank for gr in sorted(geom_results, key=lambda r: r.amd_geom_error)[: cfg.top_k_chemistry]
            if gr.structure is not None
        }
        final_candidates: list[DecodeCandidate] = []
        for gr in geom_results:
            final_struct = gr.structure
            chem_loss = float("inf")
            if gr.rank in chem_ranks and final_struct is not None:
                cand = gr._cand
                tres = gr._tres
                final_struct, _, _, chem_loss = self._reconstruct_candidate(
                    int(cand["sg"]), cand["wyckoff_hist"], tres["transport_matrix"],
                    gr.lattice_params, amd_geom_target, num_elements, k=k,
                    amd_chem_target=amd_chem_target, element_dict=self._element_dict,
                    comp_hist=comp_hist, verbose=cfg.verbose, rank=gr.rank,
                    run_chemistry=True, coarse_threshold=cfg.coarse_reject_threshold,
                    precomputed_free_values=gr.free_values,
                    chem_featuriser=(cfg.chem_scorer == "featuriser"),
                )
            final_candidates.append(
                DecodeCandidate(
                    rank=gr.rank,
                    n=gr.n,
                    sg=gr.sg,
                    joint_score=gr.joint_score,
                    structure=final_struct,
                    amd_geom_error=gr.amd_geom_error,
                    amd_chem_loss=float(chem_loss),
                    free_values=gr.free_values,
                    lattice_params=gr.lattice_params,
                    cell_source=gr.cell_source,
                )
            )

        chem_evaluated = [c for c in final_candidates if c.amd_chem_loss < float("inf")]
        if chem_evaluated:
            best = min(chem_evaluated, key=lambda c: c.amd_chem_loss)
        else:
            valid = [c for c in final_candidates if c.structure is not None]
            best = min(valid, key=lambda c: c.amd_geom_error) if valid else None

        return DecodeResult(
            structure=None if best is None else best.structure,
            best_candidate=best,
            candidates=final_candidates,
            predicted_n=top_n,
            predicted_sg=top_sg,
            n_probabilities=nsg_outputs["n_probs"],
            sg_probabilities=nsg_outputs["sg_probs"],
            composition_histogram=comp_hist,
            prepared_input=prepared,
            metadata={
                "pair_stats": pair_stats,
                "surviving_pairs": surviving_pairs,
                "elapsed_s": time.time() - t0,
                "device": str(device),
                "composition_source": cfg.composition_source,
                "retrieval": bool(self._retriever is not None),
                "lattice_params_source": prepared.lattice_params_source,
            },
        )

    # ------------------------------------------------------------------
    # Pipeline helpers adapted from the research evaluation loop
    # ------------------------------------------------------------------

    def _reconstruct_candidate(self, *args, **kwargs):
        """Call the research reconstruction routine, honouring ``verbose``.

        The research implementation prints coarse-filter progress even in its
        non-verbose mode.  Library calls should be quiet unless requested.
        """
        if self.config.verbose:
            return self._epp.reconstruct_candidate(*args, **kwargs)
        with contextlib.redirect_stdout(io.StringIO()):
            return self._epp.reconstruct_candidate(*args, **kwargs)

    def _triclinic_recovered_fit(self, lattice_params, amd_lat_target, k_lat):
        try:
            from xtaldist.lattice import lattice_amd

            red = Lattice.from_parameters(*map(float, lattice_params)).get_niggli_reduced_lattice()
            prim = red.matrix
            amd = lattice_amd(prim, k=k_lat)
            lc = abs(np.linalg.det(prim)) ** (1.0 / 3.0)
            err = float(np.max(np.abs(amd / lc - amd_lat_target)))
            return np.array(red.parameters, float), err
        except Exception:
            return None, float("inf")

    def _recovered_conventional(self, lattice_params, sg_cand: int):
        """Conventional cell implied by the recovered lattice when symmetry-compatible."""
        cfg = self.config
        if cfg.lattice_fixes and sg_cand in (1, 2):
            try:
                red = Lattice.from_parameters(*map(float, lattice_params)).get_niggli_reduced_lattice()
                return np.array(red.parameters, float)
            except Exception:
                return None
        try:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            from pymatgen.symmetry.groups import SpaceGroup

            sgo = SpaceGroup.from_int_number(int(sg_cand))
            one = Structure(Lattice.from_parameters(*map(float, lattice_params)), ["H"], [[0, 0, 0]])
            tolerances = (0.01, 0.1) if cfg.cell_check_either else (0.01,)
            for tol in tolerances:
                try:
                    sga = SpacegroupAnalyzer(one, symprec=tol)
                    system = sga.get_crystal_system()
                    if system == sgo.crystal_system:
                        return np.array(
                            sga.get_conventional_standard_structure().lattice.parameters, float
                        )
                    lattice_type = sga.get_lattice_type()
                    if cfg.lattice_fixes and lattice_type is not None and sgo.crystal_system == "trigonal":
                        want = "rhombohedral" if sgo.symbol.startswith("R") else "hexagonal"
                        if lattice_type == want:
                            return np.array(
                                sga.get_conventional_standard_structure().lattice.parameters, float
                            )
                except Exception:
                    continue
        except Exception:
            pass
        return None

    def _surviving_pairs(self, top_n, top_sg, sg_lattice_cache):
        cfg = self.config
        from pymatgen.symmetry.groups import SpaceGroup as PMGSpaceGroup

        top1_n, top1_sg = int(top_n[0]), int(top_sg[0])

        def adaptive(n, sg):
            threshold = cfg.lattice_threshold
            if n > 6:
                threshold += 0.01 * ((n - 6) // 5)
            system = PMGSpaceGroup.from_int_number(sg).crystal_system
            if system == "monoclinic":
                threshold += 0.03
            elif system == "triclinic":
                threshold += 0.05
            elif system == "orthorhombic":
                threshold += 0.01
            return min(threshold, cfg.max_adaptive_threshold)

        surviving = []
        for n_val in top_n:
            for sg_val in top_sg:
                n_int, sg_int = int(n_val), int(sg_val)
                _, lat_error = sg_lattice_cache[sg_int]
                if lat_error < adaptive(n_int, sg_int) or (n_int, sg_int) == (top1_n, top1_sg):
                    budget = self._epp.dynamic_wyckoff_budget(
                        n_int, cfg.wyckoff_base, cfg.wyckoff_multiplier, cfg.wyckoff_max
                    )
                    surviving.append((n_int, sg_int, budget))
        if len(surviving) <= 2:
            surviving = [(n, sg, min(2 * budget, cfg.wyckoff_max)) for n, sg, budget in surviving]
        return surviving

    def _seed_fn(self, cand, amd_geom_target):
        if self._retriever is None:
            return None

        def fn(orbit_specs):
            groups = [self._retriever.seeds(cand["sg"], cand["wyckoff_hist"], amd_geom_target, orbit_specs)]
            groups = [g for g in groups if g.size]
            return groups or None

        return fn


def decode_structure(structure: Structure, artifact_root: str | Path | None = None, **kwargs: Any) -> DecodeResult:
    """Convenience one-shot structure round-trip through the k=50 decoder."""
    return CrystalDecoder.from_pretrained(artifact_root, **kwargs).decode(structure)


def decode_rext(
    vector: Iterable[float],
    artifact_root: str | Path | None = None,
    *,
    precomputed_recovered_lattice_params: Iterable[float] | None = None,
    **kwargs: Any,
) -> DecodeResult:
    """Convenience one-shot decoding of a flat k=50 ``R_ext`` vector."""
    return CrystalDecoder.from_pretrained(artifact_root, **kwargs).decode(
        vector, precomputed_recovered_lattice_params=precomputed_recovered_lattice_params
    )
