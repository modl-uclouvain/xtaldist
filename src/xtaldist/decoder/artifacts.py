"""Decoder artefact locations and integrity checks.

The decoder weights are binary artefacts distributed separately from the source
repository (Zenodo in the publication workflow).  This module does not download
anything yet because the public DOI is not final; it defines the expected file
layout, verifies checksums, and gives a single place where the inference API
looks for the files.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactSpec:
    key: str
    relative_path: str
    sha256: str
    size_bytes: int
    required: bool = True


NSG_K50 = ArtifactSpec(
    key="nsg_k50",
    relative_path="models/n_sg/checkpoints_n_sg_k50/best_model.pt",
    sha256="a603eb1e65c5f5165177f663b3b3aac15c400dc454daaa7a8217ee1bf5fde4e5",
    size_bytes=46_628_032,
)
WYCKOFF_K50 = ArtifactSpec(
    key="wyckoff_k50",
    relative_path="models/wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt",
    sha256="7b4a8b8a7b1770be2b305646270cd0ae0c741747220562830f07ba51c751b78f",
    size_bytes=46_624_408,
)
TRANSPORT_K50 = ArtifactSpec(
    key="transport_k50",
    relative_path="models/transport/checkpoints_transport_k50/best_model.pt",
    sha256="24e6c6a237fe2e3ab29634ef4b57c9a8d744b5425aed807b9b3d134dddd9842d",
    size_bytes=61_308_925,
)
# Retrieval initialiser: the paper's index (retrieval_index_k50.pkl, sha256 6184ea1f...) converted to flat arrays
# without pickled objects (coord_diffusion/retrieval.py save_npz / load_npz; identical on reload, 2026-12-07).
RETRIEVAL_K50 = ArtifactSpec(
    key="retrieval_index_k50",
    relative_path="retrieval/retrieval_index_k50.npz",
    sha256="d209b7167e37c5fc8b9876afd5270c9f2168f63e4a0afecec71612be0e290f90",
    size_bytes=74_007_769,
    required=False,
)

MODEL_SPECS = (NSG_K50, WYCKOFF_K50, TRANSPORT_K50)


def default_decoder_home() -> Path:
    """Default local artefact directory.

    ``XTALDIST_DECODER_HOME`` wins. Otherwise use a per-user cache rather than a
    repository or cluster-specific path.
    """
    env = os.environ.get("XTALDIST_DECODER_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "xtaldist" / "decoder-k50"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class DecoderArtifactError(RuntimeError):
    """Raised when required decoder artefacts are missing or corrupted."""


@dataclass(frozen=True)
class DecoderArtifacts:
    root: Path
    nsg_checkpoint: Path
    wyckoff_checkpoint: Path
    transport_checkpoint: Path
    retrieval_index: Path | None = None

    @classmethod
    def from_root(
        cls,
        root: str | Path | None = None,
        *,
        verify_checksums: bool = True,
        include_retrieval: bool = False,
    ) -> "DecoderArtifacts":
        root_path = Path(root).expanduser() if root is not None else default_decoder_home()
        paths = {spec.key: root_path / spec.relative_path for spec in MODEL_SPECS}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise DecoderArtifactError(
                "Decoder model weights were not found. Download and unpack the "
                "xtaldist decoder artefact bundle, then either set "
                "XTALDIST_DECODER_HOME or pass artifact_root. Missing files:\n  "
                + "\n  ".join(missing)
            )
        if verify_checksums:
            bad = []
            for spec in MODEL_SPECS:
                path = paths[spec.key]
                if path.stat().st_size != spec.size_bytes or sha256_file(path) != spec.sha256:
                    bad.append(f"{path} (expected sha256 {spec.sha256})")
            if bad:
                raise DecoderArtifactError(
                    "Decoder weight checksum verification failed:\n  " + "\n  ".join(bad)
                )

        retrieval = None
        if include_retrieval:
            rp = root_path / RETRIEVAL_K50.relative_path
            if not rp.exists():
                raise DecoderArtifactError(
                    f"Retrieval initialiser was requested but {rp} does not exist. "
                    "Download the decoder artefact bundle, which includes the retrieval index."
                )
            if verify_checksums and (
                rp.stat().st_size != RETRIEVAL_K50.size_bytes
                or sha256_file(rp) != RETRIEVAL_K50.sha256
            ):
                raise DecoderArtifactError(
                    f"Retrieval index checksum verification failed for {rp}"
                )
            retrieval = rp

        return cls(
            root=root_path,
            nsg_checkpoint=paths[NSG_K50.key],
            wyckoff_checkpoint=paths[WYCKOFF_K50.key],
            transport_checkpoint=paths[TRANSPORT_K50.key],
            retrieval_index=retrieval,
        )


def expected_layout(root: str | Path | None = None) -> str:
    """Human-readable expected artefact layout for documentation/errors."""
    root_path = Path(root).expanduser() if root is not None else default_decoder_home()
    lines = [str(root_path) + "/"]
    for spec in MODEL_SPECS:
        lines.append(f"  {spec.relative_path}")
    lines.append(f"  {RETRIEVAL_K50.relative_path}   # optional retrieval index")
    return "\n".join(lines)
