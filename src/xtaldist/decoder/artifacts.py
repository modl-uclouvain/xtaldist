"""Decoder artefact locations and integrity checks.

The decoder weights are binary artefacts distributed separately from the source
repository and deposited at Zenodo (https://doi.org/10.5281/zenodo.25093884).
This module defines the expected file layout, downloads and unpacks the bundle,
verifies checksums, and gives a single place where the inference API looks for
the files.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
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

ZENODO_DOI = "10.5281/zenodo.25093884"
BUNDLE_URL = "https://zenodo.org/records/25093884/files/xtaldist-decoder-k50.tar.gz?download=1"
BUNDLE_TOPDIR = "xtaldist-decoder-k50"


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


def artifacts_present(root: str | Path | None = None) -> bool:
    """True if the three model weights exist under ``root``."""
    root_path = Path(root).expanduser() if root is not None else default_decoder_home()
    return all((root_path / spec.relative_path).exists() for spec in MODEL_SPECS)


def download_artifacts(root: str | Path | None = None, url: str = BUNDLE_URL) -> Path:
    """Download the decoder bundle from Zenodo and unpack it into ``root``.

    ``root`` defaults to :func:`default_decoder_home`.  The bundle (about 740 MB)
    unpacks to the layout of :func:`expected_layout`; checksums are verified when
    the artefacts are loaded.
    """
    root_path = Path(root).expanduser() if root is not None else default_decoder_home()
    root_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root_path.parent) as tmp:
        archive = Path(tmp) / "bundle.tar.gz"
        print(f"Downloading the xtaldist decoder artefacts (doi:{ZENODO_DOI}) to {root_path}")
        try:
            with urllib.request.urlopen(url) as resp, open(archive, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=1024 * 1024)
        except OSError as exc:
            raise DecoderArtifactError(
                f"Download of the decoder artefacts from {url} failed ({exc}). Download the "
                f"bundle from https://doi.org/{ZENODO_DOI}, unpack it, and set XTALDIST_DECODER_HOME."
            ) from exc
        out = Path(tmp) / "unpacked"
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                target = (out / member.name).resolve()
                if not (member.isfile() or member.isdir()) or not target.is_relative_to(out.resolve()):
                    raise DecoderArtifactError(f"Unexpected entry in the artefact bundle: {member.name}")
            tar.extractall(out, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        src = out / BUNDLE_TOPDIR
        if not src.is_dir():
            raise DecoderArtifactError(f"The artefact bundle has no top-level directory {BUNDLE_TOPDIR}")
        root_path.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            dest = root_path / item.name
            if dest.exists():
                shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
            shutil.move(str(item), str(dest))
    return root_path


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
                "Decoder model weights were not found. Use CrystalDecoder.from_pretrained(), "
                f"which downloads them, or download the bundle from https://doi.org/{ZENODO_DOI}, "
                "unpack it, and either set "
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
