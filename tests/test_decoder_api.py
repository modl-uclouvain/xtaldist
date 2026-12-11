"""Lightweight tests for the public decoder API.

These tests deliberately do not require torch or the pretrained weights.  The
artefact bundle is distributed separately, so CI/release tests must still be
able to validate imports, layout handling, and checksum logic.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from xtaldist.decoder import (
    CrystalDecoder,
    DecoderConfig,
    DecoderArtifactError,
    DecoderArtifacts,
    expected_layout,
    rext_length,
)
from xtaldist.decoder.artifacts import ArtifactSpec


def test_rext_length_paper_configuration():
    assert rext_length(k=50, k_lat=50, comp_dim=30, gauss_dim=5) == 187


def test_decoder_config_matches_paper_reconstruction_defaults():
    cfg = DecoderConfig()
    assert cfg.top_n == 5
    assert cfg.top_sg == 5
    assert cfg.top_k_reconstruct == 25
    assert cfg.composition_source == "recovered"
    assert cfg.lattice_source == "recovered"
    assert cfg.wide_search is True
    assert cfg.exact_stop == 1e-3
    assert cfg.extend_k == 5
    assert cfg.extend_exact_only is True
    assert cfg.chem_scorer == "featuriser"
    assert cfg.lattice_fixes is True
    assert cfg.cell_check_either is True


def test_expected_layout_contains_three_required_weights():
    layout = expected_layout("/tmp/decoder-test")
    assert "models/n_sg/checkpoints_n_sg_k50/best_model.pt" in layout
    assert "models/wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt" in layout
    assert "models/transport/checkpoints_transport_k50/best_model.pt" in layout


def test_missing_artifacts_raise_actionable_error(tmp_path):
    with pytest.raises(DecoderArtifactError, match="XTALDIST_DECODER_HOME"):
        DecoderArtifacts.from_root(tmp_path)


def test_crystal_decoder_fails_before_torch_import_when_artifacts_missing(tmp_path):
    with pytest.raises(DecoderArtifactError):
        CrystalDecoder(tmp_path)


def test_artifact_checksum_validation(tmp_path):
    payload = b"test checkpoint bytes"
    specs = []
    for i, name in enumerate(("nsg_k50", "wyckoff_k50", "transport_k50")):
        rel = f"models/{name}/best_model.pt"
        path = tmp_path / rel
        path.parent.mkdir(parents=True)
        path.write_bytes(payload + bytes([i]))
        import hashlib

        specs.append(
            ArtifactSpec(
                key=name,
                relative_path=rel,
                sha256=hashlib.sha256(payload + bytes([i])).hexdigest(),
                size_bytes=len(payload) + 1,
            )
        )

    with patch("xtaldist.decoder.artifacts.MODEL_SPECS", tuple(specs)):
        artifacts = DecoderArtifacts.from_root(tmp_path, verify_checksums=True)
        assert artifacts.nsg_checkpoint.name == "best_model.pt"

        bad_specs = list(specs)
        bad_specs[1] = ArtifactSpec(
            key="wyckoff_k50",
            relative_path=specs[1].relative_path,
            sha256="0" * 64,
            size_bytes=specs[1].size_bytes,
        )
        with patch("xtaldist.decoder.artifacts.MODEL_SPECS", tuple(bad_specs)):
            with pytest.raises(DecoderArtifactError, match="checksum"):
                DecoderArtifacts.from_root(tmp_path, verify_checksums=True)


def test_download_artifacts_unpacks_bundle(tmp_path):
    import tarfile

    from xtaldist.decoder.artifacts import BUNDLE_TOPDIR, MODEL_SPECS, artifacts_present, download_artifacts

    src = tmp_path / "src" / BUNDLE_TOPDIR
    for spec in MODEL_SPECS:
        (src / spec.relative_path).parent.mkdir(parents=True, exist_ok=True)
        (src / spec.relative_path).write_bytes(b"x")
    archive = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(src, arcname=BUNDLE_TOPDIR)
    root = tmp_path / "home"
    assert not artifacts_present(root)
    download_artifacts(root, url=archive.as_uri())
    assert artifacts_present(root)
