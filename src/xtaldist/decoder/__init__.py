"""Reference crystal decoder implementation.

The lightweight artefact helpers are importable without torch.  The inference
interface imports torch and the model definitions lazily when a decoder is
instantiated.
"""

from .inference import (
    CrystalDecoder,
    DecodeCandidate,
    DecoderConfig,
    DecodeResult,
    PreparedRext,
    decode_rext,
    decode_structure,
    rext_length,
)

from .artifacts import (
    DecoderArtifactError,
    DecoderArtifacts,
    default_decoder_home,
    download_artifacts,
    expected_layout,
)

__all__ = [
    "CrystalDecoder",
    "DecodeCandidate",
    "PreparedRext",
    "rext_length",
    "DecoderConfig",
    "DecodeResult",
    "decode_rext",
    "decode_structure",
    "DecoderArtifactError",
    "DecoderArtifacts",
    "default_decoder_home",
    "download_artifacts",
    "expected_layout",
]
