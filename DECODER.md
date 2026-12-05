# Crystal decoder

`xtaldist.decoder` contains the reference decoder used to reconstruct crystal structures from the late-fusion representation `R_ext`.

The pipeline stages are:

1. atom-count and space-group classification;
2. lattice recovery or per-space-group lattice fitting;
3. Wyckoff-assignment ranking;
4. site-species transport;
5. coordinate reconstruction against the geometric AMD block;
6. exact chemistry assignment against the chemical AMD block;
7. optional retrieval initialisation;
8. optional interatomic-potential-assisted stage-2 polishing.

The MACE-assisted stage-2 solver is optional. The main decoder configuration reported for the method is MACE-free.

## Installation

Install the package with the decoder dependencies:

```bash
pip install -e ".[decoder]"
```

This installs torch, JAX, and the numerical dependencies needed by the reconstruction code. GPU-enabled torch/JAX installations depend on the local CUDA installation and are not managed by this package.

## Model artefacts

The decoder weights are distributed separately from the source repository because they are immutable binary artefacts. The intended archival location is the Zenodo deposit associated with the paper; the DOI will be added before public release.

The minimal inference bundle contains three files:

| component | expected path in the unpacked bundle | SHA-256 |
|---|---|---|
| atom-count/space-group classifier | `models/n_sg/checkpoints_n_sg_k50/best_model.pt` | `a603eb1e65c5f5165177f663b3b3aac15c400dc454daaa7a8217ee1bf5fde4e5` |
| Wyckoff ranker | `models/wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt` | `7b4a8b8a7b1770be2b305646270cd0ae0c741747220562830f07ba51c751b78f` |
| site-species transport model | `models/transport/checkpoints_transport_k50/best_model.pt` | `24e6c6a237fe2e3ab29634ef4b57c9a8d744b5425aed807b9b3d134dddd9842d` |

Unpack the artefact bundle, then either pass its root explicitly or set:

```bash
export XTALDIST_DECODER_HOME=/path/to/decoder-artifacts
```

If neither is provided, the API looks in:

```text
~/.cache/xtaldist/decoder-k50
```

Checksums are verified by default before the weights are loaded. Use `verify_checksums=False` only for local development.

## Lattice handling

`R_ext` does not store the six lattice parameters explicitly. It stores a length scale and the lattice AMD block. Decoder inference first runs the lattice-recovery routine on that block, producing a primitive six-component cell vector `[a, b, c, alpha, beta, gamma]`. This recovery step is part of the decoder.

The learned atom-count/space-group, Wyckoff, and transport models are conditioned on that recovered cell vector because they were trained in that form. This is a reparameterisation of information already present in `R_ext`, not ground-truth lattice input. In the evaluation caches, the field `lattice_params` contains this recovered cell; the separate field `pymatgen_prim_params` is only a comparison quantity and is not used by the evaluation pipeline.

The recovered primitive cell is not necessarily used verbatim as the final reconstructed cell. The pipeline first performs a space-group-constrained lattice fit for every predicted space group and uses the lattice-AMD residual to prune impossible `(N, SG)` pairs. In the paper reconstruction configuration, the compatible conventional standard cell derived from the recovered primitive lattice is preferred for coordinate reconstruction; the per-space-group fitted cell is the fallback when no compatible recovered conventional cell exists. For triclinic candidates, the Niggli-reduced recovered cell can be used directly because any cell is admissible. Thus the lattice is decoded in two stages: primitive-cell recovery from the lattice fingerprint, followed by space-group-aware cell selection/fitting.

Lattice recovery can fail for a small fraction of anisotropic inputs at `k_lat = 50`. In the research evaluation these rows are recorded as `lattice_not_recovered`; in the user API they raise `LatticeRecoveryError`.

## User-facing inference API

For a structure already encoded as a flat k = 50 `R_ext` vector:

```python
from xtaldist.decoder import CrystalDecoder

decoder = CrystalDecoder.from_pretrained("/path/to/decoder-artifacts")
result = decoder.decode(rext_vector)
print(result.success)
print(result.structure)
```

No lattice parameters are supplied in normal use. The optional `precomputed_recovered_lattice_params` argument exists only for exact compatibility with evaluation-cache rows whose lattice recovery was already performed. It must not be ground-truth lattice parameters. The provenance of the lattice input is recorded in `result.metadata["lattice_params_source"]`.

For a pymatgen structure round trip:

```python
from pymatgen.core import Structure
from xtaldist.decoder import decode_structure

structure = Structure.from_file("example.cif")
result = decode_structure(structure, artifact_root="/path/to/decoder-artifacts")
```

Passing a structure first computes the paper k = 50 `R_ext` configuration. The atomic positions are not supplied to the decoder as labels; this mode is useful for validation and round-trip analysis.

The result object contains:

- `structure`: best decoded pymatgen structure, or `None`;
- `best_candidate`: numerical residuals and metadata for the selected candidate;
- `candidates`: reconstructed candidates that were attempted;
- `predicted_n`, `predicted_sg` and corresponding class probabilities;
- `composition_histogram`: composition recovered by the non-negative least-squares composition model;
- `metadata`: surviving `(N, SG)` pairs, lattice-input provenance, device, elapsed time, and candidate-enumeration statistics.

## Numerical configuration

`DecoderConfig` exposes the main inference controls. Its defaults mirror the non-retrieval paper reconstruction configuration: top-5 atom counts and space groups, Wyckoff budget 30/10/300, top 25 reconstructed candidates, recovered composition, recovered-cell reconstruction with fitted-cell fallback, wide coordinate search, `exact_stop=1e-3` with a five-candidate extension, exact chemistry on the best two geometries, and featuriser-consistent chemistry scoring.

```python
from xtaldist.decoder import CrystalDecoder, DecoderConfig

config = DecoderConfig()  # paper non-retrieval configuration
decoder = CrystalDecoder.from_pretrained(config=config)
```

For quicker exploratory inference, reduce `top_k_reconstruct`, disable `wide_search`, or reduce the Wyckoff budgets. These reductions change the search breadth and are not the paper configuration. The public API does not impose the 900 s evaluation wall-clock timeout; a decode can therefore do more work than a timed evaluation row rather than being recorded as a timeout.

## Retrieval initialisation

The optional retrieval index currently exists only as a Python pickle. Pickle is not a suitable public data format, so retrieval initialisation is disabled unless both files are present and the caller explicitly acknowledges the legacy format:

```python
decoder = CrystalDecoder.from_pretrained(
    use_retrieval=True,
    allow_legacy_pickle_retrieval=True,
)
```

The public release should replace this with a safe, versioned parquet/npz-style artefact. Until then, the minimal supported inference path is coordinate search without retrieval.

## Research entry points

The research evaluation scripts `eval_pipeline.py`, `eval_pipeline_pruned.py`, and `reconstruct_optimize.py` remain in the package for provenance. They require evaluation caches, parquet labels, state directories, and benchmark-specific command-line arguments. They are not the recommended user interface; use `CrystalDecoder` for ordinary inference.

## Current release-candidate limitations

- The Zenodo artefact DOI is not final, so the package does not yet perform automatic artefact download.
- The retrieval index format is unresolved.
- The primitive-reduction issue documented in the development repository can affect featurisation of some non-primitive input cells. This is a known release blocker and is not hidden by the decoder API.
- The stage-2 solver API is research-grade and is not part of the minimal inference interface.
