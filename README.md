# xtaldist

Python implementation of the augmented average minimum distance (AAMD) framework for crystals: interpretable structure–chemistry distances, exact invariances, block attribution, and crystal inversion.

The package provides two representations:

- **R**, an early-fusion representation in which scaled elemental embeddings augment the spatial coordinates before the average minimum distance is computed;
- **R_ext**, an extended late-fusion representation with separate geometric, lattice, composition, and spatially resolved chemical blocks.

A reference implementation of the crystal decoder used with `R_ext` is included under `xtaldist.decoder`. It exposes a user-facing `CrystalDecoder` inference API. Model weights and large caches are not included in this repository; the weights are deposited at Zenodo (https://doi.org/10.5281/zenodo.25093884), with checksums and usage documented in `DECODER.md`.

## Installation

```bash
git clone git@github.com:modl-uclouvain/xtaldist.git
cd xtaldist
pip install -e .
```

Optional components:

```bash
pip install -e ".[mattervial]"   # MatterVial element embeddings
pip install -e ".[evaluation]"   # plotting and evaluation utilities
pip install -e ".[decoder]"      # decoder dependencies
pip install -e ".[dev]"          # tests
```

The interatomic-potential-assisted stage-2 solver additionally requires a MACE installation and a suitable checkpoint. It is optional; the main decoder results do not require MACE.

## Minimal use

```python
from pymatgen.core import Structure
from xtaldist import calculate_distance, Embedding, FusionMode

s1 = Structure.from_file("a.cif")
s2 = Structure.from_file("b.cif")

d = calculate_distance(
    s1,
    s2,
    embedding=Embedding.SUBSTITUTION,
    w_chem=0.5,
    k=100,
    fusion_mode=FusionMode.EARLY_FUSION,
)
print(d["d_total"])
```

Representation construction is exposed through `structure_to_rep`, `structure_to_rep_late_fusion`, and `structure_to_rext`.

Decoder inference uses:

```python
from xtaldist.decoder import CrystalDecoder

decoder = CrystalDecoder.from_pretrained()  # downloads the weights from Zenodo on first use
result = decoder.decode(rext_vector)
print(result.structure)
```

See `DECODER.md` for the artifact layout, checksums, configuration, and current limitations.

## Repository layout

| path | contents |
|---|---|
| `src/xtaldist/` | AAMD representations, distances, embeddings, lattice utilities, evaluation utilities, and baseline descriptors |
| `src/xtaldist/decoder/` | reference implementation of the `R_ext` decoder and optional stage-2 solver |
| `tests/` | unit tests |
| `docs/` | documentation sources |
| `src/xtaldist/data/` | small embedding tables required by the package |

## Supporting data

Paper-specific benchmark scripts, result files, provenance metadata, and regeneration instructions are in the companion repository:

```text
https://github.com/modl-uclouvain/xtaldist_SupportData
```

Large model weights, caches, and raw datasets are not committed here. Their deposition or regeneration instructions are documented in the supporting-data repository.

## Citation and licence

If you use xtaldist, please cite the paper (citation metadata in `CITATION.cff`):

> R. Almeida Gouvêa, A. Babu, A. Anjum and G.-M. Rignanese, An Interpretable and Invertible Structure–Chemistry Distance for Crystals, arXiv:2612.22052 (2026). https://arxiv.org/abs/2612.22052

```bibtex
@misc{almeidagouvea2026xtaldist,
  title         = {An Interpretable and Invertible Structure--Chemistry Distance for Crystals},
  author        = {Almeida Gouv{\^e}a, Rog{\'e}rio and Babu, Anand and Anjum, Anfal and Rignanese, Gian-Marco},
  year          = {2026},
  eprint        = {2612.22052},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  doi           = {10.48550/arXiv.2612.22052},
  url           = {https://arxiv.org/abs/2612.22052}
}
```

The decoder and generator weights are cited as the Zenodo deposit https://doi.org/10.5281/zenodo.25093884.

The code is released under the MIT licence (`LICENSE`); the Zenodo deposit is under CC BY 4.0.
