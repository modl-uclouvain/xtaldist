# Crystal decoder

The public decoder interface is documented in the repository-level [DECODER.md](https://github.com/rogeriog/xtaldist/blob/master/DECODER.md) file.

In short, install the decoder extra, unpack the separately distributed model-artifact bundle, set `XTALDIST_DECODER_HOME`, and use:

```python
from xtaldist.decoder import CrystalDecoder

decoder = CrystalDecoder.from_pretrained()
result = decoder.decode(rext_vector, lattice_params=lattice_params)
```

The pretrained weights are not stored in the source repository. The retrieval initialiser is experimental because its current index is a pickle artefact.
