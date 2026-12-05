# Crystal decoder

`src/xtaldist/decoder/` contains the reference implementation of the decoder used to reconstruct crystals from `R_ext`.

The pipeline stages are:

1. atom-count and space-group classification;
2. lattice recovery;
3. Wyckoff-assignment ranking;
4. site–species transport;
5. coordinate reconstruction against the geometric AMD block;
6. optional retrieval initialisation;
7. optional interatomic-potential-assisted stage-2 polishing.

The implementation preserves the research entry points `eval_pipeline.py`, `eval_pipeline_pruned.py`, and `reconstruct_optimize.py`. These scripts expect trained model weights, representation caches, and retrieval indices that are not stored in the code repository. The supporting-data repository documents which artefacts are required and which are regenerable.

The MACE-assisted stage-2 solver is optional. The main decoder configuration reported for the method is MACE-free.
