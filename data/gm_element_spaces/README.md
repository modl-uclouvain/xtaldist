# Learned element spaces (Rignanese, Materials Cloud jg-04)

This directory holds a copy of part of the data set

G.-M. Rignanese, *How many dimensions does chemical identity need? Data and code*,
Materials Cloud Archive, doi [10.24435/materialscloud:jg-04](https://doi.org/10.24435/materialscloud:jg-04)
(record ra9n1-kvh20), which accompanies the article *How many dimensions does chemical identity
need? Learned element spaces from structures and compositions* (G.-M. Rignanese, submitted to npj
Computational Materials).

## Licence and attribution

The data are distributed under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The files here are unmodified copies of
CSV files from `element_spaces.zip` of the record. Any use should cite the data set and the
article above, and the upstream sources named in `ARCHIVE_README.md` (Alexandria and the Materials
Project, both CC BY 4.0). `ARCHIVE_README.md` and `ARCHIVE_LICENSE.txt` are the record's own README
and licence files, copied unchanged.

## Contents

1. `structural_network/86el_Nel{2,3,4,5,6,8,12,16,32}.csv`, the orthonormal matrix U learned
   jointly with the per-atom network on PBE formation energy (N = 10^5, seed 0). Columns are
   `element, well_determined, u1..uN`. `well_determined` is 0 for Kr and Xe.
2. `composition/86el_Nel{1,2,3,4,6,8,12,16,24,32}.csv`, the element vectors Z of the degree-3
   composition model. Columns are `element, z1..zN`.
3. `manifest.json`, written by `benchmarks/element_spaces/fetch_element_spaces.py`, with the
   record, the md5 of the downloaded archive files, the sha256 of every file here, the element
   list, the column names, the measured maximum of |U^T U - I| for each file and the
   `well_determined` flags.

The other parts of the record (the N = 10^6 and linear-model matrices, the 25-metal spaces, the
interpretable rotation of the 4-D space, splits, compositions and code) are not copied.

The 86 elements are Z = 1-94 without He, Ne, Ar, Po, At, Rn, Fr and Ra. Of the 89 MatterVial
elements of `data/global_mean_embeddings.h5`, He, Ne and Ar have no learned vector.

## Use in xtaldist

`xtaldist.embeddings.load_embeddings(Embedding.GM_ELEMENT_SPACE, route="net" | "comp", dim=d,
centre=False | True)` returns the vectors as a dictionary. `centre=True` subtracts the mean over
the 84 well-determined elements (all except Kr and Xe). To reproduce this directory run

```bash
python benchmarks/element_spaces/fetch_element_spaces.py --workdir <new empty directory>
```
