# How many dimensions does chemical identity need? Data and code

Data and code for the article *How many dimensions does chemical identity need? Learned element spaces from structures and compositions* (G.-M. Rignanese, submitted to npj Computational Materials).

The article measures how many dimensions an element space needs, by contracting the element channels of two models through a matrix with Ñ_el columns. In the structural route, a matrix U contracts the neighbor density of each atom. In the composition route, element vectors Z are averaged over a compound's composition. This record contains:
- the learned element spaces;
- the identifiers of every structure in the training, validation, and test sets;
- the composition table of the composition route;
- the code that produces all results.

## Contents

```
element_spaces/
  structural_network/       U learned by the network model (PBE formation energy, N = 10^5, seed 0)
    86el_Nel{2,...,32}.csv    86 elements
    25met_Nel{2,...,16}.csv   25 transition metals
    86el_Nel4_directions.csv  the four directions of Fig. S1 (electronegativity, size, d filling, fourth)
    86el_Nel4_rotation.txt    the rotation that gives these directions
  structural_network_N1e6/  U learned by the network model at N = 10^6 (20 epochs), 86 elements
  structural_linear/        U learned by the linear (ridge) model, 86 elements and 25 metals
  composition/              element vectors Z of the composition model (degree 3), learned jointly on
                            formation energy, band gap, and volume per atom
splits/                     source identifiers of every structure, one per line, in dataset order
compositions/               the composition table of the composition route, with its split
examples/load_element_space.py
code/                       training and analysis scripts
```

### Element spaces

Each CSV file has one row per element and one column per dimension:
- **Structural matrices** (`u1`, `u2`, ...) are orthonormal (U^T U = 1), exactly as used by the models. The models depend only on the span of U, so any rotation of the columns is equivalent.
- **Composition vectors** (`z1`, `z2`, ...) are stored as learned.
- **`well_determined` column (structural files only).** It is 0 for Kr and Xe. Kr occurs in none of the 120,000 pooled training structures and Xe in four, so their rows are not determined by the data. Do not read their coordinates as predictions.

Which matrix is which in the article:
- `structural_network/86el_Nel4.csv` and `86el_Nel8.csv` (and the `25met` ones) are the transferred matrices FIX-LRN of Table 3 and Tables S8 and S9.
- The full set of dimensions gives the curves of Fig. 2.
- The linear matrices are fit on 100,000 structures at Ñ_el = 4 and 8 and on 32,000 otherwise.
- The composition vectors are those of Fig. 3 and of the composition transfer test.

`86el_Nel4_directions.csv` gives the coordinates of Fig. S1:
- They are computed from the four-dimensional network space, centered on the mean of the 84 well-determined elements.
- The electronegativity direction is fitted first, then the size direction (log molar volume) orthogonal to it, then the d filling within what is left.
- The fourth direction is the remaining axis.
- These coordinates are for interpretation. A model should use the orthonormal U itself, whose span includes the near-constant direction.

`examples/load_element_space.py` shows how to load a file and contract an element-resolved neighbor density or a composition with it.

### Splits

The structures come from:
- **Alexandria:** the PBE release of 2025.07.02, and the PBEsol and SCAN calculations.
- **Materials Project:** used as a second test set.

Each file in `splits/` lists the source identifiers of one set, in the order of the arrays used by the code:

| File | Source | Structures |
|---|---|---|
| `all_train` | Alexandria PBE | 120,000 (pool from which N = 10^3–10^5 are drawn) |
| `all_val`, `all_test` | Alexandria PBE | 10,000, 30,000 |
| `all_train1m` | Alexandria PBE | 1,000,000 |
| `all_mp` | Materials Project | 30,000 |
| `tm25_train`, `tm25_val`, `tm25_test` | Alexandria PBE | 120,000, 10,000, 23,241 |
| `tm25_mp` | Materials Project | 2,599 |
| `all_ps_*`, `all_scan_*` | Alexandria PBEsol, SCAN | 120,000, 10,000, 30,000 |
| `tm25_ps_*`, `tm25_scan_*` | Alexandria PBEsol, SCAN | 21,095, 1,403, 2,593 |

How the splits are made:
- **Chemical systems held out:** the SHA-1 hash of a structure's set of elements decides its split, so a test compound never shares its element set with a training compound. Structures with more than 40 sites or |E_form| > 5 eV/atom are excluded.
- **Training subsets:** a training set of N structures is drawn from the 120,000-structure pool by a seeded permutation in the code.
- **Duplicate entries:** a few structures match several source entries with identical formation energy and atoms (8 of the 1.75 million). Their line lists all matching identifiers, separated by `|`.

**Materials Project identifiers:** these are given as stored in the snapshot we used (for example `mp-aaaaaaab`).

### Compositions

`compositions/alexandria_compositions.csv.gz` has one row per composition within the 86 elements:
- the lowest-energy Alexandria PBE polymorph, with at most 8 elements and |E_form| ≤ 5 eV/atom;
- its split (same chemical-system hash as the structures);
- its formation energy (eV/atom), band gap (eV), and volume per atom (Å^3).

Compositions are written as element symbols followed by atomic fractions.

## Code

`code/` contains the scripts used for the article; `code/README.md` lists the entry points. They need Python 3.11, PyTorch, NumPy, and pymatgen. The raw Alexandria and Materials Project data must be downloaded from their sources.

## License and attribution

- **Data:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Code:** MIT license.
- **Upstream data:** the structures and energies derive from Alexandria (CC BY 4.0) and the Materials Project (CC BY 4.0). Please cite them together with the article:
  - Schmidt, J. et al. Machine-learning-assisted determination of the global zero-temperature phase diagram of materials. *Adv. Mater.* 35, 2210788 (2023).
  - Jain, A. et al. Commentary: The Materials Project: a materials genome approach to accelerating materials innovation. *APL Mater.* 1, 011002 (2013).
