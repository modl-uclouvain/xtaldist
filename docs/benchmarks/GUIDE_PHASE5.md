# Phase 5 – Dynamic Embeddings

## Overview

Phase 5 serves as a mathematical stress test for the entire `xtaldist` embedding pipeline. Because the static elemental embeddings were originally trained using a Graph Neural Network (GNN) that actively looks at bond lengths and angles, a critical question arises: did the GNN "smuggle" geometric information into the chemical vectors? If so, using these vectors alongside geometric coordinates in `xtaldist` would result in geometric double-counting.

Phase 5 quantifies this effect by comparing static embeddings against live dynamic GNN outputs across three controlled tests: isometry (volumetric scaling), symmetry breaking, and polymorph reconstruction.

---

## Script: `phase5_dynamic_embeddings.py`

This script performs three controlled experiments comparing static lookup embeddings against live GNN-generated dynamic embeddings.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase5_dynamic_embeddings.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase5_dynamic_embeddings.py"
    ```

### Glossary

- **Static Embeddings**: Pre-computed lookup tables (e.g., `global_mean_embeddings.h5`). An element always receives the same vector regardless of its physical environment.
- **Dynamic Embeddings**: Raw GNN node vectors generated on-the-fly. These change based on local coordination geometry.
- **$\Delta e$ (Embedding Shift)**: Euclidean distance ($L^2$ norm) between a vector before and after physical distortion. $\Delta e = 0$ indicates geometric invariance.
- **Polymorphs**: Distinct crystal structures with identical reduced chemical formula (e.g., diamond and graphite). Used to control for bulk chemistry.
- **Chamfer Distance**: Distance metric for comparing point clouds of different sizes. Maps each atom in Structure A to its most similar counterpart in Structure B, preserving local details without requiring identical matrix shapes.

### Function Breakdown

**1. `apply_strain(structure, strain_factor)`**

Applies volumetric strain to a crystal structure by scaling lattice parameters. Used in T5.1 to test isometry—pure volumetric scaling without chemical change.

**2. `get_dynamic_embedding(structure, model_names)`**

Runs the MatterVial GNN live on a structure to generate dynamic node embeddings. Returns the full node-embedding matrix where each atom's vector depends on its local coordination environment.

**3. `compute_chamfer_distance(mat1, mat2)`**

Computes Chamfer distance between two node-embedding matrices of potentially different sizes (e.g., comparing unit cells with different atom counts). For each atom in mat1, finds the nearest neighbor in mat2 and vice versa, then averages the minimum distances.

**4. `test_T5_1_isometry_leak(...)`**

Samples 20 real crystal structures, applies 5% volumetric strain, and measures $\Delta e$ between baseline and strained structures using both static and dynamic embeddings. Static embeddings should show $\Delta e = 0$ (geometry-invariant), while dynamic embeddings will show non-zero shift (geometry-sensitive).

**5. `test_T5_2_symmetry_breaking(...)`**

Builds cubic and tetragonally distorted $BaTiO_3$ structures. Computes `xtaldist` AMD distance between them using static embeddings, and Chamfer distance using dynamic GNN embeddings. Tests how each representation handles fundamental symmetry changes.

**6. `test_T5_3_reconstruction(...)`**

Filters Alexandria to find polymorph groups (identical formulas). Computes pairwise distances using: (1) Static chemistry + AMD, and (2) Pre-computed dynamic GNN matrices + Chamfer distance. Computes Pearson and Spearman correlation between the two distance arrays. Tests whether the simple `xtaldist` formula can approximate complex GNN reasoning.

**7. `test_T5_4_random_pairs(...)`**

Additional control test using random structure pairs to establish baseline correlation levels.

**8. `test_T5_5_isostructural(...)`**

Tests correlation specifically on isostructural pairs (same space group, similar site counts) to control for geometric similarity.

**9. `test_T5_6_alchemical(...)`**

Tests correlation on alchemical pairs (one-element substitutions) to evaluate how well static embeddings capture substitution chemistry compared to dynamic GNN representations.

**10. `main()`**

Orchestrates all tests with appropriate data sources: live GNN inference for T5.1–T5.2 (requires synthetic structures), pre-computed parquets for T5.3–T5.6 (requires large-scale sampling). Applies global Z-normalization to all dynamic embeddings but preserves absolute magnitude (no $L^2$ normalization) to maintain chemical promiscuity information.

---

## Results

### T5.1 — Isometry Leak

| Embedding Type | $\Delta e$ (5% strain) |
|----------------|------------------------|
| Static | 0.00 (by definition) |
| Dynamic | 16.64 |

**Interpretation:** The GNN actively encodes volumetric strain in its node vectors, while static embeddings remain invariant. This confirms that static embeddings successfully decouple chemistry from geometry, preventing geometric double-counting in `xtaldist`.

![Isometry leak visualization](./figures/phase5_isometry_leak.png)

### T5.2 — Symmetry Breaking

| Metric | Distance |
|--------|----------|
| Static `xtaldist` (cubic → tetragonal) | 0.120 |
| Dynamic GNN (cubic → tetragonal) | 0.883 |

**Interpretation:** When symmetry is broken, the GNN amplifies the distance by over 7× by morphing node vectors to signal environmental change. Static embeddings remain stable, allowing the AMD algorithm to cleanly measure geometric distortion without chemical contamination.

### T5.3 — Reconstruction (Polymorph Pairs)

| Correlation | Value | p-value |
|-------------|-------|---------|
| Pearson ($r$) | 0.649 | $< 0.001$ |
| Spearman ($\rho$) | 0.652 | — |

**Interpretation:** The `xtaldist` framework (static $\mu$ + AMD) captures approximately 42% of the variance ($R^2$) of the full GNN ensemble's Chamfer distances. This indicates that the simple, interpretable mathematical formula preserves the primary structural awareness required for materials informatics while avoiding the computational cost of live GNN inference.

=== "Reconstruction Scatter"

    ![xtaldist vs GNN distances](./figures/phase5_t5_3_reconstruction.png)

=== "w_chem Sweep"

    ![Correlation vs w_chem parameter](./figures/phase5_t5_3_wchem_sweep.png)

### T5.4 — Random Pairs (Baseline)

| Correlation | Value |
|-------------|-------|
| Pearson ($r$) | 0.453 |

Random structure pairs show lower baseline correlation, confirming that the higher correlation in T5.3 reflects genuine structural similarity captured by both methods.

=== "Random Pairs Scatter"

    ![Random pairs correlation](./figures/phase5_t5_4_random_pairs.png)

=== "w_chem Sweep (Random)"

    ![Correlation vs w_chem (random)](./figures/phase5_t5_4_wchem_sweep.png)

### T5.5 — Isostructural Pairs

| Correlation | Value |
|-------------|-------|
| Pearson ($r$) | 0.698 |

Isostructural pairs (same space group, similar geometry) show higher correlation, indicating both methods align well when geometric context is similar.

![Isostructural correlation](./figures/phase5_t5_5_isostructural.png)

### T5.6 — Alchemical Pairs

| Correlation | Value |
|-------------|-------|
| Pearson ($r$) | 0.507 |

Alchemical pairs (one-element substitutions) show moderate correlation, reflecting the challenge of capturing substitution chemistry without explicit geometric context.

=== "Alchemical Scatter"

    ![Alchemical pairs correlation](./figures/phase5_t5_6_alchemical.png)

=== "Alchemical w_chem Sweep"

    ![Correlation vs w_chem (alchemical)](./figures/phase5_t5_6_scatter.png)

---

## Scientific Conclusion

**Note:** The results above are from the early fusion implementation only. The moderate correlation ($r \approx 0.65$) with dynamic GNN embeddings indicates that early fusion allows chemistry to distort geometry excessively. Alternative fusion modes (late fusion, cross term, matrix fingerprint) are being evaluated to improve agreement with the dynamic GNN ground truth.

Static representations cannot perfectly replicate the complex, non-linear, many-body interactions of a deep neural network. Phase 5 demonstrates that while `xtaldist` captures significant structural awareness, the fusion strategy critically impacts agreement with dynamic GNN outputs. The framework provides an interpretable, computationally efficient alternative to black-box dynamic featurization, with ongoing optimization of fusion modes to better balance chemical and geometric contributions.

The key advantage remains decoupling: static embeddings remain invariant to geometric perturbations, preventing the "geometric double-counting" that would occur if geometry-sensitive GNN vectors were used alongside explicit coordinate distances in the augmented space.
