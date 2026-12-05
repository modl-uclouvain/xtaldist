# Phase 3 – Property Analysis

## Overview

Phase 3 tests whether the embedding space encodes macroscopic physical properties (band gap, thermodynamic stability) beyond pure chemical information. It uses a computationally efficient proxy—representing structures as the mean of their elemental vectors—to enable large-scale property analysis without full geometric AMD computation.

Two scripts are used: a **Property Analyzer** (Script 1) that projects structures by band gap and stability, and an **xtaldist Assessment** (Script 2) that evaluates the full AMD metric against property baselines.

---

## Script 1: `phase3_property_analysis.py` (Property Analyzer)

This script samples structures from Alexandria, computes structure-level embeddings by averaging elemental vectors, and tests correlation with electronic and thermodynamic properties.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase3_property_analysis.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase3_property_analysis.py"
    ```

### Function Breakdown

**1. `sample_structures_with_properties(parquet_dir, n_structures)`**

Samples a uniform random subset of structures (default 2,000) from Alexandria parquet files, extracting composition, band gap (`band_gap_ind`), and stability (`e_above_hull`). Provides a statistically significant dataset for rapid iteration without loading the full database.

**2. `build_structure_embeddings(df, emb_dict)`**

Creates structure-level embeddings by averaging constituent elemental vectors. For a structure like $BaTiO_3$, fetches vectors for Ba, Ti, and O and computes their mean. This "bag-of-atoms" representation is a computationally cheap proxy for full AMD distance—useful for large-scale ML tasks where exact geometry is secondary.

**3. `test_T3_1_bandgap_gradient(...)`**

Projects structures to 2D using PCA and UMAP, colored by band gap (raw and log-scale). Computes Pearson correlation between the first Principal Component (PC1) and band gap. High correlation indicates the embedding space naturally orders materials by electronic structure.

**4. `test_T3_2_metal_classification(...)`**

Binary classification task: labels structures with band gap ≤ 0.01 eV as "Metal" (0), others as "Non-metal" (1). Trains 5-Nearest Neighbors classifier to predict metallicity from embedding space. Translates visual band gap gradients into a quantitative accuracy metric.

**5. `plot_stability_projection(...)`**

Projects structures using PCA, colored by `e_above_hull` with a traffic-light colormap (green = stable, red = unstable). Clips maximum red value at 1.0 eV/atom to prevent outliers from washing out the color scale. Visualizes the stability landscape to reinforce Phase 2 findings.

**6. `main()`**

Orchestrator that runs the full pipeline (T3.1, T3.2, stability plots) twice: once with Global embeddings, once with Hull embeddings. Enables direct comparison of which embedding space yields better property prediction.

---

## Script 2: `phase3_xtaldist_assessment.py` (xtaldist Assessment)

This script evaluates the full `xtaldist` AMD distance metric against property baselines, comparing against a composition-only baseline to quantify the value of geometric information.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase3_xtaldist_assessment.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase3_xtaldist_assessment.py"
    ```

### Function Breakdown

**1. `compute_boa_distances(...)`**

Computes Bandgap-on-Axis (BOA) distances: for each structure, finds the nearest neighbor in embedding space and calculates the absolute difference in band gap. Lower BOA indicates structures with similar embeddings have similar band gaps.

**2. `compute_xtaldist_distances(...)`**

Computes full `xtaldist` AMD distances between structure pairs using the specified fusion mode (early_fusion, late_fusion, cross_term, or matrix_fingerprint). Incorporates both 3D geometry and chemical embeddings.

**3. `test_xtaldist_vs_bandgap(...)`**

Computes Spearman correlation between `xtaldist` distances and band gap differences. Tests whether geometrically similar structures have similar electronic properties. Compares against composition-only baseline to isolate the contribution of geometry.

**4. `test_xtaldist_vs_stability(...)`**

Computes correlation between `xtaldist` distances and stability differences (`e_above_hull`). Tests whether the metric captures thermodynamic relationships.

**5. `main()`**

Runs correlation tests for multiple fusion modes and parameter settings (e.g., varying `w_chem`). Outputs JSON results with correlation coefficients and p-values.

---

## Results

### T3.1 — Band Gap Correlation

| Embedding | PC1–Bandgap $r$ | Metal/Insulator Accuracy |
|-----------|-----------------|-------------------------|
| Global | 0.202 | 89% |
| Hull | 0.175 | 89% |

Both embeddings achieve ~89% accuracy in classifying metals vs. insulators from composition alone, indicating the space separates conductors from insulators. The modest PC1–bandgap correlation reflects the non-linear relationship between structure and electronic properties.

### T3.1 — Band Gap Projections

=== "Global — PCA"

    ![PCA colored by band gap (Global)](./figures/phase3_bandgap_pca_global.png)

=== "Global — UMAP"

    ![UMAP colored by band gap (Global)](./figures/phase3_bandgap_umap_global.png)

=== "Hull — PCA"

    ![PCA colored by band gap (Hull)](./figures/phase3_bandgap_pca_hull.png)

=== "Hull — UMAP"

    ![UMAP colored by band gap (Hull)](./figures/phase3_bandgap_umap_hull.png)

### T3.2 — Metal/Insulator Classification

=== "Global — PCA"

    ![Metal/insulator PCA (Global)](./figures/phase3_metal_insulator_pca_global.png)

=== "Global — UMAP"

    ![Metal/insulator UMAP (Global)](./figures/phase3_metal_insulator_umap_global.png)

=== "Hull — PCA"

    ![Metal/insulator PCA (Hull)](./figures/phase3_metal_insulator_pca_hull.png)

=== "Hull — UMAP"

    ![Metal/insulator UMAP (Hull)](./figures/phase3_metal_insulator_umap_hull.png)

### Stability Projections

=== "Global"

    ![Stability projection (Global)](./figures/phase3_stability_projection_global.png)

=== "Hull"

    ![Stability projection (Hull)](./figures/phase3_stability_projection_hull.png)

### xtaldist vs. Band Gap

| Metric | Spearman $\rho$ | p-value |
|--------|----------------|---------|
| Composition-only (baseline) | -0.093 | $10^{-13}$ |
| xtaldist (early_fusion) | +0.073 | $10^{-13}$ |

**Interpretation:**

The composition-only baseline yields a negative correlation ($\rho = -0.093$), indicating it cannot distinguish polymorphs—different structures with identical composition (e.g., cubic vs. tetragonal perovskites) are assigned the same vector. The full `xtaldist` metric inverts this to positive ($\rho = +0.073$), demonstrating that incorporating geometry restores physical consistency.

The modest absolute correlation is expected due to:
- **Zero-inflation**: Metals ($E_g = 0$) dominate the dataset, suppressing linear correlation metrics
- **Non-linearity**: Band gap changes involve abrupt quantum phase transitions (e.g., Mott insulator transition), not linear scaling with structural perturbation

The critical finding is the **sign inversion**, not the magnitude: `xtaldist` resolves the topological degeneracy that composition-only representations suffer from.

### BOA Analysis

![BOA vs band gap](./figures/phase3_boa_vs_bandgap.png)

Bandgap-on-Axis (BOA) measures the band gap difference between nearest neighbors in embedding space. Lower BOA values indicate the space organizes materials by electronic similarity.
