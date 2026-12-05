# Phase 6 – PCA Dimensionality Analysis

## Overview

Phase 6 evaluates the information density of the static embeddings by systematically compressing them via Principal Component Analysis (PCA) from 832 dimensions down to as few as 2 dimensions. At each compression level, the script tests how well the compressed embeddings can reconstruct the geometric reasoning of the full dynamic GNN (using the Phase 5 reconstruction test). By comparing Hull vs. Global embeddings across this compression sweep, we determine whether filtering to thermodynamically stable structures produces a more information-dense representation.

---

## Script: `phase6_pca_shootout.py`

This script performs a dimensionality reduction sweep, testing correlation with dynamic GNN distances at each PCA compression level.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase6_pca_shootout.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase6_pca_shootout.py"
    ```

### Glossary

- **PCA (Principal Component Analysis)**: Algorithm that finds directions of maximum variance in data, compressing 832 dimensions into $k$ components by discarding least important variance.
- **$k$ (Components)**: Number of dimensions after compression. Sweep tests $k \in [2, 3, 5, 10, 20, 50, 88, 832]$.
- **Polymorph Pairs**: Structures with identical reduced chemical formula (e.g., two $SiO_2$ polymorphs). Controls for bulk chemistry to isolate geometric effects.
- **Ground Truth**: Symmetric Chamfer distance from full 832-dimensional dynamic GNN node matrices.

### Function Breakdown

**1. `load_dynamic_embeddings(...)`**

Loads pre-computed 832-dimensional dynamic GNN node embeddings from atomic parquet files. Applies Z-normalization using global parameters but preserves absolute magnitude (no $L^2$ normalization).

**2. `compress_with_pca(embeddings, k)`**

Applies PCA to reduce embeddings from 832 to $k$ dimensions. Returns the compressed component matrix.

**3. `restandardize_components(components)`**

Critical post-processing step: PCA compression inherently shrinks vector magnitude. This function applies `StandardScaler` to force each component back to unit variance ($\sigma = 1$), maintaining commensurability between chemical and geometric coordinates in the augmented $\mathbb{R}^{3+d}$ space.

**4. `compute_amd_distances(...)`**

Computes pairwise `xtaldist` AMD distances between polymorph structures using the compressed $k$-dimensional embeddings.

**5. `compute_chamfer_distances(...)`**

Computes symmetric Chamfer distances between full dynamic GNN node matrices for the same polymorph pairs. Serves as ground truth.

**6. `run_pca_sweep(...)`**

Main loop that iterates over all $k$ values, compresses both Hull and Global embeddings, computes AMD and Chamfer distances, and calculates Pearson correlation between the two distance arrays.

**7. `run_rq_sweep(...)`**

Additional sweep that tests representational quality (RQ1 linear probing, RQ2 k-NN Jaccard, RQ4 analogy) at each compression level to evaluate how PCA affects chemical reasoning tasks.

**8. `main()`**

Orchestrates the full pipeline: loads polymorph data, runs PCA compression sweep, runs RQ sweep, generates plots comparing Hull vs. Global performance across compression levels.

---

## Results

### PCA Compression vs. GNN Reconstruction

![PCA shootout: correlation vs components](./figures/phase6_pca_shootout.png)

The plot shows Pearson correlation between `xtaldist` AMD distances (using compressed static embeddings) and dynamic GNN Chamfer distances, as a function of PCA components $k$.

**Interpretation:**

- **Plateau**: As $k$ increases, correlation rises and eventually plateaus, indicating the intrinsic dimensionality of chemical rules governing lattice geometry. Dimensions beyond the plateau contain noise or redundant features.
- **Hull vs. Global**: The relative ascent rates indicate information density. If Hull embeddings reach the plateau faster, they are more information-dense—their primary components capture more structural information per dimension.

### RQ Performance Across Compression

=== "RQ1 — Linear Probing"

    ![Linear probing vs PCA components](./figures/phase6_rq1_sweep_bars.png)

=== "RQ2 — k-NN Jaccard"

    ![k-NN Jaccard vs PCA components](./figures/phase6_rq2_sweep_bars.png)

=== "RQ4 — Chemical Analogy"

    ![Analogy vs PCA components](./figures/phase6_rq4_sweep_bars.png)

=== "Combined RQ Sweep"

    ![All RQs vs PCA components](./figures/phase6_rq_sweep.png)

### Detailed RQ Results

=== "Linear Probing Detail"

    ![Linear probing detail](./figures/phase6_rq_detail/phase6_rq1_linear_probing.png)

=== "k-NN Jaccard Detail"

    ![k-NN Jaccard detail](./figures/phase6_rq_detail/phase6_rq2_knn_jaccard.png)

=== "Analogy Detail"

    ![Analogy detail](./figures/phase6_rq_detail/phase6_rq4_analogy.png)

---

## Scientific Conclusion

Phase 6 quantifies the trade-off between dimensionality and information retention. The PCA compression sweep reveals the minimum number of dimensions required to preserve structural awareness comparable to the full 832-dimensional GNN representation. The comparison between Hull and Global embeddings demonstrates whether filtering to thermodynamically stable structures yields a more efficient, information-dense chemical space.

Key findings from the compression sweep inform practical deployment: users can reduce embedding dimensionality significantly (e.g., to 50-100 components) with minimal loss in structural correlation, enabling faster computation and reduced storage requirements for large-scale materials screening.

**Note:** While individual compression of static or dynamic embeddings to 10-20 dimensions preserves properties well, Phase 8 shows that when both are compressed simultaneously, correlation degrades. This may be related to limitations in the current xtaldist fusion mode (early fusion) and requires further investigation with alternative fusion strategies (late fusion, cross term, matrix fingerprint).
