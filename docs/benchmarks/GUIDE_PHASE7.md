# Phase 7 – Dynamic Embedding PCA Analysis

## Overview

Phase 7 addresses the complementary question to Phase 6: instead of compressing static embeddings, this phase compresses the dynamic GNN node embeddings themselves and measures how well the compressed dynamic distances correlate with static+AMD distances. This identifies the intrinsic dimensionality of geometric information encoded in MatterVial's 832-dimensional node embeddings.

---

## Script: `phase7_dynamic_pca_shootout.py`

This script performs PCA compression on dynamic GNN node embeddings and tests correlation with static AMD distances across compression levels.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase7_dynamic_pca_shootout.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase7_dynamic_pca_shootout.py"
    ```

### Glossary

- **IncrementalPCA**: PCA implementation that fits models incrementally by streaming data in batches. Required because the full atomic feature database (~90 million atomic environments × 832 dimensions) cannot fit in RAM.
- **$k$ (Components)**: Number of PCA dimensions for dynamic node matrix compression. Sweep: $k \in [2, 3, 5, 10, 20, 50, 100, 832]$.
- **Re-Standardization**: After projection to $k$ dimensions, each component is divided by $\sqrt{\lambda_k}$ (square root of explained variance) to restore unit-variance scale, preventing dominant components from overshadowing weaker but information-rich ones.
- **Ground Truth**: Static AMD distances from uncompressed 832-dimensional Global elemental embeddings, computed over polymorph pairs at $w_{chem} = 0.5$.

### Function Breakdown

**1. `fit_incremental_pca(...)`**

Streams all Alexandria atomic parquet files, loading atom rows (832-dim feature vectors), applying Z-normalization, and calling `ipca.partial_fit(X)` to incrementally update the SVD decomposition. Saves the fitted model to `dynamic_pca_model.joblib` for reuse. On subsequent runs, loads the cached model unless `--force-refit` is specified.

**2. `compress_dynamic_matrix(...)`**

Projects a dynamic node matrix from 832 dimensions to $k$ dimensions using the fitted IncrementalPCA model. Applies re-standardization by dividing each component by $\sqrt{\text{explained\_variance}}$.

**3. `compute_chamfer_distance(...)`**

Computes symmetric Chamfer distance between two compressed dynamic node matrices, handling matrices of different sizes (e.g., unit cells with different atom counts).

**4. `run_dynamic_pca_sweep(...)`**

Main loop that iterates over all $k$ values: compresses dynamic node matrices for polymorph pairs, computes Chamfer distances, and calculates Pearson correlation with the fixed static AMD ground truth.

**5. `main()`**

Orchestrates the full pipeline: fits or loads the IncrementalPCA model, collects polymorph pairs, runs the compression sweep, loads Phase 6 results for overlay comparison, and generates the final correlation plot.

---

## Results

### Dynamic PCA Compression vs. Static AMD

| $k$ | Pearson $r$ | 95% CI | $n$ pairs |
|-----|-------------|--------|-----------|
| 2   | 0.451       | [0.34, 0.56] | 1000 |
| 3   | 0.472       | [0.36, 0.58] | 1000 |
| 5   | 0.533       | [0.42, 0.63] | 1000 |
| **10** | **0.652** | **[0.56, 0.74]** | **1000** |
| 20  | 0.612       | [0.51, 0.70] | 1000 |
| 50  | 0.580       | [0.48, 0.67] | 1000 |
| 100 | 0.574       | [0.46, 0.67] | 1000 |
| 832 | 0.604       | [0.50, 0.69] | 1000 |

![Dynamic PCA shootout: correlation vs components](./figures/phase7_dynamic_pca_shootout.png)

**Interpretation:**

- **Peak at $k = 10$**: Correlation peaks sharply at 10 dimensions ($r = 0.652$), indicating that only 10 principal components of the GNN's 832-dimensional output contain the majority of geometrically relevant information. The remaining 822 dimensions encode redundant statistical noise that dilutes the geometric signal when included in Chamfer distance calculations.
- **Decay after $k = 10$**: Unlike Phase 6 (where adding more static dimensions was monotonically helpful up to a plateau), the dynamic curve decreases after $k = 10$. This reflects the curse of dimensionality: in very high dimensions, all pairwise distances converge toward similar values, reducing discrimination power.
- **Convergence at $k = 832$**: At full dimensionality (no compression), the result matches the Phase 5 baseline ($r \approx 0.60$), confirming internal consistency.

---

## Scientific Conclusion

Phase 7 identifies $k = 10$ as the empirical intrinsic dimensionality of geometric information in MatterVial's dynamic embeddings. The peak correlation at 10 dimensions demonstrates that the majority of structurally relevant information is concentrated in a low-dimensional subspace, while higher dimensions primarily contribute noise.

This finding has practical implications: compressing dynamic embeddings to 10 dimensions preserves geometric awareness while significantly reducing computational cost. Phase 8 exploits this by fixing both static and dynamic embeddings at $k = 10$ simultaneously for final validation.
