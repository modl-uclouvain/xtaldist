# Phase 8 – Double PCA Validation

## Overview

Phase 8 completes the PCA compression analysis by fixing both static and dynamic embeddings at the optimal $k = 10$ dimensionality identified in Phases 6–7, then performs a sensitivity analysis on the chemical weighting parameter $w_{chem}$. Three tests validate the complete pipeline: dual compression at $k = 10$, $w_{chem}$ sensitivity sweep, and progressive dual-compression $k$ sweep.

---

## Script: `phase8_final_validation.py`

This script performs final validation tests with both static and dynamic embeddings compressed to the optimal dimensionality.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase8_final_validation.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase8_final_validation.py"
    ```

### Glossary

- **Dual Compression**: Both static elemental embeddings (via independent PCA) and dynamic node embeddings (via Phase 7 IncrementalPCA) are compressed to the same dimensionality $k$. Tests whether a single low-dimensional space can capture both static lookup-table chemistry and dynamic deep-learning geometry.
- **$w_{chem}$**: Chemical weighting parameter in `xtaldist`. At $w_{chem} = 0$, AMD distance is purely geometric. At $w_{chem} = 1$, it is purely chemical. The sweep identifies the optimal balance.
- **Bootstrap CI**: 95% confidence intervals computed via 2000 bootstrap resamples of the Pearson $r$ statistic.

### Function Breakdown

**1. `test_T8_1_dual_compression(...)`**

Compresses both static and dynamic embeddings to 10 dimensions using independent PCA bases. Computes AMD distances using $k = 10$ elemental embeddings at $w_{chem} = 0.5$, and Chamfer distances using $k = 10$ projected node matrices. Calculates Pearson $r$ and Spearman $\rho$ between the two distance arrays over polymorph pairs.

**2. `test_T8_2_wchem_sensitivity(...)`**

Fixes both embeddings at $k = 10$. Computes dynamic Chamfer array once, then recomputes static AMD array for each $w_{chem} \in [0.0, 0.1, \ldots, 1.0]$. Produces line plot of $r$ vs $w_{chem}$ with shaded 95% bootstrap CI.

**3. `test_T8_3_dual_compression_sweep(...)`**

Sweeps over $k \in [10, 20, 32, 50, 64, 88, 832]$, compressing both static and dynamic to the same dimensionality at each step. For $k > 88$, static side cannot compress further (limited by 89 elements), so those are passthrough.

**4. `bootstrap_correlation(...)`**

Computes bootstrap confidence intervals for correlation coefficients by resampling the distance arrays with replacement.

**5. `main()`**

Orchestrates all three tests: T8.1 dual compression at $k = 10$, T8.2 $w_{chem}$ sensitivity sweep, T8.3 progressive dual-compression sweep. Loads Phase 7 IncrementalPCA model, collects polymorph data, and generates all plots.

---

## Results

### T8.1 — Dual Compression (k = 10, w<sub>chem</sub> = 0.5)

| Metric | Value |
|--------|-------|
| Pearson $r$ | 0.422 |
| Spearman $\rho$ | 0.458 |
| 95% CI | [0.37, 0.48] |
| $n$ pairs | 1000 |

![Dual compression scatter at k=10](./figures/phase8_t81_scatter_k10.png)

### T8.2 — w<sub>chem</sub> Sensitivity Sweep (k = 10)

| $w_{chem}$ | Pearson $r$ | 95% CI |
|------------|-------------|--------|
| **0.0** | **0.562** | **[0.51, 0.61]** |
| 0.1 | 0.532 | [0.48, 0.58] |
| 0.2 | 0.492 | [0.44, 0.55] |
| 0.5 | 0.422 | [0.37, 0.47] |
| 1.0 | 0.217 | [0.15, 0.28] |

![w_chem sensitivity sweep at k=10](./figures/phase8_t82_wchem_sweep_k10.png)

**Interpretation:** Correlation is maximized at $w_{chem} = 0.0$ (pure geometry) and monotonically decreases as chemical weight increases. This confirms that dynamic Chamfer distance (computed directly on node matrices without spatial coordinates) is primarily geometric. The static AMD distance that best matches it leans entirely on spatial shell structure, validating the orthogonality of the embedding extraction (Phase 5's geometric decoupling proof).

### T8.3 — Progressive Dual-Compression Sweep (w<sub>chem</sub> = 0.5)

| $k$ | Pearson $r$ | 95% CI | $n$ pairs |
|-----|-------------|--------|-----------|
| 10  | 0.422       | [0.37, 0.48] | 1000 |
| 20  | 0.447       | [0.40, 0.49] | 1000 |
| 32  | 0.453       | [0.40, 0.50] | 1000 |
| 50  | 0.453       | [0.40, 0.50] | 1000 |
| 64  | 0.471       | [0.42, 0.52] | 1000 |
| 88  | 0.473       | [0.42, 0.52] | 1000 |
| 832 | 0.533       | [0.48, 0.58] | 1000 |

=== "Dual Compression Sweep"

    ![Dual compression k-sweep](./figures/phase8_t83_dual_sweep.png)

=== "Shared Basis at k=10"

    ![Shared basis scatter](./figures/phase8_t83_shared_basis_k10.png)

**Interpretation:** The dual-compression curve is relatively flat from $k = 10$ to $k = 88$, gaining only ~5 percentage points. The significant jump occurs at $k = 832$ (no compression). While individual compression of static or dynamic embeddings to 10-20 dimensions preserves properties well (Phases 6-7), the dual-compressed scenario shows degraded correlation. This may be related to limitations in the current xtaldist fusion mode (early fusion) where chemistry distorts geometry excessively. Alternative fusion strategies (late fusion, cross term, matrix fingerprint) are being evaluated to improve agreement when both representations are compressed.

---

## Scientific Conclusions

1. **Individual vs. dual compression**: Phases 6 and 7 demonstrate that compressing static or dynamic embeddings individually to 10-20 dimensions preserves properties well. However, Phase 8 shows that when both are compressed simultaneously, correlation degrades significantly. This suggests the current fusion strategy (early fusion) may not optimally handle low-dimensional representations.

2. **Early fusion hampers geometric information**: The $w_{chem}$ sweep confirms that Chamfer distance between node matrices is primarily geometric. Static AMD distance correlates best at $w_{chem} = 0$, indicating that early fusion allows chemistry to distort geometry excessively. This corroborates the finding that the current fusion strategy limits geometric awareness.

3. **Fusion mode limitations**: The degraded performance in dual compression scenarios is likely related to early fusion allowing chemistry to distort geometry excessively. Alternative fusion strategies (late fusion, cross term, matrix fingerprint) are being evaluated to improve agreement when both representations are compressed.

4. **Practical recommendation pending**: While dimensionality reduction shows promise for individual embedding spaces, the optimal production configuration requires further investigation with improved fusion modes. Current results suggest using full-dimensional embeddings or conservative compression (50-100 dimensions) until fusion strategies are optimized.
