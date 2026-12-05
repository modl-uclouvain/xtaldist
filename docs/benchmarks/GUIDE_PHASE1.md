# Phase 1 – Global Elemental Embeddings

## Overview

Phase 1 processes the full Alexandria DFT database (5M+ structures, 51 parquet files) to extract a single **832-dimensional static fingerprint** for each of 89 elements. It then validates these embeddings through clustering, correlation, and analogy tests — benchmarking against Pettifor, ICSD Substitution, and Random baselines.

The two scripts are split into a **Generator** (Script 1) and an **Interrogator** (Script 2). Script 1 builds the augmented chemical space, and Script 2 puts it on trial against simpler models to prove its worth.

---

## Script 1: `phase1_global_embeddings.py` (The Generator)

This script processes the massive Alexandria dataset to extract, normalize, and save a single, static 832-dimensional "fingerprint" for each element, followed by basic sanity checks.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase1_global_embeddings.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase1_global_embeddings.py"
    ```

### Function Breakdown

**1. `aggregate_all_files(data_dir)`**

Iterates through all 51 Alexandria Parquet files, streaming them into memory to avoid RAM exhaustion. Accumulates raw GNN node features for every occurrence of each element across the entire database. This produces the global average representation that anchors each element's mathematical vector in millions of realized chemical environments.

**2. `build_and_save_embeddings(agg, output_dir)`**

Computes element-wise means and standard deviations from the accumulated sums. Applies Z-score normalization to ensure no single GNN feature dominates, then $L^2$-normalizes to project all element vectors onto the unit hypersphere. Saves:
- `global_mean_embeddings.h5` — mean embeddings for use in `xtaldist`
- Standard deviation vectors — for flexibility analysis in Phase 4
- Normalization parameters (mean, std) — required for dynamic embedding normalization in later phases

**3. `test_T1_1_chemical_clustering(...)`**

Reduces the 832-dimensional space to 2D using PCA and UMAP, then projects elements colored by chemical properties (metal/non-metal, group, period). Computes Silhouette Score to quantify clustering quality. Validates that chemical categories naturally separate in the embedding space without explicit supervision.

**4. `test_T1_2_mantel(...)`**

Performs Mantel test comparing two distance matrices: (1) Euclidean distances between elements in the 832D embedding space, and (2) distances in simple property space (e.g., electronegativity difference, atomic radius difference). Positive Pearson correlation indicates the embedding space intrinsically encodes fundamental chemical rules.

**5. `test_T1_3_perovskite(...)`**

Loads Perovskite CIF structures and computes `xtaldist` AMD distances using the new global embeddings at $w_{\mathrm{chem}} = 0.5$. Validates that the embeddings integrate correctly with the existing mathematical framework and maintain polymorph separation capability.

**6. `plot_element_heatmap(...)`**

Generates a distance matrix heatmap comparing all 89 elements to each other, sorted by atomic number. Visualizes periodic patterns (dark bands along diagonal, checkerboard structure) confirming that elements in the same periodic group are mathematically proximate in the embedding space.

### T1.1 Results — Chemical Clustering

=== "PCA — Metal/Non-metal"

    ![PCA colored by metal/non-metal](./figures/phase1_elemental_pca_is_metal.png)

=== "PCA — Period"

    ![PCA colored by period](./figures/phase1_elemental_pca_period.png)

=== "PCA — Group"

    ![PCA colored by group](./figures/phase1_elemental_pca_group.png)

=== "UMAP — Metal/Non-metal"

    ![UMAP colored by metal/non-metal](./figures/phase1_elemental_umap_is_metal.png)

=== "UMAP — Electronegativity"

    ![UMAP colored by electronegativity](./figures/phase1_elemental_umap_electronegativity.png)

=== "UMAP — Group"

    ![UMAP colored by group](./figures/phase1_elemental_umap_group.png)

=== "UMAP — Period"

    ![UMAP colored by period](./figures/phase1_elemental_umap_period.png)

### T1.1 — Distance Heatmap

![Elemental distance heatmap](./figures/phase1_elemental_distance_heatmap.png)

---

## Script 2: `phase1_representational_quality.py` (The Interrogator)

This script answers the reviewer's inevitable question: *"Why use an 832-dimensional neural network output instead of just the 1D Pettifor scale?"* It benchmarks your new embeddings against baselines (Pettifor, ICSD Substitution, and Random Noise).

??? note "Full source code (click to expand & scroll)"

    ```python title="phase1_representational_quality.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase1_representational_quality.py"
    ```

### Function Breakdown

**1. `_align` & `_load_baselines`**

Aligns element sets between Alexandria embeddings and baseline representations (Pettifor, ICSD Substitution, Random). Removes elements present in one representation but not another to ensure fair, apples-to-apples comparison across all baselines.

**2. `rq1_linear_probing(...)`**

Trains Logistic Regression classifiers to predict chemical properties (metal/non-metal, block s/p/d/f, transition metal) using only the embedding vectors as input. Uses 5-fold cross-validation to prevent overfitting. Linear probing is a standard ML interpretability technique: high accuracy with a simple linear model indicates chemical information is cleanly separated in the latent space.

**3. `rq2_knn_jaccard(...)`**

For each element, identifies its 5 nearest neighbors in the embedding space and its 5 nearest neighbors in property space (electronegativity). Computes Jaccard index (intersection over union) to quantify neighborhood overlap. High overlap validates that local geometric structure in the embedding space corresponds to chemical similarity.

**4. `rq3_trustworthiness(...)`**

Evaluates whether 2D UMAP projections faithfully represent the high-dimensional embedding space. Trustworthiness measures how well local neighborhoods are preserved during dimensionality reduction; low values indicate unrelated points artificially collapsed together in the visualization.

**5. `rq4_analogy(...)`**

Tests relational chemical reasoning via vector arithmetic: given query $\mathbf{e}_{\mathrm{Na}} - \mathbf{e}_{\mathrm{Li}} + \mathbf{e}_{\mathrm{K}}$, searches for the nearest element vector. Correct retrieval of $\mathbf{e}_{\mathrm{Rb}}$ demonstrates the embedding space captures periodic trends and chemical relationships beyond static groupings.

**6. `plot_summary_radar(...)`**

Aggregates accuracy scores, Jaccard indices, and analogy metrics from RQ1–RQ4 into a single radar chart comparing MatterVial embeddings against Pettifor, ICSD Substitution, and Random baselines. Provides a unified visualization of representational quality across all evaluation axes.

### RQ Results — Figures

=== "RQ1 — Linear Probing"

    ![Linear probing accuracy](./figures/phase1_rq1_linear_probing.png)

=== "RQ2 — k-NN Jaccard"

    ![k-NN Jaccard similarity](./figures/phase1_rq2_knn_jaccard.png)

=== "RQ3 — Trustworthiness"

    ![Trustworthiness scores](./figures/phase1_rq3_trustworthiness.png)

=== "RQ4 — Chemical Analogy"

    ![Chemical analogy accuracy](./figures/phase1_rq4_analogy.png)

### Key Metrics Summary

| Test | MatterVial (832D) | Pettifor (1D) | ICSD Substitution (98D) | Random |
|------|-------------------|---------------|-------------------------|--------|
| Metal/Non-metal (RQ1) | **0.955** | 0.810 | 0.988 | 0.753 |
| Block s/p/d/f (RQ1) | **0.989** | 0.776 | 0.944 | 0.472 |
| Transition metal (RQ1) | **0.954** | 0.652 | 0.910 | 0.595 |
| Analogy top-1 (RQ4) | **0.739** | 0.348 | 0.435 | 0.000 |
| Analogy top-3 (RQ4) | **0.913** | 0.565 | 0.652 | 0.087 |

---

## Baselines Reference

All baselines are defined in `_load_baselines()` in the RQ script, which delegates to XTALDIST's data files:

- **Pettifor** — `xtaldist.embeddings._pettifor()` → `XTALDIST/data/mod_petti.json`
  - Modified Pettifor number: 1D empirical chemical scale derived from observed substitution patterns in crystal structures, normalized to [0, 1]
- **ICSD Substitution** — `xtaldist.embeddings._substitution()` → `XTALDIST/data/substitution.dat`
  - Co-occurrence counts of element pairs in the ICSD (Inorganic Crystal Structure Database), L2-normalized to 98D vectors
  - Each element's vector encodes how frequently it co-occurs with every other element
- **Random** — `np.random.default_rng(42)`, 832D L2-normalized Gaussian noise
  - Serves as a null baseline: any meaningful embedding should exceed this performance floor

---

## Glossary: Block (s/p/d/f) Classification

The linear probing task evaluates whether logistic regression trained on embeddings can predict electron orbital block:

| Block | Orbitals filled | Examples |
|-------|-----------------|----------|
| s | 1s, 2s, 3s… (groups 1–2) | H, He, Li, Na, K, Ca |
| p | 2p, 3p, 4p… (groups 13–18) | C, N, O, F, Si, Cl, Ge |
| d | 3d, 4d, 5d (groups 3–12) | Fe, Cu, Zn, W, Pt, Au |
| f | 4f, 5f (lanthanides + actinides) | La, Ce, U, Th |

The 98.9% accuracy indicates the embedding space is organized by electron block. This is notable because the model was not explicitly trained on block labels; it learned this structure implicitly from formation energies, band gaps, and elastic properties.
