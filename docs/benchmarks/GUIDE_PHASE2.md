# Phase 2 – Hull-Restricted Embeddings

## Overview

Phase 2 generates elemental embeddings exclusively from thermodynamically stable structures (≤50 meV/atom above the convex hull). By filtering out high-energy computational artifacts, this phase tests whether restricting the training manifold to physically realizable ground states produces a cleaner, more predictive chemical space.

Two scripts are used: a **Generator** (Script 1) that filters and aggregates, and an **Validator** (Script 2) that benchmarks Hull embeddings against Global embeddings on stability prediction and chemical reasoning tasks.

---

## Script 1: `phase2_hull_embeddings.py` (The Generator)

This script filters the Alexandria database to include only structures on or near the convex hull, then aggregates atomic features to compute hull-restricted elemental embeddings.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase2_hull_embeddings.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase2_hull_embeddings.py"
    ```

### Function Breakdown

**1. `collect_hull_mat_ids(parquet_dir, threshold_ev)`**

Scans the Alexandria database for structures with `e_above_hull ≤ threshold_ev` (default 50 meV/atom). Creates a whitelist of structure IDs that are either exactly on the convex hull or within thermal noise of it. This defines the "stable manifold" used for aggregation.

**2. `aggregate_hull_files(atomic_dir, hull_ids)`**

Streams through atomic feature parquet files, filtering atoms by the hull whitelist. Only atoms belonging to stable structures contribute to the aggregation sums and counts. This ensures elemental averages are computed exclusively from atoms in relaxed, thermodynamically viable coordination environments.

**3. `build_hull_embeddings(agg, output_dir, global_z_params_path)`**

Computes mean vectors for stable elements. Loads the $\mu$ and $\sigma$ Z-score parameters from Phase 1 and applies them to maintain coordinate space consistency with Global embeddings. Applies $L^2$ normalization to project onto the unit hypersphere. Saves `hull_mean_embeddings.h5` for use in `xtaldist`.

**4. `test_T2_1_knn_stability(...)`**

Creates a balanced dataset of stable and unstable structures. Represents each structure by averaging its constituent element vectors. Trains a k-Nearest Neighbors classifier to predict stability based solely on these mean vectors. Runs the test twice: once with Global embeddings, once with Hull embeddings.

**5. `test_T2_2_ghost_of_stability(...)`**

Identifies highly unstable structures (`e_above_hull > 0.5 eV`) and maps them into the Hull embedding space. Finds the nearest stable neighbor for each "ghost" structure. Tests whether the embedding space implicitly encodes structural relaxation vectors.

**6. `struct_vec_from_dict(...)`**

Helper function that converts a composition (element dictionary) into a single mean structure vector by averaging constituent element embeddings. Used for rapid ML classification tests without full `xtaldist` AMD computation.

**7. `plot_global_vs_hull(...)`**

Reduces Global and Hull embeddings from 832D to 2D using UMAP (`n_neighbors=15`, `min_dist=0.1`, `random_state=42`). Plots side-by-side comparisons colored by metal/non-metal. UMAP preserves local topological structure, revealing whether Hull embeddings form tighter clusters after removing unstable data.

---

## Script 2: `phase2_representational_quality.py` (The Validator)

This script evaluates Hull embeddings on the same representational quality tests from Phase 1 (linear probing, k-NN Jaccard, trustworthiness, analogy) to directly compare against Global embeddings.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase2_representational_quality.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase2_representational_quality.py"
    ```

### Function Breakdown

**1. `run_all_rq_tests(...)`**

Runs RQ1 (linear probing), RQ2 (k-NN Jaccard), RQ3 (trustworthiness), and RQ4 (chemical analogy) on the Hull embeddings using the same methodology as Phase 1. Aligns element sets between Hull and Global embeddings for fair comparison.

**2. `plot_comparison(...)`**

Generates side-by-side bar charts comparing Global vs. Hull performance across all RQ tests. Produces a radar chart summarizing the trade-offs between the two embedding strategies.

---

## Results

### T2.1 — Stability Classification (k-NN)

| Embedding | Accuracy | Std |
|-----------|----------|-----|
| Global | 79.7% | 1.25% |
| Hull | 80.1% | 0.87% |

Both embeddings achieve ~80% accuracy in predicting thermodynamic stability from composition alone, indicating that elemental vectors encode deep thermodynamic rules (oxidation states, electronegativity matching, atomic radii compatibility). Hull embeddings show a 30% reduction in cross-validation variance, demonstrating that filtering to the stable manifold produces a more consistent chemical fingerprint.

### T2.1 — UMAP Stability Projections

=== "Global Embeddings"

    ![UMAP of stable/unstable structures with Global embeddings](./figures/phase2_t2_1_stability_umap_global.png)

=== "Hull Embeddings"

    ![UMAP of stable/unstable structures with Hull embeddings](./figures/phase2_t2_1_stability_umap_hull.png)

### Global vs. Hull — RQ Comparison

=== "RQ1 — Linear Probing"

    ![Linear probing comparison](./figures/phase2_rq1_linear_probing.png)

=== "RQ2 — k-NN Jaccard"

    ![k-NN Jaccard comparison](./figures/phase2_rq2_knn_jaccard.png)

=== "RQ3 — Trustworthiness"

    ![Trustworthiness comparison](./figures/phase2_rq3_trustworthiness.png)

=== "RQ4 — Chemical Analogy"

    ![Chemical analogy comparison](./figures/phase2_rq4_analogy.png)

=== "Summary Radar"

    ![Summary radar chart](./figures/phase2_rq_summary_radar.html)

### Key Findings

| Test | Global | Hull | Winner |
|------|--------|------|--------|
| Analogy top-1 (RQ4) | 73.9% | 60.8% | Global |
| Period prediction (RQ1) | 0.538 | 0.516 | Global |
| Block prediction (RQ1) | 0.988 | 0.977 | Global |
| Metal/Non-metal (RQ1) | 0.954 | 0.966 | Hull |
| Stability classification (T2.1) | 79.7% | 80.1% | Hull (lower variance) |

**Interpretation:**

- **Global embeddings** excel at capturing fundamental chemical relationships (periodic table placement, chemical analogies). High-energy structures act as implicit data augmentation, teaching the model how elements respond to non-ideal geometric strain.
- **Hull embeddings** perform better on tasks rooted in physical ground states (metallicity, stability prediction). Filtering out computationally unviable coordination environments reduces chemical noise.

The optimal embedding choice depends on the downstream task: Global embeddings for chemical substitution logic, Hull embeddings for stability screening and flexibility analysis.
