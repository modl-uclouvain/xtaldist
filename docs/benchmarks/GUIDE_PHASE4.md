# Phase 4 – Standard Deviation Analysis

## Overview

Phase 4 leverages the standard deviation ($\sigma$) vectors extracted from Alexandria to quantify an element's "chemical flexibility"—how much its latent representation varies across different structural environments. This phase tests whether variance-weighted distances improve substitution energy prediction and whether the $\sigma$ embeddings encode physically meaningful properties like bulk modulus and coordination variability.

Two scripts are used: a **Std Analysis** (Script 1) that computes variance-weighted metrics and correlates with physical properties, and an **ML Prediction** (Script 2) that evaluates $\mu + \sigma$ embeddings on High-Entropy Alloy phase prediction.

---

## Script 1: `phase4_std_analysis.py` (Std Analysis)

This script introduces a Mahalanobis-like distance metric that weights features by their variance, then tests whether this correlates with substitution energies and physical properties.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase4_std_analysis.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase4_std_analysis.py"
    ```

### Function Breakdown

**1. `mahalanobis_like_distance(...)`**

Computes a variance-weighted distance between two elements:

$$ d = \sqrt{ \sum \frac{(\mu_{A,k} - \mu_{B,k})^2}{\sigma_{A,k}^2 + \sigma_{B,k}^2 + \epsilon} } $$

Features with high variance across Alexandria are down-weighted (assumed flexible/noisy), while features with low variance are up-weighted (assumed rigid/fundamental). This penalizes differences in stable features while ignoring differences in environmentally sensitive features.

**2. `build_pairwise_mahalanobis(...)` & `build_pairwise_euclidean(...)`**

Utility functions that compute full $N \times N$ distance matrices for all elements using both the Mahalanobis-like metric and standard Euclidean metric.

**3. `test_T4_1_flexibility_index(...)`**

Computes a scalar "Flexibility Index" for each element as the $L^2$ norm of its standard deviation vector ($||\sigma||_2$). Ranks elements and plots the top 40 most flexible, colored by metal/non-metal. Compares mean flexibility of transition metals vs. other elements. Tests whether the GNN's latent variance maps to known coordination variability.

**4. `test_T4_2_substitution_energy(...)`**

Data-mining test that searches Alexandria for isostructural pairs (same space group and site count, differing by one element). Computes formation energy difference ($\Delta E_{\mathrm{form}}$) and correlates with elemental distances (both Euclidean and Mahalanobis). Tests whether variance-weighted distances better predict substitution thermodynamics.

**5. `test_T4_3_multivalency(...)`**

Correlates the Flexibility Index with the number of common oxidation states for each element. Tests whether elements with multiple stable oxidation states exhibit higher latent variance.

**6. `test_T4_4_bulk_modulus(...)`**

Correlates the Flexibility Index with elemental bulk modulus. Tests whether incompressible elements (refractory transition metals) require larger latent variance to represent diverse bonding environments.

**7. `plot_mahalanobis_vs_euclidean(...)`**

Generates pairwise distance heatmaps for both metrics and a scatter plot comparing Euclidean vs. Mahalanobis distances. Deviations from the diagonal indicate element pairs whose relationship changes when accounting for flexibility.

---

## Script 2: `phase4_ml_prediction.py` (ML Prediction)

This script evaluates whether adding $\sigma$ embeddings to $\mu$ embeddings improves performance on a real-world materials prediction task: High-Entropy Alloy phase formation.

??? note "Full source code (click to expand & scroll)"

    ```python title="phase4_ml_prediction.py" linenums="1"
    --8<-- "benchmarks/elemental_embeddings_benchmarking/phase4_ml_prediction.py"
    ```

### Function Breakdown

**1. `load_hea_data(...)`**

Loads the High-Entropy Alloy dataset (4,685 experimental compositions with phase labels: single-phase vs. multi-phase). Constructs feature vectors by averaging elemental embeddings for each alloy.

**2. `train_xgboost_with_rfe(...)`**

Trains an XGBoost classifier with Recursive Feature Elimination (RFE) to enforce a strict feature bottleneck. Tests three feature sets: $\mu$-only, $\sigma$-only, and combined $\mu + \sigma$. RFE systematically removes the least important features to identify which embedding components the model retains.

**3. `plot_feature_selection(...)`**

Visualizes RFE results: ROC-AUC vs. number of features retained, and the proportion of $\mu$ vs. $\sigma$ features selected at each bottleneck level.

**4. `main()`**

Orchestrates the full ML pipeline with cross-validation, outputs JSON results with performance metrics and feature selection statistics.

---

## Results

### T4.1 — Flexibility Index

Transition metals exhibit higher mean flexibility compared to non-transition elements (46.7 vs. 40.9), consistent with their multiple stable oxidation states and coordination flexibility.

![Flexibility ranking](./figures/phase4_flexibility_index.png)

### T4.2 — Substitution Energy Correlation

| Metric | Spearman $\rho$ | p-value |
|--------|----------------|---------|
| Euclidean | 0.245 | $10^{-15}$ |
| Mahalanobis | 0.267 | $10^{-17}$ |

Mahalanobis distance shows slightly higher correlation with formation energy differences, indicating variance-weighting modestly improves substitution energy prediction.

=== "Euclidean"

    ![Substitution energy vs Euclidean distance](./figures/phase4_substitution_euclidean.png)

=== "Mahalanobis"

    ![Substitution energy vs Mahalanobis distance](./figures/phase4_substitution_mahalanobis.png)

### T4.3 — Multivalency

![Flexibility vs oxidation state count](./figures/phase4_t4_3_multivalency.png)

Elements with multiple common oxidation states tend to have higher Flexibility Index, supporting the interpretation that $\sigma$ encodes coordination variability.

### T4.4 — Bulk Modulus

| Correlation | Spearman $\rho$ | p-value |
|------------|----------------|---------|
| Flexibility Index vs. Bulk Modulus | 0.546 | $10^{-6}$ |

Strong positive correlation indicates that incompressible elements (refractory transition metals like Os, Re, V) require larger latent variance to represent diverse bonding environments (metallic, covalent, ionic).

![Flexibility vs bulk modulus](./figures/phase4_t4_4_bulk_modulus.png)

### Distance Matrix Comparison

=== "Euclidean Heatmap"

    ![Euclidean distance heatmap](./figures/phase4_euclidean_heatmap.png)

=== "Mahalanobis Heatmap"

    ![Mahalanobis distance heatmap](./figures/phase4_mahalanobis_heatmap.png)

=== "Scatter Comparison"

    ![Mahalanobis vs Euclidean scatter](./figures/phase4_mahal_vs_eucl.png)

### HEA Phase Prediction

| Feature Set | Peak ROC-AUC | Features at Peak |
|-------------|--------------|------------------|
| $\mu$-only | 0.775 | $k=90$ |
| $\mu + \sigma$ | 0.783 | $k=90$ |

Combined $\mu + \sigma$ embeddings achieve a modest improvement in absolute performance. More importantly, RFE consistently retains a near-equal split of $\mu$ and $\sigma$ features across multiple bottleneck levels (e.g., 50% split at $k=60$), indicating the latent variance encodes independent chemical features that the model actively selects over redundant mean features.

=== "ML Shootout"

    ![ML performance comparison](./figures/phase4_ml_shootout.png)

=== "RFE Sweep"

    ![RFE feature selection sweep](./figures/phase4_ml_sweep.png)

=== "HEA Phase Formation"

    ![HEA phase formation results](./figures/phase4_hea_phase_formation.png)

**Interpretation:**

The standard deviation embeddings provide a physically grounded feature space that captures an element's capacity for structural distortion and environmental tolerance. While the absolute gains in downstream classification are modest, the consistent selection of $\sigma$ features by RFE demonstrates they encode independent information not present in the mean embeddings. This is particularly valuable for tasks involving doping, solid solutions, and high-entropy alloys where environmental adaptability is critical.
