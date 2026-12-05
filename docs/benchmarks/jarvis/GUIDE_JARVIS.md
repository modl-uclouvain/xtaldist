# JARVIS Evaluation

## Overview

The JARVIS (Joint Automated Repository for Various Integrated Simulations) DFT 3D dataset provides a comprehensive benchmark for evaluating embedding quality across 76,000+ crystal structures with 29 annotated materials properties. This evaluation measures how well distance metrics in embedding space correlate with actual property differences, testing the fundamental assumption that similar structures should have similar properties.

The evaluation framework computes six key metrics for each of 29 properties and each distance metric (xtaldist with various fusion modes, Chamfer distance, Euclidean distance):

- **KNN Regression Error** - Local predictability via k-nearest neighbors
- **Neighborhood Variance** - Property spread within local neighborhoods  
- **Moran's I** - Spatial autocorrelation of properties in embedding space
- **Hubness Skewness** - Detection of "hub" structures that appear as neighbors to many others
- **Cluster Purity** - Separation of crystal systems in embedding space
- **Global Monotonicity** - Correlation between embedding distance and property differences

---

## Data Preparation Scripts

Before running the main evaluation, GNN embeddings can be precomputed to avoid running live inference during the evaluation loop.

### `precompute_gnn_embeddings.py`

Runs live MatterVial inference on JARVIS structures and saves node matrices to HDF5 for reuse. Supports ML39 (576-dim), ORB (256-dim), or custom model combinations.

**Key Arguments:**
- `--jarvis-structures` - Path to JARVIS structures CSV
- `--jarvis-features` - Path to MatterVial features CSV
- `--output-dir` - Output directory for embeddings
- `--models` - Model preset: `ml39`, `orb`, or custom comma-separated list

??? note "Source code (click to expand & scroll)"

    ```python title="precompute_gnn_embeddings.py" linenums="1"
    --8<-- "benchmarks/jarvis/precompute_gnn_embeddings.py"
    ```

### `combine_gnn_embeddings.py`

Combines precomputed ML39 (576-dim) and ORB (256-dim) embeddings into a single 832-dimensional HDF5 file.

**Key Arguments:**
- `--ml39-path` - Path to ML39 embeddings HDF5
- `--orb-path` - Path to ORB embeddings HDF5  
- `--output-path` - Output path for combined embeddings

??? note "Source code (click to expand & scroll)"

    ```python title="combine_gnn_embeddings.py" linenums="1"
    --8<-- "benchmarks/jarvis/combine_gnn_embeddings.py"
    ```

---

## Main Evaluation Script: `jarvis_evaluation.py`

The main evaluation orchestrates the entire pipeline: loading JARVIS data, computing distance matrices for multiple fusion modes and chemical weights, evaluating 29 properties with 6 metrics each, generating UMAP visualizations, and saving results incrementally to CSV checkpoints.

??? note "Full source code (click to expand & scroll)"

    ```python title="jarvis_evaluation.py" linenums="1"
    --8<-- "benchmarks/jarvis/jarvis_evaluation.py"
    ```

### Function Breakdown

**1. `load_jarvis_data()`**

Loads JARVIS DFT 3D structures and MatterVial features from CSV files. Parses CIF structures using pymatgen and aligns them with features. Returns a DataFrame with properties and a list of Structure objects.

**2. `compute_and_save_metrics()`**

The core orchestration function that:
- Computes or loads distance matrices (with resume capability for Chamfer distances)
- Iterates through all 29 properties
- Computes all 6 metrics for each property at multiple k values
- Generates UMAP visualizations colored by property values
- Saves results incrementally to CSV checkpoints
- Skips already-completed property/metric combinations on restart

**3. Distance Matrix Computation**

For each fusion mode (`early_fusion`, `late_fusion`, `cross_term`, `matrix_fingerprint`), computes pairwise distance matrices using:
- Static elemental embeddings for xtaldist
- Dynamic GNN node matrices for Chamfer distance
- **Early/Late Fusion & Matrix Fingerprint**: swept over $w_{\text{chem}} \in \{0.0, 0.1, 0.25, 0.5, 0.75, 1.0\}$
- **Cross-Term**: swept over $\alpha \in \{0.1, 0.5, 1.0, 2.0, 5.0\}$ (see [Cross-Term Sweep](#cross-term-sweep) below)

**4. Property Evaluation Loop**

For each of the 29 JARVIS properties:
- Masks structures with valid property values
- Computes KNN regression error (MAE, RMSE) for k ∈ {2, 5, 10, 20}
- Computes neighborhood variance for each k
- Computes Moran's I (spatial autocorrelation)
- Computes global monotonicity (Spearman correlation)
- Computes hubness skewness and cluster purity
- Generates UMAP plots colored by property
- Saves metrics incrementally to CSV

**5. `plot_umap_colored()`**

Generates UMAP 2D embeddings from distance matrices and creates scatter plots colored by property values. Outputs both PNG and SVG formats.

---

## Evaluation Metrics

### KNN Regression Error

For each structure with a valid property, predicts the property value from k nearest neighbors based on the distance matrix, then computes error versus actual values. Lower MAE and RMSE indicate better local consistency.

### Neighborhood Variance

For each structure, computes the variance of property values within its k-nearest neighborhood, then averages across all structures. Lower variance means similar structures have more consistent properties.

### Moran's I

Spatial autocorrelation statistic using RBF kernel weights scaled by median distance. Measures whether similar property values cluster together (I > 0) or disperse (I < 0). The implementation uses chunked computation for memory safety on large datasets.

### Hubness Skewness

In high-dimensional spaces, a few points can become "hubs" that appear as nearest neighbors to many other points. This metric measures the skewness of the k-occurrence distribution. Higher values indicate more severe hubness.

### Cluster Purity

For categorical labels (crystal systems), measures the percentage of k nearest neighbors that share the same category as the query point. Higher purity indicates better separation of crystal systems in embedding space.

### Global Monotonicity

Spearman rank correlation between embedding distances and property differences. Measures whether moving further away in the embedding space corresponds to proportional changes in property values.

---

## Results

### Metrics Summary

Summary metrics are available for four fusion modes. Each fusion mode evaluates all 29 JARVIS properties with KNN regression error (MAE, RMSE), neighborhood variance, Moran's I, hubness skewness, cluster purity, and global monotonicity computed at multiple k values.

![Metrics Summary](results/figures/metrics_summary_overview.png)

For comprehensive tables with all metrics and k-value selections, see the **[Full Metrics](FULL_METRICS.md)** page.

---

### UMAP Visualizations

UMAP 2D embeddings colored by property values are available for all fusion modes (Early Fusion, Late Fusion, Cross-Term, Matrix Fingerprint) across 29 properties. Early/Late Fusion use 6 $w_{\text{chem}}$ values; Cross-Term uses 5 $\alpha$ values.

See the **[UMAPs](UMAPs.md)** page for the full interactive gallery with property selection tabs.

---

### Fusion Mode Comparison

Systematic comparison of embedding quality across:
- **Early Fusion** - Concatenate geometry and chemistry before AMD; $w_{\text{chem}}$ sweep
- **Late Fusion** - Compute AMD separately, combine distances; $w_{\text{chem}}$ sweep
- **Cross-Term** - Multiplicative geometry×chemistry interaction; $\alpha$ sweep (see below)
- **MatterVial Features** - Direct feature-space distance (baseline)

Key findings will be presented comparing KNN error, Moran's I, and cluster purity across all fusion modes.

*Analysis pending - check back soon*

---

## Cross-Term Sweep

For the `cross_term` fusion mode, $w_{\text{chem}}$ is **not applicable**. The cross-term distance is:

$$d_{\text{cross}}(i, j) = |\mathbf{r}_i - \mathbf{r}_j| \times \exp(\alpha \cdot |\mathbf{e}_i - \mathbf{e}_j|)$$

where $\alpha$ directly controls the chemistry influence:

| $\alpha$ | Effect |
|----------|--------|
| 0.0 | Pure geometry ($\exp(0) = 1$, equivalent to AMD) |
| 0.1 | Mild chemistry modulation |
| 0.5 | Moderate chemistry influence |
| 1.0 | Default / equal scale |
| 2.0 | Strong chemistry influence |
| 5.0 | Very strong chemistry weighting |

Metric names follow the pattern `xtaldist_{source}_cross_term_alpha{value}`, e.g.:
```
xtaldist_hull_cross_term_alpha0.1
xtaldist_hull_cross_term_alpha1.0
xtaldist_dynamic_cross_term_alpha2.0
```

The `--alpha-values` CLI argument controls which values are swept (default: `0.1 0.5 1.0 2.0 5.0`). The `--alpha` flag is **not used** in cross_term mode when running the standard sweep; it only applies if you call `compute_amd_cross_term` directly.

---

### GNN Embedding Comparisons

Evaluation results comparing:
- **ML39** (576-dim) - MatterVial ensemble without ORB
- **ORB** (256-dim) - ORB v3 embeddings only
- **Combined** (832-dim) - Full ML39 + ORB ensemble

Comparisons will show how embedding dimensionality and model architecture affect property prediction quality across the 29 JARVIS properties.

*Results pending - check back soon*

---

## The 29 JARVIS Properties

| # | Property | Description | Category |
|---|----------|-------------|----------|
| 1 | `formation_energy_peratom` | Formation energy per atom | Thermodynamic |
| 2 | `optb88vdw_bandgap` | Band gap (OptB88vdW functional) | Electronic |
| 3 | `ehull` | Energy above convex hull | Thermodynamic |
| 4 | `mbj_bandgap` | Band gap (modified Becke-Johnson) | Electronic |
| 5 | `bulk_modulus_kv` | Bulk modulus (Voigt) | Mechanical |
| 6 | `shear_modulus_gv` | Shear modulus (Voigt) | Mechanical |
| 7 | `magmom_oszicar` | Magnetic moment | Magnetic |
| 8 | `slme` | Spectroscopic limited max efficiency | Optoelectronic |
| 9 | `spillage` | Spillage factor | Electronic |
| 10 | `exfoliation_energy` | Exfoliation energy | Thermodynamic |
| 11 | `max_efg` | Max electric field gradient | Electronic |
| 12 | `avg_elec_mass` | Average electron effective mass | Transport |
| 13 | `avg_hole_mass` | Average hole effective mass | Transport |
| 14 | `n-Seebeck` | N-type Seebeck coefficient | Transport |
| 15 | `n-powerfact` | N-type power factor | Transport |
| 16 | `p-Seebeck` | P-type Seebeck coefficient | Transport |
| 17 | `p-powerfact` | P-type power factor | Transport |
| 18 | `optb88vdw_total_energy` | Total energy (OptB88vdW) | Thermodynamic |
| 19 | `epsx` | Dielectric constant (x) | Dielectric |
| 20 | `epsy` | Dielectric constant (y) | Dielectric |
| 21 | `epsz` | Dielectric constant (z) | Dielectric |
| 22 | `mepsx` | Ionic dielectric (x) | Dielectric |
| 23 | `mepsy` | Ionic dielectric (y) | Dielectric |
| 24 | `mepsz` | Ionic dielectric (z) | Dielectric |
| 25 | `dfpt_piezo_max_dielectric` | Max piezoelectric dielectric | Piezoelectric |
| 26 | `dfpt_piezo_max_dij` | Max piezoelectric coefficient | Piezoelectric |
| 27 | `dfpt_piezo_max_eij` | Max piezoelectric strain | Piezoelectric |
| 28 | `kpoint_length_unit` | K-point density | Computational |
| 29 | `encut` | Plane-wave energy cutoff | Computational |

---

## Citation

If you use this evaluation in your research, please cite the JARVIS dataset:

Choudhary, K., Garrity, K. F., Reid, A. C. E., et al. (2020). The joint automated repository for various integrated simulations (JARVIS) for data-driven materials design. *npj Computational Materials*, 6. https://doi.org/10.1038/s41524-020-00440-1
