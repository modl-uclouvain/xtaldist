# XTALDIST Evaluation Module

The `xtaldist.evaluation` module provides utilities for evaluating embedding quality and computing distance matrices for crystal structure comparison.

## Installation

The evaluation module requires optional dependencies for plotting and HDF5 file handling:

```bash
pip install xtaldist[evaluation]
```

This installs:
- `matplotlib>=3.7` - For plotting and visualization
- `seaborn>=0.12` - For statistical visualizations
- `h5py>=3.8` - For HDF5 file handling

For UMAP visualizations, also install:
```bash
pip install xtaldist[umap]
# or
pip install umap-learn
```

## Usage

### Import the evaluation module

```python
# Option 1: Import via main xtaldist package
from xtaldist import evaluation
from xtaldist.evaluation import distance_utils, local_metrics

# Option 2: Import evaluation submodules directly
from xtaldist.evaluation.distance_utils import compute_xtaldist_distance_matrix
from xtaldist.evaluation.local_metrics import knn_regression_error, morans_i
```

### Distance Utilities

Compute distance matrices between crystal structures using different metrics:

```python
from xtaldist.evaluation.distance_utils import (
    compute_xtaldist_distance_matrix,
    compute_chamfer_distance_matrix,
    compute_euclidean_distance_matrix,
)
from pymatgen.core import Structure

# Load your structures
structures = [Structure.from_file(f"structure_{i}.cif") for i in range(100)]

# Load elemental embeddings
import h5py
with h5py.File("elemental_embeddings.h5", 'r') as f:
    embeddings = {elem: f[elem][:] for elem in f.keys()}

# Compute xtaldist distance matrix
distance_matrix = compute_xtaldist_distance_matrix(
    structures=structures,
    static_emb=embeddings,
    w_chem=0.5,  # Chemical weight (0=pure geometry, 1=pure chemistry)
    k_amd=50,    # Number of nearest neighbors for AMD
    fusion_mode="early_fusion",
    n_jobs=-1,   # Use all CPU cores
)

# Compute Chamfer distance for dynamic embeddings
node_matrices = [...]  # List of (n_atoms, n_features) arrays
distance_matrix = compute_chamfer_distance_matrix(
    node_matrices=node_matrices,
    n_jobs=-1,
)
```

### Local Metrics

Evaluate embedding quality using various metrics:

```python
from xtaldist.evaluation.local_metrics import (
    knn_regression_error,
    neighborhood_variance,
    morans_i,
    hubness_skewness,
    cluster_purity,
    global_monotonicity,
)
import numpy as np

# Assume distance_matrix is already computed
# and properties is an array of target property values
properties = np.array([...])  # Property values for each structure

# KNN regression error
mae, rmse = knn_regression_error(distance_matrix, properties, k=10)
print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}")

# Neighborhood variance
avg_variance = neighborhood_variance(distance_matrix, properties, k=10)
print(f"Average neighborhood variance: {avg_variance:.4f}")

# Moran's I (spatial autocorrelation)
I, p_value = morans_i(distance_matrix, properties)
print(f"Moran's I: {I:.4f} (p={p_value:.4f})")

# Hubness skewness
skewness = hubness_skewness(distance_matrix, k=10)
print(f"Hubness skewness: {skewness:.4f}")

# Cluster purity (for categorical labels like crystal systems)
crystal_systems = np.array([0, 1, 2, ...])  # Integer labels
purity = cluster_purity(distance_matrix, crystal_systems, k=10)
print(f"Cluster purity: {purity:.4f}")

# Global monotonicity
rho, p_value = global_monotonicity(distance_matrix, properties, n_samples=50000)
print(f"Spearman rho: {rho:.4f} (p={p_value:.4f})")
```

### UMAP Visualization

Create UMAP embeddings and visualizations:

```python
from xtaldist.evaluation.umap_utils import compute_umap, plot_umap_colored
from pathlib import Path

# Compute UMAP embedding
embedding, valid_mask = compute_umap(
    distance_matrix=distance_matrix,
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
)

# Plot UMAP colored by property
plot_umap_colored(
    embedding=embedding,
    property_values=properties[valid_mask],
    property_name="Band Gap",
    metric_name="xtaldist_early_fusion",
    output_path=Path("umap_bandgap.png"),
)
```

## Available Functions

### `distance_utils`

- `compute_xtaldist_distance_matrix()` - Compute xtaldist distance matrix with various fusion modes
- `compute_xtaldist_dynamic_distance_matrix()` - Compute dynamic xtaldist with GNN embeddings
- `compute_chamfer_distance_matrix()` - Compute Chamfer distance for node embeddings
- `compute_euclidean_distance_matrix()` - Compute Euclidean distance for feature vectors

### `local_metrics`

- `knn_regression_error()` - KNN regression MAE and RMSE
- `neighborhood_variance()` - Average variance within k-nearest neighborhoods
- `morans_i()` - Moran's I spatial autocorrelation statistic
- `hubness_skewness()` - Hubness skewness metric
- `cluster_purity()` - KNN cluster purity for categorical labels
- `global_monotonicity()` - Spearman correlation between distances and property differences

### `umap_utils`

- `compute_umap()` - Compute UMAP embedding from distance matrix
- `plot_umap_colored()` - Generate UMAP plots colored by property values

## Checking Dependencies

To check which evaluation dependencies are available:

```python
from xtaldist.evaluation import check_evaluation_deps

deps = check_evaluation_deps()
print(deps)
# {'matplotlib': True, 'seaborn': True, 'h5py': True, 'umap-learn': False}
```

## JARVIS Evaluation Benchmark

For a complete example of using the evaluation module, see the JARVIS Evaluation benchmark in `benchmarks/jarvis/` which evaluates embedding quality on the JARVIS DFT 3D dataset with 29 materials properties.
