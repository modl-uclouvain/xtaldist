"""
Local consistency metrics for JARVIS embeddings evaluation.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
from scipy import stats as _stats
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)


def _get_k_nearest_neighbors(distance_matrix: np.ndarray, n_neighbors: int, n_jobs: int = -1) -> np.ndarray:
    """
    Memory-safe extraction of KNN indices directly from distance matrix.
    Bypasses scikit-learn's internal float64 casting which causes massive OOM spikes.
    """
    nv = distance_matrix.shape[0]
    # We need n_neighbors + 1 to account for the point itself (distance 0)
    k_search = min(n_neighbors + 1, nv)

    def _get_row_knn(i):
        row = distance_matrix[i, :]
        # O(N) partial sort to get the top k_search smallest values instantly
        idx = np.argpartition(row, k_search - 1)[:k_search]
        # O(K log K) full sort on just the tiny k-sized subset
        idx = idx[np.argsort(row[idx])]
        # Remove self (which should be distance 0, meaning it's 'i')
        idx = idx[idx != i]
        return idx[:n_neighbors]

    # Use threading to share the large distance_matrix in RAM safely
    indices = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(_get_row_knn)(i) for i in range(nv)
    )
    return np.array(indices, dtype=np.int32)


def _prepare_knn_inputs(
    distance_matrix: np.ndarray,
    properties: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare KNN inputs from already-clean distance matrix and properties.
    """
    y = properties.astype(float)
    nv = len(y)
    actual_k = min(k, nv - 2)

    if actual_k < 1:
        return None, y, np.ones(nv, dtype=bool)

    # Fill diagonal in-place
    np.fill_diagonal(distance_matrix, 0.0)

    # REPLACED SCIKIT-LEARN MEMORY HOG WITH NUMPY ARGPARTITION
    neighbor_indices = _get_k_nearest_neighbors(distance_matrix, actual_k)

    return neighbor_indices, y, np.ones(nv, dtype=bool)


def knn_regression_error(
    distance_matrix: np.ndarray,
    properties: np.ndarray,
    k: int = 10,
) -> Tuple[float, float]:
    """
    Compute KNN regression error (MAE and RMSE).
    
    For each structure with a valid property, predict property value from k nearest
    neighbors based on the distance matrix, then compute error vs actual values.
    
    Args:
        distance_matrix: Distance matrix (n_samples, n_samples)
        properties: Property values (n_samples,) — may contain NaN
        k: Number of nearest neighbors
        
    Returns:
        Tuple of (MAE, RMSE)
    """
    logger.info(f"Computing KNN regression error (k={k}) for {np.isfinite(properties).sum()} valid samples...")
    
    neighbor_indices, y, valid = _prepare_knn_inputs(distance_matrix, properties, k)
    if neighbor_indices is None:
        logger.warning("Too few valid samples for KNN regression error")
        return np.nan, np.nan
    
    nv = len(y)
    predictions = np.array([np.mean(y[neighbor_indices[i]]) for i in range(nv)])
    
    mae  = float(np.mean(np.abs(predictions - y)))
    rmse = float(np.sqrt(np.mean((predictions - y) ** 2)))
    
    logger.info(f"KNN regression error: MAE={mae:.6f}, RMSE={rmse:.6f}")
    return mae, rmse


def neighborhood_variance(
    distance_matrix: np.ndarray,
    properties: np.ndarray,
    k: int = 10,
) -> float:
    """
    Compute average neighborhood variance of property values.
    
    For each structure with a valid property, compute variance of property values
    within its k nearest neighborhood, then average across all structures.
    
    Args:
        distance_matrix: Distance matrix (n_samples, n_samples)
        properties: Property values (n_samples,) — may contain NaN
        k: Number of nearest neighbors
        
    Returns:
        Mean neighborhood variance
    """
    logger.info(f"Computing neighborhood variance (k={k}) for {np.isfinite(properties).sum()} valid samples...")
    
    neighbor_indices, y, valid = _prepare_knn_inputs(distance_matrix, properties, k)
    if neighbor_indices is None:
        logger.warning("No valid neighborhoods for variance computation")
        return np.nan
    
    variances = [float(np.var(y[neighbor_indices[i]])) for i in range(len(y))]
    mean_var = float(np.mean(variances))
    logger.info(f"Average neighborhood variance: {mean_var:.6f}")
    return mean_var


def hubness_skewness(
    distance_matrix: np.ndarray,
    k: int = 10,
) -> float:
    """
    Compute skewness of k-occurrence distribution (hubness metric).
    
    In high-dimensional spaces, a few points can become "hubs" that appear
    as nearest neighbors to many other points. This metric measures the
    skewness of the k-occurrence distribution to detect this phenomenon.
    
    Args:
        distance_matrix: Distance matrix (n_samples, n_samples) — assumed clean
        k: Number of nearest neighbors to consider
        
    Returns:
        Skewness of k-occurrence distribution (higher = more severe hubness)
    """
    logger.info(f"Computing hubness skewness (k={k})...")
    
    nv = distance_matrix.shape[0]
    actual_k = min(k, nv - 2)

    if actual_k < 1:
        logger.warning("Too few samples for hubness calculation")
        return np.nan

    np.fill_diagonal(distance_matrix, 0.0)

    # REPLACED SCIKIT-LEARN MEMORY HOG
    neighbor_indices = _get_k_nearest_neighbors(distance_matrix, actual_k)

    # Count k-occurrence: how many times each point appears as a neighbor
    k_occurrences = np.zeros(nv)
    for i in range(nv):
        for neighbor_idx in neighbor_indices[i]:
            k_occurrences[neighbor_idx] += 1
    
    # Compute skewness
    skewness = float(_stats.skew(k_occurrences))
    logger.info(f"Hubness skewness: {skewness:.6f}")
    return skewness


def global_monotonicity(
    distance_matrix: np.ndarray,
    properties: np.ndarray,
    n_samples: int = 50000,
) -> Tuple[float, float]:
    """
    Compute Spearman rank correlation between embedding distances and property differences.
    
    This measures global monotonicity: whether moving further away in the embedding space
    corresponds to proportional changes in property values.
    
    Args:
        distance_matrix: Distance matrix (n_samples, n_samples) — assumed clean
        properties: Property values (n_samples,) — assumed clean
        n_samples: Number of random pairwise distances to sample
        
    Returns:
        Tuple of (Spearman correlation coefficient, p-value)
    """
    logger.info(f"Computing global monotonicity (n_samples={n_samples})...")
    
    y = properties.astype(float)
    nv = len(y)
    
    # Sample random pairwise distances without allocating full upper triangle
    n_pairs = min(n_samples, nv * (nv - 1) // 2)
    
    # Memory-safe random pair generation
    # Generate more than needed, then filter to upper triangle (i < j)
    i_indices = np.random.randint(0, nv - 1, size=n_pairs * 3)
    j_indices = np.random.randint(0, nv, size=n_pairs * 3)
    
    valid_pairs = i_indices < j_indices
    i_indices = i_indices[valid_pairs][:n_pairs]
    j_indices = j_indices[valid_pairs][:n_pairs]
    
    # If we somehow didn't get enough (rare), pad with random valid pairs
    while len(i_indices) < n_pairs:
        i = np.random.randint(0, nv - 1)
        j = np.random.randint(i + 1, nv)
        i_indices = np.append(i_indices, i)
        j_indices = np.append(j_indices, j)
    
    # Get distances and property differences
    distances = distance_matrix[i_indices, j_indices]
    prop_diffs = np.abs(y[i_indices] - y[j_indices])
    
    # Compute Spearman correlation
    rho, p_value = _stats.spearmanr(distances, prop_diffs, nan_policy='omit')
    
    logger.info(f"Global monotonicity: rho={rho:.6f}, p={p_value:.6f}")
    return float(rho), float(p_value)


def _spg_to_crystal_system(spg_number: int) -> str:
    """
    Map space group number to crystal system.
    
    Args:
        spg_number: Space group number (1-230)
        
    Returns:
        Crystal system name (triclinic, monoclinic, orthorhombic, tetragonal, trigonal, hexagonal, cubic)
    """
    if 1 <= spg_number <= 2:
        return "triclinic"
    elif 3 <= spg_number <= 15:
        return "monoclinic"
    elif 16 <= spg_number <= 74:
        return "orthorhombic"
    elif 75 <= spg_number <= 142:
        return "tetragonal"
    elif 143 <= spg_number <= 167:
        return "trigonal"
    elif 168 <= spg_number <= 194:
        return "hexagonal"
    elif 195 <= spg_number <= 230:
        return "cubic"
    else:
        return "unknown"


def cluster_purity(
    distance_matrix: np.ndarray,
    categories: np.ndarray,
    k: int = 10,
) -> float:
    """
    Compute KNN cluster purity for categorical labels.
    
    Measures the percentage of k nearest neighbors that share the same category
    as the query point. Higher values indicate better separation of categories
    in the embedding space.
    
    Args:
        distance_matrix: Distance matrix (n_samples, n_samples) — assumed clean
        categories: Categorical labels (n_samples,) — assumed clean
        k: Number of nearest neighbors to consider
        
    Returns:
        Average cluster purity across all samples
    """
    logger.info(f"Computing cluster purity (k={k})...")
    
    cat = categories.astype(float)
    nv = len(cat)
    actual_k = min(k, nv - 2)

    if actual_k < 1:
        logger.warning("Too few samples for cluster purity")
        return np.nan

    np.fill_diagonal(distance_matrix, 0.0)

    # REPLACED SCIKIT-LEARN MEMORY HOG
    neighbor_indices = _get_k_nearest_neighbors(distance_matrix, actual_k)

    # Compute purity: percentage of neighbors with same category
    purities = []
    for i in range(nv):
        query_cat = cat[i]
        neighbor_cats = cat[neighbor_indices[i]]
        purity = np.mean(neighbor_cats == query_cat)
        purities.append(float(purity))
    
    avg_purity = float(np.mean(purities))
    logger.info(f"Cluster purity: {avg_purity:.6f}")
    return avg_purity


def morans_i(
    distance_matrix: np.ndarray,
    properties: np.ndarray,
) -> Tuple[float, float]:
    """Compute Moran's I spatial autocorrelation statistic in a memory-safe chunked loop."""
    n = len(properties)
    logger.info(f"Computing Moran's I for {n} samples...")

    y = properties.astype(float)
    nv = len(y)

    # 1. Sample to find median distance safely (avoids a 23GB boolean mask)
    sample_size = min(2000000, nv * nv)
    i_idx = np.random.randint(0, nv, sample_size)
    j_idx = np.random.randint(0, nv, sample_size)
    sampled_dists = distance_matrix[i_idx, j_idx]
    sampled_dists = sampled_dists[sampled_dists > 0]
    median_dist = float(np.median(sampled_dists)) if len(sampled_dists) > 0 else 1.0

    gamma = 1.0 / (2.0 * (median_dist ** 2)) if median_dist > 0 else 1.0

    z = y - y.mean()
    z_z  = float(np.dot(z, z))
    if z_z == 0:
        return np.nan, np.nan

    # 2. Compute Moran's I in chunks to save RAM
    chunk_size = 5000
    z_Wz = 0.0
    
    for i in range(0, nv, chunk_size):
        end_i = min(i + chunk_size, nv)
        
        # Slice chunk and cast to float32 to enforce low memory limit
        D_chunk = distance_matrix[i:end_i, :].astype(np.float32)
        
        # Zero out the diagonal for this specific block
        for local_i in range(end_i - i):
            D_chunk[local_i, i + local_i] = 0.0
            
        # Compute RBF weights
        W_chunk = np.exp(-gamma * (D_chunk ** 2), dtype=np.float32)
        for local_i in range(end_i - i):
            W_chunk[local_i, i + local_i] = 0.0
            
        # Row-standardize
        row_sums = W_chunk.sum(axis=1)
        row_sums[row_sums == 0] = 1.0
        W_chunk /= row_sums[:, None]
        
        # Accumulate numerator
        z_chunk = z[i:end_i]
        z_Wz += float(np.dot(z_chunk, W_chunk @ z))
        
        del D_chunk, W_chunk

    # For row-standardized weights, S0 is simply the number of nodes
    S0 = float(nv)
    I = (nv / S0) * (z_Wz / z_z)

    # Calculating the exact p-value requires the transpose of W for S1 and S2.
    # Building W.T densely requires the full 46GB matrix in RAM.
    # We omit the exact analytical p-value here for memory safety.
    p_value = np.nan 

    logger.info(f"Moran's I: {I:.6f} (p-value omitted for memory safety)")
    return float(I), float(p_value)


def global_silhouette_score(
    distance_matrix: np.ndarray,
    categories: np.ndarray,
    chunk_size: int = 5000,
) -> float:
    """
    Compute the global Silhouette Score for categorical labels (e.g., space groups).
    
    Measures how similar a structure is to its own topological family (cohesion) 
    compared to other families (separation). A high score (near 1.0) indicates 
    dense, perfectly partitioned clusters.
    
    Implemented with batch chunking to completely bypass scikit-learn's memory
    explosion when operating on massive precomputed distance matrices.
    
    Args:
        distance_matrix: Distance matrix (n_samples, n_samples)
        categories: Categorical labels or space groups (n_samples,)
        chunk_size: Number of rows to process simultaneously to cap RAM usage.
        
    Returns:
        Mean Silhouette Score across all samples [-1.0, 1.0]
    """
    logger.info(f"Computing global silhouette score for {len(categories)} samples...")
    
    labels = np.asarray(categories)
    unique_labels, labels_idx, label_counts = np.unique(labels, return_inverse=True, return_counts=True)
    n_samples = len(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters <= 1 or n_clusters == n_samples:
        logger.warning("Silhouette score requires 1 < n_clusters < n_samples.")
        return np.nan
        
    # Precompute masks for each cluster to speed up row-wise reductions
    cluster_masks = [labels == label for label in unique_labels]
    silhouette_scores = np.zeros(n_samples, dtype=np.float32)
    
    for i in range(0, n_samples, chunk_size):
        end_i = min(i + chunk_size, n_samples)
        D_chunk = distance_matrix[i:end_i, :]  # Shape: (chunk_size, n_samples)
        
        # Calculate mean distances from each point in the chunk to all clusters
        mean_dist_to_cluster = np.zeros((end_i - i, n_clusters), dtype=np.float32)
        for c_idx in range(n_clusters):
            mask = cluster_masks[c_idx]
            count = label_counts[c_idx]
            sum_dists = D_chunk[:, mask].sum(axis=1)
            mean_dist_to_cluster[:, c_idx] = sum_dists / max(1, count)
            
        chunk_labels_idx = labels_idx[i:end_i]
        a_i = np.zeros(end_i - i, dtype=np.float32)
        b_i = np.full(end_i - i, np.inf, dtype=np.float32)
        
        for local_idx in range(end_i - i):
            c_idx = chunk_labels_idx[local_idx]
            count = label_counts[c_idx]
            
            # a(i): intra-cluster mean distance (exclude self-distance from sum)
            if count > 1:
                a_i[local_idx] = (mean_dist_to_cluster[local_idx, c_idx] * count) / (count - 1)
            else:
                a_i[local_idx] = 0.0
                
            # b(i): minimum inter-cluster mean distance
            for other_c_idx in range(n_clusters):
                if other_c_idx != c_idx:
                    val = mean_dist_to_cluster[local_idx, other_c_idx]
                    if val < b_i[local_idx]:
                        b_i[local_idx] = val
                        
        # Calculate final silhouette ratio per point
        for local_idx in range(end_i - i):
            if label_counts[chunk_labels_idx[local_idx]] == 1:
                silhouette_scores[i + local_idx] = 0.0
            else:
                a_val = a_i[local_idx]
                b_val = b_i[local_idx]
                max_val = max(a_val, b_val)
                if max_val > 0:
                    silhouette_scores[i + local_idx] = (b_val - a_val) / max_val
                else:
                    silhouette_scores[i + local_idx] = 0.0
                    
    mean_score = float(np.mean(silhouette_scores))
    logger.info(f"Global Silhouette Score: {mean_score:.6f}")
    return mean_score


def intra_inter_distance_ratio(
    distance_matrix: np.ndarray,
    categories: np.ndarray,
    chunk_size: int = 5000,
) -> float:
    """
    Compute the ratio of average intra-cluster distance to average inter-cluster distance.
    
    A highly interpretable physical metric. A ratio << 1 indicates that points 
    within the same space group / category are vastly closer to each other than 
    to points in different categories, establishing a high signal-to-noise ratio.
    
    Args:
        distance_matrix: Distance matrix (n_samples, n_samples)
        categories: Categorical labels (n_samples,)
        chunk_size: Processing chunk size for memory safety
        
    Returns:
        Ratio of intra/inter distances.
    """
    logger.info(f"Computing intra/inter distance ratio for {len(categories)} samples...")
    
    labels = np.asarray(categories)
    n_samples = len(labels)
    
    intra_sum = 0.0
    intra_count = 0
    inter_sum = 0.0
    inter_count = 0
    
    for i in range(0, n_samples, chunk_size):
        end_i = min(i + chunk_size, n_samples)
        D_chunk = distance_matrix[i:end_i, :]
        chunk_labels = labels[i:end_i]
        
        # Broadcast to create a mask of same category: (chunk_size, n_samples)
        same_category = (chunk_labels[:, None] == labels[None, :])
        
        # Ignore diagonal (distance to self must be excluded from average)
        for local_idx in range(end_i - i):
            same_category[local_idx, i + local_idx] = False
            
        intra_mask = same_category
        inter_mask = ~(chunk_labels[:, None] == labels[None, :])
        
        intra_sum += float(np.sum(D_chunk[intra_mask]))
        intra_count += int(np.sum(intra_mask))
        
        inter_sum += float(np.sum(D_chunk[inter_mask]))
        inter_count += int(np.sum(inter_mask))
        
    if intra_count == 0 or inter_count == 0:
        logger.warning("Cannot compute ratio: missing intra or inter connections.")
        return np.nan
        
    mean_intra = intra_sum / intra_count
    mean_inter = inter_sum / inter_count
    
    if mean_inter == 0:
        return np.inf
        
    ratio = mean_intra / mean_inter
    logger.info(f"Intra/Inter Distance Ratio: {ratio:.6f} (Intra: {mean_intra:.6f}, Inter: {mean_inter:.6f})")
    return ratio