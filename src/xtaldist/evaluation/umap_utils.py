"""
UMAP embedding and plotting utilities for JARVIS embeddings evaluation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import umap

logger = logging.getLogger(__name__)


def valid_struct_mask(distance_matrix: np.ndarray) -> np.ndarray:
    """
    Return boolean mask of structures with finite off-diagonal distance rows.
    Structures that failed embedding (NaN row except diagonal) are excluded.
    """
    D = distance_matrix.copy()
    np.fill_diagonal(D, 0.0)  # ignore diagonal which may legitimately be 0 or NaN
    return np.isfinite(D).all(axis=1)


def compute_umap(
    distance_matrix: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "precomputed",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute UMAP embedding from distance matrix.
    Drops structures with any NaN distance (e.g., elements missing from embeddings).

    Returns:
        (embedding array of shape (n_valid, 2), valid boolean mask of shape (n_samples,))
    """
    mask = valid_struct_mask(distance_matrix)
    n_dropped = (~mask).sum()
    if n_dropped > 0:
        logger.info(f"Dropping {n_dropped} structures with NaN distances before UMAP")
    
    D = distance_matrix[np.ix_(mask, mask)].astype(np.float32)
    n = D.shape[0]
    if n < 4:
        raise ValueError(f"Too few valid structures for UMAP ({n})")
    
    logger.info(f"Computing UMAP embedding for {n} samples (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    
    actual_n_neighbors = min(n_neighbors, n - 1)
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=actual_n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    embedding = reducer.fit_transform(D)
    
    logger.info(f"UMAP embedding computed: shape {embedding.shape}")
    return embedding, mask


def plot_umap_colored(
    embedding: np.ndarray,
    property_values: np.ndarray,
    property_name: str,
    metric_name: str,
    output_path: Path,
    cmap: str = "viridis",
    alpha: float = 0.7,
    point_size: int = 10,
) -> None:
    """
    Generate UMAP plot colored by property values.
    
    Args:
        embedding: UMAP embeddings (n_samples, 2)
        property_values: Property values for coloring (n_samples,)
        property_name: Name of the property for title
        metric_name: Name of the distance metric for title
        output_path: Path to save the plot (PNG and SVG)
        cmap: Colormap name
        alpha: Point transparency
        point_size: Point size
    """
    logger.info(f"Generating UMAP plot for {property_name} with {metric_name}...")
    
    # embedding already subset to valid-distance structures; further filter NaN property values
    prop_valid_mask = np.isfinite(property_values)
    embedding_plot = embedding[prop_valid_mask]
    property_plot  = property_values[prop_valid_mask]
    
    if len(embedding_plot) < 2:
        logger.warning(f"Too few valid samples ({len(embedding_plot)}) for UMAP plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(
        embedding_plot[:, 0],
        embedding_plot[:, 1],
        c=property_plot,
        cmap=cmap,
        alpha=alpha,
        s=point_size,
        edgecolor="none",
    )
    
    plt.colorbar(scatter, ax=ax, label=property_name)
    ax.set_xlabel("UMAP 1", fontsize=12)
    ax.set_ylabel("UMAP 2", fontsize=12)
    ax.set_title(f"{property_name} - {metric_name}\n(n={len(embedding_plot)})", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Use explicit string concat to avoid Path.with_suffix() treating "0.00" as a file extension
    png_path = Path(str(output_path) + ".png")
    svg_path = Path(str(output_path) + ".svg")
    
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    logger.info(f"Saved UMAP plot: {png_path.name}")
    
    plt.close(fig)
