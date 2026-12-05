"""
Distance matrix computation utilities for JARVIS embeddings evaluation.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from scipy.spatial.distance import pdist, squareform, cdist
from joblib import Parallel, delayed
import h5py

logger = logging.getLogger(__name__)


def compute_xtaldist_distance_matrix(
    structures: list[Structure],
    static_emb: dict[str, np.ndarray],
    w_chem: float,
    k_amd: int = 50,
    fusion_mode: str = "early_fusion",
    alpha: float = 1.0,
    matrix_distance: str = "frobenius",
    n_jobs: int = -1,
    output_path: str = None,
) -> np.ndarray:
    """
    Compute pairwise xtaldist distance matrix in parallel using C-optimized vectorization.
    
    If output_path is provided, writes directly to HDF5 to avoid large in-memory allocation.
    Otherwise, returns the full matrix in RAM.
    """
    try:
        from xtaldist.io import structure_site_embeddings
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd
        from xtaldist.fusion import (
            compute_amd_late_fusion,
            compute_amd_cross_term,
            compute_amd_matrix_fingerprint,
        )
    except ImportError as e:
        logger.error(f"Failed to import xtaldist: {e}")
        raise

    n = len(structures)
    logger.info(f"Computing xtaldist [{fusion_mode}] (w={w_chem}) for {n} structures on {n_jobs} cores...")

    if fusion_mode == "early_fusion":
        def _compute(s):
            try:
                site_emb = structure_site_embeddings(s, static_emb)
                aug = build_augmented(s.cart_coords, site_emb, w_chem)
                return compute_amd(s, aug, k_amd, w_chem=w_chem)
            except Exception:
                return np.full(k_amd, np.nan)

        amds = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structures)
        amds_array = np.array(amds)
        n = len(amds_array)
        
        if output_path is not None:
            # Write directly to HDF5 to avoid 46GB in-memory allocation
            chunk_size = 5000
            logger.info(f"Computing chunked pdist for early_fusion (chunk_size={chunk_size})...")
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, chunk_size):
                    end_i = min(i + chunk_size, n)
                    for j in range(i, n, chunk_size):
                        end_j = min(j + chunk_size, n)
                        if i == j:
                            # Diagonal block - use pdist and squareform
                            chunk = pdist(amds_array[i:end_i], metric='chebyshev')
                            dset[i:end_i, i:end_i] = squareform(chunk)
                        else:
                            # Off-diagonal block - use cdist
                            chunk = cdist(amds_array[i:end_i], amds_array[j:end_j], metric='chebyshev')
                            dset[i:end_i, j:end_j] = chunk
                            dset[j:end_j, i:end_i] = chunk.T
                    logger.info(f"Processed rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"early_fusion distance matrix written to {output_path}")
            return None
        else:
            dist_matrix = squareform(pdist(amds_array, metric='chebyshev'))

    elif fusion_mode == "late_fusion":
        def _compute(s):
            try:
                site_emb = structure_site_embeddings(s, static_emb)
                return compute_amd_late_fusion(s, site_emb, w_chem, k_amd)
            except Exception:
                return (np.full(k_amd, np.nan), np.full(k_amd, np.nan))

        results = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structures)
        amd_geoms = np.array([r[0] for r in results])
        amd_chems = np.array([r[1] for r in results])
        n = len(amd_geoms)
        
        if output_path is not None:
            # Write directly to HDF5 to avoid 46GB in-memory allocation
            chunk_size = 5000
            logger.info(f"Computing chunked pdist for late_fusion (chunk_size={chunk_size})...")
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, chunk_size):
                    end_i = min(i + chunk_size, n)
                    for j in range(i, n, chunk_size):
                        end_j = min(j + chunk_size, n)
                        if i == j:
                            # Diagonal block
                            geom_chunk = pdist(amd_geoms[i:end_i], metric='chebyshev')
                            chem_chunk = pdist(amd_chems[i:end_i], metric='chebyshev')
                            combined = (1.0 - w_chem) * geom_chunk + w_chem * chem_chunk
                            dset[i:end_i, i:end_i] = squareform(combined)
                        else:
                            # Off-diagonal block
                            geom_chunk = cdist(amd_geoms[i:end_i], amd_geoms[j:end_j], metric='chebyshev')
                            chem_chunk = cdist(amd_chems[i:end_i], amd_chems[j:end_j], metric='chebyshev')
                            combined = (1.0 - w_chem) * geom_chunk + w_chem * chem_chunk
                            dset[i:end_i, j:end_j] = combined
                            dset[j:end_j, i:end_i] = combined.T
                    logger.info(f"Processed rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"late_fusion distance matrix written to {output_path}")
            return None
        else:
            geom_dist = pdist(amd_geoms, metric='chebyshev')
            chem_dist = pdist(amd_chems, metric='chebyshev')
            dist_matrix = squareform((1.0 - w_chem) * geom_dist + w_chem * chem_dist)

    elif fusion_mode == "cross_term":
        def _compute(s):
            try:
                site_emb = structure_site_embeddings(s, static_emb)
                return compute_amd_cross_term(s, site_emb, alpha, k_amd)
            except Exception:
                return np.full(k_amd, np.nan)

        amds = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structures)
        amds_array = np.array(amds)
        n = len(amds_array)
        
        if output_path is not None:
            # Write directly to HDF5 to avoid 46GB in-memory allocation
            chunk_size = 5000
            logger.info(f"Computing chunked pdist for cross_term (chunk_size={chunk_size})...")
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, chunk_size):
                    end_i = min(i + chunk_size, n)
                    for j in range(i, n, chunk_size):
                        end_j = min(j + chunk_size, n)
                        if i == j:
                            # Diagonal block - use pdist and squareform
                            chunk = pdist(amds_array[i:end_i], metric='chebyshev')
                            dset[i:end_i, i:end_i] = squareform(chunk)
                        else:
                            # Off-diagonal block - use cdist
                            chunk = cdist(amds_array[i:end_i], amds_array[j:end_j], metric='chebyshev')
                            dset[i:end_i, j:end_j] = chunk
                            dset[j:end_j, i:end_i] = chunk.T
                    logger.info(f"Processed rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"cross_term distance matrix written to {output_path}")
            return None
        else:
            dist_matrix = squareform(pdist(amds_array, metric='chebyshev'))

    elif fusion_mode == "matrix_fingerprint":
        def _compute(s):
            try:
                site_emb = structure_site_embeddings(s, static_emb)
                return compute_amd_matrix_fingerprint(s, site_emb, k_amd, w_chem=w_chem).flatten()
            except Exception:
                d = len(next(iter(static_emb.values())))
                return np.full(k_amd * (d + 1), np.nan)

        flat_fps = Parallel(n_jobs=n_jobs)(delayed(_compute)(s) for s in structures)
        flat_fps = np.array(flat_fps)
        n = len(flat_fps)
        
        # Identify failed structures before filling NaNs
        valid_mask = ~np.isnan(flat_fps).any(axis=1)
        
        # Temporarily fill NaNs with 0.0 so sklearn doesn't crash, and cast to float32
        # This uses single-precision BLAS (sgemm) instead of double-precision (dgemm)
        # Reduces memory from 46GB to 23GB and doubles compute speed
        safe_fps = np.nan_to_num(flat_fps, nan=0.0).astype(np.float32)
        del flat_fps
        
        logger.info(f"Matrix Fingerprint shape: {safe_fps.shape}. Executing BLAS matrix multiplication...")
        from sklearn.metrics.pairwise import euclidean_distances
        dist_matrix = euclidean_distances(safe_fps)
        del safe_fps
        
        # Restore NaNs for failed structures
        dist_matrix[~valid_mask, :] = np.nan
        dist_matrix[:, ~valid_mask] = np.nan
        
        if output_path is not None:
            # Write to HDF5 in chunks (avoids creating a full float32 copy simultaneously)
            save_chunk = 5000
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, save_chunk):
                    end_i = min(i + save_chunk, n)
                    dset[i:end_i, :] = dist_matrix[i:end_i, :].astype(np.float32)
                    logger.info(f"Saved rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"matrix_fingerprint distance matrix written to {output_path}")
            del dist_matrix
            return None

    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode!r}")

    if output_path is None:
        logger.info(f"xtaldist distance matrix computed with {np.isfinite(dist_matrix).sum()}/{n*n} finite entries")
    return dist_matrix


def compute_chamfer_distance_matrix(
    node_matrices: list[np.ndarray | None],
    n_jobs: int = -1,
    output_path: str = None,
) -> np.ndarray:
    """
    Compute pairwise Chamfer distance matrix in parallel with RESUME capability.
    
    If output_path is provided, writes directly to HDF5 incrementally. If the job
    is interrupted, running it again will pick up exactly where it left off.
    """
    n = len(node_matrices)
    logger.info(f"Computing Chamfer distance matrix for {n} structures on {n_jobs} cores...")

    def _chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
        if A is None or B is None:
            return np.nan
        dists = cdist(A, B, metric='euclidean')
        return float(np.mean(np.min(dists, axis=1)) + np.mean(np.min(dists, axis=0)))

    def _compute_row(i):
        # We only compute the upper triangle to save compute time
        row_dists = np.full(n - i - 1, np.nan, dtype=np.float32)
        mat_i = node_matrices[i]
        if mat_i is None:
            return (i, row_dists) # Return index 'i' so the main thread knows which row this is
        for j_idx, j in enumerate(range(i + 1, n)):
            mat_j = node_matrices[j]
            if mat_j is not None:
                try:
                    row_dists[j_idx] = _chamfer_distance(mat_i, mat_j)
                except Exception:
                    pass
        return (i, row_dists)

    if output_path is not None:
        output_path = Path(output_path)
        backup_path = output_path.with_suffix('.bak.h5')
        chunk_size = 100    # Flush to disk every 100 rows
        backup_every = 500  # Make a rolling backup every 500 rows

        def _open_hdf5_or_recover():
            """Open HDF5 in append mode, restoring from backup if main file is corrupted."""
            try:
                return h5py.File(str(output_path), 'a')
            except Exception as e:
                logger.warning(f"Failed to open {output_path.name}: {e}")
                if backup_path.exists():
                    try:
                        with h5py.File(str(backup_path), 'r'):
                            pass  # Validate backup is readable
                        logger.info(f"Restoring from backup {backup_path.name}...")
                        shutil.copy2(backup_path, output_path)
                        logger.info("Restored from backup. Resuming from last safe checkpoint.")
                        return h5py.File(str(output_path), 'a')
                    except Exception as e2:
                        logger.warning(f"Backup also corrupted: {e2}. Deleting main file and starting fresh. Backup preserved at {backup_path.name}.")
                else:
                    logger.warning("No backup found. Deleting corrupted main file and starting fresh.")
                output_path.unlink(missing_ok=True)
                return h5py.File(str(output_path), 'a')

        f = _open_hdf5_or_recover()
        try:
            # 1. Create or load the main distance matrix
            if 'distance_matrix' not in f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
            else:
                dset = f['distance_matrix']

            # 2. Create or load the progress tracker array
            if 'row_completed' not in f:
                status_dset = f.create_dataset('row_completed', shape=(n,), dtype=bool, fillvalue=False)
            else:
                status_dset = f['row_completed']

            # 3. Failsafe check
            if f.attrs.get('completed', False):
                logger.info("Chamfer matrix already fully completed on disk.")
                return None

            total_computed = int(status_dset[:].sum())
            logger.info(f"Resuming Chamfer computation: {total_computed}/{n} rows already done.")

            rows_since_backup = 0
            for chunk_start in range(0, n - 1, chunk_size):
                chunk_end = min(chunk_start + chunk_size, n - 1)

                # Find which rows in this chunk still need to be calculated
                status_chunk = status_dset[chunk_start:chunk_end]
                rows_to_compute = [chunk_start + idx for idx, done in enumerate(status_chunk) if not done]

                if not rows_to_compute:
                    continue

                logger.info(f"Computing Chamfer chunk {chunk_start}-{chunk_end}/{n} (Processing {len(rows_to_compute)} missing rows)...")

                # Threading prevents the Multiprocessing IPC memory explosion
                results = Parallel(n_jobs=n_jobs, backend="threading")(
                    delayed(_compute_row)(i) for i in rows_to_compute
                )

                # Write results directly into the symmetric HDF5 matrix
                for (i, row_dists) in results:
                    if len(row_dists) > 0:
                        dset[i, i + 1:] = row_dists     # Upper triangle
                        dset[i + 1:, i] = row_dists     # Lower triangle

                    if node_matrices[i] is None:
                        dset[i, :] = np.nan
                        dset[:, i] = np.nan
                    else:
                        dset[i, i] = 0.0

                # Mark these specific rows as completed
                for i in rows_to_compute:
                    status_dset[i] = True

                # Force writing to the hard drive immediately
                f.flush()
                rows_since_backup += len(rows_to_compute)

                # Rolling backup: close file, copy to .bak.h5, reopen
                if rows_since_backup >= backup_every:
                    f.close()
                    shutil.copy2(output_path, backup_path)
                    logger.info(f"Backup checkpoint saved at row {chunk_end}/{n}")
                    f = h5py.File(str(output_path), 'a')
                    dset = f['distance_matrix']
                    status_dset = f['row_completed']
                    rows_since_backup = 0

            # Handle the very last row (n-1) which has no upper triangle
            if not status_dset[n - 1]:
                if node_matrices[n - 1] is None:
                    dset[n - 1, :] = np.nan
                    dset[:, n - 1] = np.nan
                else:
                    dset[n - 1, n - 1] = 0.0
                status_dset[n - 1] = True
                f.flush()

            # Mark the entire matrix as safely finished!
            f.attrs['completed'] = True
            f.flush()
            logger.info(f"Chamfer distance matrix fully written to {output_path}")
        finally:
            f.close()
        return None
    else:
        # RAM-only fallback (for testing)
        upper_triangle = Parallel(n_jobs=n_jobs, backend="threading", verbose=10)(
            delayed(lambda x: _compute_row(x)[1])(i) for i in range(n - 1)
        )
        condensed = np.concatenate(upper_triangle) if upper_triangle else np.array([])
        dist_matrix = squareform(condensed) if len(condensed) > 0 else np.zeros((n, n))
        logger.info(f"Chamfer distance matrix computed with {np.isfinite(dist_matrix).sum()}/{n*n} finite entries")
        return dist_matrix


def compute_xtaldist_dynamic_distance_matrix(
    structures: list[Structure],
    node_matrices: list[np.ndarray | None],
    w_chem: float,
    k_amd: int = 50,
    fusion_mode: str = "early_fusion",
    alpha: float = 1.0,
    matrix_distance: str = "frobenius",
    n_jobs: int = -1,
    output_path: str = None,
) -> np.ndarray:
    """
    Compute pairwise dynamic xtaldist distance matrix in parallel.
    
    If output_path is provided, writes directly to HDF5 to avoid large in-memory allocation.
    Otherwise, returns the full matrix in RAM.
    """
    try:
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd
        from xtaldist.fusion import (
            compute_amd_late_fusion,
            compute_amd_cross_term,
            compute_amd_matrix_fingerprint,
        )
    except ImportError as e:
        logger.error(f"Failed to import xtaldist: {e}")
        raise

    n = len(structures)
    logger.info(f"Computing dynamic xtaldist [{fusion_mode}] (w={w_chem}) for {n} structures on {n_jobs} cores...")

    if fusion_mode == "early_fusion":
        def _compute(s, m):
            if m is None: return np.full(k_amd, np.nan)
            try:
                aug = build_augmented(s.cart_coords, m, w_chem)
                return compute_amd(s, aug, k_amd, w_chem=w_chem)
            except Exception:
                return np.full(k_amd, np.nan)

        amds_list = []
        for i in range(0, n, 2000):
            chunk_s = structures[i:i+2000]
            chunk_m = node_matrices[i:i+2000]
            amds_list.extend(Parallel(n_jobs=n_jobs)(delayed(_compute)(s, m) for s, m in zip(chunk_s, chunk_m)))
        amds_array = np.array(amds_list)
        
        if output_path is not None:
            # Write directly to HDF5 to avoid 46GB in-memory allocation
            chunk_size = 5000
            logger.info(f"Computing chunked pdist for dynamic early_fusion (chunk_size={chunk_size})...")
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, chunk_size):
                    end_i = min(i + chunk_size, n)
                    for j in range(i, n, chunk_size):
                        end_j = min(j + chunk_size, n)
                        if i == j:
                            # Diagonal block - use pdist and squareform
                            chunk = pdist(amds_array[i:end_i], metric='chebyshev')
                            dset[i:end_i, i:end_i] = squareform(chunk)
                        else:
                            # Off-diagonal block - use cdist
                            chunk = cdist(amds_array[i:end_i], amds_array[j:end_j], metric='chebyshev')
                            dset[i:end_i, j:end_j] = chunk
                            dset[j:end_j, i:end_i] = chunk.T
                    logger.info(f"Processed rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"Dynamic early_fusion distance matrix written to {output_path}")
            return None
        else:
            dist_matrix = squareform(pdist(amds_array, metric='chebyshev'))

    elif fusion_mode == "late_fusion":
        def _compute(s, m):
            if m is None: return (np.full(k_amd, np.nan), np.full(k_amd, np.nan))
            try:
                return compute_amd_late_fusion(s, m, w_chem, k_amd)
            except Exception:
                return (np.full(k_amd, np.nan), np.full(k_amd, np.nan))

        results = []
        for i in range(0, n, 2000):
            chunk_s = structures[i:i+2000]
            chunk_m = node_matrices[i:i+2000]
            results.extend(Parallel(n_jobs=n_jobs)(delayed(_compute)(s, m) for s, m in zip(chunk_s, chunk_m)))
        amd_geoms = np.array([r[0] for r in results])
        amd_chems = np.array([r[1] for r in results])
        
        if output_path is not None:
            # Write directly to HDF5 to avoid 46GB in-memory allocation
            chunk_size = 5000
            logger.info(f"Computing chunked pdist for dynamic late_fusion (chunk_size={chunk_size})...")
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, chunk_size):
                    end_i = min(i + chunk_size, n)
                    for j in range(i, n, chunk_size):
                        end_j = min(j + chunk_size, n)
                        if i == j:
                            # Diagonal block
                            geom_chunk = pdist(amd_geoms[i:end_i], metric='chebyshev')
                            chem_chunk = pdist(amd_chems[i:end_i], metric='chebyshev')
                            combined = (1.0 - w_chem) * geom_chunk + w_chem * chem_chunk
                            dset[i:end_i, i:end_i] = squareform(combined)
                        else:
                            # Off-diagonal block
                            geom_chunk = cdist(amd_geoms[i:end_i], amd_geoms[j:end_j], metric='chebyshev')
                            chem_chunk = cdist(amd_chems[i:end_i], amd_chems[j:end_j], metric='chebyshev')
                            combined = (1.0 - w_chem) * geom_chunk + w_chem * chem_chunk
                            dset[i:end_i, j:end_j] = combined
                            dset[j:end_j, i:end_i] = combined.T
                    logger.info(f"Processed rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"Dynamic late_fusion distance matrix written to {output_path}")
            return None
        else:
            geom_dist = pdist(amd_geoms, metric='chebyshev')
            chem_dist = pdist(amd_chems, metric='chebyshev')
            dist_matrix = squareform((1.0 - w_chem) * geom_dist + w_chem * chem_dist)

    elif fusion_mode == "cross_term":
        def _compute(s, m):
            if m is None: return np.full(k_amd, np.nan)
            try:
                return compute_amd_cross_term(s, m, alpha, k_amd)
            except Exception:
                return np.full(k_amd, np.nan)

        amds_list = []
        for i in range(0, n, 2000):
            chunk_s = structures[i:i+2000]
            chunk_m = node_matrices[i:i+2000]
            amds_list.extend(Parallel(n_jobs=n_jobs)(delayed(_compute)(s, m) for s, m in zip(chunk_s, chunk_m)))
        amds_array = np.array(amds_list)
        
        if output_path is not None:
            # Write directly to HDF5 to avoid 46GB in-memory allocation
            chunk_size = 5000
            logger.info(f"Computing chunked pdist for dynamic cross_term (chunk_size={chunk_size})...")
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, chunk_size):
                    end_i = min(i + chunk_size, n)
                    for j in range(i, n, chunk_size):
                        end_j = min(j + chunk_size, n)
                        if i == j:
                            # Diagonal block - use pdist and squareform
                            chunk = pdist(amds_array[i:end_i], metric='chebyshev')
                            dset[i:end_i, i:end_i] = squareform(chunk)
                        else:
                            # Off-diagonal block - use cdist
                            chunk = cdist(amds_array[i:end_i], amds_array[j:end_j], metric='chebyshev')
                            dset[i:end_i, j:end_j] = chunk
                            dset[j:end_j, i:end_i] = chunk.T
                    logger.info(f"Processed rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"Dynamic cross_term distance matrix written to {output_path}")
            return None
        else:
            dist_matrix = squareform(pdist(amds_array, metric='chebyshev'))

    elif fusion_mode == "matrix_fingerprint":
        def _compute(s, m):
            if m is None:
                for valid_m in node_matrices:
                    if valid_m is not None:
                        return np.full(k_amd * (valid_m.shape[1] + 1), np.nan)
                return np.array([np.nan])
            try:
                return compute_amd_matrix_fingerprint(s, m, k_amd, w_chem=w_chem).flatten()
            except Exception:
                return np.full(k_amd * (m.shape[1] + 1), np.nan)

        flat_fps_list = []
        for i in range(0, n, 2000):
            chunk_s = structures[i:i+2000]
            chunk_m = node_matrices[i:i+2000]
            flat_fps_list.extend(Parallel(n_jobs=n_jobs)(delayed(_compute)(s, m) for s, m in zip(chunk_s, chunk_m)))
        flat_fps = np.array(flat_fps_list)
        n = len(flat_fps)
        
        # Identify failed structures before filling NaNs
        valid_mask = ~np.isnan(flat_fps).any(axis=1)
        
        # Temporarily fill NaNs with 0.0 so sklearn doesn't crash, and cast to float32
        # This uses single-precision BLAS (sgemm) instead of double-precision (dgemm)
        # Reduces memory from 46GB to 23GB and doubles compute speed
        safe_fps = np.nan_to_num(flat_fps, nan=0.0).astype(np.float32)
        del flat_fps
        
        logger.info(f"Dynamic Fingerprint shape: {safe_fps.shape}. Executing BLAS matrix multiplication...")
        from sklearn.metrics.pairwise import euclidean_distances
        dist_matrix = euclidean_distances(safe_fps)
        del safe_fps
        
        # Restore NaNs for failed structures
        dist_matrix[~valid_mask, :] = np.nan
        dist_matrix[:, ~valid_mask] = np.nan
        
        if output_path is not None:
            # Write to HDF5 in chunks (avoids creating a full float32 copy simultaneously)
            save_chunk = 5000
            with h5py.File(output_path, 'w') as f:
                dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                        compression='gzip', compression_opts=4)
                for i in range(0, n, save_chunk):
                    end_i = min(i + save_chunk, n)
                    dset[i:end_i, :] = dist_matrix[i:end_i, :].astype(np.float32)
                    logger.info(f"Saved rows {i}-{end_i}/{n}")
                f.attrs['completed'] = True
            logger.info(f"Dynamic matrix_fingerprint distance matrix written to {output_path}")
            del dist_matrix
            return None

    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode!r}")

    if output_path is None:
        logger.info(f"Dynamic xtaldist computed with {np.isfinite(dist_matrix).sum()}/{n*n} finite entries")
    return dist_matrix


def compute_euclidean_distance_matrix(
    features: np.ndarray,
    output_path: str = None,
    chunk_size: int = 1000,
) -> np.ndarray:
    """
    Compute pairwise Euclidean distance matrix from feature vectors using chunked computation.
    
    If output_path is provided, writes to HDF5 incrementally to prevent OOM.
    Otherwise, returns the full matrix in RAM (use with caution for large datasets).
    
    Args:
        features: Feature matrix of shape (n_samples, n_features)
        output_path: If provided, writes to HDF5 file incrementally
        chunk_size: Number of rows to process at a time (default: 1000)
        
    Returns:
        Distance matrix of shape (n_samples, n_samples) if output_path is None,
        otherwise None (matrix is written to HDF5)
    """
    n = features.shape[0]
    logger.info(f"Computing Euclidean distance matrix for {n} samples (chunk_size={chunk_size})...")
    
    if output_path is not None:
        # Incremental HDF5 writing to prevent OOM
        with h5py.File(output_path, 'w') as f:
            dset = f.create_dataset('distance_matrix', shape=(n, n), dtype=np.float32,
                                    compression='gzip', compression_opts=4)
            for i in range(0, n, chunk_size):
                end_i = min(i + chunk_size, n)
                # Compute distances for this chunk against all samples
                chunk = cdist(features[i:end_i], features, metric='euclidean')
                dset[i:end_i] = chunk
                logger.info(f"Processed rows {i}-{end_i}/{n}")
            f.attrs['completed'] = True
        logger.info(f"Euclidean distance matrix written to {output_path}")
        return None
    else:
        # Original behavior - compute full matrix in RAM
        from sklearn.metrics.pairwise import euclidean_distances
        dist_matrix = euclidean_distances(features)
        logger.info(f"Euclidean distance matrix computed")
        return dist_matrix
