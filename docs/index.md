# XTALDIST — Crystal Structure Distance

![XTALDIST Logo](imgs/xtaldist_templogo.png){ align=center }

A Python pipeline for computing a continuous isometry-invariant distance between crystal structures that integrates structural geometry and chemical identity in a unified metric space.

## Concept

The core idea is to represent each atomic site as a point in an augmented space $\mathbb{R}^{3+d}$, where the first three dimensions are scaled Cartesian coordinates and the remaining $d$ dimensions are a scaled elemental embedding. The distance between two crystals is then computed using Average Minimum Distances (AMD) in this augmented space.

## Features

- **Four fusion modes**: Early Fusion (elemental embeddings added to site coordinates before AMD), Late Fusion (distance-weighted combination of geometric and chemical distances), Cross-Term (multiplicative interaction), and Matrix Fingerprint (full covariance structure)
- **MatterVial Static Embeddings**: 832-dimensional elemental lookup vectors derived from 11 MatterVial GNN models, providing geometry-independent chemical fingerprints
- **PCA compression**: Reduce to 10-20 dimensions with >98% representational quality retention for elemental properties
- **Chemically-weighted distance**: Tunable `w_chem` parameter balances geometry vs. chemistry (0=pure geometry, 1=pure chemistry)
- **Isometry guarantees**: Static embeddings guarantee zero geometric leakage into chemical representation, avoiding double-counting

## Key Findings

- **Embedding quality**: MatterVial elemental embeddings self-organize into periodic-table-like topology without supervision (Mantel test: $r=0.386$ for electronegativity, $p < 10^{-90}$)
- **Dimensionality reduction**: 10-20 PCA dimensions preserve virtually all chemical structure information for linear probing and analogy tasks
- **Static vs dynamic**: Static xtaldist achieves $r=0.546$ correlation with dynamic GNN Chamfer distances on polymorph pairs, but is not a universal replacement for live GNNs across arbitrary chemical space
- **JARVIS evaluation**: Comprehensive validation framework on 76,000+ JARVIS DFT structures spanning 29 materials properties

## Quick Start

```python
from xtaldist import compute_distance

d = compute_distance("structure_A.cif", "structure_B.cif", fusion_mode="early_fusion")
```

## Documentation

- [**Benchmarks**](benchmarks/index.md) — 8-phase validation suite proving embedding quality
- [**Evaluation Module**](evaluation.md) — Distance computation and quality metrics
- [**Deployment Guide**](deploy.md) — How this site is built and deployed
