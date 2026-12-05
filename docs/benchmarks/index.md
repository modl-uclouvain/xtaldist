# Benchmarks and Ablation Tests

This section provides comprehensive benchmarking and ablation studies for the XTALDIST crystal structure distance metric. The evaluations are organized into two main categories:

---

## Embedding Benchmarking and Ablation

A systematic 9-phase evaluation of elemental embedding quality and XTALDIST fusion modes using the Alexandria DFT database (5M+ structures). Each phase tests a specific aspect of the embedding pipeline:

| Phase | Focus | Key Tests |
|-------|-------|-----------|
| [Phase 1](GUIDE_PHASE1.md) | Global Elemental Embeddings | Chemical clustering, Mantel test, Perovskite validation |
| [Phase 2](GUIDE_PHASE2.md) | Hull Embeddings | Convex hull per composition, polymorph discrimination |
| [Phase 3](GUIDE_PHASE3.md) | Property Analysis | Formation energy vs distance, anomaly detection |
| [Phase 4](GUIDE_PHASE4.md) | Std Deviation | Flexibility embeddings, standard deviation analysis |
| [Phase 5](GUIDE_PHASE5.md) | Dynamic Embeddings | Live GNN inference, node matrix extraction |
| [Phase 6](GUIDE_PHASE6.md) | Static PCA | Dimensionality reduction of static embeddings |
| [Phase 7](GUIDE_PHASE7.md) | Dynamic PCA | Dimensionality reduction of dynamic embeddings |
| [Phase 8](GUIDE_PHASE8.md) | Double PCA Validation | Dual compression, fusion mode sensitivity |
| [Phase 9](GUIDE_PHASE9.md) | Compression-Method RQ Sweep | RQ1–RQ4, AMD correlation, property analysis for PCA/JL/NMF/coherence |

Each phase guide includes:
- Scrollable source code for all scripts
- Detailed function breakdowns
- Results with inline figures
- Scientific conclusions

---

## JARVIS Evaluation

An independent evaluation on the JARVIS DFT 3D dataset (76,000+ structures, 29 properties) measuring how well embedding distance correlates with actual property differences.

### [JARVIS Evaluation Overview](jarvis/GUIDE_JARVIS.md)

The JARVIS evaluation computes six key metrics for 29 materials properties:

1. **KNN Regression Error** - Local property predictability
2. **Neighborhood Variance** - Property consistency in local neighborhoods
3. **Moran's I** - Spatial autocorrelation in embedding space
4. **Hubness Skewness** - Detection of hub structures
5. **Cluster Purity** - Crystal system separation quality
6. **Global Monotonicity** - Distance-property correlation

**Key Scripts:**
- `precompute_gnn_embeddings.py` - Precompute GNN node embeddings
- `combine_gnn_embeddings.py` - Combine ML39 and ORB embeddings
- `jarvis_evaluation.py` - Main evaluation with comprehensive metrics

**Fusion Modes Tested:**
- Early Fusion
- Late Fusion
- Cross-term
- Matrix Fingerprint

---

## Quick Start

### Embedding Benchmarking

```bash
cd benchmarks/elemental_embeddings_benchmarking
bash run_all_phases.sh
```

### JARVIS Evaluation

```bash
cd benchmarks/jarvis
# Precompute embeddings (optional but recommended)
python precompute_gnn_embeddings.py --jarvis-structures ... --output-dir ./gnn_embeddings

# Run evaluation
python jarvis_evaluation.py --jarvis-structures ... --output-dir ./results
```

---

## Citation

If you use these benchmarks in your research, please cite XTALDIST and the respective datasets:

- **JARVIS Dataset**: Choudhary, K., Garrity, K. F., Reid, A. C. E., et al. (2020). The joint automated repository for various integrated simulations (JARVIS) for data-driven materials design. *npj Computational Materials*, 6. https://doi.org/10.1038/s41524-020-00440-1
- **Alexandria Dataset**: Schmidt, J., Hoffmann, N., Wang, H.-C., et al. (2023). Machine‐Learning‐Assisted Determination of the Global Zero‐Temperature Phase Diagram of Materials. *Advanced Materials*, 35. https://doi.org/10.1002/adma.202210788
