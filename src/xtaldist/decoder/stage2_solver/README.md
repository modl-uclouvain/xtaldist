# Stage-2 coordinate solver (G.-M. Rignanese) in the inversion decoder

Design and adoption rule: `reports/v6/DESIGN_solver.md` (with its critic review). Status, tests and results manifest:
`reports/v6/STATUS_solver.md`. Submission of the whole chain: `reports/v6/SUBMIT_solver.sh`.

The solver places symmetric random starts (pyxtal) for a given space group, Wyckoff assignment, species per orbit
and cell, relaxes them with MACE-MP (FIRE, cell fixed), polishes them against the target and selects one with his
R>mace rule (lowest polish residual, near-ties broken by the relaxed MACE energy). Credit and attribution of the
vendored code: `gm_code/ATTRIBUTION.md`.

## Files

| file | purpose |
|---|---|
| `gm_code/` | his package (`gm_xtaldist`, verbatim), analysis scripts, 304 cells and raw results (ATTRIBUTION.md) |
| `gm_port.py` | functions of his drivers (blueprint, cell, geo_R, MATCH, run_one split into relax/polish) |
| `mace_calc.py` | MACE-MP small / MP-0b3 medium from the cached checkpoints, float64, GPU only (CPU for tests) |
| `match.py` | default (ours) and strict (his) StructureMatcher, full and framework |
| `adapters.py` | ground truth, R_ext targets, decoder and true cells, species per orbit, solver inputs per configuration |
| `solver.py` | starts, relaxation, mapping to our Wyckoff free parameters, Wr and P1g polishes, R>mace |
| `rows.py` | row sets u252 / g304, per-row inputs, adapter checks (T2) |
| `oracle_ours.py` | our coordinate fit (O-A1..3, O-C1..2) |
| `oracle_relax.py` | phase S2a (GPU): starts and MACE relaxation (S-A1..4, S-C0..2) |
| `oracle_polish.py` | phase S2b (CPU): residuals, polishes, matching |
| `pipeline_hook.py` | `--stage2_solver gm` of `eval_pipeline_pruned.py` |
| `tests/` | T1 port check, T2 gate, T4 and T5 comparisons, T6 check, login-node hook check |
| `slurm/` | job scripts (`env.sh` sets the environment and verifies imports) |

Summaries: `inversion/scripts/stage2_oracle_summary_20261201.py`, `inversion/scripts/stage2_pipeline_summary_20261201.py`
(run from the repository with `XTALDIST_INV` set to the run directory).

## Run layout

Code runs from the run copy `xtaldist_inv/stage2_solver/` (kept identical to this directory). Outputs there:
`rows/`, `relax/<set>/<config>/<row>.json`, `oracle/<set>_<config>.jsonl`, `oracle/<set>_<config>_ours.jsonl`,
`results_eval_s2/`, `results_heldout_s2/`, `logs/`.

## Deviations from the design

- Mapping of a relaxed start to our free parameters reads the orbits directly in the candidate cell (`solver.read_fp`);
  `extract_fp` (spglib refinement) is the fallback. spglib's standard cell differs from a non-reduced decoder cell
  (for example a monoclinic fit with beta 44 degrees), where `extract_fp` cannot map any start.
- pyxtal 1.1.1 ignores the `seed` argument of `from_random` and draws the free coordinates from the Lattice object's
  own generator, so his starts are not reproducible from his seeds. The per-start seed is passed as `random_state` and
  seeds the lattice generator, here and in the port of his driver. The T1 per-start comparison with his jsonl is
  therefore informational; the cell-level and full-run criteria are kept.
- g304 rows are keyed by his DB row id (rows of different splits can share a split index).
