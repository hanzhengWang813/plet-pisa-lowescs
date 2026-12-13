# Reproducing the paper

Six stages. Stages 3–6 run on the released weights and need no GPU; stages 1–2
need the PISA raw files and a GPU for the full run.

| Stage | Command | Needs | Output |
|---|---|---|---|
| 1. Build the pooled dataset | `python src/plet/build/build_pool.py`, then `extract_lowescs.py`, `subset_lowescs.py`, `augment_sm.py`, `train_split.py` | PISA `.sav` files | `data/work/pool/*.parquet` |
| 2. Train | `python scripts/02_train_plet.py --data data/work/pool/lowescs_split.parquet` | GPU (24 GB), ~1.5 h | `weights/plet_c256L6_retrained.pt` |
| 3. Evaluate | `python scripts/03_evaluate.py --data <test.parquet>` | CPU, ~15 min | `outputs/eval_test.json` |
| 4. Attribute | `python scripts/04_attribute.py --data <test.parquet> --bg <val.parquet>` | CPU, 20–40 min (3,000 rows × 16 permutations) | `outputs/attribution_test.npz` |
| 5. Aggregate | `python scripts/05_aggregate.py --phi outputs/attribution_test.npz` | CPU, seconds | `outputs/tables_test.json` |
| 6. Figures | `python scripts/06_figures.py --tables outputs/tables_test.json` | CPU, seconds | `outputs/fig/*.png` |

Environment variables used by the build stage: `PISA_ROOT` (directory holding
the cycle folders with the `.sav` files), `PISA_WORK` (intermediate parquet),
`PISA_POOL` (pooled parquet). Defaults are `data/raw`, `data/work`,
`data/work/pool`.

## What each script reproduces

### Stage 3 — `scripts/03_evaluate.py`

| Reported value | Where in the paper | Reference |
|---|---|---|
| accuracy 0.801, AUC 0.887 | Abstract, Section 3.1 | `outputs/eval_paper.json` |
| test n = 117,956 | Section 2.5 | same |
| risk-ranking precision 97.9 / 94.2 / 89.7 / 84.6 / 78.9 % | Table 4 | `screening` block |

The decision threshold 0.46 was chosen on the 114,899 validation students by
maximising balanced accuracy; it ships as `weights/metrics_ref.json`.

### Stage 4 — `scripts/04_attribute.py`

Block-wise permutation Shapley with `M = 16` permutations, reference point a
random peer from the validation split. Efficiency (`sum_j phi_j = z(x) - z(ref)`)
is printed per batch and is the built-in correctness check. Output `phi` is
`(n, 163)` in log-odds.

### Stage 5 — `scripts/05_aggregate.py`

| Column | Definition |
|---|---|
| `mean_abs_phi` | mean of |phi| across students |
| `gini` | empirical Gini coefficient of |phi| (Eq. 13) |
| `coverage` | share of students with an observed value |
| `swing` | mean phi in the top 20% minus the bottom 20% of the indicator's own distribution (Eq. 11); binary indicators compare 1 vs 0 |

`table_global_paper.json`, `table_cycle_paper.json` and
`table_system_paper.json` in `outputs/` are the frozen artefacts the paper was
written from; the scripts regenerate the same quantities from `phi`.

### Stage 6 — `scripts/06_figures.py`

Figure 3 (global ranking, swing-coloured bars) and Figure 5 (cross-cycle swing
lines). Figure 4 (home possessions vs attainment across 39 systems) needs the
per-system attribution run that is not part of this release; its numbers are in
`outputs/table_system_paper.json`.

## Reproducibility notes

* **The checkpoint is byte-identical to the paper run.** SHA-256 is listed in
  `weights/SHA256SUMS`; check it with `sha256sum -c weights/SHA256SUMS` from the
  repository root. Only the two binary artefacts are listed there — the JSON
  files are plain text, so a checkout may change their line endings, and git's
  own object hashes already protect them. Loading the checkpoint through
  `plet.model.load_plet` rebuilds the
  module from the tensor shapes, so no configuration file can silently mismatch.
* **Encodings are frozen with the weights.** `weights/ple_cutpoints.npz` holds
  the 163 × 13 cut-points fitted on the training split. Inference therefore
  reproduces training inputs exactly, without access to the training data.
* **CPU vs GPU.** Re-running the full test split on CPU gives accuracy 0.8013
  and AUC 0.8868 against 0.8013 / 0.8868 on the GPU run. Probabilities differ by
  at most 1.6e-3 (different reduction order in attention) and 2 of 117,956
  predicted labels flip at the 0.46 cut-off.
* **Stage 1 is provided as-is.** The build scripts are the ones used in the
  study, with paths parameterised, but they have not been re-run end-to-end in
  this repository because the PISA `.sav` files cannot be redistributed.
