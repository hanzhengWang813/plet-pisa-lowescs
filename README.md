# PLET: Piecewise-Linear-Encoding Transformer for PISA science attainment

Code and trained weights for the paper **“Explainable Prediction Across Four PISA
Cycles: Key Factors in Science Literacy Attainment Among Low-ESCS Students
(2015–2025)”**.

The model predicts whether a socio-economically disadvantaged student reaches
PISA Level 2 in science (410 points), using 163 questionnaire-derived indicators
and a piecewise linear encoding of every numeric indicator. Predictions are then
decomposed with block-wise permutation Shapley values, which is what the paper
uses to rank the factors behind non-attainment.

```text
163 indicators ──PLE(12 bins)──> 163 × 14 tokens ──Transformer(6×)──> P(t < 410)
                                                                         │
                                             block-wise permutation Shapley
                                                                         ▼
                                                         φ per indicator (log-odds)
```

## Results on the test split (117,956 low-ESCS students)

| Model | Accuracy | AUC |
|---|---|---|
| **PLET (this repository)** | **0.801** | **0.887** |
| MLP | 0.778 | — |
| CNN | 0.784 | — |
| XGBoost | 0.785 | — |

The baselines are reported in the paper; their code and weights are **not**
included here (see [What is not included](#what-is-not-included)).

Ranking students by predicted risk is more useful than a hard label: the top 10%
of the ranking contains 97.9% of all non-attaining students, and the top 20%
contains 94.2% of those selected.

## Repository layout

```text
plet-pisa-lowescs/
├── src/plet/
│   ├── model.py          PLET (Feature-Tokenizer Transformer + PLE tokenizer)
│   ├── encoding.py       fit / apply piecewise linear encoding
│   ├── attribution.py    block-wise permutation Shapley + integrated gradients
│   ├── metrics.py        accuracy / AUC / screening precision-recall
│   ├── groups.py         the eight indicator blocks
│   ├── data.py           parquet → encoded arrays
│   ├── train.py          training loop with early stopping
│   └── build/            PISA .sav → pooled parquet (see docs/data.md)
├── scripts/
│   ├── 02_train_plet.py  train from scratch
│   ├── 03_evaluate.py    accuracy, AUC, risk-ranking table
│   ├── 04_attribute.py   block-wise Shapley on the test split
│   ├── 05_aggregate.py   mean|φ|, Gini, coverage, swing, block shares
│   └── 06_figures.py     Figures 3 and 5
├── weights/
│   ├── plet_c256L6.pt    5,513,986 parameters (22 MB)
│   ├── plet_c256L6.json  training configuration and epoch history
│   ├── ple_cutpoints.npz frozen cut-points + column order (40 KB)
│   ├── metrics_ref.json  reference metrics and decision threshold
│   └── SHA256SUMS
├── outputs/              frozen tables the paper was written from
└── docs/
    ├── data.md           PISA data, sample definition, 163 indicators
    └── reproduce.md      stage-by-stage commands and expected values
```

## Install

```bash
git clone https://github.com/hanzhengWang813/plet-pisa-lowescs.git
cd plet-pisa-lowescs
pip install -r requirements.txt          # torch, numpy, pandas, pyarrow, scikit-learn, matplotlib
```

Python 3.10+ is required. The released run used `torch 2.11` on CUDA 12.8;
everything except training also runs on CPU with `torch 2.4`.

## Quick start

### 1. Load the model

```python
import sys; sys.path.insert(0, "src")
from plet.model import load_plet

model = load_plet("weights/plet_c256L6.pt")      # architecture inferred from the tensors
print(sum(p.numel() for p in model.parameters()))  # 5513986
```

`load_plet` rebuilds the module from the checkpoint shapes and raises if any
tensor is missing or unexpected — a checkpoint cannot silently mismatch a config.

### 2. Predict

```python
import numpy as np, torch
from plet.encoding import Encoder

enc = Encoder.from_npz("weights/ple_cutpoints.npz")   # 163 × 13 cut-points, column order
X, C, U = enc.encode(df)                              # df: 163 indicator columns + k_CYC + k_CNT
with torch.no_grad():
    p = torch.softmax(model(torch.from_numpy(X), torch.from_numpy(C), torch.from_numpy(U)), -1)[:, 1]
```

`X` is `(n, 2282)` because each indicator expands to 14 columns (12 segments,
2 interpolated slots, 1 missing slot).

### 3. Attribute

```python
from plet.attribution import shapley_perm

phi = shapley_perm(model, X, C, U, ref=X_ref, n_feat=163, perms=16)
# phi: (n, 163) in log-odds; sum over features equals z(x) - z(ref) per row
```

The efficiency check is printed for every batch — it is the built-in
correctness test, because the estimator is exact in the limit of permutations.

## Reproducing the paper

| Paper item | Script | Frozen reference |
|---|---|---|
| Abstract / §3.1 accuracy 0.801, AUC 0.887 | `03_evaluate.py` | `outputs/eval_paper.json` |
| Table 4 risk-ranking precision | `03_evaluate.py` | same |
| Table 5 global ranking, Table 9 swing | `04_attribute.py` → `05_aggregate.py` | `outputs/table_global_paper.json`, `table_cycle_paper.json` |
| Table 8 across 39 systems | — (not released) | `outputs/table_system_paper.json` |
| Figures 3 and 5 | `06_figures.py` | — |

`docs/reproduce.md` gives the exact command for each stage, the runtime, and the
expected output. Re-running the released checkpoint on the 117,956-row test split
on CPU reproduces accuracy 0.8013 and AUC 0.8868 (the GPU run: 0.8013 / 0.8868). The frozen JSON files are what the manuscript numbers were read
from; the scripts regenerate the same quantities from `phi`.

## Model card

| | |
|---|---|
| Task | binary classification, science score ≥ 410 (PISA Level 2) |
| Population | low-ESCS students, PISA 2015 / 2018 / 2022 / 2025 |
| Input | 81 student + 82 within-school-mean indicators, PLE with 12 bins |
| Parameters | 5,513,986 (d_model 256, 6 layers, 8 heads, dropout 0.2) |
| Training | 2,107,682 students; AdamW, lr 1e-3, wd 1e-4, batch 2048, 24 epochs, early stopping on validation F1 (best epoch 12) |
| Validation | 114,899 students, split by school |
| Decision threshold | 0.46 (maximising balanced accuracy on validation) |
| Output | probability of non-attainment (class 1 = below threshold) |

**Intended use.** Research on the correlates of non-attainment; ranking students
for screening within a system. **Not** intended for individual high-stakes
decisions: attributions are conditional associations inside the model, not causal
effects (§4.4 of the paper).

## What is not included

* **Baselines** (MLP, CNN, XGBoost). Their comparison numbers are quoted from the
  paper; no code or weights are shipped.
* **Student-level data.** PISA micro-data cannot be redistributed. See
  `docs/data.md` for how to obtain it.
* **The 39-system attribution run.** It needs a per-system Shapley pass on three
  GPUs; its table is shipped as a frozen artefact.

## Citation

```bibtex
@software{wang2026plet,
  author  = {Wang, Hanzheng and Wu, Qiyun},
  title   = {PLET: Piecewise-Linear-Encoding Transformer for PISA Science Attainment},
  year    = {2026},
  version = {1.0.0},
  license = {MIT},
  note    = {Code and trained weights accompanying the manuscript
             "Explainable Prediction Across Four PISA Cycles"}
}
```

See also `CITATION.cff`.

## License

Code and weights: MIT. PISA data: OECD terms of use, not redistributed here.
