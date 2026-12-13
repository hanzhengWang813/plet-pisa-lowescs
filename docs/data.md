# Data

## 1. What is not in this repository

PISA student-level micro-data cannot be redistributed. This repository therefore
contains **no student records** — not the training split, not the test split, not
a sample of them. Everything that depends on the data (the released weights,
the attribution tables, the figures) is shipped as a frozen artefact, and any
script that needs the raw data expects you to place it locally.

## 2. Obtaining the data

The four cycles used in the paper are the PISA 2015, 2018, 2022 and 2025
student and school questionnaires plus the science plausible values:

| Cycle | Files needed | Where |
|---|---|---|
| 2015 | `CY6_MS_CMB_STU_QQQ.sav`, `CY6_MS_CMB_SCH_QQQ.sav` | OECD PISA 2015 database |
| 2018 | `CY07_MSU_STU_QQQ.sav`, `CY07_MSU_SCH_QQQ.sav` | OECD PISA 2018 database |
| 2022 | `CY08MSP_STU_QQQ.sav`, `CY08MSP_SCH_QQQ.sav` | OECD PISA 2022 database |
| 2025 | student and school files as released | OECD PISA 2025 database |

Registration is required at <https://www.oecd.org/pisa/data/>. Place the `.sav`
files under `data/raw/<cycle>/` and run the build step described in
`docs/reproduce.md`.

> For China the pooled sample covers the participating provinces and
> municipalities only (Beijing–Shanghai–Jiangsu–Guangdong in 2015, Beijing–
> Shanghai–Jiangsu–Zhejiang in 2018). It does not represent the country as a
> whole, and it does not cover western provinces.

## 3. Sample definition

* **Unit of analysis**: one student, four cycles pooled.
* **Raw sample**: 2,500,803 students.
* **With a science score**: 2,495,425 (5,378 without a usable plausible value
  are dropped).
* **Low-ESCS subset**: 576,911 students. Low ESCS is defined *within each cycle
  and each education system* as an ESCS index at or below the weighted 25th
  percentile of that cycle-by-system cell, with the final student weight
  `W_FSTUWT`. Students with missing ESCS cannot be classified and are excluded.
* **Label**: `y = 1` if the first plausible value of the science score is at
  least 410 points (PISA Level 2), otherwise 0.
* **Split**: by school, fixed seed. Train 2,107,682 / validation 114,899 /
  test 117,956 low-ESCS students. Splitting by school (not by student) prevents
  the within-school mean indicators from leaking across splits.

## 4. The 163 indicators

| Level | Count | Contents |
|---|---|---|
| Student | 81 | demographics and trajectory (5), family socio-economic background (12), science affect and epistemology (8), self-regulation and motivation (10), digital devices and ICT (14), teacher support and instruction (18), belonging and psychological safety (5), school structure and resources (9) |
| Within-school mean | 82 | the mean of each of the 81 student indicators inside a cycle-by-school cell, plus `sm_logn` (log school size) |

Indicator names are prefixed `s_` (student), `c_` (school) and `sm_`
(within-school mean). The exact list, the PLE cut-points and the column order
travel with the released checkpoint in `weights/ple_cutpoints.npz`:

```python
import numpy as np
z = np.load("weights/ple_cutpoints.npz", allow_pickle=True)
z["cols"].shape      # (81,)   student-level indicators
z["evcols"].shape    # (82,)   within-school mean indicators
z["edges_v"].shape   # (81, 13)  cut-points, padded; z["cnt_v"] gives how many are used
z["ukeys"][:3]       # system codes, e.g. "2015_ALB"
```

A parquet handed to the scripts must contain those 163 columns plus `y_scie`,
`k_CYC`, `k_CNT` and (for training) `split`.

## 5. Deterministic encodings

The PLE cut-points are fitted on the training split only and stored, so that
inference reproduces the training inputs exactly. If you rebuild the data
yourself, `scripts/02_train_plet.py --fit-from-train` refits them from the
parquet; the released `weights/ple_cutpoints.npz` is what the shipped
checkpoint was trained with.
