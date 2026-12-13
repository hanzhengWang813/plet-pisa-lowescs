#!/usr/bin/env python
"""Evaluate the released PLET checkpoint on a test split.

Produces exactly the numbers reported in the paper: accuracy 0.801 and
AUC 0.887 on 117,956 low-ESCS students, plus the risk-ranking table
(precision / recall of the top-k % highest-risk students).

Example
-------
    python scripts/03_evaluate.py \
        --data  data/test_lowescs.parquet \
        --fit   weights/ple_cutpoints.npz \
        --weight weights/plet_c256L6.pt \
        --out   outputs/eval_test.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from plet.encoding import Encoder          # noqa: E402
from plet.metrics import by_group, classification, screening  # noqa: E402
from plet.model import load_plet           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="parquet with the 163 columns + y_scie")
    ap.add_argument("--fit", default="weights/ple_cutpoints.npz")
    ap.add_argument("--weight", default="weights/plet_c256L6.pt")
    ap.add_argument("--th", type=float, default=0.46,
                    help="probability cut-off chosen on the validation split")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N rows")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--out", default="outputs/eval_test.json")
    a = ap.parse_args()

    enc = Encoder.from_npz(a.fit)
    df = pd.read_parquet(a.data)
    if a.limit:
        df = df.iloc[:a.limit].reset_index(drop=True)
    print("rows %d   features %d" % (len(df), enc.n_feat), flush=True)

    X, C, U = enc.encode(df)
    model = load_plet(a.weight)

    probs = []
    with torch.no_grad():
        for i in range(0, len(X), a.batch):
            xb = torch.from_numpy(X[i:i + a.batch])
            cb = torch.from_numpy(C[i:i + a.batch])
            ub = torch.from_numpy(U[i:i + a.batch])
            o = model(xb, cb, ub)
            probs.append(torch.softmax(o.float(), -1)[:, 1].numpy())
            if i % (a.batch * 10) == 0:
                print("  %d/%d" % (i, len(X)), flush=True)
    p = np.concatenate(probs)
    y = (df["y_scie"].to_numpy(np.float32) >= 410.0).astype(int)

    keys = (df["k_CYC"].astype(str).to_numpy() + "-"
            + df["k_CNT"].astype(str).to_numpy())
    res = {"classification": classification(y, p, a.th),
           "screening": screening(y, p),
           "by_system": by_group(y, p, keys, a.th, min_n=50)}
    # cycle-level summary
    byc = []
    for c, g in df.assign(_p=p, _y=y).groupby("k_CYC"):
        sub = g["_p"].to_numpy(), g["_y"].to_numpy()
        byc.append(dict(cycle=int(c), n=int(len(g)),
                        acc=float(((sub[0] >= a.th) == sub[1]).mean()),
                        pos=float(sub[1].mean())))
    res["by_cycle"] = byc

    c = res["classification"]
    print("\nacc %.4f  auc %.4f  ap %.4f  (n=%d, th=%.2f)"
          % (c["acc"], c["auc"], c["ap"], c["n"], a.th))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
