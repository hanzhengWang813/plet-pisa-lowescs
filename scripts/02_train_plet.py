#!/usr/bin/env python
"""Train PLET on the low-ESCS split.

The released checkpoint was trained with the configuration in
``weights/plet_c256L6.json`` on 2,107,682 rows.  This script reproduces that
run given the same parquet:

    python scripts/02_train_plet.py \
        --data data/lowescs_split.parquet \
        --fit  weights/ple_cutpoints.npz \
        --config weights/plet_c256L6.json \
        --out weights/plet_c256L6_retrained.pt

Pass ``--fit-from-train`` to refit the PLE cut-points on the training rows
instead of reusing the released ones.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from plet.data import arrays, make_encoder        # noqa: E402
from plet.encoding import Encoder                  # noqa: E402
from plet.train import train                       # noqa: E402
import pandas as pd                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="parquet with split column")
    ap.add_argument("--fit", default="weights/ple_cutpoints.npz")
    ap.add_argument("--config", default="weights/plet_c256L6.json")
    ap.add_argument("--fit-from-train", action="store_true")
    ap.add_argument("--out", default="weights/plet_c256L6_retrained.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_parquet(a.data)
    if a.limit:
        df = df.iloc[:a.limit].reset_index(drop=True)

    if a.fit_from_train:
        cols = [c for c in df.columns if c.startswith(("s_", "c_")) and c not in
                ("split", "k_CYC", "k_CNT", "k_w", "y_scie", "y_scie_z")]
        sub = df[df.split == "train"]
        cols = [c for c in cols if c in df.columns][:81]
        evcols = ["sm_" + c for c in cols] + ["sm_logn"]
        enc = make_encoder(df, cols, evcols, fit_rows=(df.split == "train").to_numpy())
    else:
        enc = Encoder.from_npz(a.fit)

    X, C, U, y, split = arrays(df, enc)
    tr, va = split == "train", split == "val"
    print("train %d  val %d  features %d" % (tr.sum(), va.sum(), enc.n_feat), flush=True)

    cfg = json.load(open(a.config))["cfg"] if os.path.exists(a.config) else {}
    model, hist = train(X[tr], C[tr], U[tr], y[tr], X[va], C[va], U[va], y[va],
                        cfg=cfg, seed=a.seed, ckpt_path=a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
