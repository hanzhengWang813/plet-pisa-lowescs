#!/usr/bin/env python
"""Block-wise permutation Shapley attribution for the test split.

The reference point of every explained student is the true encoding of a
randomly drawn peer from the low-ESCS validation split (``--bg``).  If no
validation pool is supplied, peers are drawn from the explained sample itself;
that variant is documented in the README because it slightly shrinks swings.

Example
-------
    python scripts/04_attribute.py \
        --data data/test_lowescs.parquet --bg data/val_lowescs.parquet \
        --fit weights/ple_cutpoints.npz --weight weights/plet_c256L6.pt \
        --per-cycle 750 --perms 16 --out outputs/attribution_test.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from plet.attribution import shapley_perm       # noqa: E402
from plet.encoding import Encoder                # noqa: E402
from plet.groups import group_shares             # noqa: E402
from plet.model import load_plet                 # noqa: E402


def gini(a):
    """Empirical Gini coefficient of |phi| (paper Eq. 13)."""
    v = np.sort(np.abs(a))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * v).sum() / ((n - 1) * v.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--bg", default="", help="reference peer pool (validation split)")
    ap.add_argument("--fit", default="weights/ple_cutpoints.npz")
    ap.add_argument("--weight", default="weights/plet_c256L6.pt")
    ap.add_argument("--per-cycle", type=int, default=750,
                    help="rows explained per cycle (750 x 4 = 3,000, the paper setting)")
    ap.add_argument("--perms", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/attribution_test.npz")
    a = ap.parse_args()

    enc = Encoder.from_npz(a.fit)
    df = pd.read_parquet(a.data)
    rng = np.random.default_rng(a.seed)

    if a.per_cycle:
        parts = []
        for _, g in df.groupby("k_CYC"):
            k = min(a.per_cycle, len(g))
            parts.append(g.sample(k, random_state=a.seed))
        df = pd.concat(parts).reset_index(drop=True)
    bg = pd.read_parquet(a.bg) if a.bg else df
    print("explain %d rows, reference pool %d rows" % (len(df), len(bg)), flush=True)

    X, C, U = enc.encode(df)
    Xb, Cb, Ub = enc.encode(bg)
    pick = rng.integers(0, len(Xb), size=len(X))
    ref, Cref, Uref = Xb[pick], Cb[pick], Ub[pick]

    model = load_plet(a.weight)
    phi = shapley_perm(model, X, C, U, ref, enc.n_feat, perms=a.perms,
                       seed=a.seed, bs=128)

    y = (df["y_scie"].to_numpy(np.float32) >= 410.0).astype(int)
    cyc = df["k_CYC"].astype(str).to_numpy()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, phi=phi.astype(np.float32), y=y, cyc=cyc,
                        names=np.array(enc.names), perms=a.perms,
                        Xraw=df[enc.names].to_numpy(np.float32))

    ma = np.abs(phi).mean(0)
    order = np.argsort(-ma)
    table = [dict(rank=i + 1, indicator=enc.names[j],
                  mean_abs_phi=float(ma[j]), gini=gini(phi[:, j]))
             for i, j in enumerate(order[:30])]
    res = dict(n=int(len(y)), perms=a.perms,
               top=[t for t in table],
               group_shares_pct=group_shares(enc.names, ma))
    pout = os.path.splitext(a.out)[0] + "_table.json"
    json.dump(res, open(pout, "w"), indent=1)
    print("top-5:", [t["indicator"] for t in table[:5]])
    print("wrote", a.out, "and", pout)


if __name__ == "__main__":
    main()
