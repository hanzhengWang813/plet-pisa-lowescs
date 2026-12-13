#!/usr/bin/env python
"""Aggregate attributed phi into the paper's tables.

Input is the ``.npz`` written by ``scripts/04_attribute.py``.  Outputs:

* ``table_global``  - global ranking by mean|phi| with Gini, coverage and swing
* ``table_cycle``   - per-cycle mean|phi| and swing (the cross-cycle table)
* ``table_groups``  - share of total attribution strength by indicator block

Definitions (paper Section 2.4):

mean|phi|        average absolute attribution across students
G                 empirical Gini coefficient of |phi| (Eq. 13)
coverage          share of students with an observed value for that indicator
swing             mean phi in the top 20% minus mean phi in the bottom 20% of
                  the indicator's own distribution (Eq. 11); for binary
                  indicators, mean phi at 1 minus mean phi at 0 (Eq. 12)

Example
-------
    python scripts/05_aggregate.py --phi outputs/attribution_test.npz \
        --out outputs/tables_test.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from plet.groups import group_shares      # noqa: E402


def gini(a):
    v = np.sort(np.abs(a))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * v).sum() / ((n - 1) * v.sum()))


def swing_of(values, phi):
    """Top-20% minus bottom-20% mean phi; binary indicators use 1 vs 0."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if ok.sum() < 20:
        return float("nan")
    u = np.unique(v[ok])
    if len(u) <= 2 and np.allclose(u, np.round(u), atol=1e-8):
        if len(u) == 1:
            return float("nan")
        hi, lo = u.max(), u.min()
        return float(np.nanmean(phi[v == hi]) - np.nanmean(phi[v == lo]))
    q20, q80 = np.nanpercentile(v[ok], [20, 80])
    top = ok & (v >= q80)
    bot = ok & (v <= q20)
    if top.sum() == 0 or bot.sum() == 0:
        return float("nan")
    return float(np.nanmean(phi[top]) - np.nanmean(phi[bot]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phi", required=True)
    ap.add_argument("--out", default="outputs/tables.json")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()

    z = np.load(a.phi, allow_pickle=True)
    phi, names = z["phi"], [str(n) for n in z["names"]]
    cyc, Xraw = z["cyc"].astype(str), z["Xraw"]
    ma = np.abs(phi).mean(0)
    order = np.argsort(-ma)

    rows = []
    for i, j in enumerate(order[:a.top]):
        v = Xraw[:, j]
        rows.append(dict(
            rank=i + 1, indicator=names[j],
            mean_abs_phi=round(float(ma[j]), 4),
            gini=round(gini(phi[:, j]), 3),
            coverage=round(float(np.isfinite(v).mean()), 4),
            swing=round(swing_of(v, phi[:, j]), 2)))

    cycles = [c for c in ["2015", "2018", "2022", "2025"] if c in set(cyc)]
    per_cycle = {}
    for c in cycles:
        m = cyc == c
        ma_c = np.abs(phi[m]).mean(0)
        per_cycle[c] = {names[j]: dict(
            mean_abs_phi=round(float(ma_c[j]), 4),
            swing=round(swing_of(Xraw[m, j], phi[m, j]), 3)) for j in order[:a.top]}

    res = dict(n=int(phi.shape[0]), cycles=cycles,
               table_global=rows,
               table_groups=group_shares(names, ma),
               table_cycle=per_cycle)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("top-5 by mean|phi|:")
    for r in rows[:5]:
        print("  %-28s %.3f  G=%.2f  cov=%.2f  swing=%+.2f"
              % (r["indicator"], r["mean_abs_phi"], r["gini"], r["coverage"], r["swing"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
