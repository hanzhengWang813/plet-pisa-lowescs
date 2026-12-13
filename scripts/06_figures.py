#!/usr/bin/env python
"""Reproduce Figure 3 (global ranking) and Figure 5 (cross-cycle swing).

Both inputs are the JSON produced by ``scripts/05_aggregate.py``.  Output is
written as PNG (and PDF if a vector version is wanted).

    python scripts/06_figures.py --tables outputs/tables_test.json --outdir outputs/fig
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fig_global(rows, out, top=15):
    rows = rows[:top]
    names = [r["indicator"].replace("sm_", "school mean ").replace("s_", "")
             .replace("c_", "").replace("_", " ").lower() for r in rows][::-1]
    val = [r["mean_abs_phi"] for r in rows][::-1]
    swing = [r["swing"] if r["swing"] is not None else 0.0 for r in rows][::-1]
    colors = ["#c0392b" if s < 0 else "#2c6fbb" for s in swing]
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.barh(names, val, color=colors, height=0.72)
    for i, (v, s) in enumerate(zip(val, swing)):
        ax.text(v + max(val) * 0.01, i, "%+.2f" % s, va="center", fontsize=7,
                color="#444")
    ax.set_xlabel("mean |phi| (log-odds)")
    ax.set_title("Top %d indicators by attribution strength" % top, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out)


def fig_cycle(table, out, items=None):
    cycles = table["cycles"] if "cycles" in table else sorted(
        next(iter(table["table_cycle"].values())).keys())
    per = table["table_cycle"]
    names = items or list(per[cycles[0]].keys())[:5][::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for n in names:
        xs, ys = [], []
        for c in cycles:
            v = per.get(c, {}).get(n)
            if v is None:
                continue
            xs.append(int(c))
            ys.append(v["swing"])
        ax.plot(xs, ys, marker="o", ms=4, label=n.replace("s_", "").replace("_", " "))
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks([int(c) for c in cycles])
    ax.set_ylabel("swing (log-odds)")
    ax.set_title("Within-cycle swing across four PISA cycles", fontsize=10)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--outdir", default="outputs/fig")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    t = json.load(open(a.tables))
    fig_global(t["table_global"], os.path.join(a.outdir, "fig3_global_ranking.png"))
    fig_cycle(t, os.path.join(a.outdir, "fig5_cross_cycle.png"))


if __name__ == "__main__":
    main()
