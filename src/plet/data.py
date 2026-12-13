"""Dataset assembly for training (parquet -> encoded arrays).

The released checkpoint was trained on the low-ESCS subset of four PISA cycles
(2015, 2018, 2022, 2025), split by school into train / validation / test with a
fixed seed.  ``load_split`` consumes that parquet: one row per student, the 163
indicator columns, ``y_scie`` (plausible-value science score), ``k_CYC``,
``k_CNT`` and a ``split`` column.

If the cut-points have already been fitted (``ple_cutpoints.npz``), pass ``fit``
to reuse them; otherwise they are fitted on the training rows only.
"""
import numpy as np
import pandas as pd

from .encoding import BINS, Encoder, fit_table, apply_table


def load_frame(path, cols=None, evcols=None):
    df = pd.read_parquet(path)
    if cols is None or evcols is None:
        raise ValueError("cols/evcols are required (see weights/ple_cutpoints.npz)")
    return df


def make_encoder(df, cols, evcols, bins=BINS, fit_rows=None):
    """Fit PLE cut-points on ``fit_rows`` (boolean mask) and return an Encoder."""
    Xv = df[cols].to_numpy(np.float32)
    Ev = df[evcols].to_numpy(np.float32)
    m = np.ones(len(df), bool) if fit_rows is None else np.asarray(fit_rows)
    ev_v, cn_v = fit_table(Xv[m], bins)
    ev_e, cn_e = fit_table(Ev[m], bins)
    cycs = sorted(df["k_CYC"].astype(str).unique().tolist())
    uid = (df["k_CYC"].astype(str) + "_" + df["k_CNT"].astype(str))
    return Encoder(cols, evcols, ev_v, cn_v, ev_e, cn_e, cycs, sorted(uid.unique()), bins)


def arrays(df, enc):
    """Return ``X, C, U, y, split`` for a frame using an existing encoder."""
    X, C, U = enc.encode(df)
    y = (df["y_scie"].to_numpy(np.float32) >= 410.0).astype(np.int64)
    split = (df["split"].astype(str).to_numpy()
             if "split" in df.columns else np.array([""] * len(df)))
    return X, C, U, y, split


def class_weights(y):
    """Balanced class weights, matching the inverse-frequency setting used in
    training (the two classes are close to 50/50, so the effect is small)."""
    w = np.ones(2, np.float32)
    for k in (0, 1):
        n = float((y == k).sum())
        if n:
            w[k] = len(y) / (2.0 * n)
    return w
