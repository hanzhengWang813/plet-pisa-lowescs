"""Piecewise linear encoding (PLE) of the 163 indicators.

Each indicator is cut into ``bins`` segments at quantiles of the training split.
A value that falls between cut-point ``k`` and ``k+1`` is linearly interpolated,
so it is represented by two non-zero entries in a ``bins + 1`` dimensional
vector.  A final extra slot flags missing values, which gives the model an
explicit "not administered / not answered" path instead of imputing a mean.

Two entry points:

``fit_ple`` / ``apply_ple``
    Fit cut-points on the training rows, then apply them anywhere.  This is the
    split used by the released checkpoint: the cut-points travel with the
    weights so that inference reproduces training inputs bit for bit.

``ple_encode``
    Convenience wrapper that fits and applies in one call, used during training.
"""
import numpy as np

BINS = 12
W = BINS + 2          # bins + 1 value slots, plus one missing slot


def fit_ple(x, bins=BINS):
    """Return ``(edges, cnt)`` for a single indicator.

    ``edges`` is padded to ``bins + 1`` entries; only the first ``cnt`` are
    meaningful.  ``cnt`` can be 0 (the whole column is missing) or 1 (the
    column is constant) — both are handled by :func:`apply_ple`.
    """
    x = np.asarray(x, np.float64)
    fin = np.isfinite(x)
    pad = np.full(bins + 1, np.nan)
    if not fin.any():
        return pad, 0
    e = np.quantile(x[fin], np.linspace(0.0, 1.0, bins + 1))
    e = np.unique(e)
    pad[:len(e)] = e
    return pad, int(len(e))


def apply_ple(x, edges, cnt, bins=BINS):
    """Encode one indicator into ``(n, bins + 2)``."""
    x = np.asarray(x, np.float64)
    n = len(x)
    out = np.zeros((n, bins + 2), np.float32)
    fin = np.isfinite(x)
    if cnt == 0:
        out[:, bins + 1] = 1.0
        return out
    e = np.asarray(edges)[:cnt]
    if cnt < 2:
        out[fin, 0] = 1.0
        out[~fin, bins + 1] = 1.0
        return out
    u = np.interp(x[fin], e, np.linspace(0.0, 1.0, len(e)))
    t = np.clip(u, 0.0, 1.0) * bins
    i0 = np.minimum(np.floor(t).astype(np.int64), bins - 1)
    fr = (t - i0).astype(np.float32)
    idx = np.where(fin)[0]
    out[idx, i0] = 1.0 - fr
    out[idx, i0 + 1] = fr
    out[~fin, bins + 1] = 1.0
    return out


def fit_table(X, bins=BINS):
    """Fit every column of ``X`` (n, F).  Returns ``(edges, cnt)``."""
    X = np.asarray(X)
    F = X.shape[1]
    edges = np.full((F, bins + 1), np.nan)
    cnt = np.zeros(F, np.int64)
    for j in range(F):
        edges[j], cnt[j] = fit_ple(X[:, j], bins)
    return edges, cnt


def apply_table(X, edges, cnt, bins=BINS):
    """Encode every column of ``X`` (n, F) into ``(n, F * (bins + 2))``."""
    X = np.asarray(X)
    F = X.shape[1]
    out = np.zeros((len(X), F * (bins + 2)), np.float32)
    for j in range(F):
        out[:, j * (bins + 2):(j + 1) * (bins + 2)] = apply_ple(
            X[:, j], edges[j], int(cnt[j]), bins)
    return out


def ple_encode(X, tr, bins=BINS):
    """Fit on the rows where ``tr`` is True, then encode all rows of ``X``."""
    edges, cnt = fit_table(np.asarray(X)[tr], bins)
    return apply_table(X, edges, cnt, bins)


class Encoder:
    """Bundle of cut-points + column order, loaded from ``fit_params.npz``."""

    def __init__(self, cols, evcols, edges_v, cnt_v, edges_e, cnt_e,
                 cycs, ukeys, bins=BINS):
        self.cols = [str(c) for c in cols]
        self.evcols = [str(c) for c in evcols]
        self.edges_v, self.cnt_v = np.asarray(edges_v), np.asarray(cnt_v, np.int64)
        self.edges_e, self.cnt_e = np.asarray(edges_e), np.asarray(cnt_e, np.int64)
        self.cycs = [str(c) for c in cycs]
        self.ukeys = np.asarray([str(u) for u in ukeys])
        self.bins = int(bins)
        self.names = self.cols + self.evcols
        self.n_feat = len(self.names)

    @classmethod
    def from_npz(cls, path):
        z = np.load(path, allow_pickle=True)
        return cls(z["cols"], z["evcols"], z["edges_v"], z["cnt_v"],
                   z["edges_e"], z["cnt_e"], z["cycs"], z["ukeys"],
                   bins=int(z["ple_bins"]) if "ple_bins" in z.files else BINS)

    def encode(self, df):
        """DataFrame -> ``(X, C, U)``; X is ``(n, 163 * 14)`` float32."""
        Xv = df[self.cols].to_numpy(np.float32)
        Ev = df[self.evcols].to_numpy(np.float32)
        X = np.hstack([apply_table(Xv, self.edges_v, self.cnt_v, self.bins),
                       apply_table(Ev, self.edges_e, self.cnt_e, self.bins)])
        C = np.searchsorted(np.array(self.cycs),
                            df["k_CYC"].astype(str).to_numpy()).astype(np.int64)
        uid = (df["k_CYC"].astype(str).to_numpy() + "_"
               + df["k_CNT"].astype(str).to_numpy())
        U = np.searchsorted(self.ukeys, uid).astype(np.int64)
        return X.astype(np.float32), C, U
