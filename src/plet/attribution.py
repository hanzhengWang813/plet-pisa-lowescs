"""Attribution on the PLE-expanded input.

The model sees ``163 * 14`` columns, but the 14 columns belonging to one
indicator form a partition of unity (two adjacent slots for an observed value,
one slot for a missing value).  Attribution therefore has to be done at the
level of *feature blocks* and summed inside each block.

Two estimators are provided:

``shapley_perm``
    Permutation-sampled Shapley values.  A path opens one feature block at a
    time, starting from a reference row (a real peer from the validation split)
    and ending at the explained row.  Every intermediate state is a convex
    combination of two valid PLE encodings, so it stays on the encoding grid —
    unlike straight-line gradient paths, which leave the grid and inflate the
    derivative.  Efficiency ``sum_j phi_j = z(x) - z(ref)`` holds exactly per
    row and is the built-in correctness check.

``integrated_gradients``
    Integrated gradients along the same straight line, block-summed.  Used as a
    robustness check on the sign of the attribution, not as the reported one.

Attributions are expressed in log-odds, ``z = o_1 - o_0``.
"""
import numpy as np
import torch


def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def zdiff(model, X, C, U, bs=1024):
    """log-odds ``o1 - o0`` for a batch of encoded rows."""
    dev = _device(model)
    out = []
    for i in range(0, len(X), bs):
        o = model(X[i:i + bs].to(dev), C[i:i + bs].to(dev), U[i:i + bs].to(dev))
        out.append((o[:, 1] - o[:, 0]).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def shapley_perm(model, X, C, U, ref, n_feat, perms=16, seed=0, bs=256,
                 width=None, verbose=True):
    """Permutation-sampled block Shapley values.

    Parameters
    ----------
    X, ref : np.ndarray (N, D)
        Encoded rows to explain and their peer reference rows, same shape.
    n_feat : int
        Number of feature blocks (163).
    width : int
        Columns per block (14 = bins + 2).  Inferred when omitted.

    Returns
    -------
    phi : np.ndarray (N, n_feat), in log-odds.
    """
    dev = _device(model)
    N, D = X.shape
    W = int(width or D // n_feat)
    assert D == n_feat * W, "input width %d != %d * %d" % (D, n_feat, W)
    rng = np.random.default_rng(seed)
    out = np.zeros((N, n_feat), np.float32)
    for i0 in range(0, N, bs):
        sl = slice(i0, min(i0 + bs, N))
        xb = torch.from_numpy(X[sl]).to(dev)
        bb = torch.from_numpy(ref[sl]).to(dev)
        cb = torch.from_numpy(C[sl]).to(dev)
        ub = torch.from_numpy(U[sl]).to(dev)
        zr = zdiff(model, bb, cb, ub, bs=len(bb))
        zx = zdiff(model, xb, cb, ub, bs=len(xb))
        acc = np.zeros((xb.shape[0], n_feat), np.float32)
        for _ in range(perms):
            order = rng.permutation(n_feat)
            cur = bb.clone()
            zc = zr.copy()
            for j in order:
                cur[:, j * W:(j + 1) * W] = xb[:, j * W:(j + 1) * W]
                zn = zdiff(model, cur, cb, ub, bs=len(cur))
                acc[:, j] += (zn - zc).astype(np.float32)
                zc = zn
        out[sl] = acc / perms
        if verbose:
            print("    rows %d/%d  (efficiency %.2e)"
                  % (min(i0 + bs, N), N,
                     np.abs(out[sl].sum(1) - (zx - zr)).max()), flush=True)
    return out


def integrated_gradients(model, X, C, U, base, steps=32, bs=64, n_feat=163):
    """Integrated gradients along the segment ``base -> X``, block-summed."""
    dev = _device(model)
    N, D = X.shape
    W = D // n_feat
    A = np.zeros((N, D), np.float32)
    for i in range(0, N, bs):
        xb = torch.from_numpy(X[i:i + bs]).to(dev)
        bb = torch.from_numpy(base[i:i + bs]).to(dev)
        cb, ub = torch.from_numpy(C[i:i + bs]).to(dev), torch.from_numpy(U[i:i + bs]).to(dev)
        gs = torch.zeros_like(xb)
        for k in range(steps):
            al = (k + 0.5) / steps
            xa = (bb + al * (xb - bb)).detach().requires_grad_(True)
            o = model(xa, cb, ub)
            g, = torch.autograd.grad((o[:, 1] - o[:, 0]).sum(), xa)
            gs += g
        A[i:i + bs] = ((xb - bb) * gs / steps).detach().cpu().numpy()
    return A.reshape(N, n_feat, W).sum(2)
