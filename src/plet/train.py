"""Training loop for PLET (binary attainment at the 410-point cut-off).

Hyper-parameters follow the released checkpoint (``weights/plet_c256L6.json``):
``d_model=256``, ``layers=6``, ``heads=8``, ``dropout=0.2``, ``bins=12``,
batch 2048, AdamW with lr 1e-3 / wd 1e-4, 24 epochs, early stopping on
validation F1 with patience 7 (minimum 7 epochs).

The loop is written to run on CPU for small subsets and on GPU for the full
2.1M-row training split; nothing else changes with device.
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .model import build_plet


def _batch(X, C, U, y, idx, device):
    return (torch.from_numpy(X[idx]).to(device),
            torch.from_numpy(C[idx]).to(device),
            torch.from_numpy(U[idx]).to(device),
            torch.from_numpy(y[idx]).to(device))


@torch.no_grad()
def evaluate(model, X, C, U, y, bs=4096, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    logits, labels = [], []
    for i in range(0, len(X), bs):
        sl = slice(i, i + bs)
        o = model(torch.from_numpy(X[sl]).to(device),
                  torch.from_numpy(C[sl]).to(device),
                  torch.from_numpy(U[sl]).to(device))
        logits.append(o.float().cpu())
        labels.append(torch.from_numpy(y[sl]))
    logit = torch.cat(logits)
    yt = torch.cat(labels).numpy()
    p = torch.softmax(logit, -1)[:, 1].numpy()
    pred = logit.argmax(-1).numpy()
    acc = float((pred == yt).mean())
    f1 = float(f1_score(yt, pred, average="binary"))
    ce = float(nn.functional.cross_entropy(logit, torch.from_numpy(yt)))
    return dict(acc=acc, f1=f1, ce=ce), p


def train(X, C, U, y, Xv, Cv, Uv, yv, cfg=None, seed=0, device=None,
          log=print, ckpt_path=None):
    """Fit PLET and return ``(model, history)``.

    ``X*`` are encoded arrays; ``Xv`` is the validation split used for early
    stopping.  Validation F1 is computed at the arg-max threshold, which is how
    the reference checkpoint selected epoch 12.
    """
    cfg = dict(cfg or {})
    d_model = int(cfg.get("d_model", 256))
    layers = int(cfg.get("layers", 6))
    heads = int(cfg.get("heads", 8))
    dropout = float(cfg.get("dropout", 0.2))
    bins = int(cfg.get("bins", 12))
    bs = int(cfg.get("bs", 2048))
    lr = float(cfg.get("lr", 1e-3))
    wd = float(cfg.get("wd", 1e-4))
    epochs = int(cfg.get("epochs", 24))
    patience = int(cfg.get("patience", 7))
    min_epochs = int(cfg.get("min_epochs", 7))

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_feat = X.shape[1] // (bins + 2)
    n_uid = int(max(U.max(), Uv.max())) + 1
    n_cyc = int(max(C.max(), Cv.max())) + 1

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_plet(n_feat=n_feat, n_cyc=n_cyc, n_uid=n_uid, bins=bins,
                       d_model=d_model, layers=layers, heads=heads,
                       dropout=dropout, n_out=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss()

    rng = np.random.default_rng(seed)
    best = dict(f1=-1.0, ep=-1, state=None)
    hist = []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(X))
        t0, tot, nb = time.time(), 0.0, 0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb, cb, ub, yb = _batch(X, C, U, y, idx, device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(xb, cb, ub), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        met, _ = evaluate(model, Xv, Cv, Uv, yv, device=device)
        met.update(ep=ep, train_loss=tot / max(nb, 1), sec=round(time.time() - t0, 1))
        hist.append(met)
        log("ep %2d  ce %.4f  f1 %.4f  acc %.4f  (%.0fs)"
            % (ep, met["ce"], met["f1"], met["acc"], met["sec"]))
        if met["f1"] > best["f1"]:
            best = dict(f1=met["f1"], ep=ep,
                        state={k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()})
        elif ep + 1 >= min_epochs and ep - best["ep"] >= patience:
            log("early stop at epoch %d (best %.4f @ %d)" % (ep, best["f1"], best["ep"]))
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    if ckpt_path:
        torch.save(model.state_dict(), ckpt_path)
        with open(ckpt_path.replace(".pt", ".json"), "w") as f:
            json.dump(dict(cfg=cfg, hist=hist, best_f1=best["f1"],
                           best_ep=best["ep"],
                           nparam=sum(p.numel() for p in model.parameters())),
                      f, indent=1)
    return model, hist
