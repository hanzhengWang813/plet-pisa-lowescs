"""Evaluation metrics used in the paper (classification + risk ranking)."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)


def classification(y, p, th=0.46):
    pred = (p >= th).astype(int)
    return dict(n=int(len(y)), threshold=float(th),
                acc=float((pred == y).mean()),
                err=int((pred != y).sum()),
                auc=float(roc_auc_score(y, p)),
                ap=float(average_precision_score(y, p)),
                pos=float(np.mean(y)),
                confusion=confusion_matrix(y, pred).tolist())


def screening(y, p, shares=(0.1, 0.2, 0.3, 0.4, 0.5)):
    """Precision (share of selected students who are non-attaining) and recall
    when students are ranked by predicted risk ``1 - p``."""
    risk = 1.0 - p
    order = np.argsort(-risk)
    ny = int((y == 0).sum())
    rows = []
    for s in shares:
        k = int(round(s * len(y)))
        sel = order[:k]
        hit = int((y[sel] == 0).sum())
        rows.append(dict(share=s, k=k, hit=hit,
                         precision=float(hit / k) if k else float("nan"),
                         recall=float(hit / ny) if ny else float("nan")))
    return rows


def by_group(y, p, keys, th=0.46, min_n=1):
    """Acc / AUC per level of ``keys`` (cycle, system, ...)."""
    rows = []
    for g in sorted(set(keys)):
        m = np.asarray(keys) == g
        if m.sum() < min_n:
            continue
        sub_p, sub_y = p[m], y[m]
        rows.append(dict(group=str(g), n=int(m.sum()),
                         acc=float(((sub_p >= th) == sub_y).mean()),
                         auc=(float(roc_auc_score(sub_y, sub_p))
                              if len(set(sub_y)) > 1 else float("nan")),
                         pos=float(sub_y.mean())))
    return rows
