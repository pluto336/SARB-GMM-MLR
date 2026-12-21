import numpy as np
from sklearn.metrics import average_precision_score


def compute_metrics(probs, targets, threshold=0.5):
    """Compute mAP and VOC-style OP/OR/OF1, CP/CR/CF1.

    probs, targets: [N, C] numpy arrays.
    """
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    n_classes = targets.shape[1]

    aps = []
    for c in range(n_classes):
        if targets[:, c].sum() == 0:
            continue
        aps.append(average_precision_score(targets[:, c], probs[:, c]))
    mAP = float(np.mean(aps))

    pred = (probs >= threshold).astype(np.int64)
    tp = (pred * targets).sum()
    fp = (pred * (1 - targets)).sum()
    fn = ((1 - pred) * targets).sum()
    OP = float(tp / max(tp + fp, 1))
    OR = float(tp / max(tp + fn, 1))
    OF1 = float(2 * OP * OR / max(OP + OR, 1e-12))

    cps, crs, cf1s = [], [], []
    for c in range(n_classes):
        t = targets[:, c]
        p = pred[:, c]
        ctp = float(((p == 1) & (t == 1)).sum())
        cfp = float(((p == 1) & (t == 0)).sum())
        cfn = float(((p == 0) & (t == 1)).sum())
        cp = ctp / max(ctp + cfp, 1.0)
        cr = ctp / max(ctp + cfn, 1.0)
        cf1 = 2 * cp * cr / max(cp + cr, 1e-12)
        cps.append(cp)
        crs.append(cr)
        cf1s.append(cf1)

    return {
        "mAP": round(mAP, 4),
        "OP": round(OP, 4),
        "OR": round(OR, 4),
        "OF1": round(OF1, 4),
        "CP": round(float(np.mean(cps)), 4),
        "CR": round(float(np.mean(crs)), 4),
        "CF1": round(float(np.mean(cf1s)), 4),
        "per_class_AP": [round(float(a), 4) for a in aps],
    }
