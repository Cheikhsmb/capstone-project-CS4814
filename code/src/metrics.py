"""Segmentation and classification metrics."""
import numpy as np
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import f1_score, accuracy_score

DIAG = float(np.hypot(40, 24))   # worst possible distance inside a 40x24 image


def dice(p, g):
    """Dice = 2TP / (2TP + FP + FN). Both empty counts as a perfect 1."""
    tp = np.logical_and(p, g).sum(); s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2 * tp / s


def iou(p, g):
    """IoU = TP / (TP + FP + FN). Both empty counts as a perfect 1."""
    inter = np.logical_and(p, g).sum(); union = np.logical_or(p, g).sum()
    return 1.0 if union == 0 else inter / union


def hausdorff(p, g):
    """Symmetric Hausdorff distance in pixels between the two masks' pixel sets.
    Both empty -> 0. Exactly one empty -> the image diagonal (worst case)."""
    a, b = np.argwhere(p), np.argwhere(g)
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if len(a) == 0 or len(b) == 0:
        return DIAG
    return max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0])


def seg_scores(preds, gts):
    d = [dice(p, g) for p, g in zip(preds, gts)]
    j = [iou(p, g) for p, g in zip(preds, gts)]
    h = [hausdorff(p, g) for p, g in zip(preds, gts)]
    return {"dice": float(np.mean(d)), "iou": float(np.mean(j)), "hausdorff": float(np.mean(h))}


def cls_scores(y, yhat, n_classes=12):
    return {"accuracy": float(accuracy_score(y, yhat)),
            "macro_f1": float(f1_score(y, yhat, average="macro", labels=range(n_classes), zero_division=0)),
            "per_class_f1": f1_score(y, yhat, average=None, labels=range(n_classes), zero_division=0).tolist()}
