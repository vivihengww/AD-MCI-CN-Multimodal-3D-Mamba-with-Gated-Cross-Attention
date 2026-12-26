"""Explicit metric conventions; three-class F1 is support-weighted."""
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def classification_metrics(y, probabilities, n_classes):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(y), n_classes) or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1):
        raise ValueError("Expected valid normalized class probabilities")
    if not len(y) or np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("Invalid true labels")
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(n_classes))
    specificity = []
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i].sum() - tp
        tn = cm.sum() - tp - fp - fn
        specificity.append(float(tn / (tn + fp)) if tn + fp else None)
    avg = "macro" if n_classes == 3 else "binary"
    return dict(accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, average=avg, labels=np.arange(n_classes), zero_division=0)),
                sensitivity=float(recall_score(y, pred, average=avg, labels=np.arange(n_classes), zero_division=0)),
                specificity=float(np.mean(specificity)) if n_classes == 3 and all(v is not None for v in specificity) else specificity[1] if n_classes == 2 else None,
                f1=float(f1_score(y, pred, average="weighted" if n_classes == 3 else "binary", zero_division=0)),
                confusion_matrix=cm.tolist(), specificity_per_class=specificity,
                conventions="Three-class PR/SN/SP macro; F1 support-weighted. Binary positive class is index 1.")
