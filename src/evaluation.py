"""Metrics and alert-threshold selection."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from .config import RECALL_TARGET

THRESHOLD_GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)


def classification_metrics(y_true, prob, threshold=0.5):
    """Precision, recall, F1, ROC-AUC, PR-AUC and the confusion counts at one threshold."""
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"threshold": round(float(threshold), 3),
            "precision": precision_score(y_true, pred, zero_division=0), "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0), "roc_auc": roc_auc_score(y_true, prob),
            "pr_auc": average_precision_score(y_true, prob), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def select_threshold(y_true, prob, recall_target=RECALL_TARGET, grid=THRESHOLD_GRID):
    """Highest-F1 threshold among those reaching the recall target (ties: higher precision).
    If no threshold reaches the target, return the one with the highest recall. Returns (threshold, target_met, sweep)."""
    y = np.asarray(y_true).astype(bool)
    prob = np.asarray(prob)
    rows = []
    for th in grid:
        pred = prob >= th
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / y.sum()
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": th, "precision": precision, "recall": recall, "f1": f1})
    sweep = pd.DataFrame(rows)
    ok = sweep[sweep["recall"] >= recall_target]
    if len(ok):
        best, met = ok.sort_values(["f1", "precision"], ascending=False).iloc[0], True
    else:
        best, met = sweep.sort_values(["recall", "f1"], ascending=False).iloc[0], False
    return float(best["threshold"]), met, sweep


def best_f1(y, p):
    """Best F1 over all thresholds (threshold-free comparison of probability scores)."""
    pr, rc, _ = precision_recall_curve(y, p)
    return float(np.max(2 * pr * rc / (pr + rc + 1e-12)))


def nasa_score(y_true, y_pred):
    """Asymmetric C-MAPSS score: late predictions (overestimated RUL) are penalised more than early ones."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
