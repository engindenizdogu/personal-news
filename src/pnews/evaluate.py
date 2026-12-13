"""Metrics for the binary task (more_like_this vs. rest) and the decision threshold.

Scores are probabilities (or any score where higher means more likely more_like_this). The
threshold is tuned on validation for F1 and then applied unchanged to test.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, cohen_kappa_score, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximizes F1 on (y, scores); ties go to the higher threshold (fewer
    positives). 0.5 if there are no positives."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]  # the last point has no threshold
    f1 = np.where(p + r > 0, 2 * p * r / np.where(p + r > 0, p + r, 1), 0.0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def binary_metrics(y: np.ndarray, scores: np.ndarray, threshold: float | None, pred: np.ndarray | None = None) -> dict:
    """F1, precision and recall for the positive class, PR-AUC, ROC-AUC, accuracy, Cohen's κ.
    Predictions are scores >= threshold, or `pred` when given (hard labels, e.g. the persona's)."""
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int) if pred is None else np.asarray(pred).astype(int)
    both = 0 < y.sum() < len(y)
    return {
        "n": int(len(y)), "positives": int(y.sum()), "predicted_positives": int(pred.sum()),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)) if y.sum() else math.nan,
        "roc_auc": float(roc_auc_score(y, scores)) if both else math.nan,
        "accuracy": float(accuracy_score(y, pred)),
        "kappa": float(cohen_kappa_score(y, pred)) if both or pred.any() else 0.0,
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value); NaNs ignored."""
    v = [x for x in values if not math.isnan(x)]
    if not v:
        return math.nan, math.nan
    return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
