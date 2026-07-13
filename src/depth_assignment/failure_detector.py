from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from depth_assignment.metrics import prediction_consistency


def disagreement_risk(reference: np.ndarray, candidates: list[np.ndarray], seed: int) -> float:
    risks: list[float] = []
    for index, candidate in enumerate(candidates):
        consistency = prediction_consistency(reference, candidate, seed=seed + index)
        risks.append(
            1.0
            - consistency["consistency_spearman"]
            + consistency["consistency_nmae"]
        )
    return float(np.mean(risks))


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels, dtype=bool)
    predicted = np.asarray(scores) >= threshold
    true_positive = int(np.sum(predicted & labels))
    false_positive = int(np.sum(predicted & ~labels))
    false_negative = int(np.sum(~predicted & labels))
    true_negative = int(np.sum(~predicted & ~labels))

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    accuracy = (true_positive + true_negative) / max(labels.size, 1)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positive_count = int(labels.sum())
    negative_count = int((~labels).sum())
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - positive_count * (positive_count + 1) / 2) / (
        positive_count * negative_count
    )


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positive_count = int(labels.sum())
    if positive_count == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    sorted_labels = labels[order]
    cumulative_positive = np.cumsum(sorted_labels)
    ranks = np.arange(1, len(labels) + 1)
    precision = cumulative_positive / ranks
    return float(precision[sorted_labels].sum() / positive_count)


def select_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float]]:
    candidates = np.unique(np.asarray(scores, dtype=np.float64))
    best_threshold = float(candidates[0])
    best_metrics = binary_metrics(labels, scores, best_threshold)
    for threshold in candidates[1:]:
        metrics = binary_metrics(labels, scores, float(threshold))
        if metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics
