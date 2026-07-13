from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from depth_assignment.failure_detector import binary_metrics


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    positive = values >= 0
    output = np.empty_like(values)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


@dataclass(frozen=True)
class CalibratedFailureDetector:
    feature_names: list[str]
    imputation: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    threshold: float = 0.5

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        missing = sorted(set(self.feature_names) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing detector features: {missing}")
        values = frame[self.feature_names].to_numpy(dtype=np.float64)
        invalid = ~np.isfinite(values)
        if invalid.any():
            values[invalid] = np.take(self.imputation, np.where(invalid)[1])
        return (values - self.mean) / self.scale

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        values = self.transform(frame)
        return sigmoid(values @ self.weights + self.bias)

    def with_threshold(self, threshold: float) -> CalibratedFailureDetector:
        return replace(self, threshold=float(threshold))

    def save(self, path: Path) -> None:
        payload = {
            "version": 2,
            "feature_names": self.feature_names,
            "imputation": self.imputation.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "threshold": self.threshold,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CalibratedFailureDetector:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != 2:
            raise ValueError(f"Unsupported detector model version: {payload.get('version')}")
        return cls(
            feature_names=list(payload["feature_names"]),
            imputation=np.asarray(payload["imputation"], dtype=np.float64),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            weights=np.asarray(payload["weights"], dtype=np.float64),
            bias=float(payload["bias"]),
            threshold=float(payload["threshold"]),
        )


def train_weighted_logistic_detector(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    l2: float = 0.1,
) -> CalibratedFailureDetector:
    feature_names = sorted(column for column in frame.columns if column.startswith("feature_"))
    if not feature_names:
        raise ValueError("No feature_ columns were provided")
    labels = np.asarray(labels, dtype=np.float64)
    if labels.shape != (len(frame),):
        raise ValueError("Labels must contain one value per feature row")
    positive_count = int(labels.sum())
    negative_count = int(len(labels) - positive_count)
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Detector training requires both positive and negative samples")

    raw = frame[feature_names].to_numpy(dtype=np.float64)
    imputation = np.nanmedian(np.where(np.isfinite(raw), raw, np.nan), axis=0)
    imputation = np.where(np.isfinite(imputation), imputation, 0.0)
    invalid = ~np.isfinite(raw)
    if invalid.any():
        raw[invalid] = np.take(imputation, np.where(invalid)[1])
    mean = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    values = (raw - mean) / scale

    sample_weights = np.where(
        labels > 0.5,
        len(labels) / (2.0 * positive_count),
        len(labels) / (2.0 * negative_count),
    )
    normalizer = float(sample_weights.sum())

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        weights = parameters[:-1]
        bias = parameters[-1]
        logits = values @ weights + bias
        losses = np.logaddexp(0.0, logits) - labels * logits
        loss = float(np.dot(sample_weights, losses) / normalizer + 0.5 * l2 * weights @ weights)
        errors = sample_weights * (sigmoid(logits) - labels) / normalizer
        gradient = np.concatenate([values.T @ errors + l2 * weights, [errors.sum()]])
        return loss, gradient

    initial = np.zeros(values.shape[1] + 1, dtype=np.float64)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(f"Detector optimization failed: {result.message}")

    return CalibratedFailureDetector(
        feature_names=feature_names,
        imputation=imputation,
        mean=mean,
        scale=scale,
        weights=result.x[:-1],
        bias=float(result.x[-1]),
    )


def select_threshold_with_recall(
    labels: np.ndarray,
    scores: np.ndarray,
    target_recall: float,
) -> tuple[float, dict[str, float]]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    candidates = np.unique(np.concatenate([[0.0], scores, [1.0]]))
    eligible: list[tuple[float, dict[str, float]]] = []
    for threshold in candidates:
        metrics = binary_metrics(labels, scores, float(threshold))
        if metrics["recall"] >= target_recall:
            eligible.append((float(threshold), metrics))
    if not eligible:
        eligible = [(float(threshold), binary_metrics(labels, scores, float(threshold))) for threshold in candidates]
    return max(
        eligible,
        key=lambda item: (item[1]["f1"], item[1]["precision"], item[0]),
    )


def stabilize_threshold_between_scores(
    scores: np.ndarray,
    threshold: float,
) -> float:
    values = np.asarray(scores, dtype=np.float64)
    values = np.unique(values[np.isfinite(values)])
    lower = values[values < threshold]
    upper = values[values >= threshold]
    if len(lower) == 0 or len(upper) == 0:
        return float(threshold)
    return float(lower[-1] + (upper[0] - lower[-1]) / 2.0)
