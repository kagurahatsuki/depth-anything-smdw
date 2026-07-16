from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from depth_assignment.nonlinear_validation import normalize_scores, raw_estimator_scores


@dataclass(frozen=True)
class NonlinearFailureDetector:
    feature_names: tuple[str, ...]
    estimator: Pipeline
    score_mean: float
    score_scale: float
    threshold: float
    metadata: dict[str, object]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        missing = sorted(set(self.feature_names) - set(frame))
        if missing:
            raise ValueError(f"Missing nonlinear detector features: {missing}")
        raw = raw_estimator_scores(self.estimator, frame.loc[:, self.feature_names])
        scores, _, _ = normalize_scores(raw, self.score_mean, self.score_scale)
        return scores

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(frame) >= self.threshold

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "feature_names": self.feature_names,
            "estimator": self.estimator,
            "score_mean": self.score_mean,
            "score_scale": self.score_scale,
            "threshold": self.threshold,
            "metadata": self.metadata,
        }
        joblib.dump(payload, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> NonlinearFailureDetector:
        payload = joblib.load(path)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported nonlinear detector artifact format")
        return cls(
            feature_names=tuple(payload["feature_names"]),
            estimator=payload["estimator"],
            score_mean=float(payload["score_mean"]),
            score_scale=float(payload["score_scale"]),
            threshold=float(payload["threshold"]),
            metadata=dict(payload["metadata"]),
        )
