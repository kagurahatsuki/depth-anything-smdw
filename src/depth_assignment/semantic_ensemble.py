from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from depth_assignment.detector_calibration import sigmoid
from depth_assignment.dual_detector import logit


@dataclass(frozen=True)
class StandardizedLogitBlend:
    first_weight: float
    first_mean: float
    first_scale: float
    second_mean: float
    second_scale: float

    def predict(
        self,
        first_probabilities: np.ndarray,
        second_probabilities: np.ndarray,
    ) -> np.ndarray:
        first = (logit(first_probabilities) - self.first_mean) / max(
            self.first_scale, 1e-8
        )
        second = (logit(second_probabilities) - self.second_mean) / max(
            self.second_scale, 1e-8
        )
        return sigmoid(self.first_weight * first + (1.0 - self.first_weight) * second)

    def to_dict(self) -> dict[str, float]:
        return {
            "first_weight": self.first_weight,
            "first_mean": self.first_mean,
            "first_scale": self.first_scale,
            "second_mean": self.second_mean,
            "second_scale": self.second_scale,
        }

    @classmethod
    def from_dict(cls, values: dict[str, float]) -> StandardizedLogitBlend:
        return cls(**{key: float(value) for key, value in values.items()})


def fit_logit_blend_normalization(
    first_probabilities: np.ndarray,
    second_probabilities: np.ndarray,
    first_weight: float,
) -> StandardizedLogitBlend:
    first = logit(first_probabilities)
    second = logit(second_probabilities)
    return StandardizedLogitBlend(
        first_weight=float(first_weight),
        first_mean=float(first.mean()),
        first_scale=float(first.std()),
        second_mean=float(second.mean()),
        second_scale=float(second.std()),
    )
