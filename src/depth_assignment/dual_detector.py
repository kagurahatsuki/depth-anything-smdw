from __future__ import annotations

import numpy as np

from depth_assignment.detector_calibration import sigmoid


def logit(probability: np.ndarray | float) -> np.ndarray:
    values = np.asarray(probability, dtype=np.float64)
    values = np.clip(values, 1e-8, 1.0 - 1e-8)
    return np.log(values / (1.0 - values))


def combine_detector_scores(
    instability_scores: np.ndarray,
    instability_threshold: float,
    scene_scores: np.ndarray,
    scene_threshold: float,
) -> np.ndarray:
    instability_margin = logit(instability_scores) - logit(instability_threshold)
    scene_margin = logit(scene_scores) - logit(scene_threshold)
    return sigmoid(np.maximum(instability_margin, scene_margin))


def combine_routed_detector_scores(
    instability_scores: np.ndarray,
    instability_threshold: float,
    scene_scores: np.ndarray,
    scene_threshold: float,
    transparent_error_scores: np.ndarray,
    transparent_error_threshold: float,
) -> np.ndarray:
    instability_margin = logit(instability_scores) - logit(instability_threshold)
    scene_margin = logit(scene_scores) - logit(scene_threshold)
    transparent_error_margin = logit(transparent_error_scores) - logit(
        transparent_error_threshold
    )
    transparent_failure_margin = np.minimum(
        scene_margin, transparent_error_margin
    )
    return sigmoid(np.maximum(instability_margin, transparent_failure_margin))
