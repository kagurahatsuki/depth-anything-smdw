from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.detector_calibration import (
    CalibratedFailureDetector,
    select_threshold_with_recall,
    stabilize_threshold_between_scores,
    train_weighted_logistic_detector,
)
from depth_assignment.failure_detector import average_precision


def test_weighted_logistic_detector_round_trip(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "feature_a": [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0],
            "feature_b": [0.0, 0.2, 0.1, 0.9, 0.8, 1.0],
        }
    )
    labels = np.array([False, False, False, True, True, True])
    model = train_weighted_logistic_detector(frame, labels, l2=0.01)
    scores = model.predict_proba(frame)
    assert scores[labels].mean() > scores[~labels].mean()

    path = tmp_path / "detector.json"
    model.with_threshold(0.4).save(path)
    loaded = CalibratedFailureDetector.load(path)
    np.testing.assert_allclose(loaded.predict_proba(frame), scores)
    assert loaded.threshold == 0.4


def test_threshold_selection_respects_recall_target() -> None:
    labels = np.array([True, True, False, False])
    scores = np.array([0.9, 0.6, 0.7, 0.1])
    threshold, metrics = select_threshold_with_recall(labels, scores, target_recall=1.0)
    assert threshold <= 0.6
    assert metrics["recall"] == 1.0


def test_stabilize_threshold_uses_adjacent_score_midpoint() -> None:
    scores = np.array([0.1, 0.4, 0.8])
    stabilized = stabilize_threshold_between_scores(scores, 0.4)
    assert stabilized == 0.25
    np.testing.assert_array_equal(scores >= stabilized, scores >= 0.4)


def test_average_precision_is_one_for_perfect_ranking() -> None:
    labels = np.array([False, True, False, True])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    assert average_precision(labels, scores) == 1.0
