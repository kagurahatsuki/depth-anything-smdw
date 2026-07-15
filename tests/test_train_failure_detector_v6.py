from __future__ import annotations

import pandas as pd
import numpy as np

from depth_assignment.detector_calibration import CalibratedFailureDetector
from scripts.train_failure_detector_v6 import (
    depth_quality_comparison,
    scene_route_audit,
)


def test_depth_quality_comparison_counts_recovered_failures() -> None:
    v1 = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c"],
            "dataset": ["cleargrasp"] * 3,
            "ordinal_accuracy": [0.6, 0.9, 0.7],
        }
    )
    v2 = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c"],
            "ordinal_accuracy": [0.9, 0.7, 0.75],
        }
    )

    summary = depth_quality_comparison(v1, v2, 0.8)["cleargrasp"]
    assert summary["v1_high_error_samples"] == 2
    assert summary["v2_high_error_samples"] == 2
    assert summary["v1_failures_recovered_by_v2"] == 1
    assert summary["new_v2_failures"] == 1


def test_scene_route_audit_reports_both_classes() -> None:
    frame = pd.DataFrame(
        {
            "dataset": ["cleargrasp", "diode"],
            "feature_scene_signal": [1.0, -1.0],
        }
    )
    model = CalibratedFailureDetector(
        feature_names=["feature_scene_signal"],
        imputation=np.array([0.0]),
        mean=np.array([0.0]),
        scale=np.array([1.0]),
        weights=np.array([5.0]),
        bias=0.0,
        threshold=0.5,
    )

    audit = scene_route_audit(frame, model)
    assert audit["metrics"]["true_positive"] == 1
    assert audit["metrics"]["true_negative"] == 1
