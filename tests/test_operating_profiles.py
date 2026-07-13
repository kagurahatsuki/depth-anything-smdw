from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.operating_profiles import (
    OperatingThresholds,
    apply_operating_profile,
    load_operating_profile,
)


def detector(threshold: float) -> CalibratedFailureDetector:
    return CalibratedFailureDetector(
        feature_names=["feature_x"],
        imputation=np.array([0.0]),
        mean=np.array([0.0]),
        scale=np.array([1.0]),
        weights=np.array([1.0]),
        bias=0.0,
        threshold=threshold,
    )


def test_load_and_apply_operating_profile(tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    path.write_text(
        json.dumps(
            {
                "version": 4,
                "profiles": {
                    "balanced": {
                        "thresholds": {
                            "instability": 0.6,
                            "scene": 0.7,
                            "transparent_error": 0.8,
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    thresholds = load_operating_profile(path, "balanced")
    assert thresholds == OperatingThresholds(0.6, 0.7, 0.8)
    instability, scene, transparent_error = apply_operating_profile(
        detector(0.1), detector(0.2), detector(0.3), thresholds
    )
    assert instability.threshold == 0.6
    assert scene.threshold == 0.7
    assert transparent_error.threshold == 0.8
