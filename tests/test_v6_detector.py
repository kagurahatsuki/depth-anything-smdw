from __future__ import annotations

import numpy as np
import pandas as pd

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.v6_detector import V6FailureDetector


def detector(feature: str, weight: float, threshold: float = 0.5) -> CalibratedFailureDetector:
    return CalibratedFailureDetector(
        feature_names=[feature],
        imputation=np.array([0.0]),
        mean=np.array([0.0]),
        scale=np.array([1.0]),
        weights=np.array([weight]),
        bias=0.0,
        threshold=threshold,
    )


def v6() -> V6FailureDetector:
    return V6FailureDetector(
        ordinary=detector("feature_v2_signal", 5.0),
        transparent_scene=detector("feature_scene_signal", 5.0),
        v1_model_id="v1",
        v1_revision="v1-revision",
        v2_model_id="v2",
        v2_revision="v2-revision",
    )


def test_transparent_scene_routes_to_v2_without_ordinary_score() -> None:
    decision = v6().decide(
        pd.DataFrame([{"feature_scene_signal": 1.0}]),
        None,
        fallback_on_ordinary_failure=False,
    )

    assert decision.transparent_scene
    assert decision.selected_model == "v2"
    assert decision.ordinary_failure is None
    assert decision.reason == "transparent_scene_v2_route"


def test_ordinary_failure_can_warn_without_changing_depth_model() -> None:
    decision = v6().decide(
        pd.DataFrame([{"feature_scene_signal": -1.0}]),
        pd.DataFrame([{"feature_v2_signal": 1.0}]),
        fallback_on_ordinary_failure=False,
    )

    assert decision.ordinary_failure
    assert decision.selected_model == "v1"
    assert not decision.fallback_applied


def test_ordinary_failure_can_apply_v2_fallback() -> None:
    decision = v6().decide(
        pd.DataFrame([{"feature_scene_signal": -1.0}]),
        pd.DataFrame([{"feature_v2_signal": 1.0}]),
        fallback_on_ordinary_failure=True,
    )

    assert decision.selected_model == "v2"
    assert decision.fallback_applied
