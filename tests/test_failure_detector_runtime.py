from __future__ import annotations

import numpy as np

from scripts.run_failure_detector_v3 import detector_reason, scene_feature_frame


def test_scene_feature_frame_uses_model_feature_names() -> None:
    frame = scene_feature_frame(np.array([0.25, -0.5]))
    assert frame.to_dict("records") == [
        {"feature_scene_000": 0.25, "feature_scene_001": -0.5}
    ]


def test_detector_reason_reports_active_failure_branches() -> None:
    assert detector_reason(False, True, False) == "none"
    assert detector_reason(True, True, True) == (
        "gamma_instability+transparent_scene_error"
    )
