from __future__ import annotations

import numpy as np

from depth_assignment.dual_detector import (
    combine_detector_scores,
    combine_routed_detector_scores,
)


def test_dual_detector_flags_either_branch_at_half() -> None:
    combined = combine_detector_scores(
        instability_scores=np.array([0.2, 0.8, 0.2]),
        instability_threshold=0.5,
        scene_scores=np.array([0.2, 0.2, 0.8]),
        scene_threshold=0.5,
    )
    np.testing.assert_array_equal(combined >= 0.5, [False, True, True])


def test_dual_detector_uses_calibrated_threshold_margins() -> None:
    combined = combine_detector_scores(
        instability_scores=np.array([0.4]),
        instability_threshold=0.3,
        scene_scores=np.array([0.8]),
        scene_threshold=0.9,
    )
    assert combined[0] >= 0.5


def test_routed_detector_requires_scene_and_transparent_error() -> None:
    combined = combine_routed_detector_scores(
        instability_scores=np.array([0.2, 0.2, 0.2, 0.8]),
        instability_threshold=0.5,
        scene_scores=np.array([0.8, 0.2, 0.8, 0.2]),
        scene_threshold=0.5,
        transparent_error_scores=np.array([0.8, 0.8, 0.2, 0.2]),
        transparent_error_threshold=0.5,
    )
    np.testing.assert_array_equal(combined >= 0.5, [True, False, False, True])
