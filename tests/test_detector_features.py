from __future__ import annotations

import numpy as np

from depth_assignment.detector_features import (
    extract_compact_detector_features,
    extract_detector_features,
)


def test_detector_features_are_finite_and_local_risk_is_visible() -> None:
    height, width = 48, 64
    x_coordinates = np.linspace(0.0, 1.0, width, dtype=np.float32)
    reference = np.tile(x_coordinates, (height, 1))
    rgb = np.repeat((reference[..., None] * 255).astype(np.uint8), 3, axis=2)
    stable = reference.copy()
    local_error = reference.copy()
    local_error[12:24, 20:36] += 0.5

    features, risk_map = extract_detector_features(
        rgb,
        reference,
        {"stable": stable, "local": local_error},
        seed=7,
    )
    assert features
    assert all(np.isfinite(value) for value in features.values())
    assert risk_map[12:24, 20:36].mean() > risk_map[:10, :10].mean()


def test_compact_features_match_extended_selected_values() -> None:
    height, width = 48, 64
    reference = np.tile(np.linspace(0.1, 1.0, width, dtype=np.float32), (height, 1))
    rgb = np.repeat((reference[..., None] * 200).astype(np.uint8), 3, axis=2)
    candidates = {
        "gamma": reference**1.1,
        "flip": reference + np.sin(reference * 5.0) * 0.01,
    }
    extended, _ = extract_detector_features(rgb, reference, candidates, seed=11)
    compact, _ = extract_compact_detector_features(reference, candidates, seed=11)
    for key, value in compact.items():
        np.testing.assert_allclose(value, extended[key], rtol=1e-5, atol=1e-6)
