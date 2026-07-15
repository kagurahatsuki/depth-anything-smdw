from __future__ import annotations

import numpy as np
import pytest

from depth_assignment.gradient_uncertainty import (
    contextual_gradient_features,
    gradient_map_statistics,
)


def test_gradient_map_statistics_are_finite() -> None:
    values = np.linspace(0.01, 2.0, 400, dtype=np.float32).reshape(20, 20)
    statistics = gradient_map_statistics(values)

    assert set(statistics) == {
        "log10_mean",
        "log10_p90",
        "log10_p99",
        "coefficient_variation",
        "p99_to_mean",
        "top05_mass",
        "spatial_entropy",
    }
    assert all(np.isfinite(value) for value in statistics.values())
    assert 0.0 <= statistics["spatial_entropy"] <= 1.0


def test_zero_gradient_map_is_rejected() -> None:
    with pytest.raises(ValueError, match="identically zero"):
        gradient_map_statistics(np.zeros((8, 8), dtype=np.float32))


def test_contextual_gradient_features_are_scale_invariant() -> None:
    y, x = np.mgrid[:24, :32]
    rgb = np.stack((x * 7, y * 9, (x + y) * 4), axis=-1).astype(np.uint8)
    depth = (x + y * 0.5).astype(np.float32)
    uncertainty = (1.0 + x / 10.0).astype(np.float32)

    first = contextual_gradient_features(rgb, depth, uncertainty)
    second = contextual_gradient_features(rgb, depth, uncertainty * 50.0)

    assert first.keys() == second.keys()
    assert np.allclose(list(first.values()), list(second.values()), atol=1e-5)
