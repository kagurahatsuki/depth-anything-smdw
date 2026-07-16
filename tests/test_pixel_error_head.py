from __future__ import annotations

import numpy as np
import torch

from depth_assignment.pixel_error_head import (
    PixelErrorHead,
    auxiliary_feature_grid,
    masked_grid_average,
    masked_map_statistics,
    ordinal_error_map,
    project_hidden_states,
)


def test_masked_grid_average_ignores_invalid_values() -> None:
    values = np.array([[2.0, 100.0], [2.0, 2.0]], dtype=np.float32)
    valid = np.array([[True, False], [True, True]])
    pooled, pooled_valid = masked_grid_average(values, valid, (1, 1))
    assert pooled_valid.item()
    assert np.isclose(pooled.item(), 2.0)


def test_ordinal_error_map_separates_correct_and_reversed_order() -> None:
    depth = np.linspace(1.0, 10.0, 20 * 20, dtype=np.float32).reshape(20, 20)
    inverse = 1.0 / depth
    valid = np.ones_like(depth, dtype=bool)
    correct, correct_valid = ordinal_error_map(inverse, depth, valid, (10, 10), seed=7)
    reversed_map, reversed_valid = ordinal_error_map(-inverse, depth, valid, (10, 10), seed=7)
    assert correct_valid.all()
    assert reversed_valid.all()
    assert float(correct.mean()) == 0.0
    assert float(reversed_map.mean()) > 0.95


def test_project_hidden_states_is_deterministic_and_spatial() -> None:
    pixel_values = torch.zeros((1, 3, 28, 42))
    hidden_states = [
        torch.arange(7 * 8, dtype=torch.float32).reshape(1, 7, 8) + index
        for index in range(13)
    ]
    first = project_hidden_states(hidden_states, pixel_values, projection_dim=4)
    second = project_hidden_states(hidden_states, pixel_values, projection_dim=4)
    assert first.shape == (4, 4, 2, 3)
    assert torch.equal(first, second)


def test_auxiliary_grid_and_pixel_head_shapes() -> None:
    rgb = np.full((20, 30, 3), 127, dtype=np.uint8)
    prediction = np.linspace(0.0, 1.0, 20 * 30, dtype=np.float32).reshape(20, 30)
    auxiliary = auxiliary_feature_grid(rgb, prediction, (5, 6))
    assert auxiliary.shape == (8, 5, 6)
    model = PixelErrorHead(projected_channels=4, width=16, dropout=0.0)
    hidden = torch.zeros((2, 4, 4, 5, 6))
    logits = model(hidden, torch.from_numpy(np.stack([auxiliary, auxiliary])))
    valid = torch.ones_like(logits, dtype=torch.bool)
    risk = model.risk_logits(logits, valid)
    statistics = masked_map_statistics(torch.sigmoid(logits), valid)
    assert logits.shape == (2, 5, 6)
    assert risk.shape == (2,)
    assert statistics.shape == (2, 3)
