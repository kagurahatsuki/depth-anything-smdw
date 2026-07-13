from __future__ import annotations

import torch

from depth_assignment.token_features import token_statistics


def test_token_statistics_has_four_normalized_feature_groups() -> None:
    hidden = torch.arange(13 * 4, dtype=torch.float32).reshape(13, 4) + 1.0
    features = token_statistics(hidden, grid_height=3, grid_width=4)
    assert len(features) == 16
    assert all(value == value for value in features.values())
