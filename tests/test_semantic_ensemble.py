from __future__ import annotations

import numpy as np

from depth_assignment.semantic_ensemble import (
    StandardizedLogitBlend,
    fit_logit_blend_normalization,
)


def test_standardized_logit_blend_round_trip_and_prediction() -> None:
    blend = fit_logit_blend_normalization(
        np.array([0.2, 0.5, 0.8]),
        np.array([0.1, 0.5, 0.9]),
        first_weight=0.25,
    )
    restored = StandardizedLogitBlend.from_dict(blend.to_dict())
    scores = restored.predict(np.array([0.2, 0.8]), np.array([0.8, 0.2]))
    assert scores.shape == (2,)
    assert np.all((scores > 0.0) & (scores < 1.0))
