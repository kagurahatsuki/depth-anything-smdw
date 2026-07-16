from __future__ import annotations

import numpy as np
import pandas as pd

from depth_assignment.nonlinear_validation import nested_nonlinear_evaluation


def nonlinear_frame() -> pd.DataFrame:
    rows = []
    for group_index in range(6):
        for sample_index in range(8):
            first = sample_index / 7.0
            second = float((sample_index + group_index) % 3) / 2.0
            high_error = (first > 0.55) != (second > 0.55)
            rows.append(
                {
                    "sample_id": f"g{group_index}_s{sample_index}",
                    "strict_group_id": f"group_{group_index}",
                    "domain": "test",
                    "high_error": high_error,
                    "ordinal_accuracy": 0.6 if high_error else 0.95,
                    "feature_first": first,
                    "feature_second": second,
                }
            )
    return pd.DataFrame(rows)


def test_nested_nonlinear_evaluation_preserves_groups() -> None:
    frame = nonlinear_frame()
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second"],
        family="extra_trees",
        outer_splits=3,
        inner_splits=2,
        candidates=[
            {"max_features": 1.0, "min_samples_leaf": 1, "max_depth": None}
        ],
    )

    assert len(evaluation.samples) == len(frame)
    assert evaluation.samples["sample_id"].is_unique
    assert np.isfinite(evaluation.samples["risk_score"]).all()
    for _, group in evaluation.samples.groupby("strict_group_id"):
        assert group["outer_fold"].nunique() == 1
