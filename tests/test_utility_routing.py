from __future__ import annotations

import numpy as np
import pandas as pd

from depth_assignment.utility_routing import (
    nested_utility_routing,
    select_routing_biases,
)


def test_bias_selection_prefers_the_more_accurate_route() -> None:
    predicted = np.asarray([[0.9, 0.7], [0.7, 0.9], [0.8, 0.81]])
    actual = np.asarray([[0.9, 0.6], [0.6, 0.95], [0.7, 0.85]])
    biases, metrics, _ = select_routing_biases(
        predicted,
        actual,
        ("v1", "v2"),
        profile="mean_first",
        ordinal_threshold=0.8,
        bias_candidates=[np.zeros(2)],
    )
    assert np.array_equal(biases, np.zeros(2))
    assert metrics["mean_ordinal_accuracy"] > actual[:, 0].mean()


def test_nested_utility_routing_covers_each_group_once() -> None:
    rng = np.random.default_rng(17)
    rows = []
    for group in range(12):
        for sample in range(4):
            signal = rng.normal() + (group % 3) * 0.4
            v1 = np.clip(0.78 + 0.07 * signal, 0.4, 0.99)
            v2 = np.clip(0.82 - 0.06 * signal, 0.4, 0.99)
            rows.append(
                {
                    "sample_id": f"{group}-{sample}",
                    "strict_group_id": f"group-{group}",
                    "domain": "a" if group % 2 else "b",
                    "high_error": v1 < 0.8,
                    "feature_signal": signal,
                    "quality_v1": v1,
                    "quality_v2": v2,
                }
            )
    frame = pd.DataFrame(rows)
    evaluations = nested_utility_routing(
        frame,
        ["feature_signal"],
        {"v1": "quality_v1", "v2": "quality_v2"},
        family="ridge",
        profiles=("mean_first",),
        outer_splits=3,
        inner_splits=2,
        candidates=[{"alpha": 1.0}],
        bias_candidates=[np.asarray([0.0, value]) for value in (-0.02, 0.0, 0.02)],
    )
    evaluation = evaluations["mean_first"]
    assert len(evaluation.samples) == len(frame)
    assert evaluation.samples["sample_id"].nunique() == len(frame)
    for fold in evaluation.folds:
        test_groups = set(fold["test_groups"])
        observed = set(
            evaluation.samples.loc[
                evaluation.samples["outer_fold"] == fold["outer_fold"],
                "strict_group_id",
            ]
        )
        assert observed == test_groups
