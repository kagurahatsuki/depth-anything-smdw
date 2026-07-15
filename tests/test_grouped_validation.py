from __future__ import annotations

import numpy as np
import pandas as pd

from depth_assignment.grouped_validation import (
    build_group_folds,
    grouped_oof_scores,
    nested_grouped_evaluation,
    select_threshold_with_group_recall,
)


def grouped_frame() -> pd.DataFrame:
    rows = []
    for group_index in range(6):
        for sample_index in range(4):
            high_error = sample_index >= 2
            rows.append(
                {
                    "sample_id": f"g{group_index}_s{sample_index}",
                    "strict_group_id": f"group_{group_index}",
                    "domain": "a" if group_index % 2 == 0 else "b",
                    "high_error": high_error,
                    "ordinal_accuracy": 0.5 if high_error else 0.95,
                    "feature_signal": float(high_error) + group_index * 0.01,
                }
            )
    return pd.DataFrame(rows)


def test_group_folds_cover_groups_once() -> None:
    frame = grouped_frame()
    folds = build_group_folds(frame, 3)
    flattened = [group for fold in folds for group in fold]
    assert sorted(flattened) == sorted(frame["strict_group_id"].unique())
    assert len(flattened) == len(set(flattened))


def test_nested_grouped_evaluation_never_splits_groups() -> None:
    frame = grouped_frame()
    evaluation = nested_grouped_evaluation(
        frame,
        ["feature_signal"],
        outer_splits=3,
        inner_splits=2,
        l2_values=(0.1, 1.0),
        target_recall=0.9,
    )
    assert len(evaluation.samples) == len(frame)
    assert evaluation.samples["sample_id"].is_unique
    assert evaluation.summary["combined"]["roc_auc"] > 0.9
    for _, group in evaluation.samples.groupby("strict_group_id"):
        assert group["outer_fold"].nunique() == 1
    np.testing.assert_array_less(
        evaluation.samples.loc[~evaluation.samples["high_error"], "risk_score"].mean(),
        evaluation.samples.loc[evaluation.samples["high_error"], "risk_score"].mean(),
    )


def test_group_recall_threshold_protects_each_eligible_group() -> None:
    labels = np.array([True, True, False, True, True, False])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    threshold, metrics = select_threshold_with_group_recall(
        labels,
        scores,
        groups,
        target_recall=0.75,
        min_group_recall=0.5,
    )
    assert threshold <= 0.6
    assert metrics["recall"] >= 0.75
    assert metrics["minimum_eligible_group_recall"] >= 0.5


def test_grouped_oof_scores_cover_each_sample() -> None:
    frame = grouped_frame()
    result = grouped_oof_scores(
        frame,
        ["feature_signal"],
        n_splits=3,
        l2=1.0,
    )

    assert result.scores.shape == (len(frame),)
    assert np.isfinite(result.scores).all()
    assert len(result.folds) == 3
    validation_groups = [
        group for fold in result.folds for group in fold["validation_groups"]
    ]
    assert sorted(validation_groups) == sorted(frame["strict_group_id"].unique())
