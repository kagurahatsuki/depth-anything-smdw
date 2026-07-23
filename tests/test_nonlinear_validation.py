from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from depth_assignment.nonlinear_validation import (
    nested_nonlinear_evaluation,
    select_operating_threshold,
)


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
        selection_objective="fpr_at_target_recall",
    )

    assert len(evaluation.samples) == len(frame)
    assert evaluation.samples["sample_id"].is_unique
    assert np.isfinite(evaluation.samples["risk_score"]).all()
    assert evaluation.summary["selection_objective"] == "fpr_at_target_recall"
    for _, group in evaluation.samples.groupby("strict_group_id"):
        assert group["outer_fold"].nunique() == 1


def test_severity_regression_produces_finite_risk_scores() -> None:
    frame = nonlinear_frame()
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second"],
        family="severity_extra_trees",
        outer_splits=3,
        inner_splits=2,
        candidates=[
            {
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "max_depth": 4,
                "n_estimators": 10,
            }
        ],
    )
    assert np.isfinite(evaluation.samples["risk_score"]).all()
    assert evaluation.summary["prediction_target"] == "continuous_error_severity"


def test_scene_pca_is_fitted_inside_grouped_evaluation() -> None:
    frame = nonlinear_frame()
    frame["feature_scene_000"] = np.linspace(-1.0, 1.0, len(frame))
    frame["feature_scene_001"] = np.sin(np.arange(len(frame)))
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second", "feature_scene_000", "feature_scene_001"],
        family="scene_pca_extra_trees",
        outer_splits=3,
        inner_splits=2,
        candidates=[
            {
                "pca_components": 2,
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "max_depth": 4,
                "n_estimators": 10,
            }
        ],
    )
    assert len(evaluation.samples) == len(frame)
    assert evaluation.summary["feature_count"] == 4


def test_scene_selector_is_fitted_inside_grouped_evaluation() -> None:
    frame = nonlinear_frame()
    frame["feature_scene_000"] = np.linspace(-1.0, 1.0, len(frame))
    frame["feature_scene_001"] = np.sin(np.arange(len(frame)))
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second", "feature_scene_000", "feature_scene_001"],
        family="scene_select_extra_trees",
        outer_splits=3,
        inner_splits=2,
        candidates=[
            {
                "selected_features": 2,
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "max_depth": 4,
                "n_estimators": 10,
            }
        ],
    )
    assert len(evaluation.samples) == len(frame)
    assert evaluation.summary["family"] == "scene_select_extra_trees"


def test_scene_selector_supports_group_bagged_extra_trees() -> None:
    frame = nonlinear_frame()
    frame["feature_scene_000"] = np.linspace(-1.0, 1.0, len(frame))
    frame["feature_scene_001"] = np.sin(np.arange(len(frame)))
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second", "feature_scene_000", "feature_scene_001"],
        family="scene_select_group_bagged_extra_trees",
        outer_splits=3,
        inner_splits=2,
        candidates=[
            {
                "selected_features": 2,
                "n_bags": 3,
                "n_estimators": 5,
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "max_depth": 4,
            }
        ],
    )
    assert np.isfinite(evaluation.samples["risk_score"]).all()
    assert evaluation.summary["family"] == "scene_select_group_bagged_extra_trees"


def test_scene_hybrid_combines_pca_and_supervised_selection() -> None:
    frame = nonlinear_frame()
    frame["feature_scene_000"] = np.linspace(-1.0, 1.0, len(frame))
    frame["feature_scene_001"] = np.sin(np.arange(len(frame)))
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second", "feature_scene_000", "feature_scene_001"],
        family="scene_hybrid_extra_trees",
        outer_splits=3,
        inner_splits=2,
        candidates=[
            {
                "pca_components": 1,
                "selected_features": 1,
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "max_depth": 4,
                "n_estimators": 10,
            }
        ],
    )
    assert np.isfinite(evaluation.samples["risk_score"]).all()
    assert evaluation.summary["family"] == "scene_hybrid_extra_trees"


def test_scene_blend_fits_both_heads_inside_grouped_evaluation() -> None:
    frame = nonlinear_frame()
    frame["feature_scene_000"] = np.linspace(-1.0, 1.0, len(frame))
    frame["feature_scene_001"] = np.sin(np.arange(len(frame)))
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second", "feature_scene_000", "feature_scene_001"],
        family="scene_pca_hybrid_blend",
        outer_splits=3,
        inner_splits=2,
        candidates=[
            {
                "pca_components": 1,
                "selected_features": 1,
                "hybrid_weight": 0.5,
                "n_estimators": 5,
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "max_depth": 4,
            }
        ],
    )
    assert np.isfinite(evaluation.samples["risk_score"]).all()
    assert evaluation.summary["family"] == "scene_pca_hybrid_blend"


def test_positive_quantile_threshold_is_recorded() -> None:
    frame = nonlinear_frame()
    evaluation = nested_nonlinear_evaluation(
        frame,
        ["feature_first", "feature_second"],
        family="extra_trees",
        outer_splits=3,
        inner_splits=2,
        threshold_strategy="positive_quantile_interpolation",
        candidates=[
            {
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "max_depth": 4,
                "n_estimators": 10,
            }
        ],
    )
    assert evaluation.summary["threshold_strategy"] == "positive_quantile_interpolation"


def test_positive_quantile_threshold_interpolates_positive_scores() -> None:
    labels = np.array([True, True, True, True, False, False])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.15, 0.25])

    threshold, selection, operating = select_operating_threshold(
        labels,
        scores,
        np.array(["a", "b", "c", "d", "e", "f"]),
        target_recall=0.75,
        min_group_recall=None,
        threshold_strategy="positive_quantile_interpolation",
    )

    assert threshold == pytest.approx(0.175)
    assert selection == operating
    assert operating["recall"] == pytest.approx(0.75)
    assert operating["false_positive_rate"] == pytest.approx(0.5)
