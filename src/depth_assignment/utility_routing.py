from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from depth_assignment.grouped_validation import build_group_folds


@dataclass(frozen=True)
class UtilityRoutingEvaluation:
    samples: pd.DataFrame
    summary: dict[str, object]
    folds: list[dict[str, object]]


def regressor_candidates(family: str) -> list[dict[str, object]]:
    if family in {"extra_trees", "random_forest"}:
        return [
            {
                "max_features": max_features,
                "min_samples_leaf": min_samples_leaf,
                "max_depth": max_depth,
            }
            for max_features, max_depth in ((0.5, None), (0.5, 12), (1.0, 12))
            for min_samples_leaf in (2, 5, 10)
        ]
    if family == "hist_gradient_boosting":
        return [
            {
                "learning_rate": learning_rate,
                "max_leaf_nodes": max_leaf_nodes,
                "l2_regularization": l2_regularization,
                "min_samples_leaf": min_samples_leaf,
            }
            for learning_rate, max_leaf_nodes in ((0.03, 7), (0.05, 15))
            for l2_regularization in (1.0, 10.0)
            for min_samples_leaf in (10, 20)
        ]
    if family == "ridge":
        return [{"alpha": alpha} for alpha in (0.1, 1.0, 10.0, 100.0)]
    raise ValueError(f"Unsupported utility regressor family: {family}")


def build_regressor(
    family: str,
    parameters: dict[str, object],
    *,
    random_state: int,
    n_estimators: int = 300,
) -> Pipeline:
    if family in {"extra_trees", "random_forest"}:
        estimator_type = (
            ExtraTreesRegressor if family == "extra_trees" else RandomForestRegressor
        )
        estimator = estimator_type(
            n_estimators=n_estimators,
            max_features=parameters["max_features"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_depth=parameters["max_depth"],
            random_state=random_state,
            n_jobs=1,
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", estimator)]
        )
    if family == "hist_gradient_boosting":
        base = HistGradientBoostingRegressor(
            learning_rate=float(parameters["learning_rate"]),
            max_iter=300,
            max_leaf_nodes=int(parameters["max_leaf_nodes"]),
            l2_regularization=float(parameters["l2_regularization"]),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            random_state=random_state,
            early_stopping=False,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", MultiOutputRegressor(base, n_jobs=1)),
            ]
        )
    if family == "ridge":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=float(parameters["alpha"]))),
            ]
        )
    raise ValueError(f"Unsupported utility regressor family: {family}")


def default_bias_candidates(model_count: int) -> list[np.ndarray]:
    if model_count < 2:
        raise ValueError("Utility routing requires at least two candidate models")
    alternatives = (-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04)
    return [
        np.asarray((0.0, *values), dtype=np.float64)
        for values in product(alternatives, repeat=model_count - 1)
    ]


def quality_summary(values: np.ndarray, ordinal_threshold: float) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "samples": float(len(values)),
        "mean_ordinal_accuracy": float(values.mean()),
        "median_ordinal_accuracy": float(np.median(values)),
        "high_error_samples": float(np.sum(values < ordinal_threshold)),
        "high_error_rate": float(np.mean(values < ordinal_threshold)),
    }


def routing_metrics(
    actual_qualities: np.ndarray,
    choices: np.ndarray,
    model_names: tuple[str, ...],
    ordinal_threshold: float,
) -> dict[str, object]:
    actual = np.asarray(actual_qualities, dtype=np.float64)
    selected_indices = np.asarray(choices, dtype=np.int64)
    selected = actual[np.arange(len(actual)), selected_indices]
    baseline = actual[:, 0]
    output: dict[str, object] = {
        **quality_summary(selected, ordinal_threshold),
        "mean_gain_vs_first_model": float(np.mean(selected - baseline)),
        "high_error_reduction_vs_first_model": float(
            np.sum(baseline < ordinal_threshold) - np.sum(selected < ordinal_threshold)
        ),
        "first_model_failures_recovered": float(
            np.sum((baseline < ordinal_threshold) & (selected >= ordinal_threshold))
        ),
        "new_failures_vs_first_model": float(
            np.sum((baseline >= ordinal_threshold) & (selected < ordinal_threshold))
        ),
        "switches_from_first_model": float(np.sum(selected_indices != 0)),
        "selection_counts": {
            name: float(np.sum(selected_indices == index))
            for index, name in enumerate(model_names)
        },
    }
    return output


def profile_key(metrics: dict[str, object], profile: str) -> tuple[float, ...]:
    mean_quality = float(metrics["mean_ordinal_accuracy"])
    high_errors = float(metrics["high_error_samples"])
    switches = float(metrics["switches_from_first_model"])
    if profile == "mean_first":
        return (mean_quality, -high_errors, -switches)
    if profile == "error_first":
        return (-high_errors, mean_quality, -switches)
    raise ValueError(f"Unsupported utility profile: {profile}")


def select_routing_biases(
    predicted_qualities: np.ndarray,
    actual_qualities: np.ndarray,
    model_names: tuple[str, ...],
    *,
    profile: str,
    ordinal_threshold: float,
    bias_candidates: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, object], tuple[float, ...]]:
    predicted = np.asarray(predicted_qualities, dtype=np.float64)
    actual = np.asarray(actual_qualities, dtype=np.float64)
    if predicted.shape != actual.shape:
        raise ValueError("Predicted and actual utility matrices must have matching shapes")
    candidates = bias_candidates or default_bias_candidates(predicted.shape[1])
    best = None
    for candidate_index, biases in enumerate(candidates):
        biases = np.asarray(biases, dtype=np.float64)
        if biases.shape != (predicted.shape[1],):
            raise ValueError("Routing bias width does not match the candidate model count")
        choices = np.argmax(predicted + biases, axis=1)
        metrics = routing_metrics(actual, choices, model_names, ordinal_threshold)
        key = (*profile_key(metrics, profile), -float(np.abs(biases).sum()), -candidate_index)
        if best is None or key > best[0]:
            best = (key, biases.copy(), metrics)
    if best is None:
        raise RuntimeError("No routing bias candidate was selected")
    return best[1], best[2], best[0]


def _evaluation_summary(
    samples: pd.DataFrame,
    model_names: tuple[str, ...],
    quality_columns: tuple[str, ...],
    ordinal_threshold: float,
) -> dict[str, object]:
    actual = samples.loc[:, quality_columns].to_numpy(dtype=np.float64)
    choices = samples["selected_model_index"].to_numpy(dtype=np.int64)
    baselines = {
        name: quality_summary(actual[:, index], ordinal_threshold)
        for index, name in enumerate(model_names)
    }
    oracle = quality_summary(actual.max(axis=1), ordinal_threshold)
    return {
        "selected": routing_metrics(actual, choices, model_names, ordinal_threshold),
        "baselines": baselines,
        "oracle": oracle,
        "per_outer_fold": {
            str(fold): routing_metrics(
                group.loc[:, quality_columns].to_numpy(dtype=np.float64),
                group["selected_model_index"].to_numpy(dtype=np.int64),
                model_names,
                ordinal_threshold,
            )
            for fold, group in samples.groupby("outer_fold", sort=True)
        },
    }


def nested_utility_routing(
    frame: pd.DataFrame,
    feature_names: list[str],
    quality_columns: dict[str, str],
    *,
    family: str,
    profiles: tuple[str, ...] = ("mean_first", "error_first"),
    outer_splits: int = 5,
    inner_splits: int = 4,
    ordinal_threshold: float = 0.8,
    candidates: list[dict[str, object]] | None = None,
    bias_candidates: list[np.ndarray] | None = None,
    group_column: str = "strict_group_id",
    random_state: int = 20260716,
    n_estimators: int = 300,
) -> dict[str, UtilityRoutingEvaluation]:
    missing = sorted((set(feature_names) | set(quality_columns.values())) - set(frame))
    if missing:
        raise ValueError(f"Missing utility routing columns: {missing}")
    model_names = tuple(quality_columns)
    quality_names = tuple(quality_columns.values())
    if len(model_names) < 2:
        raise ValueError("Utility routing requires at least two candidate models")
    working = frame.reset_index(drop=True).copy()
    if not np.isfinite(working[feature_names + list(quality_names)].to_numpy()).all():
        raise ValueError("Utility routing inputs contain non-finite values")
    parameter_candidates = candidates or regressor_candidates(family)
    outer_folds = build_group_folds(working, outer_splits, group_column=group_column)
    output_frames: dict[str, list[pd.DataFrame]] = {profile: [] for profile in profiles}
    fold_details: dict[str, list[dict[str, object]]] = {profile: [] for profile in profiles}

    for outer_index, test_groups in enumerate(outer_folds):
        test_mask = working[group_column].astype(str).isin(test_groups).to_numpy()
        outer_train = working.loc[~test_mask].reset_index(drop=True)
        outer_test = working.loc[test_mask].copy()
        train_actual = outer_train.loc[:, quality_names].to_numpy(dtype=np.float64)
        actual_inner_splits = min(inner_splits, outer_train[group_column].nunique())
        inner_folds = build_group_folds(
            outer_train,
            actual_inner_splits,
            group_column=group_column,
        )
        candidate_results = []
        for candidate_index, parameters in enumerate(parameter_candidates):
            inner_predictions = np.full_like(train_actual, np.nan, dtype=np.float64)
            for inner_index, validation_groups in enumerate(inner_folds):
                validation = (
                    outer_train[group_column]
                    .astype(str)
                    .isin(validation_groups)
                    .to_numpy()
                )
                estimator = build_regressor(
                    family,
                    parameters,
                    random_state=(
                        random_state + outer_index * 10_000 + candidate_index * 100 + inner_index
                    ),
                    n_estimators=n_estimators,
                )
                estimator.fit(
                    outer_train.loc[~validation, feature_names],
                    train_actual[~validation],
                )
                inner_predictions[validation] = estimator.predict(
                    outer_train.loc[validation, feature_names]
                )
            if not np.isfinite(inner_predictions).all():
                raise RuntimeError("Utility inner predictions do not cover every sample")
            inner_predictions = np.clip(inner_predictions, 0.0, 1.0)
            profile_results = {}
            for profile in profiles:
                biases, metrics, key = select_routing_biases(
                    inner_predictions,
                    train_actual,
                    model_names,
                    profile=profile,
                    ordinal_threshold=ordinal_threshold,
                    bias_candidates=bias_candidates,
                )
                profile_results[profile] = {
                    "biases": biases,
                    "metrics": metrics,
                    "key": key,
                }
            candidate_results.append(
                {"index": candidate_index, "parameters": parameters, "profiles": profile_results}
            )

        for profile in profiles:
            selected = max(
                candidate_results,
                key=lambda result: (*result["profiles"][profile]["key"], -result["index"]),
            )
            estimator = build_regressor(
                family,
                selected["parameters"],
                random_state=random_state + outer_index * 10_000 + selected["index"],
                n_estimators=n_estimators,
            )
            estimator.fit(outer_train[feature_names], train_actual)
            test_predictions = np.clip(estimator.predict(outer_test[feature_names]), 0.0, 1.0)
            biases = selected["profiles"][profile]["biases"]
            choices = np.argmax(test_predictions + biases, axis=1)
            routed = outer_test.copy()
            routed["outer_fold"] = outer_index
            routed["selected_model_index"] = choices
            routed["selected_model"] = [model_names[index] for index in choices]
            routed["selected_quality"] = routed.loc[:, quality_names].to_numpy()[
                np.arange(len(routed)), choices
            ]
            for index, name in enumerate(model_names):
                routed[f"predicted_quality_{name}"] = test_predictions[:, index]
                routed[f"routing_bias_{name}"] = float(biases[index])
            output_frames[profile].append(routed)
            fold_details[profile].append(
                {
                    "outer_fold": outer_index,
                    "test_groups": test_groups,
                    "selected_parameters": selected["parameters"],
                    "selected_biases": {
                        name: float(biases[index]) for index, name in enumerate(model_names)
                    },
                    "inner_routing_metrics": selected["profiles"][profile]["metrics"],
                    "candidate_results": [
                        {
                            "parameters": result["parameters"],
                            "biases": {
                                name: float(result["profiles"][profile]["biases"][index])
                                for index, name in enumerate(model_names)
                            },
                            "routing_metrics": result["profiles"][profile]["metrics"],
                        }
                        for result in candidate_results
                    ],
                }
            )

    evaluations = {}
    for profile in profiles:
        samples = pd.concat(output_frames[profile]).sort_index()
        if len(samples) != len(working) or samples["sample_id"].duplicated().any():
            raise RuntimeError("Utility outer predictions do not cover every sample once")
        summary = {
            "protocol": "nested_group_cross_validation",
            "family": family,
            "profile": profile,
            "feature_count": len(feature_names),
            "features": feature_names,
            "candidate_models": model_names,
            "quality_columns": quality_columns,
            "outer_splits": outer_splits,
            "inner_splits": inner_splits,
            "ordinal_threshold": ordinal_threshold,
            **_evaluation_summary(samples, model_names, quality_names, ordinal_threshold),
        }
        evaluations[profile] = UtilityRoutingEvaluation(
            samples=samples,
            summary=summary,
            folds=fold_details[profile],
        )
    return evaluations
