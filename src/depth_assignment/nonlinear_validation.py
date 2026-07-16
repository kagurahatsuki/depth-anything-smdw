from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from depth_assignment.detector_calibration import select_threshold_with_recall, sigmoid
from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import (
    build_group_folds,
    classification_metrics,
    select_threshold_with_group_recall,
    summarize_scores,
)


@dataclass(frozen=True)
class NonlinearEvaluation:
    samples: pd.DataFrame
    summary: dict[str, object]
    folds: list[dict[str, object]]


def estimator_candidates(family: str) -> list[dict[str, object]]:
    if family == "rbf_svm":
        return [
            {"c": c_value, "gamma": gamma}
            for c_value in (0.1, 1.0, 10.0, 100.0)
            for gamma in ("scale", 0.003, 0.01, 0.03)
        ]
    if family == "extra_trees":
        return [
            {
                "max_features": max_features,
                "min_samples_leaf": min_samples_leaf,
                "max_depth": max_depth,
            }
            for max_features, max_depth in (("sqrt", None), (0.5, None), (0.5, 10))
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
            for learning_rate, max_leaf_nodes in ((0.03, 7), (0.05, 15), (0.08, 15))
            for l2_regularization in (1.0, 10.0)
            for min_samples_leaf in (10, 20)
        ]
    if family == "mlp":
        return [
            {"hidden_layer_sizes": hidden, "alpha": alpha}
            for hidden in ((32,), (64,), (64, 16))
            for alpha in (0.001, 0.01, 0.1)
        ]
    raise ValueError(f"Unsupported nonlinear family: {family}")


def build_estimator(
    family: str,
    parameters: dict[str, object],
    *,
    random_state: int,
) -> Pipeline:
    if family == "rbf_svm":
        estimator = SVC(
            C=float(parameters["c"]),
            gamma=parameters["gamma"],
            kernel="rbf",
            class_weight="balanced",
            probability=False,
            random_state=random_state,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
    if family == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=int(parameters.get("n_estimators", 400)),
            max_features=parameters["max_features"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_depth=parameters["max_depth"],
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", estimator)]
        )
    if family == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=float(parameters["learning_rate"]),
            max_iter=300,
            max_leaf_nodes=int(parameters["max_leaf_nodes"]),
            l2_regularization=float(parameters["l2_regularization"]),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            class_weight="balanced",
            random_state=random_state,
            early_stopping=False,
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", estimator)]
        )
    if family == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=parameters["hidden_layer_sizes"],
            alpha=float(parameters["alpha"]),
            solver="lbfgs",
            max_iter=600,
            random_state=random_state,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
    raise ValueError(f"Unsupported nonlinear family: {family}")


def raw_estimator_scores(estimator: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(frame), dtype=np.float64)
    probabilities = estimator.predict_proba(frame)
    return np.asarray(probabilities[:, 1], dtype=np.float64)


def normalize_scores(
    scores: np.ndarray,
    mean: float | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, float, float]:
    scores = np.asarray(scores, dtype=np.float64)
    resolved_mean = float(scores.mean()) if mean is None else float(mean)
    resolved_scale = float(scores.std()) if scale is None else float(scale)
    resolved_scale = max(resolved_scale, 1e-8)
    return sigmoid((scores - resolved_mean) / resolved_scale), resolved_mean, resolved_scale


def nested_nonlinear_evaluation(
    frame: pd.DataFrame,
    feature_names: list[str],
    *,
    family: str,
    outer_splits: int = 5,
    inner_splits: int = 4,
    target_recall: float = 0.95,
    min_group_recall: float | None = None,
    candidates: list[dict[str, object]] | None = None,
    group_column: str = "strict_group_id",
    random_state: int = 20260716,
) -> NonlinearEvaluation:
    missing = sorted(set(feature_names) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing nonlinear detector features: {missing}")
    working = frame.reset_index(drop=True).copy()
    labels = working["high_error"].to_numpy(dtype=bool)
    parameter_candidates = candidates or estimator_candidates(family)
    outer_folds = build_group_folds(
        working,
        outer_splits,
        group_column=group_column,
    )
    output_frames = []
    fold_details = []
    for outer_index, test_groups in enumerate(outer_folds):
        test_mask = working[group_column].astype(str).isin(test_groups).to_numpy()
        outer_train = working.loc[~test_mask].reset_index(drop=True)
        outer_test = working.loc[test_mask].copy()
        train_labels = outer_train["high_error"].to_numpy(dtype=bool)
        actual_inner_splits = min(inner_splits, outer_train[group_column].nunique())
        inner_folds = build_group_folds(
            outer_train,
            actual_inner_splits,
            group_column=group_column,
        )
        best = None
        candidate_results = []
        for candidate_index, parameters in enumerate(parameter_candidates):
            inner_scores = np.full(len(outer_train), np.nan, dtype=np.float64)
            for inner_index, validation_groups in enumerate(inner_folds):
                validation = (
                    outer_train[group_column]
                    .astype(str)
                    .isin(validation_groups)
                    .to_numpy()
                )
                estimator = build_estimator(
                    family,
                    parameters,
                    random_state=(
                        random_state + outer_index * 10_000 + candidate_index * 100 + inner_index
                    ),
                )
                estimator.fit(
                    outer_train.loc[~validation, feature_names],
                    train_labels[~validation],
                )
                fitting_raw = raw_estimator_scores(
                    estimator,
                    outer_train.loc[~validation, feature_names],
                )
                _, inner_mean, inner_scale = normalize_scores(fitting_raw)
                validation_raw = raw_estimator_scores(
                    estimator,
                    outer_train.loc[validation, feature_names],
                )
                inner_scores[validation], _, _ = normalize_scores(
                    validation_raw,
                    inner_mean,
                    inner_scale,
                )
            if not np.isfinite(inner_scores).all():
                raise RuntimeError("Nonlinear inner scores do not cover every sample")
            ap = average_precision(train_labels, inner_scores)
            auc = roc_auc(train_labels, inner_scores)
            candidate_results.append(
                {"parameters": parameters, "average_precision": ap, "roc_auc": auc}
            )
            key = (ap, auc, -candidate_index)
            if best is None or key > best[0]:
                best = (key, candidate_index, parameters, inner_scores)
        if best is None:
            raise RuntimeError(f"No nonlinear model selected for outer fold {outer_index}")

        key, candidate_index, parameters, inner_scores = best
        if min_group_recall is None:
            raw_threshold, threshold_metrics = select_threshold_with_recall(
                train_labels,
                inner_scores,
                target_recall,
            )
        else:
            raw_threshold, threshold_metrics = select_threshold_with_group_recall(
                train_labels,
                inner_scores,
                outer_train[group_column].to_numpy(),
                target_recall=target_recall,
                min_group_recall=min_group_recall,
            )
        estimator = build_estimator(
            family,
            parameters,
            random_state=random_state + outer_index * 10_000 + candidate_index,
        )
        estimator.fit(outer_train[feature_names], train_labels)
        train_raw = raw_estimator_scores(estimator, outer_train[feature_names])
        _, score_mean, score_scale = normalize_scores(train_raw)
        test_raw = raw_estimator_scores(estimator, outer_test[feature_names])
        test_scores, _, _ = normalize_scores(test_raw, score_mean, score_scale)
        outer_test["outer_fold"] = outer_index
        outer_test["risk_score"] = test_scores
        outer_test["calibrated_threshold"] = raw_threshold
        outer_test["flagged"] = test_scores >= raw_threshold
        output_frames.append(outer_test)
        fold_details.append(
            {
                "outer_fold": outer_index,
                "test_groups": test_groups,
                "selected_parameters": parameters,
                "inner_average_precision": key[0],
                "inner_roc_auc": key[1],
                "threshold": raw_threshold,
                "threshold_metrics": threshold_metrics,
                "score_mean": score_mean,
                "score_scale": score_scale,
                "candidate_results": candidate_results,
            }
        )

    samples = pd.concat(output_frames).sort_index()
    if len(samples) != len(working) or samples["sample_id"].duplicated().any():
        raise RuntimeError("Nonlinear outer predictions do not cover every sample once")
    summary = {
        "protocol": "nested_group_cross_validation",
        "score_calibration": (
            "each_validation_score_is_normalized_by_its_fitted_models_training_scores"
        ),
        "family": family,
        "feature_count": len(feature_names),
        "features": feature_names,
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "target_inner_recall": target_recall,
        "minimum_inner_group_recall": min_group_recall,
        "combined": summarize_scores(samples),
        "per_outer_fold": {
            str(fold): summarize_scores(group)
            for fold, group in samples.groupby("outer_fold", sort=True)
        },
        "thresholded": classification_metrics(
            labels,
            samples.sort_index()["flagged"].to_numpy(dtype=bool),
        ),
    }
    return NonlinearEvaluation(samples=samples, summary=summary, folds=fold_details)
