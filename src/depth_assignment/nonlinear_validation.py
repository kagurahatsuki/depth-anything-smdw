from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.feature_selection import SelectKBest, f_classif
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


class GroupBaggedExtraTreesClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        *,
        n_bags: int = 5,
        n_estimators: int = 120,
        max_features: str | float = 0.5,
        min_samples_leaf: int = 2,
        max_depth: int | None = 10,
        random_state: int = 0,
    ) -> None:
        self.n_bags = n_bags
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        groups: np.ndarray | None = None,
    ) -> GroupBaggedExtraTreesClassifier:
        values = np.asarray(features)
        targets = np.asarray(labels, dtype=bool)
        if groups is None:
            raise ValueError("Group-bagged ExtraTrees requires training groups")
        group_values = np.asarray(groups).astype(str)
        if len(group_values) != len(values):
            raise ValueError("Training groups and features have different lengths")
        unique_groups = np.unique(group_values)
        if len(unique_groups) < 2:
            raise ValueError("Group bagging requires at least two training groups")
        if len(np.unique(targets)) != 2:
            raise ValueError("Group bagging requires both target classes")

        group_indices = {
            group: np.flatnonzero(group_values == group) for group in unique_groups
        }
        rng = np.random.default_rng(self.random_state)
        self.estimators_: list[ExtraTreesClassifier] = []
        self.sampled_groups_: list[list[str]] = []
        for bag_index in range(self.n_bags):
            for _ in range(100):
                sampled_groups = rng.choice(
                    unique_groups,
                    size=len(unique_groups),
                    replace=True,
                )
                indices = np.concatenate([group_indices[group] for group in sampled_groups])
                if len(np.unique(targets[indices])) == 2:
                    break
            else:
                raise RuntimeError("Could not draw a group bootstrap with both classes")
            estimator = ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                max_features=self.max_features,
                min_samples_leaf=self.min_samples_leaf,
                max_depth=self.max_depth,
                class_weight="balanced",
                random_state=self.random_state + bag_index,
                n_jobs=1,
            )
            estimator.fit(values[indices], targets[indices])
            self.estimators_.append(estimator)
            self.sampled_groups_.append(sampled_groups.tolist())
        self.classes_ = np.asarray([False, True])
        self.n_features_in_ = values.shape[1]
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features)
        probabilities = np.stack(
            [estimator.predict_proba(values) for estimator in self.estimators_]
        )
        return probabilities.mean(axis=0)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.predict_proba(features)[:, 1] >= 0.5


class BlendedSceneClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        pca_estimator: Pipeline,
        hybrid_estimator: Pipeline,
        *,
        hybrid_weight: float,
    ) -> None:
        self.pca_estimator = pca_estimator
        self.hybrid_estimator = hybrid_estimator
        self.hybrid_weight = hybrid_weight

    def fit(
        self,
        features: pd.DataFrame,
        labels: np.ndarray,
    ) -> BlendedSceneClassifier:
        targets = np.asarray(labels, dtype=bool)
        self.pca_estimator.fit(features, targets)
        self.hybrid_estimator.fit(features, targets)
        pca_raw = raw_estimator_scores(self.pca_estimator, features)
        hybrid_raw = raw_estimator_scores(self.hybrid_estimator, features)
        _, self.pca_mean_, self.pca_scale_ = normalize_scores(pca_raw)
        _, self.hybrid_mean_, self.hybrid_scale_ = normalize_scores(hybrid_raw)
        self.classes_ = np.asarray([False, True])
        self.n_features_in_ = features.shape[1]
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        pca_raw = raw_estimator_scores(self.pca_estimator, features)
        hybrid_raw = raw_estimator_scores(self.hybrid_estimator, features)
        pca_scores, _, _ = normalize_scores(
            pca_raw,
            self.pca_mean_,
            self.pca_scale_,
        )
        hybrid_scores, _, _ = normalize_scores(
            hybrid_raw,
            self.hybrid_mean_,
            self.hybrid_scale_,
        )
        scores = (
            (1.0 - self.hybrid_weight) * pca_scores
            + self.hybrid_weight * hybrid_scores
        )
        return np.column_stack([1.0 - scores, scores])

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(features)[:, 1] >= 0.5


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
    if family == "weighted_extra_trees":
        return [
            {
                "max_features": 0.5,
                "min_samples_leaf": 2,
                "max_depth": max_depth,
                "positive_weight": positive_weight,
            }
            for max_depth in (None, 10)
            for positive_weight in (1.0, 2.0, 3.0, 5.0, 8.0)
        ]
    if family == "severity_extra_trees":
        return [
            {
                "max_features": max_features,
                "min_samples_leaf": min_samples_leaf,
                "max_depth": max_depth,
            }
            for max_features, max_depth in ((0.5, None), (0.5, 10), (1.0, 10))
            for min_samples_leaf in (2, 5, 10)
        ]
    if family == "scene_pca_extra_trees":
        return [
            {
                "pca_components": components,
                "max_features": 0.5,
                "min_samples_leaf": 2,
                "max_depth": 10,
            }
            for components in (8, 16, 32)
        ]
    if family == "scene_select_extra_trees":
        return [
            {
                "selected_features": selected_features,
                "max_features": 0.5,
                "min_samples_leaf": 2,
                "max_depth": 10,
            }
            for selected_features in (8, 16, 32, 64)
        ]
    if family == "scene_select_group_bagged_extra_trees":
        return [
            {
                "selected_features": selected_features,
                "n_bags": 5,
                "n_estimators": 120,
                "max_features": 0.5,
                "min_samples_leaf": 2,
                "max_depth": 10,
            }
            for selected_features in (16, 32, 64)
        ]
    if family == "scene_hybrid_extra_trees":
        return [
            {
                "pca_components": pca_components,
                "selected_features": selected_features,
                "max_features": 0.5,
                "min_samples_leaf": 2,
                "max_depth": 10,
            }
            for pca_components, selected_features in (
                (8, 16),
                (8, 32),
                (16, 32),
                (32, 64),
            )
        ]
    if family == "scene_pca_hybrid_blend":
        return [
            {
                "pca_components": pca_components,
                "selected_features": selected_features,
                "hybrid_weight": hybrid_weight,
                "n_estimators": 200,
                "max_features": 0.5,
                "min_samples_leaf": 2,
                "max_depth": 10,
            }
            for pca_components, selected_features in ((8, 32), (32, 64))
            for hybrid_weight in (0.5, 0.75)
        ]
    if family == "scene_pca_rbf_svm":
        return [
            {"pca_components": components, "c": c_value, "gamma": "scale"}
            for components in (8, 16, 32)
            for c_value in (1.0, 10.0)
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
    if family == "severity_hist_gradient_boosting":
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
    feature_names: list[str] | None = None,
) -> Pipeline | BlendedSceneClassifier:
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
    if family in {"extra_trees", "weighted_extra_trees"}:
        class_weight = (
            {False: 1.0, True: float(parameters["positive_weight"])}
            if family == "weighted_extra_trees"
            else "balanced"
        )
        estimator = ExtraTreesClassifier(
            n_estimators=int(parameters.get("n_estimators", 400)),
            max_features=parameters["max_features"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_depth=parameters["max_depth"],
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=1,
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", estimator)]
        )
    if family == "severity_extra_trees":
        estimator = ExtraTreesRegressor(
            n_estimators=int(parameters.get("n_estimators", 400)),
            max_features=parameters["max_features"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_depth=parameters["max_depth"],
            random_state=random_state,
            n_jobs=1,
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", estimator)]
        )
    if family == "scene_pca_hybrid_blend":
        head_parameters = {
            "pca_components": parameters["pca_components"],
            "max_features": parameters["max_features"],
            "min_samples_leaf": parameters["min_samples_leaf"],
            "max_depth": parameters["max_depth"],
            "n_estimators": parameters["n_estimators"],
        }
        hybrid_parameters = {
            **head_parameters,
            "selected_features": parameters["selected_features"],
        }
        pca_estimator = build_estimator(
            "scene_pca_extra_trees",
            head_parameters,
            random_state=random_state,
            feature_names=feature_names,
        )
        hybrid_estimator = build_estimator(
            "scene_hybrid_extra_trees",
            hybrid_parameters,
            random_state=random_state + 1_000_000,
            feature_names=feature_names,
        )
        if not isinstance(pca_estimator, Pipeline) or not isinstance(
            hybrid_estimator, Pipeline
        ):
            raise RuntimeError("Scene blend heads must be sklearn pipelines")
        return BlendedSceneClassifier(
            pca_estimator,
            hybrid_estimator,
            hybrid_weight=float(parameters["hybrid_weight"]),
        )
    if family in {
        "scene_pca_extra_trees",
        "scene_pca_rbf_svm",
        "scene_select_extra_trees",
        "scene_select_group_bagged_extra_trees",
        "scene_hybrid_extra_trees",
    }:
        if feature_names is None:
            raise ValueError(f"{family} requires named input features")
        scene_names = [name for name in feature_names if name.startswith("feature_scene_")]
        base_names = [name for name in feature_names if name not in scene_names]
        if not scene_names or not base_names:
            raise ValueError(f"{family} requires both scene and detector features")
        if family == "scene_hybrid_extra_trees":
            components = int(parameters["pca_components"])
            selected_features = int(parameters["selected_features"])
            if components > len(scene_names):
                raise ValueError("PCA component count exceeds the scene embedding width")
            if selected_features > len(scene_names):
                raise ValueError("Selected feature count exceeds the scene embedding width")
            scene_transformers = [
                (
                    "scene_pca",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "pca",
                                PCA(
                                    n_components=components,
                                    whiten=True,
                                    random_state=random_state,
                                ),
                            ),
                        ]
                    ),
                    scene_names,
                ),
                (
                    "scene_select",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "selector",
                                SelectKBest(score_func=f_classif, k=selected_features),
                            ),
                        ]
                    ),
                    scene_names,
                ),
            ]
        elif family in {
            "scene_select_extra_trees",
            "scene_select_group_bagged_extra_trees",
        }:
            selected_features = int(parameters["selected_features"])
            if selected_features > len(scene_names):
                raise ValueError("Selected feature count exceeds the scene embedding width")
            scene_transformers = [
                (
                    "scene",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "selector",
                                SelectKBest(score_func=f_classif, k=selected_features),
                            ),
                        ]
                    ),
                    scene_names,
                )
            ]
        else:
            components = int(parameters["pca_components"])
            if components > len(scene_names):
                raise ValueError("PCA component count exceeds the scene embedding width")
            scene_transformers = [
                (
                    "scene",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            (
                                "pca",
                                PCA(
                                    n_components=components,
                                    whiten=True,
                                    random_state=random_state,
                                ),
                            ),
                        ]
                    ),
                    scene_names,
                )
            ]
        preprocessor = ColumnTransformer(
            [
                (
                    "base",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    base_names,
                ),
                *scene_transformers,
            ]
        )
        if family == "scene_select_group_bagged_extra_trees":
            model = GroupBaggedExtraTreesClassifier(
                n_bags=int(parameters["n_bags"]),
                n_estimators=int(parameters["n_estimators"]),
                max_features=parameters["max_features"],
                min_samples_leaf=int(parameters["min_samples_leaf"]),
                max_depth=parameters["max_depth"],
                random_state=random_state,
            )
        elif family in {
            "scene_pca_extra_trees",
            "scene_select_extra_trees",
            "scene_hybrid_extra_trees",
        }:
            model = ExtraTreesClassifier(
                n_estimators=int(parameters.get("n_estimators", 400)),
                max_features=parameters["max_features"],
                min_samples_leaf=int(parameters["min_samples_leaf"]),
                max_depth=parameters["max_depth"],
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            )
        else:
            model = SVC(
                C=float(parameters["c"]),
                gamma=parameters["gamma"],
                kernel="rbf",
                class_weight="balanced",
                probability=False,
                random_state=random_state,
            )
        return Pipeline([("preprocessor", preprocessor), ("model", model)])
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
    if family == "severity_hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            learning_rate=float(parameters["learning_rate"]),
            max_iter=300,
            max_leaf_nodes=int(parameters["max_leaf_nodes"]),
            l2_regularization=float(parameters["l2_regularization"]),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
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


def fit_estimator(
    estimator: Pipeline | BlendedSceneClassifier,
    features: pd.DataFrame,
    targets: np.ndarray,
    groups: np.ndarray,
) -> Pipeline | BlendedSceneClassifier:
    if isinstance(estimator, BlendedSceneClassifier):
        estimator.fit(features, targets)
    elif isinstance(estimator.named_steps["model"], GroupBaggedExtraTreesClassifier):
        estimator.fit(features, targets, model__groups=np.asarray(groups))
    else:
        estimator.fit(features, targets)
    return estimator


def select_operating_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    *,
    target_recall: float,
    min_group_recall: float | None,
    threshold_strategy: str,
) -> tuple[float, dict[str, float], dict[str, float]]:
    if threshold_strategy == "positive_quantile_interpolation":
        if min_group_recall is not None:
            raise ValueError("Positive-quantile interpolation does not support group recall")
        positive_scores = np.asarray(scores, dtype=np.float64)[np.asarray(labels, dtype=bool)]
        if not len(positive_scores):
            raise ValueError("Threshold interpolation requires positive samples")
        threshold = float(
            np.quantile(
                positive_scores,
                1.0 - target_recall,
                method="linear",
            )
        )
        selection_metrics = classification_metrics(labels, scores >= threshold)
    elif threshold_strategy != "recall_constraint":
        raise ValueError(f"Unsupported threshold strategy: {threshold_strategy}")
    elif min_group_recall is None:
        threshold, selection_metrics = select_threshold_with_recall(
            labels,
            scores,
            target_recall,
        )
    else:
        threshold, selection_metrics = select_threshold_with_group_recall(
            labels,
            scores,
            groups,
            target_recall=target_recall,
            min_group_recall=min_group_recall,
        )
    operating_metrics = classification_metrics(labels, scores >= threshold)
    return threshold, selection_metrics, operating_metrics


def raw_estimator_scores(
    estimator: Pipeline | BlendedSceneClassifier,
    frame: pd.DataFrame,
) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(frame), dtype=np.float64)
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(frame)
        return np.asarray(probabilities[:, 1], dtype=np.float64)
    return np.asarray(estimator.predict(frame), dtype=np.float64)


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
    selection_objective: str = "average_precision",
    threshold_strategy: str = "recall_constraint",
    candidates: list[dict[str, object]] | None = None,
    group_column: str = "strict_group_id",
    random_state: int = 20260716,
) -> NonlinearEvaluation:
    if selection_objective not in {"average_precision", "fpr_at_target_recall"}:
        raise ValueError(f"Unsupported nonlinear selection objective: {selection_objective}")
    if threshold_strategy not in {
        "recall_constraint",
        "positive_quantile_interpolation",
    }:
        raise ValueError(f"Unsupported nonlinear threshold strategy: {threshold_strategy}")
    missing = sorted(set(feature_names) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing nonlinear detector features: {missing}")
    working = frame.reset_index(drop=True).copy()
    labels = working["high_error"].to_numpy(dtype=bool)
    severity_family = family.startswith("severity_")
    if severity_family:
        if "ordinal_accuracy" not in working:
            raise ValueError("Severity regression requires ordinal_accuracy")
        targets = 1.0 - working["ordinal_accuracy"].to_numpy(dtype=np.float64)
        if not np.isfinite(targets).all():
            raise ValueError("Severity regression targets contain non-finite values")
    else:
        targets = labels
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
        train_targets = targets[~test_mask]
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
                    feature_names=feature_names,
                )
                fit_estimator(
                    estimator,
                    outer_train.loc[~validation, feature_names],
                    train_targets[~validation],
                    outer_train.loc[~validation, group_column].to_numpy(),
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
            candidate_threshold, candidate_threshold_metrics, operating_metrics = (
                select_operating_threshold(
                    train_labels,
                    inner_scores,
                    outer_train[group_column].to_numpy(),
                    target_recall=target_recall,
                    min_group_recall=min_group_recall,
                    threshold_strategy=threshold_strategy,
                )
            )
            candidate_results.append(
                {
                    "parameters": parameters,
                    "average_precision": ap,
                    "roc_auc": auc,
                    "threshold": candidate_threshold,
                    "threshold_selection_metrics": candidate_threshold_metrics,
                    "operating_metrics": operating_metrics,
                }
            )
            if selection_objective == "average_precision":
                key = (ap, auc, -candidate_index)
            else:
                key = (
                    -operating_metrics["false_positive_rate"],
                    operating_metrics["recall"],
                    operating_metrics["precision"],
                    ap,
                    auc,
                    -candidate_index,
                )
            if best is None or key > best[0]:
                best = (
                    key,
                    candidate_index,
                    parameters,
                    inner_scores,
                    ap,
                    auc,
                    candidate_threshold,
                    candidate_threshold_metrics,
                    operating_metrics,
                )
        if best is None:
            raise RuntimeError(f"No nonlinear model selected for outer fold {outer_index}")

        (
            selection_key,
            candidate_index,
            parameters,
            inner_scores,
            inner_ap,
            inner_auc,
            raw_threshold,
            threshold_metrics,
            inner_operating_metrics,
        ) = best
        estimator = build_estimator(
            family,
            parameters,
            random_state=random_state + outer_index * 10_000 + candidate_index,
            feature_names=feature_names,
        )
        fit_estimator(
            estimator,
            outer_train[feature_names],
            train_targets,
            outer_train[group_column].to_numpy(),
        )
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
                "selection_objective": selection_objective,
                "threshold_strategy": threshold_strategy,
                "selection_key": selection_key,
                "inner_average_precision": inner_ap,
                "inner_roc_auc": inner_auc,
                "threshold": raw_threshold,
                "threshold_metrics": threshold_metrics,
                "inner_operating_metrics": inner_operating_metrics,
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
        "prediction_target": "continuous_error_severity" if severity_family else "high_error",
        "selection_objective": selection_objective,
        "threshold_strategy": threshold_strategy,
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
