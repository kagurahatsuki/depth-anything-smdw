from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from depth_assignment.detector_calibration import (
    CalibratedFailureDetector,
    select_threshold_with_recall,
    train_weighted_logistic_detector,
)
from depth_assignment.dual_detector import combine_routed_detector_scores
from depth_assignment.failure_detector import (
    average_precision,
    binary_metrics,
    roc_auc,
    select_f1_threshold,
)

KEYS = ["sample_id", "dataset", "split", "domain", "condition"]
INSTABILITY_FEATURES = ["feature_gamma_consistency_nmae"]
L2_CANDIDATES = (0.001, 0.01, 0.1, 1.0, 10.0)


def merge_metrics(features: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    return features.merge(
        metrics[KEYS + ["spearman", "ordinal_accuracy"]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )


def choose_model(
    train: pd.DataFrame,
    train_labels: np.ndarray,
    validation: pd.DataFrame,
    validation_labels: np.ndarray,
) -> tuple[CalibratedFailureDetector, float, float, float, np.ndarray]:
    candidates = []
    for l2 in L2_CANDIDATES:
        model = train_weighted_logistic_detector(train, train_labels, l2=l2)
        scores = model.predict_proba(validation)
        candidates.append(
            (
                roc_auc(validation_labels, scores),
                average_precision(validation_labels, scores),
                l2,
                model,
                scores,
            )
        )
    auc, average_precision_value, l2, model, scores = max(
        candidates, key=lambda item: (item[0], item[1])
    )
    return model, l2, auc, average_precision_value, scores


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    scores = frame["failure_probability"].to_numpy(dtype=np.float64)
    correlation = float(spearmanr(scores, 1.0 - frame["spearman"]).statistic)
    return {
        "samples": float(len(frame)),
        "high_error_samples": float(labels.sum()),
        "auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "risk_error_spearman": correlation,
        **binary_metrics(labels, scores, 0.5),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the routed three-model failure detector."
    )
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--train-metrics", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--validation-metrics", type=Path, required=True)
    parser.add_argument("--train-scenes", type=Path, required=True)
    parser.add_argument("--validation-scenes", type=Path, required=True)
    parser.add_argument("--instability-model", type=Path, required=True)
    parser.add_argument("--scene-model", type=Path, required=True)
    parser.add_argument("--transparent-error-model", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    parser.add_argument("--target-recall", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_metrics = pd.read_csv(args.train_metrics)
    validation_metrics = pd.read_csv(args.validation_metrics)
    train = merge_metrics(pd.read_csv(args.train_features), train_metrics)
    validation = merge_metrics(
        pd.read_csv(args.validation_features), validation_metrics
    )
    train["high_error"] = train["ordinal_accuracy"] < args.ordinal_threshold
    validation["high_error"] = (
        validation["ordinal_accuracy"] < args.ordinal_threshold
    )

    diode_train = train[train["dataset"] == "diode"]
    diode_validation = validation[validation["dataset"] == "diode"]
    instability = train_weighted_logistic_detector(
        diode_train[INSTABILITY_FEATURES],
        diode_train["high_error"].to_numpy(),
        l2=0.01,
    )
    instability_validation_scores = instability.predict_proba(
        diode_validation[INSTABILITY_FEATURES]
    )
    instability_threshold, instability_metrics = select_threshold_with_recall(
        diode_validation["high_error"].to_numpy(),
        instability_validation_scores,
        args.target_recall,
    )
    instability = instability.with_threshold(instability_threshold)
    instability.save(args.instability_model)

    train_scenes = pd.read_csv(args.train_scenes)
    validation_scenes = pd.read_csv(args.validation_scenes)
    scene_train_labels = train_scenes["dataset"].to_numpy() == "cleargrasp"
    scene_validation_labels = validation_scenes["dataset"].to_numpy() == "cleargrasp"
    scene, scene_l2, scene_auc, scene_ap, scene_validation_scores = choose_model(
        train_scenes,
        scene_train_labels,
        validation_scenes,
        scene_validation_labels,
    )
    scene_threshold, scene_metrics = select_f1_threshold(
        scene_validation_labels, scene_validation_scores
    )
    scene = scene.with_threshold(scene_threshold)
    scene.save(args.scene_model)

    transparent_train = merge_metrics(train_scenes, train_metrics)
    transparent_train = transparent_train[
        transparent_train["dataset"] == "cleargrasp"
    ]
    transparent_validation = merge_metrics(validation_scenes, validation_metrics)
    transparent_validation = transparent_validation[
        transparent_validation["dataset"] == "cleargrasp"
    ]
    transparent_train_labels = (
        transparent_train["ordinal_accuracy"].to_numpy() < args.ordinal_threshold
    )
    transparent_validation_labels = (
        transparent_validation["ordinal_accuracy"].to_numpy()
        < args.ordinal_threshold
    )
    (
        transparent_error,
        transparent_error_l2,
        transparent_error_auc,
        transparent_error_ap,
        transparent_error_validation_scores,
    ) = choose_model(
        transparent_train,
        transparent_train_labels,
        transparent_validation,
        transparent_validation_labels,
    )
    transparent_error_threshold, transparent_error_metrics = (
        select_threshold_with_recall(
            transparent_validation_labels,
            transparent_error_validation_scores,
            args.target_recall,
        )
    )
    transparent_error = transparent_error.with_threshold(
        transparent_error_threshold
    )
    transparent_error.save(args.transparent_error_model)

    validation = validation.merge(
        validation_scenes[KEYS + scene.feature_names],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )
    validation["instability_probability"] = instability.predict_proba(validation)
    validation["transparent_scene_probability"] = scene.predict_proba(validation)
    validation["transparent_error_probability"] = transparent_error.predict_proba(
        validation
    )
    validation["failure_probability"] = combine_routed_detector_scores(
        validation["instability_probability"].to_numpy(),
        instability.threshold,
        validation["transparent_scene_probability"].to_numpy(),
        scene.threshold,
        validation["transparent_error_probability"].to_numpy(),
        transparent_error.threshold,
    )
    validation["flagged"] = validation["failure_probability"] >= 0.5

    output_columns = KEYS + [
        "image_path",
        "spearman",
        "ordinal_accuracy",
        "instability_probability",
        "transparent_scene_probability",
        "transparent_error_probability",
        "failure_probability",
        "high_error",
        "flagged",
    ]
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    validation[output_columns].to_csv(args.samples_output, index=False)

    groups = {"combined": validation}
    groups.update(
        {f"dataset_{dataset}": frame for dataset, frame in validation.groupby("dataset")}
    )
    summary = {
        "version": 3,
        "architecture": "instability_or_scene_and_transparent_error",
        "ordinal_threshold": args.ordinal_threshold,
        "instability_features": INSTABILITY_FEATURES,
        "instability_threshold": instability.threshold,
        "instability_validation": instability_metrics,
        "scene_l2": scene_l2,
        "scene_validation_auc": scene_auc,
        "scene_validation_average_precision": scene_ap,
        "scene_threshold": scene.threshold,
        "scene_validation": scene_metrics,
        "transparent_error_l2": transparent_error_l2,
        "transparent_error_validation_auc": transparent_error_auc,
        "transparent_error_validation_average_precision": transparent_error_ap,
        "transparent_error_threshold": transparent_error.threshold,
        "transparent_error_validation": transparent_error_metrics,
        "validation": {name: summarize(frame) for name, frame in groups.items()},
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
