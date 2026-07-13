from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from depth_assignment.detector_calibration import (
    select_threshold_with_recall,
    train_weighted_logistic_detector,
)
from depth_assignment.dual_detector import combine_detector_scores
from depth_assignment.failure_detector import (
    average_precision,
    binary_metrics,
    roc_auc,
    select_f1_threshold,
)

KEYS = ["sample_id", "dataset", "split", "domain", "condition"]
INSTABILITY_FEATURES = [
    "feature_gamma_consistency_nmae",
]


def merge_metrics(features: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    return features.merge(
        metrics[KEYS + ["spearman", "ordinal_accuracy"]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )


def summarize(frame: pd.DataFrame, score_column: str, threshold: float) -> dict[str, float]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    scores = frame[score_column].to_numpy(dtype=np.float64)
    correlation = float(spearmanr(scores, 1.0 - frame["spearman"]).statistic)
    return {
        "samples": float(len(frame)),
        "high_error_samples": float(labels.sum()),
        "auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "risk_error_spearman": correlation,
        **binary_metrics(labels, scores, threshold),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the dual-branch failure detector.")
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--train-metrics", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--validation-metrics", type=Path, required=True)
    parser.add_argument("--train-scenes", type=Path, required=True)
    parser.add_argument("--validation-scenes", type=Path, required=True)
    parser.add_argument("--instability-model", type=Path, required=True)
    parser.add_argument("--scene-model", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    parser.add_argument("--target-recall", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_features = pd.read_csv(args.train_features)
    validation_features = pd.read_csv(args.validation_features)
    train_metrics = pd.read_csv(args.train_metrics)
    validation_metrics = pd.read_csv(args.validation_metrics)
    train = merge_metrics(train_features, train_metrics)
    validation = merge_metrics(validation_features, validation_metrics)
    train["high_error"] = train["ordinal_accuracy"] < args.ordinal_threshold
    validation["high_error"] = validation["ordinal_accuracy"] < args.ordinal_threshold

    diode_train = train[train["dataset"] == "diode"]
    diode_validation = validation[validation["dataset"] == "diode"].copy()
    instability = train_weighted_logistic_detector(
        diode_train[INSTABILITY_FEATURES],
        diode_train["high_error"].to_numpy(),
        l2=0.01,
    )
    instability_validation_scores = instability.predict_proba(
        diode_validation[INSTABILITY_FEATURES]
    )
    instability_threshold, _ = select_threshold_with_recall(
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
    scene_candidates = []
    for l2 in (0.01, 0.1, 1.0, 10.0):
        candidate = train_weighted_logistic_detector(
            train_scenes,
            scene_train_labels,
            l2=l2,
        )
        scores = candidate.predict_proba(validation_scenes)
        scene_candidates.append(
            (roc_auc(scene_validation_labels, scores), average_precision(scene_validation_labels, scores), l2, candidate, scores)
        )
    scene_auc, scene_ap, scene_l2, scene, scene_validation_scores = max(
        scene_candidates, key=lambda item: (item[0], item[1])
    )
    scene_threshold, _ = select_f1_threshold(
        scene_validation_labels, scene_validation_scores
    )
    scene = scene.with_threshold(scene_threshold)
    scene.save(args.scene_model)

    validation = validation.merge(
        validation_scenes[KEYS + scene.feature_names],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )
    validation["instability_probability"] = instability.predict_proba(
        validation[INSTABILITY_FEATURES]
    )
    validation["transparent_scene_probability"] = scene.predict_proba(validation)
    validation["failure_probability"] = combine_detector_scores(
        validation["instability_probability"].to_numpy(),
        instability.threshold,
        validation["transparent_scene_probability"].to_numpy(),
        scene.threshold,
    )
    validation["flagged"] = validation["failure_probability"] >= 0.5
    validation.to_csv(args.samples_output, index=False)

    groups = {"combined": validation}
    groups.update(
        {f"dataset_{dataset}": frame for dataset, frame in validation.groupby("dataset")}
    )
    summary = {
        "version": 2,
        "architecture": "instability_or_transparent_scene",
        "ordinal_threshold": args.ordinal_threshold,
        "instability_features": INSTABILITY_FEATURES,
        "instability_threshold": instability.threshold,
        "scene_l2": scene_l2,
        "scene_validation_auc": scene_auc,
        "scene_validation_average_precision": scene_ap,
        "scene_threshold": scene.threshold,
        "validation": {
            name: summarize(frame, "failure_probability", 0.5)
            for name, frame in groups.items()
        },
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
