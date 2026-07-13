from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.dual_detector import combine_detector_scores
from depth_assignment.failure_detector import average_precision, binary_metrics, roc_auc

KEYS = ["sample_id", "dataset", "split", "domain", "condition"]


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    scores = frame["failure_probability"].to_numpy(dtype=np.float64)
    flagged = frame["flagged"].to_numpy(dtype=bool)
    correlation = float(spearmanr(scores, 1.0 - frame["spearman"]).statistic)
    return {
        "samples": float(len(frame)),
        "high_error_samples": float(labels.sum()),
        "flagged_samples": float(flagged.sum()),
        "true_positive": float(np.sum(labels & flagged)),
        "false_positive": float(np.sum(~labels & flagged)),
        "false_negative": float(np.sum(labels & ~flagged)),
        "true_negative": float(np.sum(~labels & ~flagged)),
        "auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "risk_error_spearman": correlation,
        **binary_metrics(labels, scores, 0.5),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the frozen dual detector.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--instability-model", type=Path, required=True)
    parser.add_argument("--scene-model", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    instability = CalibratedFailureDetector.load(args.instability_model)
    scene = CalibratedFailureDetector.load(args.scene_model)
    features = pd.read_csv(args.features)
    features = features[features["status"] == "ok"]
    metrics = pd.read_csv(args.metrics)
    scenes = pd.read_csv(args.scenes)
    scenes = scenes[scenes["status"] == "ok"]

    samples = features.merge(
        metrics[KEYS + ["spearman", "ordinal_accuracy"]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    ).merge(
        scenes[KEYS + scene.feature_names + ["embedding_elapsed_seconds"]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )
    samples["instability_probability"] = instability.predict_proba(samples)
    samples["transparent_scene_probability"] = scene.predict_proba(samples)
    samples["failure_probability"] = combine_detector_scores(
        samples["instability_probability"].to_numpy(),
        instability.threshold,
        samples["transparent_scene_probability"].to_numpy(),
        scene.threshold,
    )
    samples["high_error"] = samples["ordinal_accuracy"] < args.ordinal_threshold
    samples["flagged"] = samples["failure_probability"] >= 0.5

    diode = samples[samples["dataset"] == "diode"]
    instability_labels = diode["high_error"].to_numpy(dtype=bool)
    instability_scores = diode["instability_probability"].to_numpy(dtype=np.float64)
    scene_labels = samples["dataset"].to_numpy() == "cleargrasp"
    scene_scores = samples["transparent_scene_probability"].to_numpy(dtype=np.float64)

    groups = {"combined": samples}
    groups.update(
        {f"dataset_{dataset}": frame for dataset, frame in samples.groupby("dataset")}
    )
    summary = {
        "version": 2,
        "architecture": "instability_or_transparent_scene",
        "ordinal_threshold": args.ordinal_threshold,
        "instability_threshold": instability.threshold,
        "scene_threshold": scene.threshold,
        "scene_detection": {
            "auc": roc_auc(scene_labels, scene_scores),
            "average_precision": average_precision(scene_labels, scene_scores),
            **binary_metrics(scene_labels, scene_scores, scene.threshold),
        },
        "diode_instability_branch": {
            "auc": roc_auc(instability_labels, instability_scores),
            "average_precision": average_precision(instability_labels, instability_scores),
            **binary_metrics(
                instability_labels, instability_scores, instability.threshold
            ),
        },
        "mean_baseline_seconds": float(samples["elapsed_seconds"].mean()),
        "mean_transform_seconds": float(samples["detector_elapsed_seconds"].mean()),
        "mean_embedding_seconds": float(samples["embedding_elapsed_seconds"].mean()),
        "test": {name: summarize(frame) for name, frame in groups.items()},
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    output_columns = KEYS + [
        "image_path",
        "spearman",
        "ordinal_accuracy",
        "instability_probability",
        "transparent_scene_probability",
        "failure_probability",
        "high_error",
        "flagged",
        "risk_map_path",
    ]
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    samples[output_columns].to_csv(args.samples_output, index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
