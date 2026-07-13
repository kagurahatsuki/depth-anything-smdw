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
from depth_assignment.failure_detector import average_precision, binary_metrics, roc_auc

MERGE_KEYS = ["sample_id", "dataset", "split", "domain", "condition"]


def merge_features_and_metrics(features_path: Path, metrics_path: Path) -> pd.DataFrame:
    features = pd.read_csv(features_path)
    features = features[features["status"] == "ok"]
    metrics = pd.read_csv(metrics_path)
    return features.merge(
        metrics[MERGE_KEYS + ["spearman", "ordinal_accuracy"]],
        on=MERGE_KEYS,
        how="inner",
        validate="one_to_one",
    )


def score_summary(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    scores = frame["failure_probability"].to_numpy(dtype=np.float64)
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
    parser = argparse.ArgumentParser(description="Train the calibrated V2 failure detector.")
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--train-metrics", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--validation-metrics", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    parser.add_argument("--target-recall", type=float, default=0.80)
    parser.add_argument("--l2", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = merge_features_and_metrics(args.train_features, args.train_metrics)
    validation = merge_features_and_metrics(
        args.validation_features, args.validation_metrics
    )
    train_labels = train["ordinal_accuracy"].to_numpy() < args.ordinal_threshold
    validation_labels = (
        validation["ordinal_accuracy"].to_numpy() < args.ordinal_threshold
    )

    model = train_weighted_logistic_detector(train, train_labels, l2=args.l2)
    validation_scores = model.predict_proba(validation)
    threshold, threshold_metrics = select_threshold_with_recall(
        validation_labels,
        validation_scores,
        args.target_recall,
    )
    model = model.with_threshold(threshold)
    model.save(args.model_output)

    validation = validation.copy()
    validation["failure_probability"] = validation_scores
    validation["high_error"] = validation_labels
    validation["flagged"] = validation_scores >= threshold
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    validation.to_csv(args.samples_output, index=False)

    groups = {"combined": validation}
    groups.update(
        {
            f"dataset_{dataset}": frame
            for dataset, frame in validation.groupby("dataset")
        }
    )
    summary = {
        "version": 2,
        "ordinal_threshold": args.ordinal_threshold,
        "target_validation_recall": args.target_recall,
        "probability_threshold": threshold,
        "feature_count": len(model.feature_names),
        "l2": args.l2,
        "training_samples": len(train),
        "training_high_error_samples": int(train_labels.sum()),
        "validation_threshold_metrics": threshold_metrics,
        "validation": {
            name: score_summary(frame, threshold) for name, frame in groups.items()
        },
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
