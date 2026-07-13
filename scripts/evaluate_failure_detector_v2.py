from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.failure_detector import average_precision, binary_metrics, roc_auc

MERGE_KEYS = ["sample_id", "dataset", "split", "domain", "condition"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the frozen V2 failure detector.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--features", type=Path, action="append", required=True)
    parser.add_argument("--metrics", type=Path, action="append", required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    return parser.parse_args()


def summarize(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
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


def main() -> None:
    args = parse_args()
    if len(args.features) != len(args.metrics):
        raise SystemExit("Provide the same number of --features and --metrics files")
    model = CalibratedFailureDetector.load(args.model)

    merged_frames: list[pd.DataFrame] = []
    for features_path, metrics_path in zip(args.features, args.metrics, strict=True):
        features = pd.read_csv(features_path)
        features = features[features["status"] == "ok"]
        metrics = pd.read_csv(metrics_path)
        merged = features.merge(
            metrics[MERGE_KEYS + ["spearman", "ordinal_accuracy"]],
            on=MERGE_KEYS,
            how="inner",
            validate="one_to_one",
        )
        merged_frames.append(merged)
    samples = pd.concat(merged_frames, ignore_index=True)
    samples["failure_probability"] = model.predict_proba(samples)
    samples["high_error"] = samples["ordinal_accuracy"] < args.ordinal_threshold
    samples["flagged"] = samples["failure_probability"] >= model.threshold

    groups = {"combined": samples}
    groups.update(
        {f"dataset_{dataset}": frame for dataset, frame in samples.groupby("dataset")}
    )
    summary = {
        "version": 2,
        "ordinal_threshold": args.ordinal_threshold,
        "probability_threshold": model.threshold,
        "feature_count": len(model.feature_names),
        "test": {
            name: summarize(frame, model.threshold) for name, frame in groups.items()
        },
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.samples_output, index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
