from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from depth_assignment.failure_detector import binary_metrics, roc_auc, select_f1_threshold


def merge_scores(scores_path: Path, metrics_path: Path) -> pd.DataFrame:
    scores = pd.read_csv(scores_path)
    metrics = pd.read_csv(metrics_path)
    keys = ["sample_id", "dataset", "split", "domain", "condition"]
    return scores.merge(
        metrics[keys + ["spearman", "ordinal_accuracy"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )


def evaluate_group(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    labels = frame["ordinal_accuracy"].to_numpy() < 0.80
    scores = frame["risk_score"].to_numpy()
    return {
        "samples": float(len(frame)),
        "high_error_samples": float(labels.sum()),
        "auc": roc_auc(labels, scores),
        "risk_error_spearman": float(spearmanr(scores, 1.0 - frame["spearman"]).statistic),
        **binary_metrics(labels, scores, threshold),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate the failure detector.")
    parser.add_argument("--diode-scores", type=Path, required=True)
    parser.add_argument("--diode-metrics", type=Path, required=True)
    parser.add_argument("--cleargrasp-scores", type=Path, required=True)
    parser.add_argument("--cleargrasp-metrics", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    diode = merge_scores(args.diode_scores, args.diode_metrics)
    cleargrasp = merge_scores(args.cleargrasp_scores, args.cleargrasp_metrics)

    calibration = diode[diode["split"] == "dev"]
    calibration_labels = calibration["ordinal_accuracy"].to_numpy() < 0.80
    threshold, calibration_metrics = select_f1_threshold(
        calibration_labels, calibration["risk_score"].to_numpy()
    )

    groups = {
        "diode_dev_calibration": calibration,
        "diode_test": diode[diode["split"] == "test"],
        "cleargrasp_test": cleargrasp,
    }
    summary = {
        name: evaluate_group(frame, threshold) for name, frame in groups.items()
    }
    summary["diode_dev_calibration"].update(calibration_metrics)
    payload = {"risk_threshold": threshold, "high_error_ordinal_threshold": 0.80, **summary}

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    samples = pd.concat(
        [frame.assign(evaluation_group=name) for name, frame in groups.items()],
        ignore_index=True,
    )
    samples["high_error"] = samples["ordinal_accuracy"] < 0.80
    samples["flagged"] = samples["risk_score"] >= threshold
    samples.to_csv(args.samples, index=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
