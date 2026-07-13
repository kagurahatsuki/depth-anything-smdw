from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.failure_detector import (
    average_precision,
    binary_metrics,
    roc_auc,
)


def detector_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    flagged = scores >= threshold
    return {
        "samples": float(len(labels)),
        "high_error_samples": float(labels.sum()),
        "flagged_samples": float(flagged.sum()),
        "true_positive": float(np.sum(labels & flagged)),
        "false_positive": float(np.sum(~labels & flagged)),
        "false_negative": float(np.sum(labels & ~flagged)),
        "true_negative": float(np.sum(~labels & ~flagged)),
        "auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        **binary_metrics(labels, scores, threshold),
    }


def compare_group(frame: pd.DataFrame, v1_threshold: float) -> dict[str, object]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    v1_scores = frame["v1_risk_score"].to_numpy(dtype=np.float64)
    v3_scores = frame["v3_failure_probability"].to_numpy(dtype=np.float64)
    v1 = detector_metrics(labels, v1_scores, v1_threshold)
    v3 = detector_metrics(labels, v3_scores, 0.5)
    comparable = [
        "auc",
        "average_precision",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]
    v1_flagged = v1_scores >= v1_threshold
    v3_flagged = v3_scores >= 0.5
    return {
        "v1": v1,
        "v3": v3,
        "delta_v3_minus_v1": {key: v3[key] - v1[key] for key in comparable},
        "paired": {
            "failures_recovered_by_v3": float(
                np.sum(labels & ~v1_flagged & v3_flagged)
            ),
            "failures_lost_by_v3": float(
                np.sum(labels & v1_flagged & ~v3_flagged)
            ),
            "false_alarms_removed_by_v3": float(
                np.sum(~labels & v1_flagged & ~v3_flagged)
            ),
            "false_alarms_added_by_v3": float(
                np.sum(~labels & ~v1_flagged & v3_flagged)
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare V1 and V3 detectors on identical labeled samples."
    )
    parser.add_argument("--v1-scores", type=Path, required=True)
    parser.add_argument("--v1-summary", type=Path, required=True)
    parser.add_argument("--v3-samples", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    v1_summary = json.loads(args.v1_summary.read_text(encoding="utf-8"))
    v1_threshold = float(v1_summary["risk_threshold"])
    ordinal_threshold = float(v1_summary["high_error_ordinal_threshold"])
    v1 = pd.read_csv(args.v1_scores)
    v3 = pd.read_csv(args.v3_samples)
    metrics = pd.read_csv(args.metrics)

    samples = v1[
        ["sample_id", "dataset", "domain", "condition", "risk_score"]
    ].rename(columns={"risk_score": "v1_risk_score"})
    samples = samples.merge(
        metrics[["sample_id", "ordinal_accuracy"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        v3[["sample_id", "failure_probability"]].rename(
            columns={"failure_probability": "v3_failure_probability"}
        ),
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )
    if len(samples) != len(v1) or len(samples) != len(v3):
        raise RuntimeError(
            f"Comparison matched {len(samples)} samples; V1={len(v1)}, V3={len(v3)}"
        )
    samples["high_error"] = samples["ordinal_accuracy"] < ordinal_threshold

    groups = {"combined": samples}
    groups.update(
        {f"dataset_{name}": frame for name, frame in samples.groupby("dataset")}
    )
    groups.update(
        {
            f"domain_{dataset}_{domain}": frame
            for (dataset, domain), frame in samples.groupby(["dataset", "domain"])
        }
    )
    comparison = {
        "v1_threshold": v1_threshold,
        "v3_threshold": 0.5,
        "ordinal_threshold": ordinal_threshold,
        "groups": {
            name: compare_group(frame, v1_threshold)
            for name, frame in groups.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison["groups"]["combined"], indent=2))


if __name__ == "__main__":
    main()
