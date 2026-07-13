from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.dual_detector import combine_routed_detector_scores
from depth_assignment.failure_detector import (
    average_precision,
    binary_metrics,
    roc_auc,
)
from depth_assignment.operating_profiles import (
    OperatingThresholds,
    load_operating_profile,
)


def summarize(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    flagged = scores >= 0.5
    false_positive = int(np.sum(~labels & flagged))
    true_negative = int(np.sum(~labels & ~flagged))
    return {
        "samples": float(len(labels)),
        "high_error_samples": float(labels.sum()),
        "flagged_samples": float(flagged.sum()),
        "true_positive": float(np.sum(labels & flagged)),
        "false_positive": float(false_positive),
        "false_negative": float(np.sum(labels & ~flagged)),
        "true_negative": float(true_negative),
        "auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "false_positive_rate": false_positive
        / max(false_positive + true_negative, 1),
        **binary_metrics(labels, scores, 0.5),
    }


def profile_scores(
    samples: pd.DataFrame,
    thresholds: OperatingThresholds,
) -> np.ndarray:
    return combine_routed_detector_scores(
        samples["instability_probability"].to_numpy(dtype=np.float64),
        thresholds.instability,
        samples["transparent_scene_probability"].to_numpy(dtype=np.float64),
        thresholds.scene,
        samples["transparent_error_probability"].to_numpy(dtype=np.float64),
        thresholds.transparent_error,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen operating profiles on labeled samples."
    )
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = pd.read_csv(args.samples)
    profile_document = json.loads(args.profiles.read_text(encoding="utf-8"))
    profile_names = list(profile_document["profiles"])
    labels = samples["high_error"].to_numpy(dtype=bool)
    scores_by_profile = {
        name: profile_scores(samples, load_operating_profile(args.profiles, name))
        for name in profile_names
    }

    groups = {"combined": samples.index.to_numpy()}
    groups.update(
        {
            f"dataset_{dataset}": frame.index.to_numpy()
            for dataset, frame in samples.groupby("dataset")
        }
    )
    evaluations = {
        name: {
            group_name: summarize(labels[indices], scores[indices])
            for group_name, indices in groups.items()
        }
        for name, scores in scores_by_profile.items()
    }

    baseline_flags = scores_by_profile["high_recall"] >= 0.5
    transitions = {}
    for name, scores in scores_by_profile.items():
        if name == "high_recall":
            continue
        flags = scores >= 0.5
        transitions[name] = {
            "false_alarms_removed": float(
                np.sum(~labels & baseline_flags & ~flags)
            ),
            "false_alarms_added": float(np.sum(~labels & ~baseline_flags & flags)),
            "detected_failures_lost": float(
                np.sum(labels & baseline_flags & ~flags)
            ),
            "failures_recovered": float(np.sum(labels & ~baseline_flags & flags)),
        }

    payload = {
        "version": 4,
        "samples": str(args.samples),
        "profiles": str(args.profiles),
        "evaluations": evaluations,
        "transitions_from_high_recall": transitions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                name: groups["combined"]
                for name, groups in evaluations.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
