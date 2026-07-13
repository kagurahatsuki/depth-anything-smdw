from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.detector_calibration import (
    CalibratedFailureDetector,
    select_threshold_with_recall,
)
from depth_assignment.failure_detector import select_f1_threshold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate routed-detector thresholds on development samples."
    )
    parser.add_argument(
        "--samples",
        type=Path,
        action="append",
        required=True,
        help="A validation/development samples CSV; repeat for multiple files.",
    )
    parser.add_argument("--instability-model", type=Path, required=True)
    parser.add_argument("--scene-model", type=Path, required=True)
    parser.add_argument("--transparent-error-model", type=Path, required=True)
    parser.add_argument("--output-instability-model", type=Path, required=True)
    parser.add_argument("--output-scene-model", type=Path, required=True)
    parser.add_argument("--output-transparent-error-model", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--instability-target-recall", type=float, default=0.80)
    parser.add_argument("--transparent-target-recall", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = pd.concat(
        [pd.read_csv(path) for path in args.samples], ignore_index=True
    )
    required = {
        "dataset",
        "high_error",
        "instability_probability",
        "transparent_scene_probability",
        "transparent_error_probability",
    }
    missing = sorted(required - set(samples.columns))
    if missing:
        raise ValueError(f"Missing calibration columns: {missing}")

    diode = samples[samples["dataset"] == "diode"]
    cleargrasp = samples[samples["dataset"] == "cleargrasp"]
    instability_threshold, instability_metrics = select_threshold_with_recall(
        diode["high_error"].to_numpy(dtype=bool),
        diode["instability_probability"].to_numpy(dtype=np.float64),
        args.instability_target_recall,
    )
    scene_labels = samples["dataset"].to_numpy() == "cleargrasp"
    scene_threshold, scene_metrics = select_f1_threshold(
        scene_labels,
        samples["transparent_scene_probability"].to_numpy(dtype=np.float64),
    )
    transparent_threshold, transparent_metrics = select_threshold_with_recall(
        cleargrasp["high_error"].to_numpy(dtype=bool),
        cleargrasp["transparent_error_probability"].to_numpy(dtype=np.float64),
        args.transparent_target_recall,
    )

    instability = CalibratedFailureDetector.load(args.instability_model)
    scene = CalibratedFailureDetector.load(args.scene_model)
    transparent_error = CalibratedFailureDetector.load(
        args.transparent_error_model
    )
    instability.with_threshold(instability_threshold).save(
        args.output_instability_model
    )
    scene.with_threshold(scene_threshold).save(args.output_scene_model)
    transparent_error.with_threshold(transparent_threshold).save(
        args.output_transparent_error_model
    )

    summary = {
        "version": 3,
        "sample_files": [str(path) for path in args.samples],
        "samples": int(len(samples)),
        "instability_threshold": instability_threshold,
        "instability_metrics": instability_metrics,
        "scene_threshold": scene_threshold,
        "scene_metrics": scene_metrics,
        "transparent_error_threshold": transparent_threshold,
        "transparent_error_metrics": transparent_metrics,
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
