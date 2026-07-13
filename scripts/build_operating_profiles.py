from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.detector_calibration import CalibratedFailureDetector


def routed_flags(
    frame: pd.DataFrame,
    instability_threshold: float,
    scene_threshold: float,
    transparent_error_threshold: float,
) -> np.ndarray:
    return (
        frame["instability_probability"].to_numpy(dtype=np.float64)
        >= instability_threshold
    ) | (
        (
            frame["transparent_scene_probability"].to_numpy(dtype=np.float64)
            >= scene_threshold
        )
        & (
            frame["transparent_error_probability"].to_numpy(dtype=np.float64)
            >= transparent_error_threshold
        )
    )


def classification_metrics(
    labels: np.ndarray,
    flagged: np.ndarray,
    *,
    beta: float = 1.0,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    true_positive = int(np.sum(labels & flagged))
    false_positive = int(np.sum(~labels & flagged))
    false_negative = int(np.sum(labels & ~flagged))
    true_negative = int(np.sum(~labels & ~flagged))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    beta_squared = beta**2
    f_beta = (
        (1.0 + beta_squared)
        * precision
        * recall
        / max(beta_squared * precision + recall, 1e-12)
    )
    return {
        "samples": float(len(labels)),
        "high_error_samples": float(labels.sum()),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
        "true_negative": float(true_negative),
        "precision": precision,
        "recall": recall,
        "f_beta": f_beta,
        "false_positive_rate": false_positive
        / max(false_positive + true_negative, 1),
        "accuracy": (true_positive + true_negative) / max(len(labels), 1),
    }


def subgroup_metrics(
    frame: pd.DataFrame,
    labels: np.ndarray,
    flagged: np.ndarray,
) -> dict[str, dict[str, float]]:
    output = {}
    for key, group in frame.groupby(["dataset", "source", "domain"], sort=True):
        indices = group.index.to_numpy()
        if labels[indices].sum() < 2:
            continue
        name = "/".join(str(value) for value in key)
        output[name] = classification_metrics(labels[indices], flagged[indices])
    return output


def candidate_thresholds(scores: pd.Series) -> np.ndarray:
    values = scores.to_numpy(dtype=np.float64)
    return np.unique(np.concatenate([values, [np.nextafter(values.max(), np.inf)]]))


def evaluate_candidate(
    frame: pd.DataFrame,
    labels: np.ndarray,
    instability_threshold: float,
    scene_threshold: float,
    transparent_error_threshold: float,
    beta: float = 1.0,
) -> tuple[dict[str, float], np.ndarray]:
    flagged = routed_flags(
        frame,
        instability_threshold,
        scene_threshold,
        transparent_error_threshold,
    )
    return classification_metrics(labels, flagged, beta=beta), flagged


def select_balanced_profile(
    frame: pd.DataFrame,
    scene_threshold: float,
    min_diode_recall: float,
    min_cleargrasp_recall: float,
    min_subgroup_recall: float,
) -> tuple[float, float, dict[str, float], np.ndarray]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    diode = frame["dataset"].to_numpy() == "diode"
    cleargrasp = ~diode
    subgroups = [
        group.index.to_numpy()
        for _, group in frame.groupby(["dataset", "source", "domain"])
        if labels[group.index.to_numpy()].sum() >= 2
    ]
    best = None
    for instability_threshold in candidate_thresholds(
        frame["instability_probability"]
    ):
        for transparent_threshold in candidate_thresholds(
            frame["transparent_error_probability"]
        ):
            metrics, flagged = evaluate_candidate(
                frame,
                labels,
                float(instability_threshold),
                scene_threshold,
                float(transparent_threshold),
            )
            diode_metrics = classification_metrics(labels[diode], flagged[diode])
            cleargrasp_metrics = classification_metrics(
                labels[cleargrasp], flagged[cleargrasp]
            )
            if diode_metrics["recall"] < min_diode_recall:
                continue
            if cleargrasp_metrics["recall"] < min_cleargrasp_recall:
                continue
            if any(
                classification_metrics(labels[group], flagged[group])["recall"]
                < min_subgroup_recall
                for group in subgroups
            ):
                continue
            key = (
                metrics["false_positive"],
                -metrics["true_positive"],
                -metrics["f_beta"],
            )
            if best is None or key < best[0]:
                best = (
                    key,
                    float(instability_threshold),
                    float(transparent_threshold),
                    metrics,
                    flagged,
                )
    if best is None:
        raise RuntimeError("No balanced operating point satisfies the constraints")
    return best[1], best[2], best[3], best[4]


def select_low_false_positive_profile(
    frame: pd.DataFrame,
    scene_threshold: float,
    beta: float,
) -> tuple[float, float, dict[str, float], np.ndarray]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    best = None
    for instability_threshold in candidate_thresholds(
        frame["instability_probability"]
    ):
        for transparent_threshold in candidate_thresholds(
            frame["transparent_error_probability"]
        ):
            metrics, flagged = evaluate_candidate(
                frame,
                labels,
                float(instability_threshold),
                scene_threshold,
                float(transparent_threshold),
                beta=beta,
            )
            key = (
                metrics["f_beta"],
                metrics["precision"],
                -metrics["false_positive"],
                metrics["recall"],
            )
            if best is None or key > best[0]:
                best = (
                    key,
                    float(instability_threshold),
                    float(transparent_threshold),
                    metrics,
                    flagged,
                )
    if best is None:
        raise RuntimeError("No low-false-positive operating point was found")
    return best[1], best[2], best[3], best[4]


def profile_payload(
    frame: pd.DataFrame,
    labels: np.ndarray,
    instability_threshold: float,
    scene_threshold: float,
    transparent_error_threshold: float,
    beta: float = 1.0,
) -> dict[str, object]:
    metrics, flagged = evaluate_candidate(
        frame,
        labels,
        instability_threshold,
        scene_threshold,
        transparent_error_threshold,
        beta=beta,
    )
    return {
        "thresholds": {
            "instability": instability_threshold,
            "scene": scene_threshold,
            "transparent_error": transparent_error_threshold,
        },
        "calibration": metrics,
        "subgroups": subgroup_metrics(frame, labels, flagged),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build reproducible failure-detector operating profiles."
    )
    parser.add_argument("--samples", type=Path, action="append", required=True)
    parser.add_argument("--instability-model", type=Path, required=True)
    parser.add_argument("--scene-model", type=Path, required=True)
    parser.add_argument("--transparent-error-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-diode-recall", type=float, default=0.75)
    parser.add_argument("--min-cleargrasp-recall", type=float, default=0.80)
    parser.add_argument("--min-subgroup-recall", type=float, default=0.70)
    parser.add_argument("--low-fp-beta", type=float, default=0.50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = []
    for path in args.samples:
        frame = pd.read_csv(path)
        frame["source"] = path.stem
        frames.append(frame)
    samples = pd.concat(frames, ignore_index=True)
    labels = samples["high_error"].to_numpy(dtype=bool)

    instability = CalibratedFailureDetector.load(args.instability_model)
    scene = CalibratedFailureDetector.load(args.scene_model)
    transparent_error = CalibratedFailureDetector.load(
        args.transparent_error_model
    )
    balanced_instability, balanced_transparent, _, _ = select_balanced_profile(
        samples,
        scene.threshold,
        args.min_diode_recall,
        args.min_cleargrasp_recall,
        args.min_subgroup_recall,
    )
    low_fp_instability, low_fp_transparent, _, _ = (
        select_low_false_positive_profile(
            samples,
            scene.threshold,
            args.low_fp_beta,
        )
    )

    payload = {
        "version": 4,
        "architecture": "shared_weights_multiple_operating_profiles",
        "default_profile": "balanced",
        "calibration_sources": [str(path) for path in args.samples],
        "selection": {
            "balanced": {
                "min_diode_recall": args.min_diode_recall,
                "min_cleargrasp_recall": args.min_cleargrasp_recall,
                "min_subgroup_recall": args.min_subgroup_recall,
            },
            "low_false_positive": {"f_beta": args.low_fp_beta},
        },
        "profiles": {
            "high_recall": profile_payload(
                samples,
                labels,
                instability.threshold,
                scene.threshold,
                transparent_error.threshold,
            ),
            "balanced": profile_payload(
                samples,
                labels,
                balanced_instability,
                scene.threshold,
                balanced_transparent,
            ),
            "low_false_positive": profile_payload(
                samples,
                labels,
                low_fp_instability,
                scene.threshold,
                low_fp_transparent,
                beta=args.low_fp_beta,
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    concise = {
        name: profile["calibration"] for name, profile in payload["profiles"].items()
    }
    print(json.dumps(concise, indent=2))


if __name__ == "__main__":
    main()
