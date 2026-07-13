from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from depth_assignment.dual_detector import (
    combine_guarded_rescue_routed_detector_scores,
)
from depth_assignment.failure_detector import (
    average_precision,
    binary_metrics,
    roc_auc,
)
from depth_assignment.v5_detector import V5FailureDetector

KEYS = ["sample_id", "dataset", "split", "domain", "condition"]


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    scores = frame["failure_probability"].to_numpy(dtype=np.float64)
    flagged = frame["flagged"].to_numpy(dtype=bool)
    false_positive = int(np.sum(~labels & flagged))
    true_negative = int(np.sum(~labels & ~flagged))
    return {
        "samples": float(len(frame)),
        "high_error_samples": float(labels.sum()),
        "flagged_samples": float(flagged.sum()),
        "true_positive": float(np.sum(labels & flagged)),
        "false_positive": float(false_positive),
        "false_negative": float(np.sum(labels & ~flagged)),
        "true_negative": float(true_negative),
        "auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "risk_error_spearman": float(
            spearmanr(scores, 1.0 - frame["spearman"]).statistic
        ),
        "false_positive_rate": false_positive
        / max(false_positive + true_negative, 1),
        **binary_metrics(labels, scores, 0.5),
    }


def metric_delta(
    current: dict[str, float], baseline: dict[str, float]
) -> dict[str, float]:
    keys = [
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "accuracy",
    ]
    return {
        key: float(current[key] - baseline[key])
        for key in keys
        if key in current and key in baseline
    }


def transition_counts(
    labels: np.ndarray,
    baseline_flags: np.ndarray,
    current_flags: np.ndarray,
) -> dict[str, float]:
    return {
        "false_alarms_removed": float(
            np.sum(~labels & baseline_flags & ~current_flags)
        ),
        "false_alarms_added": float(
            np.sum(~labels & ~baseline_flags & current_flags)
        ),
        "detected_failures_lost": float(
            np.sum(labels & baseline_flags & ~current_flags)
        ),
        "failures_recovered": float(
            np.sum(labels & ~baseline_flags & current_flags)
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen V5 detector and compare it with V3/V4."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("models/failure_detector_v5.json")
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/detector_v3_audit_features.csv"),
    )
    parser.add_argument(
        "--scenes",
        type=Path,
        default=Path("results/detector_v3_audit_scene_embeddings.csv"),
    )
    parser.add_argument(
        "--tokens",
        type=Path,
        default=Path(
            "results/detector_v5_cleargrasp_audit_token_statistics.csv"
        ),
    )
    parser.add_argument(
        "--base-samples",
        type=Path,
        default=Path("results/failure_detector_v3_routed_audit_samples.csv"),
    )
    parser.add_argument(
        "--v3-summary",
        type=Path,
        default=Path("results/failure_detector_v3_routed_audit_summary.json"),
    )
    parser.add_argument(
        "--v4-comparison",
        type=Path,
        default=Path("results/failure_detector_v3_vs_v4_audit_comparison.json"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path(
            "results/failure_detector_v3_v4_v5_audit_comparison.json"
        ),
    )
    parser.add_argument(
        "--samples-output",
        type=Path,
        default=Path("results/failure_detector_v5_audit_samples.csv"),
    )
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = V5FailureDetector.load(args.config)
    base = pd.read_csv(args.base_samples).rename(
        columns={
            "failure_probability": "failure_probability_v3",
            "flagged": "flagged_v3",
        }
    )
    features = pd.read_csv(args.features)
    scenes = pd.read_csv(args.scenes)
    tokens = pd.read_csv(args.tokens)

    features = features[features["status"] == "ok"]
    scenes = scenes[scenes["status"] == "ok"]
    tokens = tokens[tokens["status"] == "ok"]
    scene_feature_names = sorted(
        set(detector.semantic.feature_names)
        | set(detector.indoor_scene.feature_names)
        | set(detector.scene.feature_names)
        | {
            name
            for name in detector.transparent_error.feature_names
            if name.startswith("feature_scene_")
        }
    )
    token_feature_names = [
        name
        for name in detector.transparent_error.feature_names
        if name.startswith("feature_token_")
    ]
    samples = base.merge(
        features[KEYS + detector.gamma.feature_names],
        on=KEYS,
        validate="one_to_one",
    ).merge(
        scenes[KEYS + scene_feature_names],
        on=KEYS,
        validate="one_to_one",
    ).merge(
        tokens[KEYS + token_feature_names],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    gamma_scores = detector.gamma.predict_proba(samples)
    samples["v5_gamma_probability"] = gamma_scores
    semantic_scores = detector.semantic.predict_proba(samples)
    samples["v5_instability_probability"] = detector.blend.predict(
        gamma_scores, semantic_scores
    )
    samples["v5_transparent_scene_probability"] = detector.scene.predict_proba(
        samples
    )
    samples["v5_indoor_scene_probability"] = detector.indoor_scene.predict_proba(
        samples
    )
    samples["v5_transparent_error_probability"] = (
        detector.transparent_error.predict_proba(samples)
    )
    samples["failure_probability"] = combine_guarded_rescue_routed_detector_scores(
        samples["v5_instability_probability"].to_numpy(),
        detector.instability_threshold,
        samples["v5_transparent_scene_probability"].to_numpy(),
        detector.scene_threshold,
        samples["v5_transparent_error_probability"].to_numpy(),
        detector.transparent_error_threshold,
        samples["v5_indoor_scene_probability"].to_numpy(),
        detector.indoor_threshold,
        samples["v5_gamma_probability"].to_numpy(),
        detector.gamma_rescue_threshold,
    )
    samples["high_error"] = (
        samples["ordinal_accuracy"] < args.ordinal_threshold
    )
    samples["flagged"] = samples["failure_probability"] >= 0.5
    transparent_scene = (
        samples["v5_transparent_scene_probability"] >= detector.scene_threshold
    )
    samples["reason"] = np.select(
        [
            transparent_scene
            & (
                samples["v5_transparent_error_probability"]
                >= detector.transparent_error_threshold
            ),
            ~transparent_scene
            & (
                samples["v5_instability_probability"]
                >= detector.instability_threshold
            ),
            ~transparent_scene
            & (
                samples["v5_indoor_scene_probability"]
                >= detector.indoor_threshold
            )
            & (
                samples["v5_gamma_probability"]
                >= detector.gamma_rescue_threshold
            ),
        ],
        [
            "transparent_scene_error",
            "semantic_gamma_instability",
            "indoor_gamma_rescue",
        ],
        default="none",
    )

    groups = {"combined": samples}
    groups.update(
        {
            f"dataset_{dataset}": frame
            for dataset, frame in samples.groupby("dataset")
        }
    )
    groups.update(
        {
            f"dataset_{dataset}_domain_{domain}": frame
            for (dataset, domain), frame in samples.groupby(
                ["dataset", "domain"]
            )
        }
    )
    evaluation = {name: summarize(frame) for name, frame in groups.items()}
    diode = samples[samples["dataset"] == "diode"]
    cleargrasp = samples[samples["dataset"] == "cleargrasp"]
    scene_labels = samples["dataset"].to_numpy() == "cleargrasp"

    v3_document = json.loads(args.v3_summary.read_text(encoding="utf-8"))
    v4_document = json.loads(args.v4_comparison.read_text(encoding="utf-8"))
    v3_metrics = v3_document["test"]["combined"]
    v4_metrics = v4_document["evaluations"]["balanced"]["combined"]
    combined = evaluation["combined"]
    labels = samples["high_error"].to_numpy(dtype=bool)
    v3_flags = samples["flagged_v3"].to_numpy(dtype=bool)
    current_flags = samples["flagged"].to_numpy(dtype=bool)

    summary = {
        "version": 5,
        "architecture": (
            "semantic_instability_with_guarded_gamma_rescue_and_"
            "local_transparent_error"
        ),
        "routing": "exclusive_by_transparent_scene_with_indoor_rescue",
        "ordinal_threshold": args.ordinal_threshold,
        "thresholds": {
            "instability": detector.instability_threshold,
            "indoor_scene": detector.indoor_threshold,
            "gamma_rescue": detector.gamma_rescue_threshold,
            "scene": detector.scene_threshold,
            "transparent_error": detector.transparent_error_threshold,
        },
        "scene_detection": {
            "auc": roc_auc(
                scene_labels,
                samples["v5_transparent_scene_probability"].to_numpy(),
            ),
            "average_precision": average_precision(
                scene_labels,
                samples["v5_transparent_scene_probability"].to_numpy(),
            ),
            **binary_metrics(
                scene_labels,
                samples["v5_transparent_scene_probability"].to_numpy(),
                detector.scene_threshold,
            ),
        },
        "indoor_scene_detection": {
            "auc": roc_auc(
                diode["domain"].eq("indoors").to_numpy(),
                diode["v5_indoor_scene_probability"].to_numpy(),
            ),
            "average_precision": average_precision(
                diode["domain"].eq("indoors").to_numpy(),
                diode["v5_indoor_scene_probability"].to_numpy(),
            ),
            **binary_metrics(
                diode["domain"].eq("indoors").to_numpy(),
                diode["v5_indoor_scene_probability"].to_numpy(),
                detector.indoor_threshold,
            ),
        },
        "diode_instability_branch": {
            "auc": roc_auc(
                diode["high_error"].to_numpy(),
                diode["failure_probability"].to_numpy(),
            ),
            "average_precision": average_precision(
                diode["high_error"].to_numpy(),
                diode["failure_probability"].to_numpy(),
            ),
            **binary_metrics(
                diode["high_error"].to_numpy(),
                diode["failure_probability"].to_numpy(),
                0.5,
            ),
        },
        "cleargrasp_transparent_error_branch": {
            "auc": roc_auc(
                cleargrasp["high_error"].to_numpy(),
                cleargrasp["v5_transparent_error_probability"].to_numpy(),
            ),
            "average_precision": average_precision(
                cleargrasp["high_error"].to_numpy(),
                cleargrasp["v5_transparent_error_probability"].to_numpy(),
            ),
            **binary_metrics(
                cleargrasp["high_error"].to_numpy(),
                cleargrasp["v5_transparent_error_probability"].to_numpy(),
                detector.transparent_error_threshold,
            ),
        },
        "audit": evaluation,
        "comparison": {
            "v3_high_recall": v3_metrics,
            "v4_balanced": v4_metrics,
            "v5_recall_preserving": combined,
            "v5_minus_v3": metric_delta(combined, v3_metrics),
            "v5_minus_v4_balanced": metric_delta(combined, v4_metrics),
            "transitions_from_v3": transition_counts(
                labels, v3_flags, current_flags
            ),
        },
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    output_columns = KEYS + [
        "image_path",
        "spearman",
        "ordinal_accuracy",
        "v5_gamma_probability",
        "v5_instability_probability",
        "v5_indoor_scene_probability",
        "v5_transparent_scene_probability",
        "v5_transparent_error_probability",
        "failure_probability",
        "high_error",
        "flagged",
        "reason",
        "risk_map_path",
    ]
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    samples[output_columns].to_csv(args.samples_output, index=False)
    print(json.dumps(summary["comparison"], indent=2))


if __name__ == "__main__":
    main()
