from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.detector_calibration import (
    CalibratedFailureDetector,
    select_threshold_with_recall,
    stabilize_threshold_between_scores,
    train_weighted_logistic_detector,
)
from depth_assignment.dual_detector import (
    combine_guarded_rescue_routed_detector_scores,
)
from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.semantic_ensemble import fit_logit_blend_normalization

SCENE_PREFIX = "feature_scene_"
TOKEN_PREFIXES = ("feature_token_max_", "feature_token_std_")


def load_common_split(
    scene_path: Path,
    feature_path: Path,
    metric_path: Path,
) -> pd.DataFrame:
    scenes = pd.read_csv(scene_path)
    features = pd.read_csv(feature_path)
    metrics = pd.read_csv(metric_path)
    return scenes.merge(
        features[["sample_id", "feature_gamma_consistency_nmae"]],
        on="sample_id",
        validate="one_to_one",
    ).merge(
        metrics[["sample_id", "ordinal_accuracy"]],
        on="sample_id",
        validate="one_to_one",
    )


def load_cleargrasp_split(
    common: pd.DataFrame,
    token_path: Path,
) -> pd.DataFrame:
    tokens = pd.read_csv(token_path)
    token_columns = [
        "sample_id",
        *[
            column
            for column in tokens
            if column.startswith(TOKEN_PREFIXES)
        ],
    ]
    return common[common["dataset"] == "cleargrasp"].merge(
        tokens[token_columns], on="sample_id", validate="one_to_one"
    )


def classification_metrics(labels: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    true_positive = int(np.sum(labels & flagged))
    false_positive = int(np.sum(~labels & flagged))
    false_negative = int(np.sum(labels & ~flagged))
    true_negative = int(np.sum(~labels & ~flagged))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "samples": float(len(labels)),
        "high_error_samples": float(labels.sum()),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
        "true_negative": float(true_negative),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": false_positive
        / max(false_positive + true_negative, 1),
        "accuracy": (true_positive + true_negative) / max(len(labels), 1),
    }


def select_recall_preserving_thresholds(
    samples: pd.DataFrame,
    scene_threshold: float,
    min_recall: float,
    min_subgroup_recall: float,
) -> tuple[float, float, dict[str, float]]:
    labels = samples["high_error"].to_numpy(dtype=bool)
    scene = (
        samples["transparent_scene_probability"].to_numpy(dtype=np.float64)
        >= scene_threshold
    )
    instability = samples["v5_instability_probability"].to_numpy(dtype=np.float64)
    transparent = samples["v5_transparent_error_probability"].to_numpy(
        dtype=np.float64
    )
    instability_candidates = np.unique(
        np.concatenate(
            [
                instability[~scene],
                [np.nextafter(instability[~scene].max(), np.inf)],
            ]
        )
    )
    transparent_candidates = np.unique(
        np.concatenate(
            [
                transparent[scene],
                [np.nextafter(transparent[scene].max(), np.inf)],
            ]
        )
    )
    subgroups = [
        group.index.to_numpy()
        for _, group in samples.groupby(["dataset", "source", "domain"])
        if labels[group.index.to_numpy()].sum() >= 2
    ]
    best = None
    for instability_threshold in instability_candidates:
        ordinary_flag = (~scene) & (instability >= instability_threshold)
        for transparent_threshold in transparent_candidates:
            flagged = ordinary_flag | (scene & (transparent >= transparent_threshold))
            metrics = classification_metrics(labels, flagged)
            if metrics["recall"] < min_recall:
                continue
            if any(
                classification_metrics(labels[group], flagged[group])["recall"]
                < min_subgroup_recall
                for group in subgroups
            ):
                continue
            key = (metrics["false_positive"], -metrics["true_positive"])
            if best is None or key < best[0]:
                best = (
                    key,
                    float(instability_threshold),
                    float(transparent_threshold),
                    metrics,
                )
    if best is None:
        raise RuntimeError("No V5 threshold pair satisfies the recall constraints")
    return best[1], best[2], best[3]


def select_rescue_threshold(
    negative_scores: np.ndarray,
    max_false_positive_rate: float,
) -> tuple[float, dict[str, float]]:
    scores = np.asarray(negative_scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        raise ValueError("Rescue calibration requires known-good samples")
    candidates = np.unique(
        np.concatenate([scores, [np.nextafter(scores.max(), np.inf)]])
    )
    eligible = [
        float(threshold)
        for threshold in candidates
        if np.mean(scores >= threshold) <= max_false_positive_rate
    ]
    threshold = min(eligible)
    flagged = scores >= threshold
    return threshold, {
        "known_good_samples": float(len(scores)),
        "false_alarms": float(flagged.sum()),
        "false_positive_rate": float(flagged.mean()),
        "false_positive_rate_budget": max_false_positive_rate,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the V5 semantic/local failure detector."
    )
    parser.add_argument(
        "--gamma-model",
        type=Path,
        default=Path("models/failure_detector_v3_instability_final.json"),
    )
    parser.add_argument(
        "--scene-model",
        type=Path,
        default=Path("models/failure_detector_v3_transparent_scene_final.json"),
    )
    parser.add_argument(
        "--semantic-model-output",
        type=Path,
        default=Path("models/failure_detector_v5_diode_semantic.json"),
    )
    parser.add_argument(
        "--indoor-model-output",
        type=Path,
        default=Path("models/failure_detector_v5_indoor_scene.json"),
    )
    parser.add_argument(
        "--transparent-model-output",
        type=Path,
        default=Path("models/failure_detector_v5_transparent_error.json"),
    )
    parser.add_argument(
        "--config-output",
        type=Path,
        default=Path("models/failure_detector_v5.json"),
    )
    parser.add_argument(
        "--samples-output",
        type=Path,
        default=Path("results/failure_detector_v5_calibration_samples.csv"),
    )
    parser.add_argument("--gamma-weight", type=float, default=0.15)
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--min-subgroup-recall", type=float, default=0.70)
    parser.add_argument("--rescue-fpr-budget", type=float, default=0.08)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common_paths = {
        "train": (
            Path("results/detector_v2_train_scene_embeddings.csv"),
            Path("results/detector_v2_train_features.csv"),
            Path("results/detector_v2_train_metrics.csv"),
        ),
        "validation": (
            Path("results/detector_v2_validation_scene_embeddings.csv"),
            Path("results/detector_v2_validation_features.csv"),
            Path("results/detector_v2_validation_metrics.csv"),
        ),
        "development": (
            Path("results/detector_v2_test_scene_embeddings.csv"),
            Path("results/detector_v2_test_features.csv"),
            Path("results/detector_v2_test_metrics.csv"),
        ),
    }
    token_paths = {
        "train": Path("results/detector_v5_cleargrasp_train_token_statistics.csv"),
        "validation": Path(
            "results/detector_v5_cleargrasp_validation_token_statistics.csv"
        ),
        "development": Path(
            "results/detector_v5_cleargrasp_development_token_statistics.csv"
        ),
    }
    common = {
        name: load_common_split(*paths) for name, paths in common_paths.items()
    }
    cleargrasp = {
        name: load_cleargrasp_split(common[name], token_paths[name])
        for name in common
    }

    scene_columns = [
        column for column in common["train"] if column.startswith(SCENE_PREFIX)
    ]
    diode_train = common["train"][common["train"]["dataset"] == "diode"]
    diode_labels = diode_train["ordinal_accuracy"].to_numpy() < 0.8
    semantic = train_weighted_logistic_detector(
        diode_train[scene_columns], diode_labels, l2=10_000.0
    )
    indoor_scene = train_weighted_logistic_detector(
        diode_train[scene_columns],
        diode_train["domain"].eq("indoors").to_numpy(),
        l2=0.1,
    )
    gamma = CalibratedFailureDetector.load(args.gamma_model)
    blend = fit_logit_blend_normalization(
        gamma.predict_proba(diode_train),
        semantic.predict_proba(diode_train),
        args.gamma_weight,
    )
    semantic.save(args.semantic_model_output)

    transparent_columns = [
        column
        for column in cleargrasp["train"]
        if column.startswith(SCENE_PREFIX) or column.startswith(TOKEN_PREFIXES)
    ]
    cleargrasp_labels = (
        cleargrasp["train"]["ordinal_accuracy"].to_numpy() < 0.8
    )
    transparent_error = train_weighted_logistic_detector(
        cleargrasp["train"][transparent_columns],
        cleargrasp_labels,
        l2=0.1,
    )

    base_samples = {
        "validation": pd.read_csv(
            "results/failure_detector_v3_routed_validation_samples.csv"
        ),
        "development": pd.read_csv(
            "results/failure_detector_v3_routed_development_final_samples.csv"
        ),
    }
    calibration_frames = []
    branch_metrics = {}
    for name in ("validation", "development"):
        frame = base_samples[name].copy()
        frame["source"] = name
        frame["v5_instability_probability"] = frame["instability_probability"]
        frame["v5_transparent_error_probability"] = frame[
            "transparent_error_probability"
        ]
        common_frame = common[name]
        indoor_scores = indoor_scene.predict_proba(common_frame)
        indoor_mapping = dict(
            zip(common_frame["sample_id"], indoor_scores, strict=True)
        )
        frame["v5_indoor_scene_probability"] = frame["sample_id"].map(
            indoor_mapping
        )

        diode = common_frame[common_frame["dataset"] == "diode"]
        diode_scores = blend.predict(
            gamma.predict_proba(diode), semantic.predict_proba(diode)
        )
        diode_mapping = dict(zip(diode["sample_id"], diode_scores, strict=True))
        diode_mask = frame["dataset"] == "diode"
        frame.loc[diode_mask, "v5_instability_probability"] = frame.loc[
            diode_mask, "sample_id"
        ].map(diode_mapping)

        clear = cleargrasp[name]
        clear_scores = transparent_error.predict_proba(clear)
        clear_mapping = dict(zip(clear["sample_id"], clear_scores, strict=True))
        clear_mask = frame["dataset"] == "cleargrasp"
        frame.loc[clear_mask, "v5_transparent_error_probability"] = frame.loc[
            clear_mask, "sample_id"
        ].map(clear_mapping)

        branch_metrics[name] = {
            "diode_auc": roc_auc(
                diode["ordinal_accuracy"].to_numpy() < 0.8, diode_scores
            ),
            "diode_average_precision": average_precision(
                diode["ordinal_accuracy"].to_numpy() < 0.8, diode_scores
            ),
            "indoor_scene_auc": roc_auc(
                diode["domain"].eq("indoors").to_numpy(),
                indoor_scene.predict_proba(diode),
            ),
            "cleargrasp_auc": roc_auc(
                clear["ordinal_accuracy"].to_numpy() < 0.8, clear_scores
            ),
            "cleargrasp_average_precision": average_precision(
                clear["ordinal_accuracy"].to_numpy() < 0.8, clear_scores
            ),
        }
        calibration_frames.append(frame)

    calibration = pd.concat(calibration_frames, ignore_index=True)
    scene = CalibratedFailureDetector.load(args.scene_model)
    diode_calibration = calibration[calibration["dataset"] == "diode"]
    indoor_labels = diode_calibration["domain"].eq("indoors").to_numpy()
    raw_indoor_threshold, _ = select_threshold_with_recall(
        indoor_labels,
        diode_calibration["v5_indoor_scene_probability"].to_numpy(),
        target_recall=1.0,
    )
    indoor_threshold = stabilize_threshold_between_scores(
        diode_calibration["v5_indoor_scene_probability"].to_numpy(),
        raw_indoor_threshold,
    )
    indoor_scene = indoor_scene.with_threshold(indoor_threshold)
    indoor_scene.save(args.indoor_model_output)
    indoor_metrics = classification_metrics(
        indoor_labels,
        diode_calibration["v5_indoor_scene_probability"].to_numpy()
        >= indoor_threshold,
    )

    raw_instability_threshold, raw_transparent_threshold, raw_metrics = (
        select_recall_preserving_thresholds(
            calibration,
            scene.threshold,
            args.min_recall,
            args.min_subgroup_recall,
        )
    )
    scene_flagged = (
        calibration["transparent_scene_probability"].to_numpy()
        >= scene.threshold
    )
    instability_threshold = stabilize_threshold_between_scores(
        calibration.loc[~scene_flagged, "v5_instability_probability"].to_numpy(),
        raw_instability_threshold,
    )
    transparent_threshold = stabilize_threshold_between_scores(
        calibration.loc[
            scene_flagged, "v5_transparent_error_probability"
        ].to_numpy(),
        raw_transparent_threshold,
    )
    transparent_error = transparent_error.with_threshold(transparent_threshold)
    transparent_error.save(args.transparent_model_output)

    labels = calibration["high_error"].to_numpy(dtype=bool)
    primary_flagged = (~scene_flagged) & (
        calibration["v5_instability_probability"].to_numpy()
        >= instability_threshold
    )
    transparent_flagged = scene_flagged & (
        calibration["v5_transparent_error_probability"].to_numpy()
        >= transparent_threshold
    )
    calibration_without_rescue = classification_metrics(
        labels, primary_flagged | transparent_flagged
    )
    indoor_flagged = (
        calibration["v5_indoor_scene_probability"].to_numpy()
        >= indoor_threshold
    )
    rescue_reference = (
        ~scene_flagged
        & indoor_flagged
        & ~labels
        & ~primary_flagged
    )
    gamma_rescue_threshold, rescue_calibration = select_rescue_threshold(
        calibration.loc[rescue_reference, "instability_probability"].to_numpy(),
        args.rescue_fpr_budget,
    )
    calibration["failure_probability"] = (
        combine_guarded_rescue_routed_detector_scores(
            calibration["v5_instability_probability"].to_numpy(),
            instability_threshold,
            calibration["transparent_scene_probability"].to_numpy(),
            scene.threshold,
            calibration["v5_transparent_error_probability"].to_numpy(),
            transparent_threshold,
            calibration["v5_indoor_scene_probability"].to_numpy(),
            indoor_threshold,
            calibration["instability_probability"].to_numpy(),
            gamma_rescue_threshold,
        )
    )
    calibration["flagged"] = calibration["failure_probability"] >= 0.5
    calibration_metrics = classification_metrics(
        labels, calibration["flagged"].to_numpy()
    )
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    calibration.to_csv(args.samples_output, index=False)

    config = {
        "version": 5,
        "architecture": (
            "semantic_instability_with_guarded_gamma_rescue_and_"
            "local_transparent_error"
        ),
        "routing": "exclusive_by_transparent_scene_with_indoor_rescue",
        "models": {
            "gamma": str(args.gamma_model),
            "diode_semantic": str(args.semantic_model_output),
            "indoor_scene": str(args.indoor_model_output),
            "transparent_scene": str(args.scene_model),
            "transparent_error": str(args.transparent_model_output),
        },
        "instability_blend": blend.to_dict(),
        "thresholds": {
            "instability": instability_threshold,
            "indoor_scene": indoor_threshold,
            "gamma_rescue": gamma_rescue_threshold,
            "scene": scene.threshold,
            "transparent_error": transparent_threshold,
        },
        "raw_selected_thresholds": {
            "instability": raw_instability_threshold,
            "indoor_scene": raw_indoor_threshold,
            "transparent_error": raw_transparent_threshold,
        },
        "threshold_stabilization": "midpoint_between_adjacent_calibration_scores",
        "feature_spec": {
            "diode_semantic": "scene_embedding",
            "indoor_scene": "scene_embedding",
            "transparent_error": ["scene_embedding", "token_max", "token_std"],
        },
        "selection": {
            "min_recall": args.min_recall,
            "min_subgroup_recall": args.min_subgroup_recall,
            "rescue_false_positive_rate_budget": args.rescue_fpr_budget,
        },
        "branch_metrics": branch_metrics,
        "indoor_scene_calibration": indoor_metrics,
        "rescue_calibration": rescue_calibration,
        "calibration_before_threshold_stabilization": raw_metrics,
        "calibration_without_rescue": calibration_without_rescue,
        "calibration": calibration_metrics,
    }
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
