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
from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import (
    classification_metrics,
    grouped_oof_scores,
)

V1_MODEL = "LiheYoung/depth-anything-small-hf"
V1_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
V2_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
V2_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"


def prefixed_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(column for column in frame if column.startswith(f"feature_{prefix}_"))


def ordinary_feature_names(frame: pd.DataFrame) -> list[str]:
    names = []
    for prefix in ("structure", "blur", "flip", "gamma", "resample", "v2"):
        names.extend(prefixed_columns(frame, prefix))
    names = sorted(set(names))
    if not prefixed_columns(frame, "v2"):
        raise ValueError("V6 training requires cross-version disagreement features")
    return names


def merge_training_inputs(
    features_path: Path,
    metrics_path: Path,
    ordinal_threshold: float,
) -> pd.DataFrame:
    features = pd.read_csv(features_path)
    if "status" in features:
        features = features[features["status"] == "ok"].copy()
    metrics = pd.read_csv(metrics_path)
    metric_columns = ["sample_id", "image_path", "ordinal_accuracy"]
    merged = features.merge(
        metrics[metric_columns],
        on=["sample_id", "image_path"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(features) or len(merged) != len(metrics):
        raise RuntimeError("V6 feature and metric tables do not match one-to-one")
    merged["high_error"] = merged["ordinal_accuracy"] < ordinal_threshold
    return merged


def depth_quality_comparison(
    v1_metrics: pd.DataFrame,
    v2_metrics: pd.DataFrame,
    ordinal_threshold: float,
) -> dict[str, object]:
    merged = v1_metrics[["sample_id", "dataset", "ordinal_accuracy"]].merge(
        v2_metrics[["sample_id", "ordinal_accuracy"]],
        on="sample_id",
        suffixes=("_v1", "_v2"),
        validate="one_to_one",
    )
    output = {}
    for dataset, group in merged.groupby("dataset", sort=True):
        v1 = group["ordinal_accuracy_v1"].to_numpy(dtype=np.float64)
        v2 = group["ordinal_accuracy_v2"].to_numpy(dtype=np.float64)
        output[str(dataset)] = {
            "samples": len(group),
            "v1_mean_ordinal_accuracy": float(v1.mean()),
            "v2_mean_ordinal_accuracy": float(v2.mean()),
            "v1_high_error_samples": int((v1 < ordinal_threshold).sum()),
            "v2_high_error_samples": int((v2 < ordinal_threshold).sum()),
            "v1_failures_recovered_by_v2": int(
                ((v1 < ordinal_threshold) & (v2 >= ordinal_threshold)).sum()
            ),
            "new_v2_failures": int(
                ((v1 >= ordinal_threshold) & (v2 < ordinal_threshold)).sum()
            ),
            "v2_better_fraction": float(np.mean(v2 > v1)),
        }
    return output


def scene_route_audit(
    embeddings: pd.DataFrame,
    model: CalibratedFailureDetector,
) -> dict[str, object]:
    scores = model.predict_proba(embeddings)
    labels = embeddings["dataset"].eq("cleargrasp").to_numpy()
    metrics = classification_metrics(labels, scores >= model.threshold)
    return {
        "protocol": "development_dataset_route_audit_not_independent_test",
        "threshold": model.threshold,
        "metrics": metrics,
        "minimum_cleargrasp_score": float(scores[labels].min()),
        "maximum_diode_score": float(scores[~labels].max()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the ordinary-scene branch of the V6 failure detector."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/detector_v6_all_features.csv"),
    )
    parser.add_argument(
        "--v1-metrics",
        type=Path,
        default=Path("results/detector_v6_baseline_metrics.csv"),
    )
    parser.add_argument(
        "--v2-metrics",
        type=Path,
        default=Path("results/detector_v6_v2_metrics.csv"),
    )
    parser.add_argument(
        "--nested-summary",
        type=Path,
        default=Path("results/v6_all_r95/v6_ablation_summary.json"),
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/failure_detector_v6_ordinary.json"),
    )
    parser.add_argument(
        "--config-output",
        type=Path,
        default=Path("models/failure_detector_v6.json"),
    )
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=Path("results/failure_detector_v6_ordinary_oof.csv"),
    )
    parser.add_argument(
        "--scene-model",
        type=Path,
        default=Path("models/failure_detector_v3_transparent_scene_final.json"),
    )
    parser.add_argument(
        "--scene-embeddings",
        type=Path,
        default=Path("results/detector_v6_scene_embeddings.csv"),
    )
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--l2", type=float, action="append")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = merge_training_inputs(
        args.features,
        args.v1_metrics,
        args.ordinal_threshold,
    )
    ordinary = frame[frame["dataset"] == "diode"].reset_index(drop=True)
    features = ordinary_feature_names(ordinary)
    labels = ordinary["high_error"].to_numpy(dtype=bool)
    l2_values = tuple(args.l2 or (0.1, 1.0, 10.0, 100.0))
    candidates = []
    best = None
    for l2 in l2_values:
        result = grouped_oof_scores(
            ordinary,
            features,
            n_splits=args.folds,
            l2=l2,
        )
        ap = average_precision(labels, result.scores)
        auc = roc_auc(labels, result.scores)
        candidate = {
            "l2": l2,
            "average_precision": ap,
            "roc_auc": auc,
            "folds": result.folds,
        }
        candidates.append(candidate)
        key = (ap, auc, l2)
        if best is None or key > best[0]:
            best = (key, l2, result.scores)
    if best is None:
        raise RuntimeError("No valid V6 OOF model")

    _, selected_l2, oof_scores = best
    raw_threshold, threshold_selection = select_threshold_with_recall(
        labels,
        oof_scores,
        args.target_recall,
    )
    threshold = stabilize_threshold_between_scores(oof_scores, raw_threshold)
    oof_metrics = classification_metrics(labels, oof_scores >= threshold)
    model = train_weighted_logistic_detector(
        ordinary[features],
        labels,
        l2=selected_l2,
    ).with_threshold(threshold)
    model.save(args.model_output)

    oof = ordinary[
        [
            "sample_id",
            "dataset",
            "domain",
            "strict_group_id",
            "ordinal_accuracy",
            "high_error",
        ]
    ].copy()
    oof["risk_score"] = oof_scores
    oof["threshold"] = threshold
    oof["flagged"] = oof_scores >= threshold
    args.oof_output.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.oof_output, index=False)

    nested = json.loads(args.nested_summary.read_text(encoding="utf-8"))
    quality = depth_quality_comparison(
        pd.read_csv(args.v1_metrics),
        pd.read_csv(args.v2_metrics),
        args.ordinal_threshold,
    )
    route_audit = scene_route_audit(
        pd.read_csv(args.scene_embeddings, low_memory=False),
        CalibratedFailureDetector.load(args.scene_model),
    )
    config = {
        "version": 6,
        "architecture": "cross_version_disagreement_with_transparent_v2_route",
        "models": {
            "v1": {"model_id": V1_MODEL, "revision": V1_REVISION},
            "v2": {"model_id": V2_MODEL, "revision": V2_REVISION},
            "ordinary_failure_detector": args.model_output.as_posix(),
            "transparent_scene_detector": args.scene_model.as_posix(),
        },
        "routing": {
            "transparent_scene": "use_v2_without_claiming_v1_error_classification",
            "ordinary_scene": "score_v1_failure_with_all_tta_v2",
            "ordinary_failure_fallback": "optional_v2",
        },
        "feature_spec": {
            "variant": "all_tta_v2",
            "feature_count": len(features),
            "features": features,
            "transforms": ["blur", "flip", "gamma", "resample"],
        },
        "training": {
            "dataset": "DIODE full validation set",
            "samples": len(ordinary),
            "strict_groups": int(ordinary["strict_group_id"].nunique()),
            "ordinal_error_threshold": args.ordinal_threshold,
            "selected_l2": selected_l2,
            "l2_selection": "five-fold strict-group out-of-fold average precision",
            "l2_candidates": candidates,
            "target_oof_recall": args.target_recall,
            "raw_oof_threshold": raw_threshold,
            "stabilized_oof_threshold": threshold,
            "threshold_selection_metrics": threshold_selection,
            "oof_metrics": oof_metrics,
        },
        "validation": {
            "protocol": "development_only_nested_group_cross_validation",
            "independent_final_test": False,
            "ordinary_nested_result": nested["datasets"]["all_tta_v2"]["diode"],
            "transparent_detector_result": nested["datasets"]["all_tta_v2"][
                "cleargrasp"
            ],
            "development_route_audit": route_audit,
            "depth_quality_comparison": quality,
            "limitation": (
                "Variant selection reused development outer folds; a new independent "
                "scene-level test set is required for a final performance claim."
            ),
        },
    }
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
