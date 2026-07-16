from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from depth_assignment.detector_calibration import select_threshold_with_recall
from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import build_group_folds, classification_metrics
from depth_assignment.nonlinear_model import NonlinearFailureDetector
from depth_assignment.nonlinear_validation import (
    build_estimator,
    estimator_candidates,
    normalize_scores,
    raw_estimator_scores,
)

V1_MODEL = "LiheYoung/depth-anything-small-hf"
V1_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
V2_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
V2_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
DPT_MODEL = "Intel/dpt-hybrid-midas"
DPT_REVISION = "11eaf7a1cf4bd70740697dbc216f98980c0aeb03"


def prefixed_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(column for column in frame if column.startswith(f"feature_{prefix}_"))


def feature_names(frame: pd.DataFrame) -> list[str]:
    prefixes = ("structure", "blur", "flip", "gamma", "resample", "v2", "dpt")
    names = sorted(sum([prefixed_columns(frame, prefix) for prefix in prefixes], []))
    for required in ("v2", "dpt"):
        if not prefixed_columns(frame, required):
            raise ValueError(f"V7 training requires {required} disagreement features")
    return names


def load_training_frame(features_path: Path, metrics_path: Path) -> pd.DataFrame:
    features = pd.read_csv(features_path, low_memory=False)
    if "status" in features:
        features = features[features["status"] == "ok"].copy()
    metrics = pd.read_csv(metrics_path, low_memory=False)
    frame = features.merge(
        metrics[["sample_id", "image_path", "ordinal_accuracy"]],
        on=["sample_id", "image_path"],
        validate="one_to_one",
    )
    if len(frame) != len(features) or len(frame) != len(metrics):
        raise RuntimeError("V7 training inputs do not match one-to-one")
    frame["high_error"] = frame["ordinal_accuracy"] < 0.8
    return frame


def grouped_candidate_scores(
    frame: pd.DataFrame,
    names: list[str],
    parameters: dict[str, object],
    *,
    folds: int,
    random_state: int,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    labels = frame["high_error"].to_numpy(dtype=bool)
    scores = np.full(len(frame), np.nan, dtype=np.float64)
    details = []
    for fold_index, validation_groups in enumerate(build_group_folds(frame, folds)):
        validation = frame["strict_group_id"].astype(str).isin(validation_groups).to_numpy()
        estimator = build_estimator(
            "extra_trees",
            parameters,
            random_state=random_state + fold_index,
        )
        estimator.fit(frame.loc[~validation, names], labels[~validation])
        fitting_raw = raw_estimator_scores(estimator, frame.loc[~validation, names])
        _, score_mean, score_scale = normalize_scores(fitting_raw)
        validation_raw = raw_estimator_scores(estimator, frame.loc[validation, names])
        scores[validation], _, _ = normalize_scores(
            validation_raw,
            score_mean,
            score_scale,
        )
        details.append(
            {
                "fold": fold_index,
                "validation_groups": validation_groups,
                "train_samples": int((~validation).sum()),
                "validation_samples": int(validation.sum()),
            }
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("V7 grouped OOF scores do not cover every sample")
    return scores, details


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the full V7 nonlinear detector.")
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/detector_v7_dpt_features.csv"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("results/detector_v6_baseline_metrics.csv"),
    )
    parser.add_argument(
        "--nested-summary",
        type=Path,
        default=Path("results/v7_dpt_nonlinear_calibrated/v7_nonlinear_summary.json"),
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/failure_detector_v7.joblib"),
    )
    parser.add_argument(
        "--config-output",
        type=Path,
        default=Path("models/failure_detector_v7.json"),
    )
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=Path("results/failure_detector_v7_oof.csv"),
    )
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_training_frame(args.features, args.metrics)
    ordinary = frame[frame["dataset"] == "diode"].reset_index(drop=True)
    names = feature_names(ordinary)
    labels = ordinary["high_error"].to_numpy(dtype=bool)
    candidate_results = []
    best = None
    for candidate_index, parameters in enumerate(estimator_candidates("extra_trees")):
        scores, folds = grouped_candidate_scores(
            ordinary,
            names,
            parameters,
            folds=args.folds,
            random_state=20260716 + candidate_index * 100,
        )
        ap = average_precision(labels, scores)
        auc = roc_auc(labels, scores)
        result = {
            "parameters": parameters,
            "average_precision": ap,
            "roc_auc": auc,
            "folds": folds,
        }
        candidate_results.append(result)
        key = (ap, auc, -candidate_index)
        if best is None or key > best[0]:
            best = (key, parameters, scores)
    if best is None:
        raise RuntimeError("No V7 ExtraTrees candidate was selected")

    _, selected_parameters, oof_scores = best
    threshold, threshold_selection = select_threshold_with_recall(
        labels,
        oof_scores,
        args.target_recall,
    )
    oof_metrics = classification_metrics(labels, oof_scores >= threshold)
    estimator = build_estimator(
        "extra_trees",
        selected_parameters,
        random_state=20260716,
    )
    estimator.fit(ordinary[names], labels)
    training_raw = raw_estimator_scores(estimator, ordinary[names])
    _, score_mean, score_scale = normalize_scores(training_raw)
    metadata = {
        "version": 7,
        "family": "extra_trees",
        "feature_variant": "all_tta_v2_dpt",
        "score_calibration": (
            "each_validation_score_is_normalized_by_its_fitted_models_training_scores"
        ),
        "candidate_models": {
            "v1": {"model_id": V1_MODEL, "revision": V1_REVISION},
            "v2": {"model_id": V2_MODEL, "revision": V2_REVISION},
            "dpt": {"model_id": DPT_MODEL, "revision": DPT_REVISION},
        },
        "selected_parameters": selected_parameters,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "validation_scope": "development_only_no_independent_final_test",
    }
    model = NonlinearFailureDetector(
        feature_names=tuple(names),
        estimator=estimator,
        score_mean=score_mean,
        score_scale=score_scale,
        threshold=threshold,
        metadata=metadata,
    )
    model.save(args.model_output)

    oof = ordinary[
        ["sample_id", "dataset", "domain", "strict_group_id", "ordinal_accuracy", "high_error"]
    ].copy()
    oof["risk_score"] = oof_scores
    oof["threshold"] = threshold
    oof["flagged"] = oof_scores >= threshold
    args.oof_output.parent.mkdir(parents=True, exist_ok=True)
    oof.to_csv(args.oof_output, index=False)

    nested = json.loads(args.nested_summary.read_text(encoding="utf-8"))
    nested_key = "extra_trees/all_tta_v2_dpt"
    config = {
        **metadata,
        "architecture": "tta_cross_version_dpt_disagreement_with_nonlinear_head",
        "model_artifact": args.model_output.as_posix(),
        "feature_spec": {"feature_count": len(names), "features": names},
        "training": {
            "dataset": "DIODE full development validation set",
            "samples": len(ordinary),
            "strict_groups": int(ordinary["strict_group_id"].nunique()),
            "ordinal_error_threshold": 0.8,
            "target_oof_recall": args.target_recall,
            "selected_parameters": selected_parameters,
            "candidate_results": candidate_results,
            "oof_threshold": threshold,
            "oof_threshold_selection": threshold_selection,
            "oof_metrics": oof_metrics,
            "score_mean": score_mean,
            "score_scale": score_scale,
        },
        "validation": {
            "protocol": "development_only_nested_group_cross_validation",
            "independent_final_test": False,
            "nested_result": nested[nested_key]["summary"],
            "limitation": (
                "All samples belong to development data. A new scene-level test set is "
                "required before claiming final generalization performance."
            ),
        },
    }
    args.config_output.parent.mkdir(parents=True, exist_ok=True)
    args.config_output.write_text(
        json.dumps(json_safe(config), indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_parameters": selected_parameters,
                "feature_count": len(names),
                "oof_metrics": oof_metrics,
                "model_output": args.model_output.as_posix(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
