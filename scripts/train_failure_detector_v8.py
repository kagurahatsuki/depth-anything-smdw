from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import build_group_folds, classification_metrics
from depth_assignment.nonlinear_model import NonlinearFailureDetector
from depth_assignment.nonlinear_validation import (
    build_estimator,
    estimator_candidates,
    normalize_scores,
    raw_estimator_scores,
    select_operating_threshold,
)

V1_MODEL = "LiheYoung/depth-anything-small-hf"
V1_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
V2_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
V2_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
DPT_MODEL = "Intel/dpt-hybrid-midas"
DPT_REVISION = "11eaf7a1cf4bd70740697dbc216f98980c0aeb03"
FAMILY = "scene_pca_extra_trees"
VARIANT = "all_tta_v2_dpt_scene"
THRESHOLD_STRATEGY = "positive_quantile_interpolation"


def prefixed_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(column for column in frame if column.startswith(f"feature_{prefix}_"))


def detector_feature_names(frame: pd.DataFrame) -> list[str]:
    prefixes = ("structure", "blur", "flip", "gamma", "resample", "v2", "dpt")
    names = sorted(sum([prefixed_columns(frame, prefix) for prefix in prefixes], []))
    for required in ("v2", "dpt"):
        if not prefixed_columns(frame, required):
            raise ValueError(f"V8 training requires {required} disagreement features")
    return names


def scene_feature_names(frame: pd.DataFrame) -> list[str]:
    names = prefixed_columns(frame, "scene")
    if not names:
        raise ValueError("V8 training requires frozen scene embeddings")
    return names


def feature_names(frame: pd.DataFrame) -> list[str]:
    return sorted(detector_feature_names(frame) + scene_feature_names(frame))


def load_training_frame(
    features_path: Path,
    metrics_path: Path,
    scene_embeddings_path: Path,
) -> pd.DataFrame:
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
        raise RuntimeError("V8 feature and metric inputs do not match one-to-one")

    scenes = pd.read_csv(scene_embeddings_path, low_memory=False)
    scene_names = scene_feature_names(scenes)
    if scenes["sample_id"].duplicated().any():
        raise RuntimeError("V8 scene embeddings contain duplicate sample IDs")
    before = len(frame)
    frame = frame.merge(
        scenes[["sample_id", *scene_names]],
        on="sample_id",
        validate="one_to_one",
    )
    if len(frame) != before:
        raise RuntimeError("V8 scene embeddings do not cover every training sample")
    if not np.isfinite(frame[scene_names].to_numpy(dtype=np.float64)).all():
        raise ValueError("V8 scene embeddings contain non-finite values")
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
            FAMILY,
            parameters,
            random_state=random_state + fold_index,
            feature_names=names,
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
                "score_mean": score_mean,
                "score_scale": score_scale,
            }
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("V8 grouped OOF scores do not cover every sample")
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
    parser = argparse.ArgumentParser(description="Train the full V8 scene-aware detector.")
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
        "--scene-embeddings",
        type=Path,
        default=Path("results/detector_v6_scene_embeddings.csv"),
    )
    parser.add_argument(
        "--nested-summary",
        type=Path,
        default=Path("results/v8_scene_pca_quantile/v7_nonlinear_summary.json"),
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/failure_detector_v8.joblib"),
    )
    parser.add_argument(
        "--config-output",
        type=Path,
        default=Path("models/failure_detector_v8.json"),
    )
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=Path("results/failure_detector_v8_oof.csv"),
    )
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_training_frame(args.features, args.metrics, args.scene_embeddings)
    ordinary = frame[frame["dataset"] == "diode"].reset_index(drop=True)
    names = feature_names(ordinary)
    labels = ordinary["high_error"].to_numpy(dtype=bool)
    groups = ordinary["strict_group_id"].to_numpy()
    candidate_results = []
    best = None
    for candidate_index, parameters in enumerate(estimator_candidates(FAMILY)):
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
            best = (key, candidate_index, parameters, scores)
    if best is None:
        raise RuntimeError("No V8 scene-PCA ExtraTrees candidate was selected")

    _, candidate_index, selected_parameters, oof_scores = best
    threshold, threshold_selection, oof_metrics = select_operating_threshold(
        labels,
        oof_scores,
        groups,
        target_recall=args.target_recall,
        min_group_recall=None,
        threshold_strategy=THRESHOLD_STRATEGY,
    )
    estimator = build_estimator(
        FAMILY,
        selected_parameters,
        random_state=20260716 + candidate_index,
        feature_names=names,
    )
    estimator.fit(ordinary[names], labels)
    training_raw = raw_estimator_scores(estimator, ordinary[names])
    _, score_mean, score_scale = normalize_scores(training_raw)
    metadata = {
        "version": 8,
        "family": FAMILY,
        "feature_variant": VARIANT,
        "threshold_strategy": THRESHOLD_STRATEGY,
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
    nested_key = f"{FAMILY}/{VARIANT}"
    config = {
        **metadata,
        "architecture": "fold_fitted_scene_pca_plus_tta_cross_model_disagreement",
        "model_artifact": args.model_output.as_posix(),
        "feature_spec": {
            "feature_count": len(names),
            "detector_feature_count": len(detector_feature_names(ordinary)),
            "scene_embedding_count": len(scene_feature_names(ordinary)),
            "features": names,
        },
        "training": {
            "dataset": "DIODE full development validation set",
            "samples": len(ordinary),
            "strict_groups": int(ordinary["strict_group_id"].nunique()),
            "ordinal_error_threshold": 0.8,
            "nominal_target_oof_recall": args.target_recall,
            "threshold_strategy": THRESHOLD_STRATEGY,
            "selected_parameters": selected_parameters,
            "candidate_results": candidate_results,
            "oof_threshold": threshold,
            "oof_threshold_selection": threshold_selection,
            "oof_metrics": oof_metrics,
            "score_mean": score_mean,
            "score_scale": score_scale,
            "warning": "Training OOF metrics are calibration diagnostics, not validation.",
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
                "oof_metrics": classification_metrics(labels, oof_scores >= threshold),
                "model_output": args.model_output.as_posix(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
