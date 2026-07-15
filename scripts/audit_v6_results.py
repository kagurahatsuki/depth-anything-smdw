from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import classification_metrics

V1_MODEL = "LiheYoung/depth-anything-small-hf"
V1_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
V2_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
V2_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"


def resolve_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root / candidate


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_check(
    checks: list[dict[str, object]],
    name: str,
    condition: bool,
    details: object,
) -> None:
    checks.append({"name": name, "passed": bool(condition), "details": details})
    if not condition:
        raise AssertionError(f"V6 audit failed: {name}: {details}")


def prediction_array_audit(
    v1: pd.DataFrame,
    v2: pd.DataFrame,
    project_root: Path,
) -> dict[str, object]:
    joined = v1[["sample_id", "raw_path"]].merge(
        v2[["sample_id", "raw_path"]],
        on="sample_id",
        suffixes=("_v1", "_v2"),
        validate="one_to_one",
    )
    dtypes: dict[str, int] = {}
    total_values = 0
    for row in joined.itertuples(index=False):
        first = np.load(
            resolve_path(row.raw_path_v1, project_root),
            mmap_mode="r",
        )
        second = np.load(
            resolve_path(row.raw_path_v2, project_root),
            mmap_mode="r",
        )
        if first.ndim != 2 or first.shape != second.shape:
            raise AssertionError(f"Prediction shape mismatch for {row.sample_id}")
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise AssertionError(f"Non-finite prediction for {row.sample_id}")
        if float(np.max(first)) <= float(np.min(first)):
            raise AssertionError(f"Constant V1 prediction for {row.sample_id}")
        if float(np.max(second)) <= float(np.min(second)):
            raise AssertionError(f"Constant V2 prediction for {row.sample_id}")
        dtypes[f"v1/{first.dtype}"] = dtypes.get(f"v1/{first.dtype}", 0) + 1
        dtypes[f"v2/{second.dtype}"] = dtypes.get(f"v2/{second.dtype}", 0) + 1
        total_values += int(first.size + second.size)
    return {
        "arrays_checked": len(joined) * 2,
        "numeric_values_checked": total_values,
        "dtypes": dtypes,
    }


def compare_metrics(
    actual: dict[str, float],
    expected: dict[str, float],
    tolerance: float = 1e-12,
) -> bool:
    return all(
        key in expected and abs(float(value) - float(expected[key])) <= tolerance
        for key, value in actual.items()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit V6 artifacts and reported metrics.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/v6_integrity_audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    paths = {
        "manifest": root / "data/processed/detector_v6_manifest.csv",
        "v1_predictions": root / "results/detector_v6_baseline_predictions.csv",
        "v2_predictions": root / "results/detector_v6_v2_predictions.csv",
        "v1_metrics": root / "results/detector_v6_baseline_metrics.csv",
        "v2_metrics": root / "results/detector_v6_v2_metrics.csv",
        "features": root / "results/detector_v6_all_features.csv",
        "samples": root / "results/v6_all_r95/v6_ablation_samples.csv",
        "summary": root / "results/v6_all_r95/v6_ablation_summary.json",
        "model": root / "models/failure_detector_v6_ordinary.json",
        "config": root / "models/failure_detector_v6.json",
    }
    checks: list[dict[str, object]] = []
    record_check(
        checks,
        "required_files_exist",
        all(path.is_file() for path in paths.values()),
        {name: path.is_file() for name, path in paths.items()},
    )

    manifest = pd.read_csv(paths["manifest"], low_memory=False)
    sample_ids = set(manifest["sample_id"].astype(str))
    record_check(checks, "manifest_samples", len(manifest) == 1057, len(manifest))
    record_check(
        checks,
        "manifest_unique_samples",
        manifest["sample_id"].is_unique,
        manifest["sample_id"].nunique(),
    )
    record_check(
        checks,
        "strict_group_count",
        manifest["strict_group_id"].nunique() == 23,
        manifest.groupby("dataset")["strict_group_id"].nunique().to_dict(),
    )

    v1_predictions = pd.read_csv(paths["v1_predictions"], low_memory=False)
    v2_predictions = pd.read_csv(paths["v2_predictions"], low_memory=False)
    for name, frame, model_id, revision in (
        ("v1", v1_predictions, V1_MODEL, V1_REVISION),
        ("v2", v2_predictions, V2_MODEL, V2_REVISION),
    ):
        coverage = set(frame["sample_id"].astype(str)) == sample_ids
        valid = (
            len(frame) == len(manifest)
            and frame["sample_id"].is_unique
            and (frame["status"] == "ok").all()
            and coverage
        )
        record_check(checks, f"{name}_prediction_coverage", valid, len(frame))
        pinned = set(frame["model_id"]) == {model_id} and set(
            frame["model_revision"]
        ) == {revision}
        record_check(
            checks,
            f"{name}_model_is_pinned",
            pinned,
            {
                "model_id": frame["model_id"].unique().tolist(),
                "revision": frame["model_revision"].unique().tolist(),
            },
        )
    array_audit = prediction_array_audit(v1_predictions, v2_predictions, root)
    record_check(checks, "prediction_arrays", True, array_audit)

    features = pd.read_csv(paths["features"], low_memory=False)
    feature_columns = [column for column in features if column.startswith("feature_")]
    allowed_prefixes = (
        "feature_structure_",
        "feature_blur_",
        "feature_flip_",
        "feature_gamma_",
        "feature_resample_",
        "feature_aggregate_",
        "feature_v2_",
        "feature_gradient_",
    )
    forbidden = [
        column
        for column in feature_columns
        if not column.startswith(allowed_prefixes)
        or "elapsed" in column
        or column in {"feature_mode", "feature_status"}
    ]
    record_check(
        checks,
        "feature_coverage",
        len(features) == len(manifest)
        and features["sample_id"].is_unique
        and set(features["sample_id"].astype(str)) == sample_ids,
        len(features),
    )
    record_check(
        checks,
        "feature_values_finite",
        np.isfinite(features[feature_columns].to_numpy()).all(),
        {"feature_count": len(feature_columns)},
    )
    record_check(checks, "feature_names_have_no_metadata_leakage", not forbidden, forbidden)
    record_check(
        checks,
        "feature_model_revisions",
        set(features["secondary_model_revision"]) == {V2_REVISION}
        and set(features["gradient_model_revision"]) == {V1_REVISION},
        {
            "secondary": features["secondary_model_revision"].unique().tolist(),
            "gradient": features["gradient_model_revision"].unique().tolist(),
        },
    )

    v1_metrics = pd.read_csv(paths["v1_metrics"], low_memory=False)
    v2_metrics = pd.read_csv(paths["v2_metrics"], low_memory=False)
    metric_columns = [
        "spearman",
        "ordinal_accuracy",
        "aligned_inverse_nmae",
        "aligned_abs_rel",
    ]
    for name, frame in (("v1", v1_metrics), ("v2", v2_metrics)):
        valid = (
            len(frame) == len(manifest)
            and frame["sample_id"].is_unique
            and set(frame["sample_id"].astype(str)) == sample_ids
            and np.isfinite(frame[metric_columns].to_numpy()).all()
            and frame["ordinal_accuracy"].between(0.0, 1.0).all()
        )
        record_check(checks, f"{name}_metric_integrity", valid, len(frame))
    high_error_count = int((v1_metrics["ordinal_accuracy"] < 0.8).sum())
    record_check(checks, "high_error_count", high_error_count == 296, high_error_count)

    samples = pd.read_csv(paths["samples"], low_memory=False)
    candidate = samples[samples["variant"] == "all_tta_v2"].copy()
    record_check(
        checks,
        "outer_predictions_cover_once",
        len(candidate) == len(manifest)
        and candidate["sample_id"].is_unique
        and set(candidate["sample_id"].astype(str)) == sample_ids,
        len(candidate),
    )
    record_check(
        checks,
        "each_group_has_one_outer_fold",
        (candidate.groupby("strict_group_id")["outer_fold"].nunique() == 1).all(),
        candidate.groupby("dataset")["outer_fold"].nunique().to_dict(),
    )
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    for dataset in ("diode", "cleargrasp"):
        subset = candidate[candidate["dataset"] == dataset]
        labels = subset["high_error"].to_numpy(dtype=bool)
        flagged = subset["flagged"].to_numpy(dtype=bool)
        scores = subset["risk_score"].to_numpy(dtype=np.float64)
        recalculated = classification_metrics(labels, flagged)
        reported = summary["datasets"]["all_tta_v2"][dataset]["combined"]
        record_check(
            checks,
            f"{dataset}_threshold_metrics_recalculate",
            compare_metrics(recalculated, reported["thresholded"]),
            recalculated,
        )
        ranking_matches = abs(roc_auc(labels, scores) - reported["roc_auc"]) < 1e-12 and abs(
            average_precision(labels, scores) - reported["average_precision"]
        ) < 1e-12
        record_check(
            checks,
            f"{dataset}_ranking_metrics_recalculate",
            ranking_matches,
            {
                "roc_auc": roc_auc(labels, scores),
                "average_precision": average_precision(labels, scores),
            },
        )

    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    model = CalibratedFailureDetector.load(paths["model"])
    config_features = config["feature_spec"]["features"]
    record_check(
        checks,
        "saved_model_matches_config",
        model.feature_names == config_features
        and len(model.feature_names) == 84
        and abs(model.threshold - config["training"]["stabilized_oof_threshold"])
        < 1e-15,
        {"features": len(model.feature_names), "threshold": model.threshold},
    )
    record_check(
        checks,
        "no_false_independent_test_claim",
        config["validation"]["independent_final_test"] is False,
        config["validation"]["protocol"],
    )

    output_path = resolve_path(args.output, root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "version": 6,
        "status": "pass",
        "checks_passed": len(checks),
        "checks": checks,
        "hashes": {name: sha256(path) for name, path in paths.items()},
    }
    output_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"status": "pass", "checks": len(checks), **array_audit}, indent=2))


if __name__ == "__main__":
    main()
