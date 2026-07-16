from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import classification_metrics
from depth_assignment.nonlinear_model import NonlinearFailureDetector

V1_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
V2_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
DPT_REVISION = "11eaf7a1cf4bd70740697dbc216f98980c0aeb03"
V7_KEY = "extra_trees/all_tta_v2_dpt"
V8_KEY = "scene_pca_extra_trees/all_tta_v2_dpt_scene"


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
        raise AssertionError(f"V8 audit failed: {name}: {details}")


def compare_metrics(
    actual: dict[str, float],
    expected: dict[str, float],
    tolerance: float = 1e-12,
) -> bool:
    return all(
        key in expected and abs(float(value) - float(expected[key])) <= tolerance
        for key, value in actual.items()
    )


def grouped_bootstrap_comparison(
    frame: pd.DataFrame,
    *,
    iterations: int = 20_000,
    seed: int = 20260716,
) -> dict[str, object]:
    grouped = frame.groupby("strict_group_id", sort=True)
    negative_counts = grouped["high_error"].apply(lambda values: int((~values).sum()))
    positive_counts = grouped["high_error"].sum().astype(int)
    v7_false = grouped.apply(
        lambda group: int((~group["high_error"] & group["flagged_v7"]).sum()),
        include_groups=False,
    )
    v8_false = grouped.apply(
        lambda group: int((~group["high_error"] & group["flagged_v8"]).sum()),
        include_groups=False,
    )
    v7_true = grouped.apply(
        lambda group: int((group["high_error"] & group["flagged_v7"]).sum()),
        include_groups=False,
    )
    v8_true = grouped.apply(
        lambda group: int((group["high_error"] & group["flagged_v8"]).sum()),
        include_groups=False,
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(grouped), size=(iterations, len(grouped)))
    negative_denominators = negative_counts.to_numpy(dtype=float)[draws].sum(axis=1)
    positive_denominators = positive_counts.to_numpy(dtype=float)[draws].sum(axis=1)
    fpr_differences = (
        v8_false.to_numpy(dtype=float)[draws].sum(axis=1)
        - v7_false.to_numpy(dtype=float)[draws].sum(axis=1)
    ) / negative_denominators
    recall_differences = (
        v8_true.to_numpy(dtype=float)[draws].sum(axis=1)
        - v7_true.to_numpy(dtype=float)[draws].sum(axis=1)
    ) / positive_denominators
    negative = ~frame["high_error"].to_numpy(dtype=bool)
    positive = ~negative
    flagged_v7 = frame["flagged_v7"].to_numpy(dtype=bool)
    flagged_v8 = frame["flagged_v8"].to_numpy(dtype=bool)
    return {
        "iterations": iterations,
        "unit": "strict_scene_group",
        "fpr": {
            "statistic": "v8_minus_v7",
            "observed": float(flagged_v8[negative].mean() - flagged_v7[negative].mean()),
            "ci95": [
                float(value) for value in np.quantile(fpr_differences, (0.025, 0.975))
            ],
            "probability_below_zero": float(np.mean(fpr_differences < 0.0)),
        },
        "recall": {
            "statistic": "v8_minus_v7",
            "observed": float(flagged_v8[positive].mean() - flagged_v7[positive].mean()),
            "ci95": [
                float(value)
                for value in np.quantile(recall_differences, (0.025, 0.975))
            ],
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit V8 artifacts and strict results.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/v8_integrity_audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    paths = {
        "manifest": root / "data/processed/detector_v6_manifest.csv",
        "features": root / "results/detector_v7_dpt_features.csv",
        "scene_embeddings": root / "results/detector_v6_scene_embeddings.csv",
        "v7_samples": root / "results/v7_dpt_nonlinear_calibrated/v7_nonlinear_samples.csv",
        "v7_summary": root / "results/v7_dpt_nonlinear_calibrated/v7_nonlinear_summary.json",
        "v7_audit": root / "results/v7_integrity_audit.json",
        "v8_samples": root / "results/v8_scene_pca_quantile/v7_nonlinear_samples.csv",
        "v8_summary": root / "results/v8_scene_pca_quantile/v7_nonlinear_summary.json",
        "no_scene_summary": root / "results/v8_quantile_no_scene/v7_nonlinear_summary.json",
        "discrete_summary": root / "results/v8_scene_pca/v7_nonlinear_summary.json",
        "experiment_registry": root / "results/v8_experiment_registry.json",
        "training_oof": root / "results/failure_detector_v8_oof.csv",
        "model": root / "models/failure_detector_v8.joblib",
        "config": root / "models/failure_detector_v8.json",
    }
    checks: list[dict[str, object]] = []
    record_check(
        checks,
        "required_files_exist",
        all(path.is_file() for path in paths.values()),
        {name: path.is_file() for name, path in paths.items()},
    )

    manifest = pd.read_csv(paths["manifest"], low_memory=False)
    manifest_ids = set(manifest["sample_id"].astype(str))
    record_check(
        checks,
        "manifest_integrity",
        len(manifest) == 1057 and manifest["sample_id"].is_unique,
        {"samples": len(manifest), "strict_groups": manifest["strict_group_id"].nunique()},
    )

    previous_audit = json.loads(paths["v7_audit"].read_text(encoding="utf-8"))
    record_check(
        checks,
        "v7_source_audit_passed",
        previous_audit["status"] == "pass"
        and previous_audit["hashes"]["features"] == sha256(paths["features"]),
        {
            "status": previous_audit["status"],
            "checks": previous_audit["checks_passed"],
        },
    )

    features = pd.read_csv(paths["features"], low_memory=False)
    base_feature_names = [
        column
        for column in features
        if column.startswith("feature_")
        and any(
            column.startswith(f"feature_{prefix}_")
            for prefix in ("structure", "blur", "flip", "gamma", "resample", "v2", "dpt")
        )
    ]
    record_check(
        checks,
        "base_feature_integrity",
        len(features) == len(manifest)
        and features["sample_id"].is_unique
        and set(features["sample_id"].astype(str)) == manifest_ids
        and len(base_feature_names) == 98
        and np.isfinite(features[base_feature_names].to_numpy()).all(),
        {"samples": len(features), "detector_features": len(base_feature_names)},
    )

    scenes = pd.read_csv(paths["scene_embeddings"], low_memory=False)
    scene_names = sorted(
        column for column in scenes if column.startswith("feature_scene_")
    )
    forbidden_scene_names = [
        name
        for name in scene_names
        if any(token in name for token in ("ordinal", "error", "label", "metric"))
    ]
    record_check(
        checks,
        "scene_embedding_integrity",
        len(scenes) == len(manifest)
        and scenes["sample_id"].is_unique
        and set(scenes["sample_id"].astype(str)) == manifest_ids
        and len(scene_names) == 768
        and np.isfinite(scenes[scene_names].to_numpy()).all()
        and not forbidden_scene_names,
        {
            "samples": len(scenes),
            "embedding_width": len(scene_names),
            "forbidden_names": forbidden_scene_names,
        },
    )

    v7_all = pd.read_csv(paths["v7_samples"], low_memory=False)
    v7 = v7_all[
        (v7_all["family"] == "extra_trees")
        & (v7_all["variant"] == "all_tta_v2_dpt")
    ].copy()
    v8_all = pd.read_csv(paths["v8_samples"], low_memory=False)
    v8 = v8_all[
        (v8_all["family"] == "scene_pca_extra_trees")
        & (v8_all["variant"] == "all_tta_v2_dpt_scene")
    ].copy()
    for name, frame in (("v7", v7), ("v8", v8)):
        record_check(
            checks,
            f"{name}_strict_outer_coverage",
            len(frame) == 771
            and frame["sample_id"].is_unique
            and frame["strict_group_id"].nunique() == 20
            and (frame.groupby("strict_group_id")["outer_fold"].nunique() == 1).all(),
            {"samples": len(frame), "groups": frame["strict_group_id"].nunique()},
        )

    summary = json.loads(paths["v8_summary"].read_text(encoding="utf-8"))
    reported = summary[V8_KEY]["summary"]["combined"]
    labels = v8["high_error"].to_numpy(dtype=bool)
    flagged = v8["flagged"].to_numpy(dtype=bool)
    scores = v8["risk_score"].to_numpy(dtype=np.float64)
    recalculated = classification_metrics(labels, flagged)
    record_check(
        checks,
        "v8_threshold_metrics_recalculate",
        compare_metrics(recalculated, reported["thresholded"]),
        recalculated,
    )
    recalculated_ranking = {
        "roc_auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
    }
    record_check(
        checks,
        "v8_ranking_metrics_recalculate",
        compare_metrics(recalculated_ranking, reported),
        recalculated_ranking,
    )
    protocol = summary[V8_KEY]["summary"]
    record_check(
        checks,
        "v8_nested_protocol_and_fold_fitted_pca",
        protocol["protocol"] == "nested_group_cross_validation"
        and protocol["selection_objective"] == "average_precision"
        and protocol["threshold_strategy"] == "positive_quantile_interpolation"
        and protocol["feature_count"] == 866
        and all(
            fold["selected_parameters"]["pca_components"] in (8, 16, 32)
            for fold in summary[V8_KEY]["folds"]
        ),
        {
            "protocol": protocol["protocol"],
            "threshold_strategy": protocol["threshold_strategy"],
            "features": protocol["feature_count"],
        },
    )

    registry = json.loads(paths["experiment_registry"].read_text(encoding="utf-8"))
    registry_metrics = registry["primary_result"]["metrics"]
    record_check(
        checks,
        "experiment_registry_matches_primary_summary",
        compare_metrics(
            {
                "roc_auc": reported["roc_auc"],
                "average_precision": reported["average_precision"],
                "recall": reported["thresholded"]["recall"],
                "false_positive_rate": reported["thresholded"]["false_positive_rate"],
                "precision": reported["thresholded"]["precision"],
            },
            registry_metrics,
        ),
        registry_metrics,
    )

    paired = v7[["sample_id", "strict_group_id", "high_error", "flagged"]].merge(
        v8[["sample_id", "strict_group_id", "high_error", "flagged"]],
        on=["sample_id", "strict_group_id", "high_error"],
        suffixes=("_v7", "_v8"),
        validate="one_to_one",
    )
    negative = ~paired["high_error"]
    positive = paired["high_error"]
    corrected_false_alarms = int(
        (negative & paired["flagged_v7"] & ~paired["flagged_v8"]).sum()
    )
    new_false_alarms = int(
        (negative & ~paired["flagged_v7"] & paired["flagged_v8"]).sum()
    )
    recovered_failures = int(
        (positive & ~paired["flagged_v7"] & paired["flagged_v8"]).sum()
    )
    new_misses = int(
        (positive & paired["flagged_v7"] & ~paired["flagged_v8"]).sum()
    )
    discordant_negatives = corrected_false_alarms + new_false_alarms
    paired_p = float(
        binomtest(corrected_false_alarms, discordant_negatives, 0.5).pvalue
    )
    comparison = {
        "v7": classification_metrics(
            paired["high_error"].to_numpy(dtype=bool),
            paired["flagged_v7"].to_numpy(dtype=bool),
        ),
        "v8": classification_metrics(
            paired["high_error"].to_numpy(dtype=bool),
            paired["flagged_v8"].to_numpy(dtype=bool),
        ),
        "corrected_v7_false_alarms": corrected_false_alarms,
        "new_v8_false_alarms": new_false_alarms,
        "recovered_v7_failures": recovered_failures,
        "new_v8_misses": new_misses,
        "paired_exact_binomial_p": paired_p,
        "group_bootstrap": grouped_bootstrap_comparison(paired),
    }
    record_check(
        checks,
        "v8_same_recall_lower_fpr_than_v7",
        comparison["v8"]["recall"] == comparison["v7"]["recall"]
        and comparison["v8"]["false_positive_rate"]
        < comparison["v7"]["false_positive_rate"],
        comparison,
    )
    record_check(
        checks,
        "v8_paired_improvement_is_statistically_supported",
        corrected_false_alarms > new_false_alarms
        and paired_p < 0.05
        and comparison["group_bootstrap"]["fpr"]["ci95"][1] < 0.0,
        {
            "corrected": corrected_false_alarms,
            "new": new_false_alarms,
            "paired_p": paired_p,
            "group_ci95": comparison["group_bootstrap"]["fpr"]["ci95"],
        },
    )

    no_scene = json.loads(paths["no_scene_summary"].read_text(encoding="utf-8"))
    no_scene_metrics = no_scene[V7_KEY]["summary"]["combined"]["thresholded"]
    discrete = json.loads(paths["discrete_summary"].read_text(encoding="utf-8"))
    discrete_metrics = discrete[V8_KEY]["summary"]["combined"]["thresholded"]
    record_check(
        checks,
        "scene_and_interpolated_threshold_ablations",
        no_scene_metrics["recall"] < reported["thresholded"]["recall"]
        and discrete_metrics["false_positive_rate"]
        > reported["thresholded"]["false_positive_rate"],
        {
            "primary": reported["thresholded"],
            "no_scene_quantile": no_scene_metrics,
            "scene_discrete_threshold": discrete_metrics,
        },
    )

    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    model = NonlinearFailureDetector.load(paths["model"])
    fitted_pca = (
        model.estimator.named_steps["preprocessor"]
        .named_transformers_["scene"]
        .named_steps["pca"]
    )
    record_check(
        checks,
        "saved_model_matches_config",
        config["version"] == 8
        and model.metadata["version"] == 8
        and len(model.feature_names) == 866
        and list(model.feature_names) == config["feature_spec"]["features"]
        and config["feature_spec"]["detector_feature_count"] == 98
        and config["feature_spec"]["scene_embedding_count"] == 768
        and abs(model.threshold - config["training"]["oof_threshold"]) < 1e-15
        and fitted_pca.n_components_ == config["training"]["selected_parameters"]["pca_components"]
        and model.metadata["candidate_models"]["v1"]["revision"] == V1_REVISION
        and model.metadata["candidate_models"]["v2"]["revision"] == V2_REVISION
        and model.metadata["candidate_models"]["dpt"]["revision"] == DPT_REVISION,
        {
            "features": len(model.feature_names),
            "pca_components": fitted_pca.n_components_,
            "threshold": model.threshold,
        },
    )

    diode_features = features[features["dataset"] == "diode"].merge(
        scenes[["sample_id", *scene_names]],
        on="sample_id",
        validate="one_to_one",
    )
    deployment_scores = model.predict_proba(diode_features)
    record_check(
        checks,
        "saved_model_scores_are_finite",
        len(deployment_scores) == 771
        and np.isfinite(deployment_scores).all()
        and (deployment_scores >= 0.0).all()
        and (deployment_scores <= 1.0).all(),
        {
            "samples": len(deployment_scores),
            "minimum": float(deployment_scores.min()),
            "maximum": float(deployment_scores.max()),
        },
    )

    training_oof = pd.read_csv(paths["training_oof"], low_memory=False)
    training_metrics = classification_metrics(
        training_oof["high_error"].to_numpy(dtype=bool),
        training_oof["flagged"].to_numpy(dtype=bool),
    )
    record_check(
        checks,
        "training_oof_is_reproducible_calibration_only",
        len(training_oof) == 771
        and training_oof["sample_id"].is_unique
        and compare_metrics(training_metrics, config["training"]["oof_metrics"])
        and "not validation" in config["training"]["warning"],
        training_metrics,
    )
    record_check(
        checks,
        "no_false_independent_test_claim",
        config["validation"]["independent_final_test"] is False
        and registry["independent_final_test"] is False,
        config["validation"]["protocol"],
    )

    output_path = resolve_path(args.output, root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "version": 8,
        "status": "pass",
        "checks_passed": len(checks),
        "checks": checks,
        "detector_comparison": comparison,
        "limitations": [
            "All V8 performance comparisons are development-only nested group cross-validation.",
            "The group bootstrap measures scene-group sampling uncertainty but is not an independent final test.",
            "V8 algorithm and operating-point selection occurred on the same development corpus.",
            "Per-fold recall remains variable because only 118 positive samples are distributed across 20 scene groups.",
        ],
        "hashes": {name: sha256(path) for name, path in paths.items()},
    }
    output_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "pass",
                "checks": len(checks),
                "detector_comparison": comparison,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
