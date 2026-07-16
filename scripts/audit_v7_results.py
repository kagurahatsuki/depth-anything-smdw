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
from depth_assignment.utility_routing import routing_metrics

DPT_MODEL = "Intel/dpt-hybrid-midas"
DPT_REVISION = "11eaf7a1cf4bd70740697dbc216f98980c0aeb03"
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
        raise AssertionError(f"V7 audit failed: {name}: {details}")


def compare_metrics(
    actual: dict[str, float],
    expected: dict[str, float],
    tolerance: float = 1e-12,
) -> bool:
    return all(
        key in expected and abs(float(value) - float(expected[key])) <= tolerance
        for key, value in actual.items()
    )


def prediction_array_audit(
    predictions: pd.DataFrame,
    project_root: Path,
) -> dict[str, object]:
    dtypes: dict[str, int] = {}
    numeric_values = 0
    for row in predictions.itertuples(index=False):
        values = np.load(resolve_path(row.raw_path, project_root), mmap_mode="r")
        if values.ndim != 2 or not np.isfinite(values).all():
            raise AssertionError(f"Invalid DPT prediction array for {row.sample_id}")
        if float(np.max(values)) <= float(np.min(values)):
            raise AssertionError(f"Constant DPT prediction for {row.sample_id}")
        dtypes[str(values.dtype)] = dtypes.get(str(values.dtype), 0) + 1
        numeric_values += int(values.size)
    return {
        "arrays_checked": len(predictions),
        "numeric_values_checked": numeric_values,
        "dtypes": dtypes,
    }


def grouped_bootstrap_detector(
    frame: pd.DataFrame,
    *,
    iterations: int = 20_000,
    seed: int = 20260716,
) -> dict[str, object]:
    negative = frame[~frame["high_error"]].copy()
    grouped = negative.groupby("strict_group_id", sort=True)
    counts = grouped.size().to_numpy(dtype=np.float64)
    old_false = grouped["flagged_v6"].sum().to_numpy(dtype=np.float64)
    new_false = grouped["flagged_v7"].sum().to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(counts), size=(iterations, len(counts)))
    denominators = counts[draws].sum(axis=1)
    differences = (
        new_false[draws].sum(axis=1) - old_false[draws].sum(axis=1)
    ) / denominators
    return {
        "iterations": iterations,
        "unit": "strict_scene_group",
        "statistic": "v7_fpr_minus_v6_fpr",
        "observed": float(negative["flagged_v7"].mean() - negative["flagged_v6"].mean()),
        "ci95": [float(value) for value in np.quantile(differences, (0.025, 0.975))],
        "probability_below_zero": float(np.mean(differences < 0.0)),
    }


def grouped_bootstrap_utility(
    frame: pd.DataFrame,
    *,
    iterations: int = 20_000,
    seed: int = 20260717,
) -> dict[str, object]:
    working = frame.copy()
    working["gain"] = working["selected_quality"] - working["quality_v1"]
    working["error_reduction"] = (
        (working["quality_v1"] < 0.8).astype(float)
        - (working["selected_quality"] < 0.8).astype(float)
    )
    grouped = working.groupby("strict_group_id", sort=True)
    counts = grouped.size().to_numpy(dtype=np.float64)
    gain_sums = grouped["gain"].sum().to_numpy(dtype=np.float64)
    error_sums = grouped["error_reduction"].sum().to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(counts), size=(iterations, len(counts)))
    denominators = counts[draws].sum(axis=1)
    mean_gains = gain_sums[draws].sum(axis=1) / denominators
    error_rate_reductions = error_sums[draws].sum(axis=1) / denominators
    return {
        "iterations": iterations,
        "unit": "strict_scene_group",
        "mean_gain": {
            "observed": float(working["gain"].mean()),
            "ci95": [float(value) for value in np.quantile(mean_gains, (0.025, 0.975))],
            "probability_above_zero": float(np.mean(mean_gains > 0.0)),
        },
        "high_error_rate_reduction": {
            "observed": float(working["error_reduction"].mean()),
            "ci95": [
                float(value) for value in np.quantile(error_rate_reductions, (0.025, 0.975))
            ],
            "probability_above_zero": float(np.mean(error_rate_reductions > 0.0)),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit V7 artifacts and strict results.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/v7_integrity_audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    paths = {
        "manifest": root / "data/processed/detector_v6_manifest.csv",
        "dpt_predictions": root / "results/detector_v7_dpt_predictions.csv",
        "dpt_metrics": root / "results/detector_v7_dpt_metrics.csv",
        "features": root / "results/detector_v7_dpt_features.csv",
        "v6_samples": root / "results/v6_all_r95/v6_ablation_samples.csv",
        "v7_samples": (
            root / "results/v7_dpt_nonlinear_calibrated/v7_nonlinear_samples.csv"
        ),
        "v7_summary": (
            root / "results/v7_dpt_nonlinear_calibrated/v7_nonlinear_summary.json"
        ),
        "experiment_registry": root / "results/v7_experiment_registry.json",
        "utility_samples": root / "results/v7_utility_extra/v7_utility_samples.csv",
        "utility_summary": root / "results/v7_utility_extra/v7_utility_summary.json",
        "training_oof": root / "results/failure_detector_v7_oof.csv",
        "model": root / "models/failure_detector_v7.joblib",
        "config": root / "models/failure_detector_v7.json",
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
    record_check(
        checks,
        "manifest_integrity",
        len(manifest) == 1057 and manifest["sample_id"].is_unique,
        {"samples": len(manifest), "strict_groups": manifest["strict_group_id"].nunique()},
    )

    predictions = pd.read_csv(paths["dpt_predictions"], low_memory=False)
    prediction_valid = (
        len(predictions) == len(manifest)
        and predictions["sample_id"].is_unique
        and set(predictions["sample_id"].astype(str)) == sample_ids
        and (predictions["status"] == "ok").all()
        and set(predictions["model_id"]) == {DPT_MODEL}
        and set(predictions["model_revision"]) == {DPT_REVISION}
    )
    record_check(checks, "dpt_prediction_coverage_and_revision", prediction_valid, len(predictions))
    array_audit = prediction_array_audit(predictions, root)
    record_check(checks, "dpt_prediction_arrays", True, array_audit)

    dpt_metrics = pd.read_csv(paths["dpt_metrics"], low_memory=False)
    metric_columns = [
        "spearman",
        "ordinal_accuracy",
        "aligned_inverse_nmae",
        "aligned_abs_rel",
    ]
    metric_valid = (
        len(dpt_metrics) == len(manifest)
        and dpt_metrics["sample_id"].is_unique
        and set(dpt_metrics["sample_id"].astype(str)) == sample_ids
        and np.isfinite(dpt_metrics[metric_columns].to_numpy()).all()
        and dpt_metrics["ordinal_accuracy"].between(0.0, 1.0).all()
    )
    record_check(checks, "dpt_metric_integrity", metric_valid, len(dpt_metrics))

    features = pd.read_csv(paths["features"], low_memory=False)
    dpt_features = [column for column in features if column.startswith("feature_dpt_")]
    all_features = [column for column in features if column.startswith("feature_")]
    forbidden = [
        column
        for column in all_features
        if any(token in column for token in ("ordinal", "error", "label", "metric", "elapsed"))
    ]
    record_check(
        checks,
        "feature_integrity",
        len(features) == len(manifest)
        and features["sample_id"].is_unique
        and len(dpt_features) == 14
        and np.isfinite(features[all_features].to_numpy()).all(),
        {"samples": len(features), "all_features": len(all_features), "dpt_features": 14},
    )
    record_check(checks, "feature_names_have_no_target_leakage", not forbidden, forbidden)
    provenance_valid = (
        set(features["secondary_model_revision"]) == {V2_REVISION}
        and set(features["dpt_model_revision"]) == {DPT_REVISION}
    )
    record_check(
        checks,
        "feature_model_provenance",
        provenance_valid,
        {
            "v2": features["secondary_model_revision"].unique().tolist(),
            "dpt": features["dpt_model_revision"].unique().tolist(),
        },
    )

    v6_all = pd.read_csv(paths["v6_samples"], low_memory=False)
    v6 = v6_all[
        (v6_all["dataset"] == "diode") & (v6_all["variant"] == "all_tta_v2")
    ].copy()
    v7_all = pd.read_csv(paths["v7_samples"], low_memory=False)
    v7 = v7_all[
        (v7_all["family"] == "extra_trees")
        & (v7_all["variant"] == "all_tta_v2_dpt")
    ].copy()
    for name, frame in (("v6", v6), ("v7", v7)):
        record_check(
            checks,
            f"{name}_strict_outer_coverage",
            len(frame) == 771
            and frame["sample_id"].is_unique
            and (frame.groupby("strict_group_id")["outer_fold"].nunique() == 1).all(),
            {"samples": len(frame), "groups": frame["strict_group_id"].nunique()},
        )

    summary = json.loads(paths["v7_summary"].read_text(encoding="utf-8"))
    reported = summary["extra_trees/all_tta_v2_dpt"]["summary"]["combined"]
    labels = v7["high_error"].to_numpy(dtype=bool)
    flagged = v7["flagged"].to_numpy(dtype=bool)
    scores = v7["risk_score"].to_numpy(dtype=np.float64)
    recalculated = classification_metrics(labels, flagged)
    record_check(
        checks,
        "v7_threshold_metrics_recalculate",
        compare_metrics(recalculated, reported["thresholded"]),
        recalculated,
    )
    ranking_valid = (
        abs(roc_auc(labels, scores) - reported["roc_auc"]) < 1e-12
        and abs(average_precision(labels, scores) - reported["average_precision"]) < 1e-12
    )
    record_check(
        checks,
        "v7_ranking_metrics_recalculate",
        ranking_valid,
        {"roc_auc": roc_auc(labels, scores), "average_precision": average_precision(labels, scores)},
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

    paired = v6[["sample_id", "strict_group_id", "high_error", "flagged"]].merge(
        v7[["sample_id", "strict_group_id", "high_error", "flagged"]],
        on=["sample_id", "strict_group_id", "high_error"],
        suffixes=("_v6", "_v7"),
        validate="one_to_one",
    )
    negatives = paired[~paired["high_error"]]
    corrected_false_alarms = int((negatives["flagged_v6"] & ~negatives["flagged_v7"]).sum())
    new_false_alarms = int((~negatives["flagged_v6"] & negatives["flagged_v7"]).sum())
    discordant = corrected_false_alarms + new_false_alarms
    mcnemar_p = (
        float(binomtest(corrected_false_alarms, discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    detector_comparison = {
        "v6": classification_metrics(
            paired["high_error"].to_numpy(dtype=bool),
            paired["flagged_v6"].to_numpy(dtype=bool),
        ),
        "v7": classification_metrics(
            paired["high_error"].to_numpy(dtype=bool),
            paired["flagged_v7"].to_numpy(dtype=bool),
        ),
        "corrected_v6_false_alarms": corrected_false_alarms,
        "new_v7_false_alarms": new_false_alarms,
        "paired_exact_binomial_p": mcnemar_p,
        "group_bootstrap": grouped_bootstrap_detector(paired),
    }
    record_check(
        checks,
        "v7_same_recall_lower_fpr_than_v6",
        detector_comparison["v7"]["recall"] == detector_comparison["v6"]["recall"]
        and detector_comparison["v7"]["false_positive_rate"]
        < detector_comparison["v6"]["false_positive_rate"],
        detector_comparison,
    )

    utility_all = pd.read_csv(paths["utility_samples"], low_memory=False)
    utility = utility_all[
        (utility_all["family"] == "extra_trees")
        & (utility_all["variant"] == "all_tta_v2_dpt")
        & (utility_all["candidate_set"] == "v1_v2_dpt")
        & (utility_all["profile"] == "mean_first")
    ].copy()
    record_check(
        checks,
        "utility_strict_outer_coverage",
        len(utility) == 771
        and utility["sample_id"].is_unique
        and (utility.groupby("strict_group_id")["outer_fold"].nunique() == 1).all(),
        len(utility),
    )
    utility_recalculated = routing_metrics(
        utility[["quality_v1", "quality_v2", "quality_dpt"]].to_numpy(),
        utility["selected_model_index"].to_numpy(),
        ("v1", "v2", "dpt"),
        0.8,
    )
    utility_summary = json.loads(paths["utility_summary"].read_text(encoding="utf-8"))
    utility_key = "extra_trees/all_tta_v2_dpt/v1_v2_dpt/mean_first"
    utility_reported = utility_summary[utility_key]["summary"]["selected"]
    record_check(
        checks,
        "utility_metrics_recalculate",
        compare_metrics(
            {
                "mean_ordinal_accuracy": float(
                    utility_recalculated["mean_ordinal_accuracy"]
                ),
                "high_error_samples": float(utility_recalculated["high_error_samples"]),
            },
            utility_reported,
        ),
        utility_recalculated,
    )
    utility_uncertainty = grouped_bootstrap_utility(utility)

    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    model = NonlinearFailureDetector.load(paths["model"])
    record_check(
        checks,
        "saved_model_matches_config",
        len(model.feature_names) == 98
        and list(model.feature_names) == config["feature_spec"]["features"]
        and abs(model.threshold - config["training"]["oof_threshold"]) < 1e-15
        and model.metadata["candidate_models"]["dpt"]["revision"] == DPT_REVISION,
        {"features": len(model.feature_names), "threshold": model.threshold},
    )
    diode_features = features[features["dataset"] == "diode"].reset_index(drop=True)
    deployment_scores = model.predict_proba(diode_features)
    record_check(
        checks,
        "saved_model_scores_are_finite",
        np.isfinite(deployment_scores).all()
        and (deployment_scores >= 0.0).all()
        and (deployment_scores <= 1.0).all(),
        {
            "minimum": float(deployment_scores.min()),
            "maximum": float(deployment_scores.max()),
        },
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
        "version": 7,
        "status": "pass",
        "checks_passed": len(checks),
        "checks": checks,
        "detector_comparison": detector_comparison,
        "utility_uncertainty": utility_uncertainty,
        "limitations": [
            "All V7 comparisons are development-only nested group cross-validation.",
            "The confidence intervals quantify scene-group sampling uncertainty but do not replace an independent final test.",
            "V7 model and variant selection occurred on the same development corpus.",
        ],
        "hashes": {name: sha256(path) for name, path in paths.items()},
    }
    output_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "pass",
                "checks": len(checks),
                **array_audit,
                "detector_comparison": detector_comparison,
                "utility_uncertainty": utility_uncertainty,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
