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

V8_KEY = "scene_pca_extra_trees/all_tta_v2_dpt_scene"
RUNS = {
    "aggregate_scene": (
        "v9_aggregate_scene",
        "scene_pca_extra_trees/all_tta_v2_dpt_aggregate_scene",
    ),
    "scene_select_r950": (
        "v9_scene_select",
        "scene_select_extra_trees/all_tta_v2_dpt_scene",
    ),
    "scene_select_r960": (
        "v9_scene_select_r960",
        "scene_select_extra_trees/all_tta_v2_dpt_scene",
    ),
    "group_bagged_r960": (
        "v9_scene_select_group_bagged_r960",
        "scene_select_group_bagged_extra_trees/all_tta_v2_dpt_scene",
    ),
    "group_bagged_r970": (
        "v9_scene_select_group_bagged_r970",
        "scene_select_group_bagged_extra_trees/all_tta_v2_dpt_scene",
    ),
    "scene_hybrid_r950": (
        "v9_scene_hybrid",
        "scene_hybrid_extra_trees/all_tta_v2_dpt_scene",
    ),
    "scene_hybrid_r960": (
        "v9_scene_hybrid_r960",
        "scene_hybrid_extra_trees/all_tta_v2_dpt_scene",
    ),
    "scene_hybrid_discrete": (
        "v9_scene_hybrid_discrete",
        "scene_hybrid_extra_trees/all_tta_v2_dpt_scene",
    ),
    "scene_blend_r950": (
        "v9_scene_blend",
        "scene_pca_hybrid_blend/all_tta_v2_dpt_scene",
    ),
    "scene_blend_discrete": (
        "v9_scene_blend_discrete",
        "scene_pca_hybrid_blend/all_tta_v2_dpt_scene",
    ),
}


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
        raise AssertionError(f"V9 audit failed: {name}: {details}")


def compare_metrics(
    actual: dict[str, float],
    expected: dict[str, float],
    tolerance: float = 1e-12,
) -> bool:
    return all(
        key in expected and abs(float(value) - float(expected[key])) <= tolerance
        for key, value in actual.items()
    )


def grouped_fpr_bootstrap(
    frame: pd.DataFrame,
    *,
    iterations: int = 20_000,
    seed: int = 20260716,
) -> dict[str, object]:
    negative = frame[~frame["high_error"]]
    grouped = negative.groupby("strict_group_id", sort=True)
    counts = grouped.size().to_numpy(dtype=float)
    v8_false = grouped["flagged_v8"].sum().to_numpy(dtype=float)
    v9_false = grouped["flagged_v9"].sum().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(counts), size=(iterations, len(counts)))
    differences = (
        v9_false[draws].sum(axis=1) - v8_false[draws].sum(axis=1)
    ) / counts[draws].sum(axis=1)
    return {
        "iterations": iterations,
        "unit": "strict_scene_group",
        "statistic": "v9_fpr_minus_v8_fpr",
        "observed": float(negative["flagged_v9"].mean() - negative["flagged_v8"].mean()),
        "ci95": [float(value) for value in np.quantile(differences, (0.025, 0.975))],
        "probability_below_zero": float(np.mean(differences < 0.0)),
    }


def load_run(root: Path, directory: str, key: str) -> tuple[pd.DataFrame, dict[str, object]]:
    run_root = root / "results" / directory
    payload = json.loads(
        (run_root / "v7_nonlinear_summary.json").read_text(encoding="utf-8")
    )
    family, variant = key.split("/", maxsplit=1)
    samples = pd.read_csv(run_root / "v7_nonlinear_samples.csv", low_memory=False)
    samples = samples[
        samples["family"].eq(family) & samples["variant"].eq(variant)
    ].copy()
    return samples, payload[key]["summary"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit strict V9 detector experiments.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/v9_integrity_audit.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    registry_path = root / "results/v9_experiment_registry.json"
    v8_audit_path = root / "results/v8_integrity_audit.json"
    v8_root = root / "results/v8_scene_pca_quantile"
    required = [registry_path, v8_audit_path]
    for directory, _ in RUNS.values():
        required.extend(
            [
                root / "results" / directory / "v7_nonlinear_summary.json",
                root / "results" / directory / "v7_nonlinear_samples.csv",
            ]
        )
    record_check(
        checks := [],
        "required_files_exist",
        all(path.is_file() for path in required),
        {path.as_posix(): path.is_file() for path in required},
    )

    v8_audit = json.loads(v8_audit_path.read_text(encoding="utf-8"))
    record_check(
        checks,
        "frozen_v8_audit_passed",
        v8_audit["status"] == "pass" and v8_audit["version"] == 8,
        {"status": v8_audit["status"], "checks": v8_audit["checks_passed"]},
    )

    run_frames: dict[str, pd.DataFrame] = {}
    run_metrics: dict[str, dict[str, object]] = {}
    for name, (directory, key) in RUNS.items():
        samples, summary = load_run(root, directory, key)
        labels = samples["high_error"].to_numpy(dtype=bool)
        flagged = samples["flagged"].to_numpy(dtype=bool)
        scores = samples["risk_score"].to_numpy(dtype=float)
        thresholded = classification_metrics(labels, flagged)
        ranking = {
            "roc_auc": roc_auc(labels, scores),
            "average_precision": average_precision(labels, scores),
        }
        coverage_valid = (
            len(samples) == 771
            and samples["sample_id"].is_unique
            and samples["strict_group_id"].nunique() == 20
            and (samples.groupby("strict_group_id")["outer_fold"].nunique() == 1).all()
        )
        metrics_valid = compare_metrics(thresholded, summary["combined"]["thresholded"])
        ranking_valid = compare_metrics(ranking, summary["combined"])
        protocol_valid = (
            summary["protocol"] == "nested_group_cross_validation"
            and summary["selection_objective"] == "average_precision"
        )
        record_check(
            checks,
            f"{name}_strict_result_recalculates",
            coverage_valid and metrics_valid and ranking_valid and protocol_valid,
            {
                "samples": len(samples),
                "groups": samples["strict_group_id"].nunique(),
                **ranking,
                **thresholded,
            },
        )
        run_frames[name] = samples
        run_metrics[name] = {
            **ranking,
            **thresholded,
            "threshold_strategy": summary["threshold_strategy"],
            "target_inner_recall": summary["target_inner_recall"],
        }

    repeated_score_groups = {
        "scene_select": ("scene_select_r950", "scene_select_r960"),
        "group_bagged": ("group_bagged_r960", "group_bagged_r970"),
        "scene_hybrid": (
            "scene_hybrid_r950",
            "scene_hybrid_r960",
            "scene_hybrid_discrete",
        ),
        "scene_blend": ("scene_blend_r950", "scene_blend_discrete"),
    }
    repeated_score_checks = {}
    for family, names in repeated_score_groups.items():
        reference = run_frames[names[0]].sort_values("sample_id")
        reference_ids = reference["sample_id"].to_numpy()
        reference_scores = reference["risk_score"].to_numpy(dtype=float)
        repeated_score_checks[family] = all(
            np.array_equal(
                run_frames[name].sort_values("sample_id")["sample_id"].to_numpy(),
                reference_ids,
            )
            and np.array_equal(
                run_frames[name].sort_values("sample_id")["risk_score"].to_numpy(dtype=float),
                reference_scores,
            )
            for name in names[1:]
        )
    record_check(
        checks,
        "repeated_runs_have_identical_risk_scores",
        all(repeated_score_checks.values()),
        repeated_score_checks,
    )

    v8_payload = json.loads(
        (v8_root / "v7_nonlinear_summary.json").read_text(encoding="utf-8")
    )
    v8_all = pd.read_csv(v8_root / "v7_nonlinear_samples.csv", low_memory=False)
    v8 = v8_all[
        v8_all["family"].eq("scene_pca_extra_trees")
        & v8_all["variant"].eq("all_tta_v2_dpt_scene")
    ].copy()
    v8_reported = v8_payload[V8_KEY]["summary"]["combined"]["thresholded"]
    record_check(
        checks,
        "v8_baseline_is_unchanged",
        int(v8_reported["true_positive"]) == 113
        and int(v8_reported["false_positive"]) == 131,
        v8_reported,
    )

    closest = run_frames["scene_select_r960"]
    paired = v8[["sample_id", "strict_group_id", "high_error", "flagged"]].merge(
        closest[["sample_id", "strict_group_id", "high_error", "flagged"]],
        on=["sample_id", "strict_group_id", "high_error"],
        suffixes=("_v8", "_v9"),
        validate="one_to_one",
    )
    negative = ~paired["high_error"]
    positive = paired["high_error"]
    corrected = int((negative & paired["flagged_v8"] & ~paired["flagged_v9"]).sum())
    new_false = int((negative & ~paired["flagged_v8"] & paired["flagged_v9"]).sum())
    recovered = int((positive & ~paired["flagged_v8"] & paired["flagged_v9"]).sum())
    new_misses = int((positive & paired["flagged_v8"] & ~paired["flagged_v9"]).sum())
    paired_p = float(binomtest(corrected, corrected + new_false, 0.5).pvalue)
    bootstrap = grouped_fpr_bootstrap(paired)
    closest_comparison = {
        "corrected_v8_false_alarms": corrected,
        "new_v9_false_alarms": new_false,
        "recovered_v8_failures": recovered,
        "new_v9_misses": new_misses,
        "paired_exact_binomial_p": paired_p,
        "group_bootstrap": bootstrap,
    }
    record_check(
        checks,
        "closest_candidate_has_no_supported_improvement",
        run_metrics["scene_select_r960"]["true_positive"] == 113
        and run_metrics["scene_select_r960"]["false_positive"] == 130
        and corrected == 23
        and new_false == 22
        and paired_p >= 0.05
        and bootstrap["ci95"][0] < 0.0 < bootstrap["ci95"][1],
        closest_comparison,
    )

    same_recall = {
        name: metrics
        for name, metrics in run_metrics.items()
        if int(metrics["true_positive"]) >= 113
    }
    record_check(
        checks,
        "no_v9_candidate_qualifies_for_promotion",
        set(same_recall) == {
            "scene_select_r960",
            "group_bagged_r970",
            "scene_hybrid_r960",
            "scene_hybrid_discrete",
        }
        and all(
            int(metrics["false_positive"]) > 131
            for name, metrics in same_recall.items()
            if name != "scene_select_r960"
        ),
        {
            name: {
                "tp": metrics["true_positive"],
                "fp": metrics["false_positive"],
            }
            for name, metrics in same_recall.items()
        },
    )

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registered_trials = {
        Path(trial["path"]).parent.name: trial for trial in registry["trials"]
    }
    registry_metrics_match = all(
        directory in registered_trials
        and int(registered_trials[directory]["true_positive"])
        == int(run_metrics[name]["true_positive"])
        and int(registered_trials[directory]["false_positive"])
        == int(run_metrics[name]["false_positive"])
        for name, (directory, _) in RUNS.items()
    )
    record_check(
        checks,
        "registry_metrics_match_recalculated_runs",
        len(registered_trials) == len(RUNS) and registry_metrics_match,
        {
            directory: {
                "true_positive": registered_trials[directory]["true_positive"],
                "false_positive": registered_trials[directory]["false_positive"],
            }
            for directory in registered_trials
        },
    )
    record_check(
        checks,
        "registry_preserves_v8_as_official",
        registry["status"] == "no_candidate_promoted"
        and registry["official_detector_version"] == 8
        and registry["independent_final_test"] is False
        and not (root / "models/failure_detector_v9.joblib").exists(),
        {
            "status": registry["status"],
            "official_detector_version": registry["official_detector_version"],
        },
    )

    output = args.output if args.output.is_absolute() else root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    hash_paths = {
        "registry": registry_path,
        "v8_audit": v8_audit_path,
        **{
            f"{name}_summary": root / "results" / directory / "v7_nonlinear_summary.json"
            for name, (directory, _) in RUNS.items()
        },
        **{
            f"{name}_samples": root / "results" / directory / "v7_nonlinear_samples.csv"
            for name, (directory, _) in RUNS.items()
        },
    }
    audit = {
        "version": 9,
        "status": "pass_no_candidate_promoted",
        "official_detector_version": 8,
        "checks_passed": len(checks),
        "checks": checks,
        "run_metrics": run_metrics,
        "closest_candidate_comparison": closest_comparison,
        "limitations": [
            "All V9 runs are development-only nested strict-group cross-validation.",
            "Multiple V9 hypotheses were explored on the same development corpus.",
            "The one-false-positive numerical reduction has no paired or group-bootstrap support.",
            "Outer-score fusion was used only as a screening diagnostic and is not a reportable result.",
        ],
        "hashes": {name: sha256(path) for name, path in hash_paths.items()},
    }
    output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": audit["status"],
                "checks": len(checks),
                "official_detector_version": 8,
                "closest_candidate_comparison": closest_comparison,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
