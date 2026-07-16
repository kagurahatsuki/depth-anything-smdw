from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import classification_metrics, oracle_fpr_at_recall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit V10 pixel-error-head experiments.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/v10_integrity_audit.json"),
    )
    return parser.parse_args()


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
        raise AssertionError(f"V10 audit failed: {name}: {details}")


def metrics_match(
    actual: dict[str, float],
    expected: dict[str, float],
    *,
    tolerance: float = 1e-12,
) -> bool:
    return all(
        key in expected and abs(float(value) - float(expected[key])) <= tolerance
        for key, value in actual.items()
    )


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    paths = {
        "registry": root / "results/v10_experiment_registry.json",
        "target": root / "results/v10_pixel_target_validation/summary.json",
        "cache_index": root / "results/v10_pixel_cache/index.csv",
        "head_summary": root / "results/v10_pixel_head_oof/summary.json",
        "head_samples": root / "results/v10_pixel_head_oof/oof_samples.csv",
        "equal_summary": root / "results/v10_pixel_fusion_nested/summary.json",
        "raw_summary": root / "results/v10_pixel_fusion_raw_r960/summary.json",
        "sweep_summary": root / "results/v10_pixel_fusion_sweep/summary.json",
        "sweep_samples": root / "results/v10_pixel_fusion_sweep/sweep.csv",
        "candidate_summary": root / "results/v10_pixel_fusion_candidate/summary.json",
        "candidate_samples": root / "results/v10_pixel_fusion_candidate/samples.csv",
        "v8_audit": root / "results/v8_integrity_audit.json",
    }
    checks: list[dict[str, object]] = []
    record_check(
        checks,
        "required_files_exist",
        all(path.is_file() for path in paths.values()),
        {name: path.is_file() for name, path in paths.items()},
    )

    v8_audit = json.loads(paths["v8_audit"].read_text(encoding="utf-8"))
    record_check(
        checks,
        "v8_reference_audit_passed",
        v8_audit["status"] == "pass" and v8_audit["version"] == 8,
        {"status": v8_audit["status"], "version": v8_audit["version"]},
    )

    target = json.loads(paths["target"].read_text(encoding="utf-8"))
    record_check(
        checks,
        "pixel_target_matches_ordinal_failure",
        target["samples"] == 771
        and target["positive_samples"] == 118
        and target["mean_target_vs_ordinal_error_spearman"] > 0.96
        and target["mean_target_vs_ordinal_error_mae"] < 0.03
        and "upper-bound" in target["warning"],
        target,
    )

    cache_index = pd.read_csv(paths["cache_index"], low_memory=False)
    cache_digest = hashlib.sha256()
    cache_bytes = 0
    cache_shapes_valid = True
    cache_values_valid = True
    for _, row in cache_index.sort_values("sample_id").iterrows():
        cache_path = root / str(row["cache_path"])
        if not cache_path.is_file():
            cache_shapes_valid = False
            continue
        file_digest = sha256(cache_path)
        cache_digest.update(str(row["sample_id"]).encode("utf-8"))
        cache_digest.update(file_digest.encode("ascii"))
        cache_bytes += cache_path.stat().st_size
        with np.load(cache_path) as cached:
            hidden = cached["hidden"]
            auxiliary = cached["auxiliary"]
            target_map = cached["target"]
            valid = cached["valid"].astype(bool)
        cache_shapes_valid &= (
            hidden.shape == (4, 48, 37, 49)
            and auxiliary.shape == (8, 37, 49)
            and target_map.shape == (37, 49)
            and valid.shape == (37, 49)
        )
        cache_values_valid &= (
            np.isfinite(hidden).all()
            and np.isfinite(auxiliary).all()
            and np.isfinite(target_map).all()
            and valid.any()
            and np.all((target_map[valid] >= 0.0) & (target_map[valid] <= 1.0))
        )
    cache_coverage = (
        len(cache_index) == 771
        and cache_index["sample_id"].is_unique
        and cache_index["cache_path"].is_unique
        and cache_index["strict_group_id"].nunique() == 20
        and int(cache_index["high_error"].astype(bool).sum()) == 118
        and cache_index["status"].isin(["ok", "cached"]).all()
    )
    record_check(
        checks,
        "pixel_cache_is_complete_and_finite",
        cache_coverage and cache_shapes_valid and cache_values_valid,
        {
            "samples": len(cache_index),
            "groups": cache_index["strict_group_id"].nunique(),
            "bytes": cache_bytes,
            "aggregate_sha256": cache_digest.hexdigest(),
            "shapes_valid": cache_shapes_valid,
            "values_valid": cache_values_valid,
        },
    )

    head_summary = json.loads(paths["head_summary"].read_text(encoding="utf-8"))
    head = pd.read_csv(paths["head_samples"], low_memory=False)
    head_labels = head["high_error"].astype(bool).to_numpy()
    ordinal_accuracy = head["ordinal_accuracy"].to_numpy(dtype=np.float64)
    head_recalculated = {}
    head_valid = len(head) == 771 and head["sample_id"].is_unique
    for score_name in ("risk_score", "map_mean", "map_top10_mean", "map_std"):
        scores = head[score_name].to_numpy(dtype=np.float64)
        recalculated = {
            "roc_auc": roc_auc(head_labels, scores),
            "average_precision": average_precision(head_labels, scores),
            "oracle_fpr_at_recall_90": oracle_fpr_at_recall(head_labels, scores, 0.90),
            "oracle_fpr_at_recall_95": oracle_fpr_at_recall(head_labels, scores, 0.95),
            "risk_error_spearman": float(
                pd.Series(scores).corr(pd.Series(1.0 - ordinal_accuracy), method="spearman")
            ),
        }
        head_recalculated[score_name] = recalculated
        head_valid &= metrics_match(
            recalculated,
            head_summary["score_summaries"][score_name],
            tolerance=1e-10,
        )
    record_check(
        checks,
        "standalone_pixel_oof_recalculates",
        head_valid,
        head_recalculated,
    )

    candidate_summary = json.loads(paths["candidate_summary"].read_text(encoding="utf-8"))
    candidate = pd.read_csv(paths["candidate_samples"], low_memory=False)
    candidate_labels = candidate["high_error"].astype(bool).to_numpy()
    candidate_flagged = candidate["fusion_flagged"].astype(bool).to_numpy()
    candidate_scores = candidate["fusion_score"].to_numpy(dtype=np.float64)
    candidate_thresholded = classification_metrics(candidate_labels, candidate_flagged)
    candidate_ranking = {
        "roc_auc": roc_auc(candidate_labels, candidate_scores),
        "average_precision": average_precision(candidate_labels, candidate_scores),
        "oracle_fpr_at_recall_90": oracle_fpr_at_recall(
            candidate_labels,
            candidate_scores,
            0.90,
        ),
        "oracle_fpr_at_recall_95": oracle_fpr_at_recall(
            candidate_labels,
            candidate_scores,
            0.95,
        ),
        "risk_error_spearman": float(
            pd.Series(candidate_scores).corr(
                pd.Series(1.0 - candidate["ordinal_accuracy"].to_numpy()),
                method="spearman",
            )
        ),
    }
    candidate_coverage = (
        len(candidate) == 771
        and candidate["sample_id"].is_unique
        and candidate["strict_group_id"].nunique() == 20
        and (candidate.groupby("strict_group_id")["outer_fold"].nunique() == 1).all()
    )
    record_check(
        checks,
        "candidate_strict_result_recalculates",
        candidate_coverage
        and metrics_match(candidate_thresholded, candidate_summary["fusion"]["thresholded"])
        and metrics_match(candidate_ranking, candidate_summary["fusion"]["ranking"], tolerance=1e-10),
        {"ranking": candidate_ranking, "thresholded": candidate_thresholded},
    )

    sweep_summary = json.loads(paths["sweep_summary"].read_text(encoding="utf-8"))
    sweep = pd.read_csv(paths["sweep_samples"], low_memory=False)
    matching = sweep[
        sweep["pixel_score_mode"].eq("normalized")
        & np.isclose(sweep["pixel_weight"], 0.3)
        & np.isclose(sweep["target_inner_recall"], 0.945)
    ]
    improved_region = sweep[
        (sweep["true_positive"] >= 113) & (sweep["false_positive"] < 131)
    ]
    candidate_in_sweep = (
        len(matching) == 1
        and int(matching.iloc[0]["true_positive"]) == 113
        and int(matching.iloc[0]["false_positive"]) == 109
        and sweep_summary["configuration_count"] == 154
        and sweep_summary["warning"].startswith("This is a multiple-comparison")
    )
    record_check(
        checks,
        "candidate_is_transparently_post_hoc",
        candidate_in_sweep
        and len(improved_region) == 15
        and candidate_summary["configuration_status"]
        == "exploratory_selected_from_prior_oof_diagnostics",
        {
            "configuration_count": len(sweep),
            "same_recall_lower_fp_configurations": len(improved_region),
            "candidate_rows": len(matching),
        },
    )

    bootstrap = candidate_summary["paired_group_bootstrap"]
    record_check(
        checks,
        "candidate_is_not_overclaimed",
        candidate_summary["fusion"]["thresholded"]["true_positive"] == 113
        and candidate_summary["fusion"]["thresholded"]["false_positive"] == 109
        and bootstrap["fpr_delta_ci95_low"] < 0.0 < bootstrap["fpr_delta_ci95_high"]
        and candidate_summary["limitations"][1]
        == "The fusion configuration was selected after prior OOF diagnostics.",
        {
            "paired_exchange": candidate_summary["paired_exchange"],
            "group_bootstrap": bootstrap,
        },
    )

    registry = json.loads(paths["registry"].read_text(encoding="utf-8"))
    selected_trial = next(
        trial for trial in registry["trials"] if trial["name"] == "selected_exploratory_candidate"
    )
    record_check(
        checks,
        "registry_preserves_v8_as_official",
        registry["status"] == "exploratory_candidate_not_promoted"
        and registry["official_detector_version"] == 8
        and registry["independent_final_test"] is False
        and registry["promotion_decision"]["promoted"] is False
        and selected_trial["true_positive"] == 113
        and selected_trial["false_positive"] == 109
        and not (root / "models/failure_detector_v10.joblib").exists(),
        {
            "status": registry["status"],
            "official_detector_version": registry["official_detector_version"],
            "candidate": selected_trial,
        },
    )

    output = {
        "version": 10,
        "status": "pass",
        "checks_passed": len(checks),
        "checks": checks,
        "artifacts": {
            name: {"path": path.relative_to(root).as_posix(), "sha256": sha256(path)}
            for name, path in paths.items()
        },
        "conclusion": (
            "The pixel head adds ranking information and nominates a 113 TP / 109 FP "
            "development-fold candidate, but V8 remains official because the candidate was "
            "selected post hoc and its strict-group bootstrap interval crosses zero."
        ),
    }
    output_path = args.output if args.output.is_absolute() else root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(json_safe(output), indent=2), encoding="utf-8")
    print(json.dumps({"status": "pass", "checks": len(checks)}, indent=2))


if __name__ == "__main__":
    main()
