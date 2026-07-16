from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.grouped_validation import (
    classification_metrics,
    nested_grouped_evaluation,
    summarize_scores,
)


def prefixed_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(column for column in frame if column.startswith(f"feature_{prefix}_"))


def feature_variants(frame: pd.DataFrame) -> dict[str, list[str]]:
    structure = prefixed_columns(frame, "structure")
    transforms = {
        name: prefixed_columns(frame, name) for name in ("gamma", "flip", "blur", "resample")
    }
    compact_gamma = [
        "feature_gamma_consistency_nmae",
        "feature_gamma_residual_p95",
        "feature_gamma_residual_p99",
    ]
    variants = {
        "gamma_compact": compact_gamma,
        "structure_only": structure,
        **{name: sorted(structure + columns) for name, columns in transforms.items()},
        "gamma_flip": sorted(structure + transforms["gamma"] + transforms["flip"]),
        "all_tta": sorted(structure + sum(transforms.values(), [])),
    }
    optional = {
        "v2": prefixed_columns(frame, "v2"),
        "gradient": prefixed_columns(frame, "gradient"),
        "dpt": prefixed_columns(frame, "dpt"),
    }
    if optional["v2"]:
        v2_compact = [
            "feature_v2_consistency_nmae",
            "feature_v2_residual_p95",
            "feature_v2_residual_p99",
        ]
        variants["v2_compact"] = v2_compact
        variants["v2_only"] = sorted(structure + optional["v2"])
        variants["all_tta_v2"] = sorted(variants["all_tta"] + optional["v2"])
    if optional["gradient"]:
        variants["gradient_only"] = sorted(structure + optional["gradient"])
        variants["all_tta_gradient"] = sorted(
            variants["all_tta"] + optional["gradient"]
        )
    if optional["dpt"]:
        variants["dpt_only"] = sorted(structure + optional["dpt"])
        variants["all_tta_dpt"] = sorted(variants["all_tta"] + optional["dpt"])
    if optional["v2"] and optional["gradient"]:
        variants["all_sources"] = sorted(
            variants["all_tta"] + optional["v2"] + optional["gradient"]
        )
    if optional["v2"] and optional["dpt"]:
        variants["v2_dpt"] = sorted(structure + optional["v2"] + optional["dpt"])
        variants["all_tta_v2_dpt"] = sorted(
            variants["all_tta"] + optional["v2"] + optional["dpt"]
        )
    if all(optional.values()):
        variants["all_sources_dpt"] = sorted(
            variants["all_tta"]
            + optional["v2"]
            + optional["gradient"]
            + optional["dpt"]
        )
    for name, columns in variants.items():
        if not columns or any(column not in frame for column in columns):
            raise ValueError(f"Feature variant {name} is incomplete")
    return variants


def merge_inputs(features_path: Path, metrics_path: Path, ordinal_threshold: float) -> pd.DataFrame:
    features = pd.read_csv(features_path)
    features = features[features["status"] == "ok"].copy()
    metrics = pd.read_csv(metrics_path)
    metric_columns = [
        "sample_id",
        "image_path",
        "ordinal_accuracy",
        "spearman",
        "aligned_inverse_nmae",
        "aligned_abs_rel",
    ]
    frame = features.merge(
        metrics[metric_columns],
        on=["sample_id", "image_path"],
        how="inner",
        validate="one_to_one",
    )
    if len(frame) != len(features) or len(frame) != len(metrics):
        raise RuntimeError(
            f"V6 inputs do not match: features={len(features)} metrics={len(metrics)} merged={len(frame)}"
        )
    frame["high_error"] = frame["ordinal_accuracy"] < ordinal_threshold
    return frame


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leakage-resistant V6 feature ablations.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/v6"))
    parser.add_argument("--ordinal-threshold", type=float, default=0.80)
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--min-group-recall", type=float)
    parser.add_argument("--l2", type=float, action="append")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = merge_inputs(args.features, args.metrics, args.ordinal_threshold)
    variants = feature_variants(frame)
    l2_values = tuple(args.l2 or (0.1, 1.0, 10.0, 100.0))
    all_samples = []
    summary: dict[str, object] = {
        "version": 6,
        "protocol": "development_only_nested_group_cross_validation",
        "independent_final_test": False,
        "ordinal_threshold": args.ordinal_threshold,
        "target_inner_recall": args.target_recall,
        "minimum_inner_group_recall": args.min_group_recall,
        "datasets": {},
    }
    fold_details: dict[str, object] = {}
    for variant_name, feature_names in variants.items():
        variant_summary = {}
        for dataset, outer_splits, inner_splits in (("diode", 5, 4), ("cleargrasp", 3, 2)):
            subset = frame[frame["dataset"] == dataset].copy()
            evaluation = nested_grouped_evaluation(
                subset,
                feature_names,
                outer_splits=outer_splits,
                inner_splits=inner_splits,
                l2_values=l2_values,
                target_recall=args.target_recall,
                min_group_recall=args.min_group_recall,
            )
            samples = evaluation.samples.copy()
            samples["variant"] = variant_name
            all_samples.append(samples)
            variant_summary[dataset] = evaluation.summary
            fold_details[f"{variant_name}/{dataset}"] = evaluation.folds
        summary["datasets"][variant_name] = variant_summary

    samples = pd.concat(all_samples, ignore_index=True)
    combined = {}
    for variant, variant_samples in samples.groupby("variant", sort=True):
        labels = variant_samples["high_error"].to_numpy(dtype=bool)
        flagged = variant_samples["flagged"].to_numpy(dtype=bool)
        combined[str(variant)] = {
            "thresholded": classification_metrics(labels, flagged),
            "per_dataset": {
                str(dataset): summarize_scores(group)
                for dataset, group in variant_samples.groupby("dataset", sort=True)
            },
        }
    summary["combined"] = combined
    summary["folds"] = fold_details

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.output_dir / "v6_ablation_samples.csv", index=False)
    (args.output_dir / "v6_ablation_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(combined), indent=2))


if __name__ == "__main__":
    main()
