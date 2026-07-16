from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.utility_routing import nested_utility_routing


def prefixed_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(column for column in frame if column.startswith(f"feature_{prefix}_"))


def feature_variants(frame: pd.DataFrame) -> dict[str, list[str]]:
    structure = prefixed_columns(frame, "structure")
    tta = sum(
        [prefixed_columns(frame, name) for name in ("blur", "flip", "gamma", "resample")],
        [],
    )
    v2 = prefixed_columns(frame, "v2")
    dpt = prefixed_columns(frame, "dpt")
    variants = {
        "all_tta_v2": sorted(structure + tta + v2),
        "v2_only": sorted(structure + v2),
    }
    if dpt:
        variants["v2_dpt"] = sorted(structure + v2 + dpt)
        variants["all_tta_v2_dpt"] = sorted(structure + tta + v2 + dpt)
    return variants


def load_frame(
    features_path: Path,
    v1_metrics_path: Path,
    v2_metrics_path: Path,
    dpt_metrics_path: Path | None,
) -> pd.DataFrame:
    features = pd.read_csv(features_path, low_memory=False)
    if "status" in features:
        features = features[features["status"] == "ok"].copy()
    frame = features.merge(
        pd.read_csv(v1_metrics_path)[["sample_id", "image_path", "ordinal_accuracy"]]
        .rename(columns={"ordinal_accuracy": "quality_v1"}),
        on=["sample_id", "image_path"],
        validate="one_to_one",
    )
    frame = frame.merge(
        pd.read_csv(v2_metrics_path)[["sample_id", "ordinal_accuracy"]].rename(
            columns={"ordinal_accuracy": "quality_v2"}
        ),
        on="sample_id",
        validate="one_to_one",
    )
    if dpt_metrics_path is not None:
        frame = frame.merge(
            pd.read_csv(dpt_metrics_path)[["sample_id", "ordinal_accuracy"]].rename(
                columns={"ordinal_accuracy": "quality_dpt"}
            ),
            on="sample_id",
            validate="one_to_one",
        )
    if len(frame) != len(features):
        raise RuntimeError("Utility routing inputs do not match one-to-one")
    frame["high_error"] = frame["quality_v1"] < 0.8
    return frame


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly evaluate V7 direct model-utility routing."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/detector_v7_dpt_features.csv"),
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
        "--dpt-metrics",
        type=Path,
        default=Path("results/detector_v7_dpt_metrics.csv"),
    )
    parser.add_argument(
        "--candidate-set",
        choices=("v1_v2", "v1_v2_dpt"),
        default="v1_v2_dpt",
    )
    parser.add_argument("--family", action="append")
    parser.add_argument("--variant", action="append")
    parser.add_argument("--profile", action="append")
    parser.add_argument("--ordinal-threshold", type=float, default=0.8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v7_utility_router"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dpt_path = args.dpt_metrics if args.candidate_set == "v1_v2_dpt" else None
    frame = load_frame(args.features, args.v1_metrics, args.v2_metrics, dpt_path)
    diode = frame[frame["dataset"] == "diode"].reset_index(drop=True)
    variants = feature_variants(diode)
    selected_variants = args.variant or ["all_tta_v2_dpt"]
    families = args.family or ["extra_trees", "hist_gradient_boosting", "ridge"]
    profiles = tuple(args.profile or ["mean_first", "error_first"])
    quality_columns = {"v1": "quality_v1", "v2": "quality_v2"}
    if args.candidate_set == "v1_v2_dpt":
        quality_columns["dpt"] = "quality_dpt"

    results = {}
    sample_frames = []
    for variant in selected_variants:
        if variant not in variants:
            raise ValueError(f"Unknown utility feature variant: {variant}")
        for family in families:
            print(f"evaluating family={family} variant={variant}", flush=True)
            evaluations = nested_utility_routing(
                diode,
                variants[variant],
                quality_columns,
                family=family,
                profiles=profiles,
                ordinal_threshold=args.ordinal_threshold,
            )
            for profile, evaluation in evaluations.items():
                key = f"{family}/{variant}/{args.candidate_set}/{profile}"
                results[key] = {
                    "summary": evaluation.summary,
                    "folds": evaluation.folds,
                }
                samples = evaluation.samples.copy()
                samples["family"] = family
                samples["variant"] = variant
                samples["candidate_set"] = args.candidate_set
                samples["profile"] = profile
                sample_frames.append(samples)
                selected = evaluation.summary["selected"]
                print(
                    f"{key}: mean={selected['mean_ordinal_accuracy']:.6f} "
                    f"gain={selected['mean_gain_vs_first_model']:+.6f} "
                    f"high_errors={selected['high_error_samples']:.0f} "
                    f"reduction={selected['high_error_reduction_vs_first_model']:+.0f}",
                    flush=True,
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(sample_frames, ignore_index=True).to_csv(
        args.output_dir / "v7_utility_samples.csv",
        index=False,
    )
    (args.output_dir / "v7_utility_summary.json").write_text(
        json.dumps(json_safe(results), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
