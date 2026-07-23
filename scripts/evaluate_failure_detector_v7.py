from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.nonlinear_validation import nested_nonlinear_evaluation


def prefixed_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(column for column in frame if column.startswith(f"feature_{prefix}_"))


def feature_variants(frame: pd.DataFrame) -> dict[str, list[str]]:
    structure = prefixed_columns(frame, "structure")
    tta = sum(
        [prefixed_columns(frame, name) for name in ("blur", "flip", "gamma", "resample")],
        [],
    )
    v2 = prefixed_columns(frame, "v2")
    gradient = prefixed_columns(frame, "gradient")
    dpt = prefixed_columns(frame, "dpt")
    scene = prefixed_columns(frame, "scene")
    aggregate = prefixed_columns(frame, "aggregate")
    variants = {
        "all_tta_v2": sorted(structure + tta + v2),
        "v2_only": sorted(structure + v2),
    }
    if gradient:
        variants["all_sources"] = sorted(structure + tta + v2 + gradient)
    if dpt:
        variants["dpt_only"] = sorted(structure + dpt)
        variants["all_tta_dpt"] = sorted(structure + tta + dpt)
        variants["v2_dpt"] = sorted(structure + v2 + dpt)
        variants["all_tta_v2_dpt"] = sorted(structure + tta + v2 + dpt)
    if gradient and dpt:
        variants["all_sources_dpt"] = sorted(structure + tta + v2 + gradient + dpt)
    if dpt and scene:
        variants["all_tta_v2_dpt_scene"] = sorted(structure + tta + v2 + dpt + scene)
        if aggregate:
            variants["all_tta_v2_dpt_aggregate_scene"] = sorted(
                structure + tta + aggregate + v2 + dpt + scene
            )
    return variants


def load_frame(features_path: Path, metrics_path: Path) -> pd.DataFrame:
    features = pd.read_csv(features_path, low_memory=False)
    metrics = pd.read_csv(metrics_path, low_memory=False)
    frame = features.merge(
        metrics[["sample_id", "image_path", "ordinal_accuracy"]],
        on=["sample_id", "image_path"],
        validate="one_to_one",
    )
    if len(frame) != len(features) or len(frame) != len(metrics):
        raise RuntimeError("V7 features and metrics do not match one-to-one")
    frame["high_error"] = frame["ordinal_accuracy"] < 0.8
    return frame


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly evaluate aggressive nonlinear V7 detector heads."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/detector_v6_all_features.csv"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("results/detector_v6_baseline_metrics.csv"),
    )
    parser.add_argument(
        "--scene-embeddings",
        type=Path,
        help="Optional V1 scene embeddings, reduced inside each training fold.",
    )
    parser.add_argument("--family", action="append")
    parser.add_argument("--variant", action="append")
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--min-group-recall", type=float)
    parser.add_argument(
        "--selection-objective",
        choices=("average_precision", "fpr_at_target_recall"),
        default="average_precision",
    )
    parser.add_argument(
        "--threshold-strategy",
        choices=("recall_constraint", "positive_quantile_interpolation"),
        default="recall_constraint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v7_nonlinear"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_frame(args.features, args.metrics)
    if args.scene_embeddings is not None:
        scenes = pd.read_csv(args.scene_embeddings, low_memory=False)
        scene_columns = prefixed_columns(scenes, "scene")
        if not scene_columns:
            raise ValueError("Scene embedding table contains no feature_scene_ columns")
        before = len(frame)
        frame = frame.merge(
            scenes[["sample_id", *scene_columns]],
            on="sample_id",
            validate="one_to_one",
        )
        if len(frame) != before:
            raise RuntimeError("Scene embeddings do not cover every V7 sample")
    diode = frame[frame["dataset"] == "diode"].reset_index(drop=True)
    variants = feature_variants(diode)
    selected_variants = args.variant or ["all_tta_v2"]
    families = args.family or ["rbf_svm", "extra_trees", "hist_gradient_boosting"]
    results = {}
    sample_frames = []
    for variant in selected_variants:
        if variant not in variants:
            raise ValueError(f"Unknown V7 feature variant: {variant}")
        for family in families:
            print(f"evaluating family={family} variant={variant}", flush=True)
            evaluation = nested_nonlinear_evaluation(
                diode,
                variants[variant],
                family=family,
                target_recall=args.target_recall,
                min_group_recall=args.min_group_recall,
                selection_objective=args.selection_objective,
                threshold_strategy=args.threshold_strategy,
            )
            key = f"{family}/{variant}"
            results[key] = {"summary": evaluation.summary, "folds": evaluation.folds}
            samples = evaluation.samples.copy()
            samples["family"] = family
            samples["variant"] = variant
            sample_frames.append(samples)
            combined = evaluation.summary["combined"]
            print(
                f"{key}: auc={combined['roc_auc']:.4f} "
                f"ap={combined['average_precision']:.4f} "
                f"recall={combined['thresholded']['recall']:.4f} "
                f"fpr={combined['thresholded']['false_positive_rate']:.4f}",
                flush=True,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(sample_frames, ignore_index=True).to_csv(
        args.output_dir / "v7_nonlinear_samples.csv",
        index=False,
    )
    (args.output_dir / "v7_nonlinear_summary.json").write_text(
        json.dumps(json_safe(results), indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
