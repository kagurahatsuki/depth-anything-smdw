from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import (
    build_group_folds,
    classification_metrics,
    oracle_fpr_at_recall,
)
from depth_assignment.nonlinear_validation import (
    build_estimator,
    estimator_candidates,
    fit_estimator,
    normalize_scores,
    raw_estimator_scores,
    select_operating_threshold,
)


FAMILY = "scene_pca_extra_trees"
THRESHOLD_STRATEGY = "positive_quantile_interpolation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explore fixed fusion weights and recall targets from cached V10 folds."
    )
    parser.add_argument(
        "--pixel-index",
        type=Path,
        default=Path("results/v10_pixel_cache/index.csv"),
    )
    parser.add_argument(
        "--pixel-oof",
        type=Path,
        default=Path("results/v10_pixel_head_oof/oof_samples.csv"),
    )
    parser.add_argument(
        "--inner-cache-dir",
        type=Path,
        default=Path("results/v10_pixel_inner_cache_e12"),
    )
    parser.add_argument(
        "--v8-samples",
        type=Path,
        default=Path("results/v8_scene_pca_quantile/v7_nonlinear_samples.csv"),
    )
    parser.add_argument(
        "--v8-summary",
        type=Path,
        default=Path("results/v8_scene_pca_quantile/v7_nonlinear_summary.json"),
    )
    parser.add_argument(
        "--normalized-fusion-summary",
        type=Path,
        default=Path("results/v10_pixel_fusion_nested/summary.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v10_pixel_fusion_sweep"),
    )
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260716)
    return parser.parse_args()


def load_single_experiment(path: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    experiment = next(iter(document.values()))
    return experiment["summary"], experiment["folds"]


def candidate_index(parameters: dict[str, object]) -> int:
    for index, candidate in enumerate(estimator_candidates(FAMILY)):
        if candidate == parameters:
            return index
    raise ValueError(f"Unregistered V8 parameters: {parameters}")


def load_pixel_means(
    path: Path,
    fitting_ids: np.ndarray,
    validation_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as cached:
        cached_fitting_ids = cached["fitting_sample_ids"].astype(str)
        cached_validation_ids = cached["validation_sample_ids"].astype(str)
        fitting = cached["fitting_map_mean"].astype(np.float64)
        validation = cached["validation_map_mean"].astype(np.float64)
    if not np.array_equal(cached_fitting_ids, fitting_ids.astype(str)):
        raise RuntimeError(f"Fitting IDs changed for {path}")
    if not np.array_equal(cached_validation_ids, validation_ids.astype(str)):
        raise RuntimeError(f"Validation IDs changed for {path}")
    return fitting, validation


def main() -> None:
    args = parse_args()
    pixel_index = pd.read_csv(args.pixel_index, low_memory=False)
    pixel_oof = pd.read_csv(args.pixel_oof, low_memory=False)[
        ["sample_id", "outer_fold", "map_mean"]
    ].rename(columns={"outer_fold": "pixel_outer_fold", "map_mean": "pixel_raw"})
    v8_samples = pd.read_csv(args.v8_samples, low_memory=False)
    v8_summary, v8_folds = load_single_experiment(args.v8_summary)
    normalized_summary = json.loads(args.normalized_fusion_summary.read_text(encoding="utf-8"))
    normalization_by_fold = {
        int(fold["outer_fold"]): (
            float(fold["outer_pixel_score_mean"]),
            float(fold["outer_pixel_score_scale"]),
        )
        for fold in normalized_summary["folds"]
    }
    feature_names = list(v8_summary["features"])
    frame = v8_samples.merge(
        pixel_index[["sample_id", "cache_path"]],
        on="sample_id",
        validate="one_to_one",
    ).merge(pixel_oof, on="sample_id", validate="one_to_one")
    frame["high_error"] = frame["high_error"].astype(bool)

    components = []
    for fold_record in v8_folds:
        outer_index = int(fold_record["outer_fold"])
        test_groups = [str(group) for group in fold_record["test_groups"]]
        test = frame["strict_group_id"].astype(str).isin(test_groups).to_numpy()
        outer_train = frame.loc[~test].reset_index(drop=True)
        outer_test = frame.loc[test].reset_index(drop=True)
        parameters = dict(fold_record["selected_parameters"])
        selected_index = candidate_index(parameters)
        inner_v8 = np.full(len(outer_train), np.nan, dtype=np.float64)
        inner_pixel_raw = np.full(len(outer_train), np.nan, dtype=np.float64)
        inner_pixel_normalized = np.full(len(outer_train), np.nan, dtype=np.float64)
        for inner_index, validation_groups in enumerate(
            build_group_folds(outer_train, args.inner_folds)
        ):
            validation = (
                outer_train["strict_group_id"]
                .astype(str)
                .isin(validation_groups)
                .to_numpy()
            )
            fitting_frame = outer_train.loc[~validation].reset_index(drop=True)
            validation_frame = outer_train.loc[validation].reset_index(drop=True)
            estimator = build_estimator(
                FAMILY,
                parameters,
                random_state=(
                    args.seed + outer_index * 10_000 + selected_index * 100 + inner_index
                ),
                feature_names=feature_names,
            )
            fit_estimator(
                estimator,
                fitting_frame[feature_names],
                fitting_frame["high_error"].to_numpy(dtype=bool),
                fitting_frame["strict_group_id"].to_numpy(),
            )
            fitting_v8 = raw_estimator_scores(estimator, fitting_frame[feature_names])
            _, v8_mean, v8_scale = normalize_scores(fitting_v8)
            validation_v8 = raw_estimator_scores(estimator, validation_frame[feature_names])
            inner_v8[validation], _, _ = normalize_scores(
                validation_v8,
                v8_mean,
                v8_scale,
            )
            fitting_pixel, validation_pixel = load_pixel_means(
                args.inner_cache_dir / f"outer_{outer_index}_inner_{inner_index}.npz",
                fitting_frame["sample_id"].astype(str).to_numpy(),
                validation_frame["sample_id"].astype(str).to_numpy(),
            )
            inner_pixel_raw[validation] = validation_pixel
            _, pixel_mean, pixel_scale = normalize_scores(fitting_pixel)
            inner_pixel_normalized[validation], _, _ = normalize_scores(
                validation_pixel,
                pixel_mean,
                pixel_scale,
            )
        if not all(
            np.isfinite(values).all()
            for values in (inner_v8, inner_pixel_raw, inner_pixel_normalized)
        ):
            raise RuntimeError(f"Incomplete inner components in outer fold {outer_index}")
        train_labels = outer_train["high_error"].to_numpy(dtype=bool)
        if not np.isclose(
            average_precision(train_labels, inner_v8),
            fold_record["inner_average_precision"],
            atol=1e-12,
        ):
            raise RuntimeError(f"V8 inner AP mismatch in outer fold {outer_index}")
        pixel_mean, pixel_scale = normalization_by_fold[outer_index]
        outer_pixel_normalized, _, _ = normalize_scores(
            outer_test["pixel_raw"].to_numpy(dtype=np.float64),
            pixel_mean,
            pixel_scale,
        )
        components.append(
            {
                "outer_index": outer_index,
                "train_labels": train_labels,
                "train_groups": outer_train["strict_group_id"].to_numpy(),
                "inner_v8": inner_v8,
                "inner_pixel_raw": inner_pixel_raw,
                "inner_pixel_normalized": inner_pixel_normalized,
                "test_indices": np.flatnonzero(test),
                "outer_v8": outer_test["risk_score"].to_numpy(dtype=np.float64),
                "outer_pixel_raw": outer_test["pixel_raw"].to_numpy(dtype=np.float64),
                "outer_pixel_normalized": outer_pixel_normalized,
            }
        )

    labels = frame["high_error"].to_numpy(dtype=bool)
    weights = np.round(np.linspace(0.0, 1.0, 11), 2)
    recall_targets = (0.94, 0.945, 0.95, 0.955, 0.96, 0.965, 0.97)
    rows = []
    for mode in ("raw", "normalized"):
        for weight in weights:
            scores = np.full(len(frame), np.nan, dtype=np.float64)
            flagged = np.zeros(len(frame), dtype=bool)
            for target_recall in recall_targets:
                for component in components:
                    pixel_key = f"inner_pixel_{mode}"
                    outer_pixel_key = f"outer_pixel_{mode}"
                    inner_fusion = (
                        (1.0 - weight) * component["inner_v8"]
                        + weight * component[pixel_key]
                    )
                    threshold, _, _ = select_operating_threshold(
                        component["train_labels"],
                        inner_fusion,
                        component["train_groups"],
                        target_recall=target_recall,
                        min_group_recall=None,
                        threshold_strategy=THRESHOLD_STRATEGY,
                    )
                    outer_fusion = (
                        (1.0 - weight) * component["outer_v8"]
                        + weight * component[outer_pixel_key]
                    )
                    indices = component["test_indices"]
                    scores[indices] = outer_fusion
                    flagged[indices] = outer_fusion >= threshold
                metrics = classification_metrics(labels, flagged)
                rows.append(
                    {
                        "pixel_score_mode": mode,
                        "pixel_weight": weight,
                        "target_inner_recall": target_recall,
                        **metrics,
                        "roc_auc": roc_auc(labels, scores),
                        "average_precision": average_precision(labels, scores),
                        "oracle_fpr_at_recall_95": oracle_fpr_at_recall(
                            labels,
                            scores,
                            0.95,
                        ),
                    }
                )
    sweep = pd.DataFrame(rows)
    eligible = sweep[sweep["true_positive"] >= 113].sort_values(
        ["false_positive", "true_positive", "average_precision"],
        ascending=[True, False, False],
    )
    best = eligible.iloc[0].to_dict() if len(eligible) else None
    summary = {
        "version": 10,
        "protocol": "post_hoc_nested_component_sensitivity_sweep",
        "configuration_count": len(sweep),
        "eligible_configuration_count": len(eligible),
        "eligibility_rule": "true_positive >= 113",
        "best_eligible_configuration": best,
        "v8_reference": {
            "true_positive": 113,
            "false_positive": 131,
            "false_negative": 5,
        },
        "warning": (
            "This is a multiple-comparison exploration over development folds. The best "
            "configuration is optimistically selected and is not confirmatory evidence."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(args.output_dir / "sweep.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(eligible.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
