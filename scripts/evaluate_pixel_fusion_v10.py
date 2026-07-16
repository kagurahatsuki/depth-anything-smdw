from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, spearmanr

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
from depth_assignment.pixel_error_training import make_model, predict_model, train_model


FAMILY = "scene_pca_extra_trees"
THRESHOLD_STRATEGY = "positive_quantile_interpolation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly calibrate a fixed V8 and pixel-error-head fusion."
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
        "--pixel-model-dir",
        type=Path,
        default=Path("results/v10_pixel_head_oof"),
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
        "--output-dir",
        type=Path,
        default=Path("results/v10_pixel_fusion_nested"),
    )
    parser.add_argument(
        "--inner-cache-dir",
        type=Path,
        default=Path("results/v10_pixel_inner_cache_e12"),
    )
    parser.add_argument(
        "--pixel-score-mode",
        choices=("normalized", "raw"),
        default="normalized",
    )
    parser.add_argument("--pixel-weight", type=float, default=0.5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-loss-weight", type=float, default=0.5)
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--outer-limit", type=int)
    return parser.parse_args()


def load_v8_summary(path: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if len(document) != 1:
        raise RuntimeError("Expected exactly one V8 experiment in the summary")
    experiment = next(iter(document.values()))
    return experiment["summary"], experiment["folds"]


def selected_candidate_index(parameters: dict[str, object]) -> int:
    for index, candidate in enumerate(estimator_candidates(FAMILY)):
        if candidate == parameters:
            return index
    raise ValueError(f"V8 selected parameters are not registered: {parameters}")


def score_summary(
    labels: np.ndarray,
    scores: np.ndarray,
    ordinal_accuracy: np.ndarray,
) -> dict[str, float]:
    return {
        "roc_auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "oracle_fpr_at_recall_90": oracle_fpr_at_recall(labels, scores, 0.90),
        "oracle_fpr_at_recall_95": oracle_fpr_at_recall(labels, scores, 0.95),
        "risk_error_spearman": float(
            spearmanr(scores, 1.0 - ordinal_accuracy).statistic
        ),
    }


def paired_group_bootstrap(
    samples: pd.DataFrame,
    *,
    repetitions: int = 20_000,
    seed: int = 20260716,
) -> dict[str, float]:
    groups = sorted(samples["strict_group_id"].astype(str).unique())
    group_indices = {
        group: np.flatnonzero(samples["strict_group_id"].astype(str).to_numpy() == group)
        for group in groups
    }
    labels = samples["high_error"].to_numpy(dtype=bool)
    fusion = samples["fusion_flagged"].to_numpy(dtype=bool)
    v8 = samples["v8_flagged"].to_numpy(dtype=bool)
    rng = np.random.default_rng(seed)
    fpr_differences = []
    recall_differences = []
    for _ in range(repetitions):
        selected_groups = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([group_indices[str(group)] for group in selected_groups])
        bootstrap_labels = labels[indices]
        negatives = ~bootstrap_labels
        positives = bootstrap_labels
        if not negatives.any() or not positives.any():
            continue
        fpr_differences.append(
            float(fusion[indices][negatives].mean() - v8[indices][negatives].mean())
        )
        recall_differences.append(
            float(fusion[indices][positives].mean() - v8[indices][positives].mean())
        )
    fpr_values = np.asarray(fpr_differences)
    recall_values = np.asarray(recall_differences)
    return {
        "repetitions": int(len(fpr_values)),
        "fpr_delta_mean": float(fpr_values.mean()),
        "fpr_delta_ci95_low": float(np.percentile(fpr_values, 2.5)),
        "fpr_delta_ci95_high": float(np.percentile(fpr_values, 97.5)),
        "probability_fpr_lower": float(np.mean(fpr_values < 0.0)),
        "recall_delta_mean": float(recall_values.mean()),
        "recall_delta_ci95_low": float(np.percentile(recall_values, 2.5)),
        "recall_delta_ci95_high": float(np.percentile(recall_values, 97.5)),
    }


def paired_exchange(samples: pd.DataFrame) -> dict[str, object]:
    labels = samples["high_error"].to_numpy(dtype=bool)
    fusion = samples["fusion_flagged"].to_numpy(dtype=bool)
    v8 = samples["v8_flagged"].to_numpy(dtype=bool)
    corrected_false_positives = int(np.sum(~labels & v8 & ~fusion))
    introduced_false_positives = int(np.sum(~labels & ~v8 & fusion))
    negative_exchanges = corrected_false_positives + introduced_false_positives
    p_value = (
        float(
            binomtest(
                min(corrected_false_positives, introduced_false_positives),
                negative_exchanges,
                0.5,
            ).pvalue
        )
        if negative_exchanges
        else 1.0
    )
    return {
        "corrected_v8_false_positives": corrected_false_positives,
        "introduced_false_positives": introduced_false_positives,
        "negative_mcnemar_exact_p": p_value,
        "v8_only_true_positives": int(np.sum(labels & v8 & ~fusion)),
        "fusion_only_true_positives": int(np.sum(labels & ~v8 & fusion)),
    }


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def prepare_inner_cache(args: argparse.Namespace) -> None:
    configuration = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "image_loss_weight": args.image_loss_weight,
        "seed": args.seed,
        "inner_folds": args.inner_folds,
    }
    args.inner_cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.inner_cache_dir / "configuration.json"
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing != configuration:
            raise RuntimeError(
                f"Inner pixel cache configuration mismatch: {existing} != {configuration}"
            )
    else:
        metadata_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")


def load_inner_pixel_cache(
    path: Path,
    fitting_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    if not path.exists():
        return None
    # These caches are generated locally by this script. Older files stored IDs as
    # object arrays, so allow_pickle is required only for backward-compatible IDs.
    with np.load(path, allow_pickle=True) as cached:
        fitting_ids = cached["fitting_sample_ids"].astype(str)
        validation_ids = cached["validation_sample_ids"].astype(str)
        fitting_map_mean = cached["fitting_map_mean"].astype(np.float64)
        validation_map_mean = cached["validation_map_mean"].astype(np.float64)
        final_loss = float(cached["final_loss"])
    if not np.array_equal(fitting_ids, fitting_frame["sample_id"].astype(str).to_numpy()):
        raise RuntimeError(f"Fitting sample order changed for inner cache {path}")
    if not np.array_equal(
        validation_ids,
        validation_frame["sample_id"].astype(str).to_numpy(),
    ):
        raise RuntimeError(f"Validation sample order changed for inner cache {path}")
    return fitting_map_mean, validation_map_mean, final_loss


def save_inner_pixel_cache(
    path: Path,
    fitting_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    fitting_map_mean: np.ndarray,
    validation_map_mean: np.ndarray,
    final_loss: float,
) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        fitting_sample_ids=np.asarray(
            fitting_frame["sample_id"].astype(str).tolist(),
            dtype=np.str_,
        ),
        validation_sample_ids=np.asarray(
            validation_frame["sample_id"].astype(str).tolist(),
            dtype=np.str_,
        ),
        fitting_map_mean=np.asarray(fitting_map_mean, dtype=np.float32),
        validation_map_mean=np.asarray(validation_map_mean, dtype=np.float32),
        final_loss=np.asarray(final_loss, dtype=np.float64),
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.pixel_weight <= 1.0:
        raise ValueError("pixel_weight must be in [0, 1]")
    prepare_inner_cache(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pixel_index = pd.read_csv(args.pixel_index, low_memory=False)
    pixel_index = pixel_index[pixel_index["status"].isin(["ok", "cached"])].copy()
    pixel_oof = pd.read_csv(args.pixel_oof, low_memory=False)[
        ["sample_id", "outer_fold", "map_mean"]
    ].rename(columns={"outer_fold": "pixel_outer_fold", "map_mean": "pixel_map_mean"})
    v8_samples = pd.read_csv(args.v8_samples, low_memory=False)
    v8_summary, v8_folds = load_v8_summary(args.v8_summary)
    feature_names = list(v8_summary["features"])
    pixel_columns = [
        "sample_id",
        "cache_path",
        "layer_count",
        "projection_dim",
        "auxiliary_channels",
    ]
    frame = v8_samples.merge(
        pixel_index[pixel_columns],
        on="sample_id",
        validate="one_to_one",
    ).merge(pixel_oof, on="sample_id", validate="one_to_one")
    if len(frame) != len(v8_samples) or len(frame) != len(pixel_index):
        raise RuntimeError("V8 and pixel inputs do not have identical sample coverage")
    frame["high_error"] = frame["high_error"].astype(bool)
    frame["flagged"] = frame["flagged"].astype(bool)
    if not np.isfinite(frame[feature_names].to_numpy(dtype=np.float64)).all():
        raise ValueError("V8 features contain non-finite values")

    output = frame[
        [
            "sample_id",
            "domain",
            "strict_group_id",
            "ordinal_accuracy",
            "high_error",
            "outer_fold",
            "risk_score",
            "flagged",
        ]
    ].rename(columns={"risk_score": "v8_score", "flagged": "v8_flagged"})
    for column in (
        "pixel_score",
        "fusion_score",
        "fusion_threshold",
    ):
        output[column] = np.nan
    output["fusion_flagged"] = pd.Series(pd.NA, index=output.index, dtype="boolean")

    fold_details = []
    started = time.perf_counter()
    evaluated_folds = v8_folds[: args.outer_limit] if args.outer_limit else v8_folds
    for fold_record in evaluated_folds:
        outer_index = int(fold_record["outer_fold"])
        test_groups = [str(group) for group in fold_record["test_groups"]]
        test_mask = frame["strict_group_id"].astype(str).isin(test_groups).to_numpy()
        if set(frame.loc[test_mask, "strict_group_id"].astype(str)) != set(test_groups):
            raise RuntimeError(f"V8 outer fold {outer_index} group membership changed")
        if not (frame.loc[test_mask, "outer_fold"].astype(int) == outer_index).all():
            raise RuntimeError(f"V8 samples disagree with fold record {outer_index}")
        if not (frame.loc[test_mask, "pixel_outer_fold"].astype(int) == outer_index).all():
            raise RuntimeError(f"Pixel OOF samples disagree with fold record {outer_index}")
        outer_train = frame.loc[~test_mask].reset_index(drop=True)
        outer_test = frame.loc[test_mask].reset_index(drop=True)
        train_labels = outer_train["high_error"].to_numpy(dtype=bool)
        parameters = dict(fold_record["selected_parameters"])
        candidate_index = selected_candidate_index(parameters)
        inner_folds = build_group_folds(outer_train, args.inner_folds)
        inner_v8_scores = np.full(len(outer_train), np.nan, dtype=np.float64)
        inner_pixel_scores = np.full(len(outer_train), np.nan, dtype=np.float64)
        inner_details = []
        for inner_index, validation_groups in enumerate(inner_folds):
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
                    args.seed + outer_index * 10_000 + candidate_index * 100 + inner_index
                ),
                feature_names=feature_names,
            )
            fit_estimator(
                estimator,
                fitting_frame[feature_names],
                fitting_frame["high_error"].to_numpy(dtype=bool),
                fitting_frame["strict_group_id"].to_numpy(),
            )
            fitting_v8_raw = raw_estimator_scores(estimator, fitting_frame[feature_names])
            _, v8_mean, v8_scale = normalize_scores(fitting_v8_raw)
            validation_v8_raw = raw_estimator_scores(estimator, validation_frame[feature_names])
            inner_v8_scores[validation], _, _ = normalize_scores(
                validation_v8_raw,
                v8_mean,
                v8_scale,
            )

            inner_cache_path = (
                args.inner_cache_dir / f"outer_{outer_index}_inner_{inner_index}.npz"
            )
            cached_pixel = load_inner_pixel_cache(
                inner_cache_path,
                fitting_frame,
                validation_frame,
            )
            if cached_pixel is None:
                pixel_model, history = train_model(
                    fitting_frame,
                    device=device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    weight_decay=args.weight_decay,
                    image_loss_weight=args.image_loss_weight,
                    seed=args.seed + outer_index * 100 + inner_index,
                )
                fitting_pixel = predict_model(
                    pixel_model,
                    fitting_frame,
                    device=device,
                    batch_size=args.batch_size * 2,
                )["map_mean"]
                validation_pixel = predict_model(
                    pixel_model,
                    validation_frame,
                    device=device,
                    batch_size=args.batch_size * 2,
                )["map_mean"]
                final_loss = history[-1]["total_loss"]
                save_inner_pixel_cache(
                    inner_cache_path,
                    fitting_frame,
                    validation_frame,
                    fitting_pixel,
                    validation_pixel,
                    final_loss,
                )
                del pixel_model
            else:
                fitting_pixel, validation_pixel, final_loss = cached_pixel
            _, pixel_mean, pixel_scale = normalize_scores(fitting_pixel)
            if args.pixel_score_mode == "normalized":
                inner_pixel_scores[validation], _, _ = normalize_scores(
                    validation_pixel,
                    pixel_mean,
                    pixel_scale,
                )
            else:
                inner_pixel_scores[validation] = validation_pixel
            inner_details.append(
                {
                    "inner_fold": inner_index,
                    "validation_groups": validation_groups,
                    "fitting_samples": len(fitting_frame),
                    "validation_samples": len(validation_frame),
                    "v8_score_mean": v8_mean,
                    "v8_score_scale": v8_scale,
                    "pixel_score_mean": pixel_mean,
                    "pixel_score_scale": pixel_scale,
                    "pixel_final_loss": final_loss,
                    "pixel_cache_path": inner_cache_path.as_posix(),
                }
            )
            del estimator
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"outer={outer_index} inner={inner_index} "
                f"fit={len(fitting_frame)} validation={len(validation_frame)}"
            )
        if not np.isfinite(inner_v8_scores).all() or not np.isfinite(inner_pixel_scores).all():
            raise RuntimeError(f"Inner scores are incomplete in outer fold {outer_index}")
        reproduced_v8_ap = average_precision(train_labels, inner_v8_scores)
        reproduced_v8_auc = roc_auc(train_labels, inner_v8_scores)
        if not np.isclose(reproduced_v8_ap, fold_record["inner_average_precision"], atol=1e-12):
            raise RuntimeError(f"V8 inner AP was not reproduced in outer fold {outer_index}")
        if not np.isclose(reproduced_v8_auc, fold_record["inner_roc_auc"], atol=1e-12):
            raise RuntimeError(f"V8 inner AUC was not reproduced in outer fold {outer_index}")

        inner_fusion_scores = (
            (1.0 - args.pixel_weight) * inner_v8_scores
            + args.pixel_weight * inner_pixel_scores
        )
        threshold, threshold_selection, threshold_metrics = select_operating_threshold(
            train_labels,
            inner_fusion_scores,
            outer_train["strict_group_id"].to_numpy(),
            target_recall=args.target_recall,
            min_group_recall=None,
            threshold_strategy=THRESHOLD_STRATEGY,
        )

        checkpoint = torch.load(
            args.pixel_model_dir / f"fold_{outer_index}.pt",
            map_location=device,
            weights_only=True,
        )
        outer_pixel_model = make_model(outer_train).to(device)
        outer_pixel_model.load_state_dict(checkpoint["state_dict"])
        outer_training_pixel = predict_model(
            outer_pixel_model,
            outer_train,
            device=device,
            batch_size=args.batch_size * 2,
        )["map_mean"]
        outer_test_pixel = predict_model(
            outer_pixel_model,
            outer_test,
            device=device,
            batch_size=args.batch_size * 2,
        )["map_mean"]
        if not np.allclose(
            outer_test_pixel,
            outer_test["pixel_map_mean"].to_numpy(dtype=np.float64),
            atol=1e-6,
        ):
            raise RuntimeError(f"Saved pixel OOF scores changed in outer fold {outer_index}")
        _, outer_pixel_mean, outer_pixel_scale = normalize_scores(outer_training_pixel)
        if args.pixel_score_mode == "normalized":
            outer_pixel_scores, _, _ = normalize_scores(
                outer_test_pixel,
                outer_pixel_mean,
                outer_pixel_scale,
            )
        else:
            outer_pixel_scores = outer_test_pixel.astype(np.float64)
        outer_fusion_scores = (
            (1.0 - args.pixel_weight)
            * outer_test["risk_score"].to_numpy(dtype=np.float64)
            + args.pixel_weight * outer_pixel_scores
        )
        source_indices = np.flatnonzero(test_mask)
        output.loc[source_indices, "pixel_score"] = outer_pixel_scores
        output.loc[source_indices, "fusion_score"] = outer_fusion_scores
        output.loc[source_indices, "fusion_threshold"] = threshold
        output.loc[source_indices, "fusion_flagged"] = outer_fusion_scores >= threshold
        fold_details.append(
            {
                "outer_fold": outer_index,
                "test_groups": test_groups,
                "selected_v8_parameters": parameters,
                "reproduced_v8_inner_average_precision": reproduced_v8_ap,
                "reproduced_v8_inner_roc_auc": reproduced_v8_auc,
                "pixel_inner_average_precision": average_precision(
                    train_labels,
                    inner_pixel_scores,
                ),
                "pixel_inner_roc_auc": roc_auc(train_labels, inner_pixel_scores),
                "fusion_inner_average_precision": average_precision(
                    train_labels,
                    inner_fusion_scores,
                ),
                "fusion_inner_roc_auc": roc_auc(train_labels, inner_fusion_scores),
                "threshold": threshold,
                "threshold_selection": threshold_selection,
                "threshold_metrics": threshold_metrics,
                "outer_pixel_score_mean": outer_pixel_mean,
                "outer_pixel_score_scale": outer_pixel_scale,
                "inner_folds": inner_details,
            }
        )
        del outer_pixel_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    evaluated = output[output["fusion_score"].notna()].copy()
    evaluated["fusion_flagged"] = evaluated["fusion_flagged"].astype(bool)
    labels = evaluated["high_error"].to_numpy(dtype=bool)
    ordinal_accuracy = evaluated["ordinal_accuracy"].to_numpy(dtype=np.float64)
    fusion_scores = evaluated["fusion_score"].to_numpy(dtype=np.float64)
    v8_scores = evaluated["v8_score"].to_numpy(dtype=np.float64)
    summary = {
        "version": 10,
        "protocol": "nested_group_threshold_calibration_fixed_fusion",
        "validation_scope": "development_only_no_independent_final_test",
        "completed_outer_folds": len(evaluated_folds),
        "samples": len(evaluated),
        "positive_samples": int(labels.sum()),
        "strict_groups": int(evaluated["strict_group_id"].nunique()),
        "pixel_weight": args.pixel_weight,
        "pixel_score_mode": args.pixel_score_mode,
        "configuration_status": "exploratory_selected_from_prior_oof_diagnostics",
        "target_inner_recall": args.target_recall,
        "threshold_strategy": THRESHOLD_STRATEGY,
        "device": str(device),
        "elapsed_seconds": time.perf_counter() - started,
        "fusion": {
            "ranking": score_summary(labels, fusion_scores, ordinal_accuracy),
            "thresholded": classification_metrics(
                labels,
                evaluated["fusion_flagged"].to_numpy(dtype=bool),
            ),
        },
        "v8_reference": {
            "ranking": score_summary(labels, v8_scores, ordinal_accuracy),
            "thresholded": classification_metrics(
                labels,
                evaluated["v8_flagged"].to_numpy(dtype=bool),
            ),
        },
        "paired_exchange": paired_exchange(evaluated),
        "paired_group_bootstrap": paired_group_bootstrap(evaluated),
        "folds": fold_details,
        "integrity_checks": {
            "identical_sample_coverage": len(frame) == len(v8_samples) == len(pixel_index),
            "v8_inner_scores_exactly_reproduced": True,
            "saved_pixel_outer_scores_reproduced": True,
            "outer_group_overlap": False,
        },
        "limitations": [
            "All samples are DIODE development data.",
            "The fusion configuration was selected after prior OOF diagnostics.",
            "An independent scene-level test set is still required for a final claim.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluated.to_csv(args.output_dir / "samples.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            json_safe({key: value for key, value in summary.items() if key != "folds"}),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
