from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import (
    build_group_folds,
    classification_metrics,
    oracle_fpr_at_recall,
)
from depth_assignment.nonlinear_validation import normalize_scores, select_operating_threshold
from depth_assignment.pixel_error_training import predict_model, train_model


THRESHOLD_STRATEGY = "positive_quantile_interpolation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and cross-fit the V10 pixel-level ordinal-error head."
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("results/v10_pixel_cache/index.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v10_pixel_head_oof"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-loss-weight", type=float, default=0.5)
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260716)
    return parser.parse_args()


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
    frame = pd.read_csv(args.index, low_memory=False)
    frame = frame[frame["status"].isin(["ok", "cached"])].reset_index(drop=True)
    if frame["sample_id"].duplicated().any():
        raise RuntimeError("Pixel cache index contains duplicate samples")
    if frame["strict_group_id"].nunique() < args.folds:
        raise ValueError("Not enough strict groups for the requested folds")
    frame["high_error"] = frame["high_error"].astype(bool)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    labels = frame["high_error"].to_numpy(dtype=bool)
    folds = build_group_folds(frame, args.folds)
    oof = frame[
        ["sample_id", "domain", "strict_group_id", "ordinal_accuracy", "high_error"]
    ].copy()
    for column in (
        "raw_risk_logit",
        "risk_score",
        "map_mean",
        "map_top10_mean",
        "map_std",
        "map_mae",
    ):
        oof[column] = np.nan
    oof["outer_fold"] = -1
    fold_details = []
    started = time.perf_counter()
    for fold_index, validation_groups in enumerate(folds):
        validation = frame["strict_group_id"].astype(str).isin(validation_groups).to_numpy()
        training_frame = frame.loc[~validation].reset_index(drop=True)
        validation_frame = frame.loc[validation].reset_index(drop=True)
        model, history = train_model(
            training_frame,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            image_loss_weight=args.image_loss_weight,
            seed=args.seed + fold_index,
        )
        training_predictions = predict_model(
            model,
            training_frame,
            device=device,
            batch_size=args.batch_size * 2,
        )
        validation_predictions = predict_model(
            model,
            validation_frame,
            device=device,
            batch_size=args.batch_size * 2,
        )
        _, score_mean, score_scale = normalize_scores(training_predictions["raw_risk_logit"])
        validation_scores, _, _ = normalize_scores(
            validation_predictions["raw_risk_logit"],
            score_mean,
            score_scale,
        )
        source_indices = np.flatnonzero(validation)
        oof.loc[source_indices, "outer_fold"] = fold_index
        oof.loc[source_indices, "risk_score"] = validation_scores
        for name, values in validation_predictions.items():
            oof.loc[source_indices, name] = values
        checkpoint = {
            "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "layer_count": int(frame["layer_count"].iloc[0]),
            "projection_dim": int(frame["projection_dim"].iloc[0]),
            "auxiliary_channels": int(frame["auxiliary_channels"].iloc[0]),
            "score_mean": score_mean,
            "score_scale": score_scale,
            "validation_groups": validation_groups,
        }
        torch.save(checkpoint, args.output_dir / f"fold_{fold_index}.pt")
        fold_details.append(
            {
                "fold": fold_index,
                "validation_groups": validation_groups,
                "training_samples": len(training_frame),
                "validation_samples": len(validation_frame),
                "training_positives": int(training_frame["high_error"].sum()),
                "validation_positives": int(validation_frame["high_error"].sum()),
                "score_mean": score_mean,
                "score_scale": score_scale,
                "history": history,
            }
        )
        print(
            f"fold={fold_index} train={len(training_frame)} validation={len(validation_frame)} "
            f"final_loss={history[-1]['total_loss']:.5f}"
        )

    score_columns = ["risk_score", "map_mean", "map_top10_mean", "map_std"]
    if oof[[*score_columns, "map_mae"]].isna().any().any():
        raise RuntimeError("OOF predictions do not cover every sample")
    ordinal_accuracy = oof["ordinal_accuracy"].to_numpy(dtype=np.float64)
    score_summaries = {
        name: score_summary(labels, oof[name].to_numpy(dtype=np.float64), ordinal_accuracy)
        for name in score_columns
    }
    threshold, threshold_selection, threshold_metrics = select_operating_threshold(
        labels,
        oof["risk_score"].to_numpy(dtype=np.float64),
        oof["strict_group_id"].to_numpy(),
        target_recall=args.target_recall,
        min_group_recall=None,
        threshold_strategy=THRESHOLD_STRATEGY,
    )
    oof["diagnostic_threshold"] = threshold
    oof["diagnostic_flagged"] = oof["risk_score"] >= threshold
    summary = {
        "version": 10,
        "protocol": "fixed_hyperparameter_strict_group_oof_with_global_threshold_diagnostic",
        "validation_scope": "development_only_no_independent_final_test",
        "model": "frozen_multilayer_tokens_plus_pixel_ordinal_error_head",
        "samples": len(frame),
        "positive_samples": int(labels.sum()),
        "strict_groups": int(frame["strict_group_id"].nunique()),
        "device": str(device),
        "elapsed_seconds": time.perf_counter() - started,
        "hyperparameters": {
            "folds": args.folds,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "image_loss_weight": args.image_loss_weight,
            "seed": args.seed,
        },
        "score_summaries": score_summaries,
        "diagnostic_threshold": threshold,
        "diagnostic_threshold_selection": threshold_selection,
        "diagnostic_threshold_metrics": threshold_metrics,
        "diagnostic_threshold_metrics_recomputed": classification_metrics(
            labels,
            oof["diagnostic_flagged"].to_numpy(dtype=bool),
        ),
        "mean_heldout_pixel_mae": float(oof["map_mae"].mean()),
        "folds": fold_details,
        "limitations": [
            "All samples are DIODE development data.",
            "The global OOF threshold is a calibration diagnostic, not nested validation.",
            "No V10 result is promoted without nested threshold calibration and paired testing.",
        ],
    }
    oof.to_csv(args.output_dir / "oof_samples.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_safe({key: value for key, value in summary.items() if key != "folds"}), indent=2))


if __name__ == "__main__":
    main()
