from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from depth_assignment.detector_calibration import (
    select_threshold_with_recall,
    stabilize_threshold_between_scores,
    train_weighted_logistic_detector,
)
from depth_assignment.failure_detector import average_precision, roc_auc


@dataclass(frozen=True)
class GroupedEvaluation:
    samples: pd.DataFrame
    summary: dict[str, object]
    folds: list[dict[str, object]]


@dataclass(frozen=True)
class GroupedOofScores:
    scores: np.ndarray
    folds: list[dict[str, object]]


def classification_metrics(labels: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    true_positive = int(np.sum(labels & flagged))
    false_positive = int(np.sum(~labels & flagged))
    false_negative = int(np.sum(labels & ~flagged))
    true_negative = int(np.sum(~labels & ~flagged))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "samples": float(len(labels)),
        "positive_samples": float(labels.sum()),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
        "true_negative": float(true_negative),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2.0 * precision * recall / max(precision + recall, 1e-12)),
        "false_positive_rate": float(
            false_positive / max(false_positive + true_negative, 1)
        ),
        "accuracy": float((true_positive + true_negative) / max(len(labels), 1)),
    }


def oracle_fpr_at_recall(
    labels: np.ndarray,
    scores: np.ndarray,
    target_recall: float,
) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    candidates = np.unique(np.concatenate([[0.0], scores, [1.0]]))
    values = []
    for threshold in candidates:
        metrics = classification_metrics(labels, scores >= threshold)
        if metrics["recall"] >= target_recall:
            values.append(metrics["false_positive_rate"])
    return float(min(values)) if values else float("nan")


def select_threshold_with_group_recall(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    *,
    target_recall: float,
    min_group_recall: float,
    min_group_positives: int = 2,
) -> tuple[float, dict[str, float]]:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(groups).astype(str)
    if labels.shape != scores.shape or labels.shape != groups.shape:
        raise ValueError("Labels, scores, and groups must have matching shapes")
    eligible_groups = [
        group
        for group in np.unique(groups)
        if int(labels[groups == group].sum()) >= min_group_positives
    ]
    candidates = np.unique(np.concatenate([[0.0], scores, [1.0]]))
    eligible: list[tuple[float, dict[str, float]]] = []
    for threshold in candidates:
        flagged = scores >= threshold
        metrics = classification_metrics(labels, flagged)
        if metrics["recall"] < target_recall:
            continue
        group_recalls = [
            classification_metrics(labels[groups == group], flagged[groups == group])["recall"]
            for group in eligible_groups
        ]
        if group_recalls and min(group_recalls) < min_group_recall:
            continue
        metrics["minimum_eligible_group_recall"] = (
            float(min(group_recalls)) if group_recalls else float("nan")
        )
        metrics["eligible_recall_groups"] = float(len(group_recalls))
        eligible.append((float(threshold), metrics))
    if not eligible:
        raise RuntimeError("No threshold satisfies the pooled and group recall constraints")
    return max(
        eligible,
        key=lambda item: (
            item[1]["precision"],
            item[1]["f1"],
            item[0],
        ),
    )


def build_group_folds(
    frame: pd.DataFrame,
    n_splits: int,
    *,
    group_column: str = "strict_group_id",
    label_column: str = "high_error",
    stratum_column: str = "domain",
) -> list[list[str]]:
    if n_splits < 2:
        raise ValueError("Grouped evaluation requires at least two folds")
    required = {group_column, label_column, stratum_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing grouping columns: {missing}")

    records = []
    for group_id, group in frame.groupby(group_column, sort=True):
        strata = group[stratum_column].astype(str).unique()
        if len(strata) != 1:
            raise ValueError(f"Group {group_id} spans multiple strata: {strata.tolist()}")
        positives = int(group[label_column].astype(bool).sum())
        records.append(
            {
                "group": str(group_id),
                "stratum": str(strata[0]),
                "samples": len(group),
                "positives": positives,
                "negatives": len(group) - positives,
            }
        )
    if len(records) < n_splits:
        raise ValueError(f"Cannot create {n_splits} folds from {len(records)} groups")

    records.sort(
        key=lambda item: (
            -item["positives"],
            -item["negatives"],
            -item["samples"],
            item["group"],
        )
    )
    folds: list[list[str]] = [[] for _ in range(n_splits)]
    fold_positives = [0] * n_splits
    fold_negatives = [0] * n_splits
    fold_strata: list[dict[str, int]] = [{} for _ in range(n_splits)]
    for record in records:
        stratum = str(record["stratum"])
        fold_index = min(
            range(n_splits),
            key=lambda index: (
                fold_strata[index].get(stratum, 0),
                fold_positives[index],
                fold_negatives[index],
                len(folds[index]),
                index,
            ),
        )
        folds[fold_index].append(str(record["group"]))
        fold_positives[fold_index] += int(record["positives"])
        fold_negatives[fold_index] += int(record["negatives"])
        fold_strata[fold_index][stratum] = fold_strata[fold_index].get(stratum, 0) + 1

    if any(not fold for fold in folds):
        raise RuntimeError("Grouped fold construction produced an empty fold")
    flattened = [group for fold in folds for group in fold]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("A group was assigned to more than one fold")
    return [sorted(fold) for fold in folds]


def summarize_scores(samples: pd.DataFrame) -> dict[str, object]:
    labels = samples["high_error"].to_numpy(dtype=bool)
    scores = samples["risk_score"].to_numpy(dtype=np.float64)
    flagged = samples["flagged"].to_numpy(dtype=bool)
    error_severity = 1.0 - samples["ordinal_accuracy"].to_numpy(dtype=np.float64)
    correlation = float(spearmanr(scores, error_severity).statistic)
    return {
        "thresholded": classification_metrics(labels, flagged),
        "roc_auc": roc_auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "risk_error_spearman": correlation,
        "oracle_fpr_at_recall_90": oracle_fpr_at_recall(labels, scores, 0.90),
        "oracle_fpr_at_recall_95": oracle_fpr_at_recall(labels, scores, 0.95),
    }


def _metric_key(labels: np.ndarray, scores: np.ndarray, l2: float) -> tuple[float, float, float]:
    ap = average_precision(labels, scores)
    auc = roc_auc(labels, scores)
    return (
        ap if np.isfinite(ap) else -np.inf,
        auc if np.isfinite(auc) else -np.inf,
        l2,
    )


def grouped_oof_scores(
    frame: pd.DataFrame,
    feature_names: list[str],
    *,
    n_splits: int,
    l2: float,
    group_column: str = "strict_group_id",
) -> GroupedOofScores:
    missing = sorted(set(feature_names) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing detector feature columns: {missing}")
    working = frame.reset_index(drop=True)
    labels = working["high_error"].to_numpy(dtype=bool)
    scores = np.full(len(working), np.nan, dtype=np.float64)
    fold_details = []
    for fold_index, validation_groups in enumerate(
        build_group_folds(working, n_splits, group_column=group_column)
    ):
        validation = (
            working[group_column].astype(str).isin(validation_groups).to_numpy()
        )
        fitting_labels = labels[~validation]
        if fitting_labels.all() or (~fitting_labels).all():
            raise ValueError(f"OOF fold {fold_index} training data has only one class")
        model = train_weighted_logistic_detector(
            working.loc[~validation, feature_names],
            fitting_labels,
            l2=l2,
        )
        scores[validation] = model.predict_proba(
            working.loc[validation, feature_names]
        )
        fold_details.append(
            {
                "fold": fold_index,
                "validation_groups": validation_groups,
                "train_samples": int((~validation).sum()),
                "validation_samples": int(validation.sum()),
            }
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("Grouped OOF scores do not cover every sample")
    return GroupedOofScores(scores=scores, folds=fold_details)


def nested_grouped_evaluation(
    frame: pd.DataFrame,
    feature_names: list[str],
    *,
    outer_splits: int,
    inner_splits: int,
    l2_values: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
    target_recall: float = 0.90,
    min_group_recall: float | None = None,
    group_column: str = "strict_group_id",
) -> GroupedEvaluation:
    if not feature_names or any(not name.startswith("feature_") for name in feature_names):
        raise ValueError("All detector feature names must start with feature_")
    missing = sorted(set(feature_names) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing detector feature columns: {missing}")
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall must be in (0, 1]")

    working = frame.reset_index(drop=True).copy()
    outer_folds = build_group_folds(working, outer_splits, group_column=group_column)
    output_frames = []
    fold_details: list[dict[str, object]] = []
    for outer_index, test_groups in enumerate(outer_folds):
        test_mask = working[group_column].astype(str).isin(test_groups).to_numpy()
        outer_train = working.loc[~test_mask].reset_index().rename(columns={"index": "source_index"})
        outer_test = working.loc[test_mask].copy()
        if set(outer_train[group_column].astype(str)) & set(outer_test[group_column].astype(str)):
            raise RuntimeError("Outer training and test groups overlap")

        available_inner_groups = outer_train[group_column].nunique()
        actual_inner_splits = min(inner_splits, available_inner_groups)
        if actual_inner_splits < 2:
            raise ValueError("Each outer fold needs at least two inner groups")
        inner_folds = build_group_folds(
            outer_train,
            actual_inner_splits,
            group_column=group_column,
        )
        train_labels = outer_train["high_error"].to_numpy(dtype=bool)
        best: tuple[tuple[float, float, float], float, np.ndarray] | None = None
        for l2 in l2_values:
            inner_scores = np.full(len(outer_train), np.nan, dtype=np.float64)
            valid = True
            for validation_groups in inner_folds:
                validation_mask = (
                    outer_train[group_column].astype(str).isin(validation_groups).to_numpy()
                )
                fitting_labels = train_labels[~validation_mask]
                if fitting_labels.all() or (~fitting_labels).all():
                    valid = False
                    break
                model = train_weighted_logistic_detector(
                    outer_train.loc[~validation_mask, feature_names],
                    fitting_labels,
                    l2=l2,
                )
                inner_scores[validation_mask] = model.predict_proba(
                    outer_train.loc[validation_mask, feature_names]
                )
            if not valid or not np.isfinite(inner_scores).all():
                continue
            key = _metric_key(train_labels, inner_scores, l2)
            if best is None or key > best[0]:
                best = (key, l2, inner_scores)
        if best is None:
            raise RuntimeError(f"No valid inner model for outer fold {outer_index}")

        key, selected_l2, inner_scores = best
        if min_group_recall is None:
            raw_threshold, threshold_metrics = select_threshold_with_recall(
                train_labels,
                inner_scores,
                target_recall,
            )
        else:
            raw_threshold, threshold_metrics = select_threshold_with_group_recall(
                train_labels,
                inner_scores,
                outer_train[group_column].to_numpy(),
                target_recall=target_recall,
                min_group_recall=min_group_recall,
            )
        threshold = stabilize_threshold_between_scores(inner_scores, raw_threshold)
        model = train_weighted_logistic_detector(
            outer_train[feature_names],
            train_labels,
            l2=selected_l2,
        ).with_threshold(threshold)
        test_scores = model.predict_proba(outer_test[feature_names])
        outer_test["outer_fold"] = outer_index
        outer_test["selected_l2"] = selected_l2
        outer_test["calibrated_threshold"] = threshold
        outer_test["risk_score"] = test_scores
        outer_test["flagged"] = test_scores >= threshold
        output_frames.append(outer_test)
        fold_details.append(
            {
                "outer_fold": outer_index,
                "test_groups": test_groups,
                "train_samples": len(outer_train),
                "test_samples": len(outer_test),
                "train_positive_samples": int(train_labels.sum()),
                "test_positive_samples": int(outer_test["high_error"].sum()),
                "selected_l2": selected_l2,
                "inner_average_precision": key[0],
                "inner_roc_auc": key[1],
                "raw_threshold": raw_threshold,
                "calibrated_threshold": threshold,
                "inner_threshold_metrics": threshold_metrics,
            }
        )

    samples = pd.concat(output_frames).sort_index()
    if len(samples) != len(working) or samples["sample_id"].duplicated().any():
        raise RuntimeError("Outer-fold predictions do not cover each sample exactly once")
    per_fold = {
        str(fold): summarize_scores(group)
        for fold, group in samples.groupby("outer_fold", sort=True)
    }
    per_domain = {
        str(domain): summarize_scores(group)
        for domain, group in samples.groupby("domain", sort=True)
    }
    summary = {
        "protocol": "nested_group_cross_validation",
        "feature_count": len(feature_names),
        "features": feature_names,
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "target_inner_recall": target_recall,
        "minimum_inner_group_recall": min_group_recall,
        "l2_candidates": list(l2_values),
        "combined": summarize_scores(samples),
        "per_outer_fold": per_fold,
        "per_domain": per_domain,
    }
    return GroupedEvaluation(samples=samples, summary=summary, folds=fold_details)
