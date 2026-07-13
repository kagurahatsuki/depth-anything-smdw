from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.stats import spearmanr


@dataclass(frozen=True)
class AffineAlignment:
    scale: float
    shift: float
    aligned: np.ndarray


def resize_prediction(prediction: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float32).squeeze()
    if prediction.shape == target_shape:
        return prediction
    return cv2.resize(
        prediction,
        (target_shape[1], target_shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )


def sample_valid_indices(mask: np.ndarray, max_points: int, seed: int) -> np.ndarray:
    indices = np.flatnonzero(mask.ravel())
    if indices.size <= max_points:
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, size=max_points, replace=False))


def affine_align(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    max_points: int = 50_000,
    seed: int = 20260713,
) -> AffineAlignment:
    indices = sample_valid_indices(mask, max_points, seed)
    x = prediction.ravel()[indices].astype(np.float64)
    y = target.ravel()[indices].astype(np.float64)
    design = np.column_stack([x, np.ones_like(x)])
    scale, shift = np.linalg.lstsq(design, y, rcond=None)[0]
    aligned = prediction.astype(np.float64) * scale + shift
    return AffineAlignment(float(scale), float(shift), aligned.astype(np.float32))


def ordinal_accuracy(
    prediction: np.ndarray,
    target_inverse_depth: np.ndarray,
    mask: np.ndarray,
    pair_count: int = 20_000,
    seed: int = 20260713,
) -> float:
    indices = sample_valid_indices(mask, max(pair_count * 2, 10_000), seed)
    if indices.size < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    first = rng.choice(indices, size=pair_count, replace=True)
    second = rng.choice(indices, size=pair_count, replace=True)
    target_difference = target_inverse_depth.ravel()[first] - target_inverse_depth.ravel()[second]
    prediction_difference = prediction.ravel()[first] - prediction.ravel()[second]

    threshold = max(float(np.nanpercentile(np.abs(target_difference), 20)), 1e-6)
    informative = np.abs(target_difference) > threshold
    if not informative.any():
        return float("nan")
    correct = np.sign(target_difference[informative]) == np.sign(
        prediction_difference[informative]
    )
    return float(np.mean(correct))


def evaluate_relative_depth(
    prediction: np.ndarray,
    ground_truth_depth: np.ndarray,
    valid_mask: np.ndarray,
    seed: int = 20260713,
) -> dict[str, float]:
    prediction = resize_prediction(prediction, ground_truth_depth.shape)
    valid = valid_mask & np.isfinite(prediction)
    if valid.sum() < 100:
        raise ValueError("Fewer than 100 valid pixels are available for evaluation")

    inverse_depth = np.zeros_like(ground_truth_depth, dtype=np.float32)
    inverse_depth[valid] = 1.0 / ground_truth_depth[valid]
    indices = sample_valid_indices(valid, 50_000, seed)
    prediction_values = prediction.ravel()[indices]
    target_values = inverse_depth.ravel()[indices]
    correlation = float(spearmanr(prediction_values, target_values).statistic)

    alignment = affine_align(prediction, inverse_depth, valid, seed=seed)
    inverse_error = np.abs(alignment.aligned[valid] - inverse_depth[valid])
    normalized_inverse_mae = float(inverse_error.mean() / np.abs(inverse_depth[valid]).mean())

    positive_floor = max(float(np.percentile(inverse_depth[valid], 1)) * 0.1, 1e-6)
    aligned_depth = 1.0 / np.maximum(alignment.aligned[valid], positive_floor)
    abs_rel = float(np.mean(np.abs(aligned_depth - ground_truth_depth[valid]) / ground_truth_depth[valid]))

    return {
        "valid_pixels": float(valid.sum()),
        "valid_ratio": float(valid.mean()),
        "spearman": correlation,
        "ordinal_accuracy": ordinal_accuracy(prediction, inverse_depth, valid, seed=seed),
        "affine_scale": alignment.scale,
        "affine_shift": alignment.shift,
        "aligned_inverse_nmae": normalized_inverse_mae,
        "aligned_abs_rel": abs_rel,
    }


def prediction_consistency(
    reference: np.ndarray,
    candidate: np.ndarray,
    mask: np.ndarray | None = None,
    seed: int = 20260713,
) -> dict[str, float]:
    candidate = resize_prediction(candidate, reference.shape)
    valid = np.isfinite(reference) & np.isfinite(candidate)
    if mask is not None:
        valid &= mask
    indices = sample_valid_indices(valid, 50_000, seed)
    correlation = float(
        spearmanr(reference.ravel()[indices], candidate.ravel()[indices]).statistic
    )
    alignment = affine_align(candidate, reference, valid, seed=seed)
    denominator = max(float(np.mean(np.abs(reference[valid]))), 1e-6)
    nmae = float(np.mean(np.abs(alignment.aligned[valid] - reference[valid])) / denominator)
    return {"consistency_spearman": correlation, "consistency_nmae": nmae}

