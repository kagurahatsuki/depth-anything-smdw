from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import spearmanr

from depth_assignment.metrics import affine_align, prediction_consistency, resize_prediction


def finite_quantile(values: np.ndarray, quantile: float) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0
    return float(np.quantile(finite, quantile))


def robust_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    lower = finite_quantile(values, 0.02)
    upper = finite_quantile(values, 0.98)
    scale = max(upper - lower, 1e-6)
    return np.clip((values - lower) / scale, 0.0, 1.0)


def gradient_magnitude(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    horizontal = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(horizontal, vertical)


def tile_statistics(values: np.ndarray, rows: int = 4, columns: int = 6) -> dict[str, float]:
    tiles: list[float] = []
    for y_indices in np.array_split(np.arange(values.shape[0]), rows):
        for x_indices in np.array_split(np.arange(values.shape[1]), columns):
            tile = values[np.ix_(y_indices, x_indices)]
            tiles.append(float(np.mean(tile)))
    tile_values = np.asarray(tiles, dtype=np.float64)
    return {
        "tile_mean_max": float(tile_values.max()),
        "tile_mean_p90": float(np.quantile(tile_values, 0.9)),
        "tile_mean_std": float(tile_values.std()),
    }


def local_rank_statistics(
    reference: np.ndarray,
    candidate: np.ndarray,
    rows: int = 4,
    columns: int = 6,
) -> dict[str, float]:
    correlations: list[float] = []
    for y_indices in np.array_split(np.arange(reference.shape[0]), rows):
        for x_indices in np.array_split(np.arange(reference.shape[1]), columns):
            reference_tile = reference[np.ix_(y_indices, x_indices)]
            candidate_tile = candidate[np.ix_(y_indices, x_indices)]
            if reference_tile.size > 2_000:
                stride = max(1, int(np.sqrt(reference_tile.size / 2_000)))
                reference_tile = reference_tile[::stride, ::stride]
                candidate_tile = candidate_tile[::stride, ::stride]
            reference_values = reference_tile.ravel()
            candidate_values = candidate_tile.ravel()
            if reference_values.std() < 1e-8 or candidate_values.std() < 1e-8:
                correlation = 1.0 if np.allclose(reference_values, candidate_values) else 0.0
            else:
                correlation = float(
                    spearmanr(reference_values, candidate_values).statistic
                )
            correlations.append(correlation if np.isfinite(correlation) else 1.0)
    values = np.asarray(correlations, dtype=np.float64)
    return {
        "local_rank_min": float(values.min()),
        "local_rank_p10": float(np.quantile(values, 0.1)),
        "local_rank_mean": float(values.mean()),
    }


def disagreement_features(
    reference: np.ndarray,
    candidate: np.ndarray,
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    candidate = resize_prediction(candidate, reference.shape)
    valid = np.isfinite(reference) & np.isfinite(candidate)
    alignment = affine_align(candidate, reference, valid, seed=seed)
    reference_range = finite_quantile(reference[valid], 0.95) - finite_quantile(
        reference[valid], 0.05
    )
    residual = np.zeros_like(reference, dtype=np.float32)
    residual[valid] = np.abs(alignment.aligned[valid] - reference[valid]) / max(
        reference_range, 1e-6
    )
    valid_residual = residual[valid]
    consistency = prediction_consistency(reference, candidate, seed=seed)
    features = {
        "consistency_spearman": consistency["consistency_spearman"],
        "consistency_nmae": consistency["consistency_nmae"],
        "residual_mean": float(valid_residual.mean()),
        "residual_p50": finite_quantile(valid_residual, 0.50),
        "residual_p90": finite_quantile(valid_residual, 0.90),
        "residual_p95": finite_quantile(valid_residual, 0.95),
        "residual_p99": finite_quantile(valid_residual, 0.99),
        "residual_top05_mean": float(
            valid_residual[valid_residual >= finite_quantile(valid_residual, 0.95)].mean()
        ),
        **tile_statistics(residual),
        **local_rank_statistics(reference, alignment.aligned),
    }
    return features, residual


def structure_features(rgb: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.shape[:2] != prediction.shape:
        rgb = cv2.resize(rgb, (prediction.shape[1], prediction.shape[0]))
    grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    depth = robust_normalize(prediction)
    rgb_gradient = robust_normalize(gradient_magnitude(grayscale))
    depth_gradient = robust_normalize(gradient_magnitude(depth))

    strong_rgb_edge = rgb_gradient >= finite_quantile(rgb_gradient, 0.90)
    weak_depth_edge = depth_gradient <= finite_quantile(depth_gradient, 0.50)
    mismatch = rgb_gradient * (1.0 - depth_gradient)
    edge_values = mismatch[strong_rgb_edge]
    downsampled_rgb = cv2.resize(rgb_gradient, (96, 96), interpolation=cv2.INTER_AREA)
    downsampled_depth = cv2.resize(depth_gradient, (96, 96), interpolation=cv2.INTER_AREA)
    edge_correlation = float(
        spearmanr(downsampled_rgb.ravel(), downsampled_depth.ravel()).statistic
    )

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    laplacian = cv2.Laplacian(grayscale, cv2.CV_32F)
    return {
        "brightness_mean": float(grayscale.mean()),
        "brightness_std": float(grayscale.std()),
        "saturation_mean": float(hsv[..., 1].mean() / 255.0),
        "laplacian_variance": float(laplacian.var()),
        "rgb_edge_density": float(strong_rgb_edge.mean()),
        "rgb_depth_edge_correlation": edge_correlation if np.isfinite(edge_correlation) else 0.0,
        "missing_depth_edge_ratio": float((strong_rgb_edge & weak_depth_edge).sum() / strong_rgb_edge.sum()),
        "edge_mismatch_mean": float(edge_values.mean()),
        "edge_mismatch_p95": finite_quantile(edge_values, 0.95),
        "depth_gradient_p90": finite_quantile(depth_gradient, 0.90),
        "depth_gradient_p99": finite_quantile(depth_gradient, 0.99),
        **{f"edge_{key}": value for key, value in tile_statistics(mismatch).items()},
    }


def extract_detector_features(
    rgb: np.ndarray,
    reference: np.ndarray,
    candidates: dict[str, np.ndarray],
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    features = {f"feature_structure_{key}": value for key, value in structure_features(rgb, reference).items()}
    residual_maps: list[np.ndarray] = []
    candidate_features: dict[str, list[float]] = {}
    for index, (name, candidate) in enumerate(sorted(candidates.items())):
        values, residual = disagreement_features(reference, candidate, seed + index)
        residual_maps.append(residual)
        for key, value in values.items():
            features[f"feature_{name}_{key}"] = value
            candidate_features.setdefault(key, []).append(value)

    for key, values in candidate_features.items():
        array = np.asarray(values, dtype=np.float64)
        features[f"feature_aggregate_{key}_mean"] = float(array.mean())
        features[f"feature_aggregate_{key}_max"] = float(array.max())
        features[f"feature_aggregate_{key}_min"] = float(array.min())

    risk_map = np.max(np.stack(residual_maps), axis=0)
    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("Detector feature extraction produced a non-finite value")
    return features, risk_map.astype(np.float32)


def compact_disagreement_features(
    reference: np.ndarray,
    candidate: np.ndarray,
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    candidate = resize_prediction(candidate, reference.shape)
    valid = np.isfinite(reference) & np.isfinite(candidate)
    alignment = affine_align(candidate, reference, valid, seed=seed)
    absolute_error = np.zeros_like(reference, dtype=np.float32)
    absolute_error[valid] = np.abs(alignment.aligned[valid] - reference[valid])
    denominator = max(float(np.mean(np.abs(reference[valid]))), 1e-6)
    reference_range = finite_quantile(reference[valid], 0.95) - finite_quantile(
        reference[valid], 0.05
    )
    residual = absolute_error / max(reference_range, 1e-6)
    valid_residual = residual[valid]
    return {
        "consistency_nmae": float(absolute_error[valid].mean() / denominator),
        "residual_p95": finite_quantile(valid_residual, 0.95),
        "residual_p99": finite_quantile(valid_residual, 0.99),
    }, residual


def extract_compact_detector_features(
    reference: np.ndarray,
    candidates: dict[str, np.ndarray],
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    features: dict[str, float] = {}
    residual_maps: list[np.ndarray] = []
    candidate_features: dict[str, list[float]] = {}
    for index, (name, candidate) in enumerate(sorted(candidates.items())):
        values, residual = compact_disagreement_features(
            reference, candidate, seed + index
        )
        residual_maps.append(residual)
        for key, value in values.items():
            features[f"feature_{name}_{key}"] = value
            candidate_features.setdefault(key, []).append(value)
    for key, values in candidate_features.items():
        array = np.asarray(values, dtype=np.float64)
        features[f"feature_aggregate_{key}_mean"] = float(array.mean())
        features[f"feature_aggregate_{key}_max"] = float(array.max())
        features[f"feature_aggregate_{key}_min"] = float(array.min())
    risk_map = np.max(np.stack(residual_maps), axis=0)
    return features, risk_map.astype(np.float32)
