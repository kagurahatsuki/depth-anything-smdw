from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from depth_assignment.model import DepthAnythingRunner, Prediction


def gamma_correct(rgb: np.ndarray, gamma: float) -> np.ndarray:
    if gamma <= 0:
        raise ValueError("Gamma must be positive")
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.round(np.clip(values**gamma, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_clahe(rgb: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2LAB)
    luminance, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = cv2.merge([clahe.apply(luminance), a_channel, b_channel])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


def robust_normalize(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    median = float(np.median(depth))
    mad = float(np.median(np.abs(depth - median)))
    scale = max(mad * 1.4826, 1e-6)
    return (depth - median) / scale


def fuse_depths(depths: list[np.ndarray]) -> np.ndarray:
    if not depths:
        raise ValueError("At least one depth map is required")
    normalized = [robust_normalize(depth) for depth in depths]
    return np.mean(normalized, axis=0, dtype=np.float32)


def predict_enhanced(
    runner: DepthAnythingRunner,
    image: Image.Image,
    gamma: float,
    use_clahe: bool,
    use_flip_tta: bool,
    use_bilateral: bool,
) -> Prediction:
    rgb = np.asarray(image.convert("RGB"))
    enhanced = gamma_correct(rgb, gamma)
    if use_clahe:
        enhanced = apply_clahe(enhanced)

    predictions: list[Prediction] = [runner.predict(Image.fromarray(enhanced))]
    if use_flip_tta:
        predictions.insert(0, runner.predict(image))
        flipped = Image.fromarray(np.ascontiguousarray(enhanced[:, ::-1]))
        flipped_prediction = runner.predict(flipped)
        predictions.append(
            Prediction(
                relative_depth=np.ascontiguousarray(flipped_prediction.relative_depth[:, ::-1]),
                elapsed_seconds=flipped_prediction.elapsed_seconds,
                peak_vram_mb=flipped_prediction.peak_vram_mb,
            )
        )

    fused = fuse_depths([prediction.relative_depth for prediction in predictions])
    if use_bilateral:
        fused = cv2.bilateralFilter(fused, d=5, sigmaColor=0.5, sigmaSpace=5.0)
    return Prediction(
        relative_depth=fused,
        elapsed_seconds=sum(prediction.elapsed_seconds for prediction in predictions),
        peak_vram_mb=max(prediction.peak_vram_mb for prediction in predictions),
    )

