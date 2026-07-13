from __future__ import annotations

import cv2
import numpy as np


def apply_low_light(rgb: np.ndarray, gamma: float) -> np.ndarray:
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.round(np.clip(values**gamma, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_gaussian_noise(rgb: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=rgb.shape)
    return np.clip(np.asarray(rgb, dtype=np.float32) + noise, 0.0, 255.0).astype(np.uint8)


def apply_gaussian_blur(rgb: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size % 2 == 0 or kernel_size < 1:
        raise ValueError("Gaussian blur kernel size must be a positive odd number")
    return cv2.GaussianBlur(np.asarray(rgb), (kernel_size, kernel_size), sigmaX=0)

