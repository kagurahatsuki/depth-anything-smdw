from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from depth_assignment.detector_features import (
    finite_quantile,
    gradient_magnitude,
    robust_normalize,
    tile_statistics,
)
from depth_assignment.model import DepthAnythingRunner

DEFAULT_GRADIENT_LAYERS = tuple(
    f"neck.fusion_stage.layers.{index}" for index in range(4)
)
GRADIENT_SCALE = 65_536.0


@dataclass(frozen=True)
class GradientUncertaintyResult:
    uncertainty_map: np.ndarray
    features: dict[str, float]
    elapsed_seconds: float
    peak_vram_mb: float


def _standardize_depth(depth: torch.Tensor) -> torch.Tensor:
    centered = depth.float() - depth.float().mean(dim=(-2, -1), keepdim=True)
    scale = centered.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-6)
    return centered / scale


def gradient_map_statistics(values: np.ndarray) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    finite = np.clip(finite, 0.0, None)
    if finite.size == 0:
        raise ValueError("Gradient map has no finite values")
    if float(finite.max()) <= 0.0:
        raise ValueError("Gradient map is identically zero")
    mean = max(float(finite.mean()), 1e-20)
    p90 = finite_quantile(finite, 0.90)
    p99 = finite_quantile(finite, 0.99)
    total = max(float(finite.sum()), 1e-20)
    probability = finite / total
    nonzero = probability > 0
    entropy = -float(np.sum(probability[nonzero] * np.log(probability[nonzero])))
    entropy /= max(math.log(finite.size), 1.0)
    top_mask = finite >= finite_quantile(finite, 0.95)
    return {
        "log10_mean": float(np.log10(mean)),
        "log10_p90": float(np.log10(max(p90, 1e-20))),
        "log10_p99": float(np.log10(max(p99, 1e-20))),
        "coefficient_variation": float(finite.std() / mean),
        "p99_to_mean": float(p99 / mean),
        "top05_mass": float(finite[top_mask].sum() / total),
        "spatial_entropy": entropy,
    }


def contextual_gradient_features(
    rgb: np.ndarray,
    prediction: np.ndarray,
    uncertainty_map: np.ndarray,
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float32)
    uncertainty = cv2.resize(
        np.asarray(uncertainty_map, dtype=np.float32),
        (prediction.shape[1], prediction.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    uncertainty = np.clip(uncertainty, 0.0, None)
    uncertainty /= max(float(uncertainty.mean()), 1e-8)
    rgb = cv2.resize(np.asarray(rgb, dtype=np.uint8), (prediction.shape[1], prediction.shape[0]))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rgb_gradient = robust_normalize(gradient_magnitude(gray))
    depth_gradient = robust_normalize(gradient_magnitude(robust_normalize(prediction)))
    reduced_uncertainty = cv2.resize(uncertainty, (96, 96), interpolation=cv2.INTER_AREA)
    reduced_rgb = cv2.resize(rgb_gradient, (96, 96), interpolation=cv2.INTER_AREA)
    reduced_depth = cv2.resize(depth_gradient, (96, 96), interpolation=cv2.INTER_AREA)
    def safe_correlation(first: np.ndarray, second: np.ndarray) -> float:
        first = first.ravel()
        second = second.ravel()
        if first.std() < 1e-8 or second.std() < 1e-8:
            return 0.0
        return float(np.corrcoef(first, second)[0, 1])

    rgb_correlation = safe_correlation(reduced_uncertainty, reduced_rgb)
    depth_correlation = safe_correlation(reduced_uncertainty, reduced_depth)

    height, width = uncertainty.shape
    border = np.ones_like(uncertainty, dtype=bool)
    border[height // 5 : -height // 5, width // 5 : -width // 5] = False
    center = ~border
    features = {
        "rgb_edge_ratio": float(
            np.sum(uncertainty * rgb_gradient) / max(float(rgb_gradient.sum()), 1e-8)
        ),
        "depth_edge_ratio": float(
            np.sum(uncertainty * depth_gradient)
            / max(float(depth_gradient.sum()), 1e-8)
        ),
        "rgb_edge_correlation": rgb_correlation if np.isfinite(rgb_correlation) else 0.0,
        "depth_edge_correlation": (
            depth_correlation if np.isfinite(depth_correlation) else 0.0
        ),
        "border_center_ratio": float(
            uncertainty[border].mean() / max(float(uncertainty[center].mean()), 1e-8)
        ),
        **tile_statistics(uncertainty),
    }
    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("Contextual gradient features contain a non-finite value")
    return features


def gradient_uncertainty(
    runner: DepthAnythingRunner,
    image: Image.Image,
    layer_names: tuple[str, ...] = DEFAULT_GRADIENT_LAYERS,
) -> GradientUncertaintyResult:
    modules = dict(runner.model.named_modules())
    missing = [name for name in layer_names if name not in modules]
    if missing:
        raise ValueError(f"Gradient layers are missing from the model: {missing}")

    original_inputs = runner.processor(images=image, return_tensors="pt")
    flipped_image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    flipped_inputs = runner.processor(images=flipped_image, return_tensors="pt")
    original_pixels = original_inputs["pixel_values"].to(
        device=runner.device, dtype=runner.dtype
    )
    flipped_pixels = flipped_inputs["pixel_values"].to(
        device=runner.device, dtype=runner.dtype
    )

    if runner.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runner.device)
        torch.cuda.synchronize(runner.device)
    started = time.perf_counter()
    with torch.no_grad():
        flipped_depth = runner.model(pixel_values=flipped_pixels).predicted_depth
        reference = torch.flip(flipped_depth, dims=(-1,)).detach()

    captured: dict[str, torch.Tensor] = {}

    def capture(name: str):
        def hook(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"Gradient layer {name} did not return a tensor")
            captured[name] = output

        return hook

    handles = [modules[name].register_forward_hook(capture(name)) for name in layer_names]
    try:
        with torch.enable_grad():
            predicted_depth = runner.model(pixel_values=original_pixels).predicted_depth
            absent = [name for name in layer_names if name not in captured]
            if absent:
                raise RuntimeError(f"Gradient hooks did not capture layers: {absent}")
            loss = functional.mse_loss(
                _standardize_depth(predicted_depth),
                _standardize_depth(reference),
            )
            activations = tuple(captured[name] for name in layer_names)
            scaled_gradients = torch.autograd.grad(
                loss * GRADIENT_SCALE,
                activations,
                create_graph=False,
            )
    finally:
        for handle in handles:
            handle.remove()

    output_size = predicted_depth.shape[-2:]
    normalized_maps: list[torch.Tensor] = []
    features = {"normalized_flip_loss": float(loss.detach().cpu())}
    for index, gradient in enumerate(scaled_gradients):
        unscaled = gradient.float() / GRADIENT_SCALE
        magnitude = unscaled.square().mean(dim=1, keepdim=True).sqrt()
        resized = functional.interpolate(
            magnitude,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        layer_map = resized[0, 0].detach().cpu().numpy()
        statistics = gradient_map_statistics(layer_map)
        features[f"layer_{index}_log10_mean"] = statistics["log10_mean"]
        features[f"layer_{index}_p99_to_mean"] = statistics["p99_to_mean"]
        normalized_maps.append(resized / resized.mean().clamp_min(1e-20))

    aggregate = torch.stack(normalized_maps).mean(dim=0)[0, 0]
    aggregate_map = aggregate.detach().cpu().numpy().astype(np.float32)
    features.update(
        {
            f"aggregate_{name}": value
            for name, value in gradient_map_statistics(aggregate_map).items()
        }
    )
    if runner.device.type == "cuda":
        torch.cuda.synchronize(runner.device)
        peak_vram_mb = torch.cuda.max_memory_allocated(runner.device) / 1024**2
    else:
        peak_vram_mb = 0.0
    elapsed = time.perf_counter() - started
    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("Gradient uncertainty produced a non-finite feature")
    return GradientUncertaintyResult(aggregate_map, features, elapsed, peak_vram_mb)
