from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
import torch
from torch import nn

from depth_assignment.token_features import PATCH_SIZE


DEFAULT_HIDDEN_INDICES = (3, 6, 9, 12)
DEFAULT_PROJECTION_DIM = 48
DEFAULT_PROJECTION_SEED = 20260716
AUXILIARY_CHANNELS = 8


def infer_patch_grid(
    pixel_values: torch.Tensor,
    token_count: int,
    *,
    patch_size: int = PATCH_SIZE,
) -> tuple[int, int]:
    if pixel_values.ndim != 4:
        raise ValueError("pixel_values must have shape [batch, channels, height, width]")
    grid_height = pixel_values.shape[-2] // patch_size
    grid_width = pixel_values.shape[-1] // patch_size
    if grid_height * grid_width != token_count:
        raise ValueError(
            f"Token count {token_count} does not match the inferred "
            f"{grid_height}x{grid_width} patch grid"
        )
    return grid_height, grid_width


def random_orthogonal_projections(
    layer_count: int,
    input_dim: int,
    output_dim: int = DEFAULT_PROJECTION_DIM,
    *,
    seed: int = DEFAULT_PROJECTION_SEED,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if not 0 < output_dim <= input_dim:
        raise ValueError("output_dim must be in [1, input_dim]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrices = []
    for _ in range(layer_count):
        random_matrix = torch.randn(input_dim, output_dim, generator=generator)
        orthogonal, _ = torch.linalg.qr(random_matrix, mode="reduced")
        matrices.append(orthogonal * math.sqrt(input_dim / output_dim))
    return torch.stack(matrices).to(device=device)


def project_hidden_states(
    hidden_states: Sequence[torch.Tensor],
    pixel_values: torch.Tensor,
    *,
    hidden_indices: tuple[int, ...] = DEFAULT_HIDDEN_INDICES,
    projection_dim: int = DEFAULT_PROJECTION_DIM,
    projection_seed: int = DEFAULT_PROJECTION_SEED,
    projections: torch.Tensor | None = None,
) -> torch.Tensor:
    if not hidden_indices:
        raise ValueError("At least one hidden state is required")
    selected = [hidden_states[index] for index in hidden_indices]
    if any(hidden.ndim != 3 or hidden.shape[0] != 1 for hidden in selected):
        raise ValueError("Hidden states must have shape [1, tokens, channels]")
    token_count = selected[0].shape[1] - 1
    channel_count = selected[0].shape[2]
    if any(hidden.shape[1:] != selected[0].shape[1:] for hidden in selected):
        raise ValueError("Selected hidden states must have matching shapes")
    grid_height, grid_width = infer_patch_grid(pixel_values, token_count)
    if projections is None:
        projections = random_orthogonal_projections(
            len(selected),
            channel_count,
            projection_dim,
            seed=projection_seed,
            device=selected[0].device,
        )
    expected_shape = (len(selected), channel_count, projection_dim)
    if projections.shape != expected_shape:
        raise ValueError(
            f"projections must have shape {expected_shape}, got {tuple(projections.shape)}"
        )
    projections = projections.to(device=selected[0].device, dtype=torch.float32)
    projected_layers = []
    for hidden, projection in zip(selected, projections, strict=True):
        tokens = hidden[0, 1:].float()
        projected = tokens @ projection
        projected_layers.append(
            projected.transpose(0, 1).reshape(projection_dim, grid_height, grid_width)
        )
    return torch.stack(projected_layers)


def masked_grid_average(
    values: np.ndarray,
    valid_mask: np.ndarray,
    output_shape: tuple[int, int],
    *,
    min_coverage: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32).squeeze()
    valid = np.asarray(valid_mask, dtype=bool).squeeze()
    if values.ndim != 2 or valid.shape != values.shape:
        raise ValueError("values and valid_mask must be matching two-dimensional arrays")
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_coverage must be in [0, 1]")
    output_height, output_width = output_shape
    resize_shape = (output_width, output_height)
    finite = valid & np.isfinite(values)
    weights = finite.astype(np.float32)
    weighted_values = np.where(finite, values, 0.0) * weights
    coverage = cv2.resize(weights, resize_shape, interpolation=cv2.INTER_AREA)
    numerator = cv2.resize(weighted_values, resize_shape, interpolation=cv2.INTER_AREA)
    pooled = numerator / np.maximum(coverage, 1e-8)
    pooled_valid = coverage >= min_coverage
    pooled[~pooled_valid] = 0.0
    return pooled.astype(np.float32), pooled_valid


def ordinal_error_map(
    prediction: np.ndarray,
    ground_truth_depth: np.ndarray,
    valid_mask: np.ndarray,
    output_shape: tuple[int, int],
    *,
    anchor_count: int = 96,
    seed: int = 20260716,
) -> tuple[np.ndarray, np.ndarray]:
    if anchor_count < 2:
        raise ValueError("anchor_count must be at least two")
    prediction = np.asarray(prediction, dtype=np.float32).squeeze()
    ground_truth_depth = np.asarray(ground_truth_depth, dtype=np.float32).squeeze()
    valid = np.asarray(valid_mask, dtype=bool).squeeze()
    if ground_truth_depth.shape != valid.shape:
        raise ValueError("ground_truth_depth and valid_mask must have matching shapes")

    inverse_depth = np.zeros_like(ground_truth_depth, dtype=np.float32)
    inverse_depth[valid] = 1.0 / ground_truth_depth[valid]
    target_grid, target_valid = masked_grid_average(
        inverse_depth,
        valid,
        output_shape,
    )
    prediction_grid, prediction_valid = masked_grid_average(
        prediction,
        np.isfinite(prediction),
        output_shape,
        min_coverage=0.9,
    )
    token_valid = target_valid & prediction_valid
    valid_indices = np.flatnonzero(token_valid.ravel())
    if valid_indices.size < 2:
        raise ValueError("Fewer than two valid grid tokens are available")

    rng = np.random.default_rng(seed)
    if valid_indices.size > anchor_count:
        anchor_indices = np.sort(rng.choice(valid_indices, anchor_count, replace=False))
    else:
        anchor_indices = valid_indices
    flat_target = target_grid.ravel()
    flat_prediction = prediction_grid.ravel()
    target_difference = (
        flat_target[valid_indices, None] - flat_target[anchor_indices][None, :]
    )
    prediction_difference = (
        flat_prediction[valid_indices, None] - flat_prediction[anchor_indices][None, :]
    )
    threshold = max(float(np.percentile(np.abs(target_difference), 20)), 1e-6)
    informative = np.abs(target_difference) > threshold
    incorrect = np.sign(target_difference) != np.sign(prediction_difference)
    informative_count = informative.sum(axis=1)
    pixel_valid = informative_count >= min(8, len(anchor_indices))
    error_values = np.zeros(len(valid_indices), dtype=np.float32)
    error_values[pixel_valid] = (
        (incorrect & informative).sum(axis=1)[pixel_valid]
        / informative_count[pixel_valid]
    )

    error_map = np.zeros(output_shape, dtype=np.float32)
    error_valid = np.zeros(output_shape, dtype=bool)
    error_map.ravel()[valid_indices[pixel_valid]] = error_values[pixel_valid]
    error_valid.ravel()[valid_indices[pixel_valid]] = True
    return error_map, error_valid


def auxiliary_feature_grid(
    rgb: np.ndarray,
    prediction: np.ndarray,
    output_shape: tuple[int, int],
) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape [height, width, 3]")
    prediction = np.asarray(prediction, dtype=np.float32).squeeze()
    if prediction.ndim != 2:
        raise ValueError("prediction must be two-dimensional")
    output_height, output_width = output_shape
    resize_shape = (output_width, output_height)
    resized_rgb = cv2.resize(rgb, resize_shape, interpolation=cv2.INTER_AREA).astype(np.float32)
    resized_rgb /= 255.0
    resized_depth = cv2.resize(
        prediction,
        resize_shape,
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    finite = np.isfinite(resized_depth)
    if not finite.any():
        raise ValueError("prediction does not contain finite values")
    low, high = np.percentile(resized_depth[finite], [5, 95])
    scale = max(float(high - low), 1e-6)
    normalized_depth = np.clip((resized_depth - low) / scale, 0.0, 1.0).astype(
        np.float32
    )
    depth_dx = np.abs(cv2.Sobel(normalized_depth, cv2.CV_32F, 1, 0, ksize=3))
    depth_dy = np.abs(cv2.Sobel(normalized_depth, cv2.CV_32F, 0, 1, ksize=3))
    depth_magnitude = np.hypot(depth_dx, depth_dy)
    grayscale = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
    image_dx = cv2.Sobel(grayscale, cv2.CV_32F, 1, 0, ksize=3)
    image_dy = cv2.Sobel(grayscale, cv2.CV_32F, 0, 1, ksize=3)
    image_magnitude = np.hypot(image_dx, image_dy)

    def normalize_magnitude(values: np.ndarray) -> np.ndarray:
        denominator = max(float(np.percentile(values, 95)), 1e-6)
        return np.clip(values / denominator, 0.0, 1.0)

    return np.concatenate(
        [
            resized_rgb.transpose(2, 0, 1),
            normalized_depth[None],
            normalize_magnitude(depth_dx)[None],
            normalize_magnitude(depth_dy)[None],
            normalize_magnitude(depth_magnitude)[None],
            normalize_magnitude(image_magnitude)[None],
        ],
        axis=0,
    ).astype(np.float32)


def masked_map_statistics(
    probabilities: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    top_fraction: float = 0.1,
) -> torch.Tensor:
    if probabilities.ndim != 3 or valid_mask.shape != probabilities.shape:
        raise ValueError("probabilities and valid_mask must have shape [batch, height, width]")
    if not 0.0 < top_fraction <= 1.0:
        raise ValueError("top_fraction must be in (0, 1]")
    rows = []
    for values, valid in zip(probabilities, valid_mask, strict=True):
        selected = values[valid]
        if selected.numel() == 0:
            raise ValueError("Every sample must contain at least one valid token")
        top_count = max(1, math.ceil(selected.numel() * top_fraction))
        mean = selected.mean()
        top_mean = selected.topk(top_count).values.mean()
        standard_deviation = selected.std(unbiased=False)
        rows.append(torch.stack([mean, top_mean, standard_deviation]))
    return torch.stack(rows)


class PixelErrorHead(nn.Module):
    def __init__(
        self,
        *,
        layer_count: int = len(DEFAULT_HIDDEN_INDICES),
        projected_channels: int = DEFAULT_PROJECTION_DIM,
        auxiliary_channels: int = AUXILIARY_CHANNELS,
        width: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        input_channels = layer_count * projected_channels + auxiliary_channels
        self.decoder = nn.Sequential(
            nn.Conv2d(input_channels, width, kernel_size=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(width, width // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, width // 2),
            nn.GELU(),
            nn.Conv2d(width // 2, 1, kernel_size=1),
        )
        self.risk_head = nn.Linear(3, 1)

    def forward(self, projected_hidden: torch.Tensor, auxiliary: torch.Tensor) -> torch.Tensor:
        if projected_hidden.ndim != 5:
            raise ValueError("projected_hidden must have shape [batch, layers, channels, H, W]")
        batch, layers, channels, height, width = projected_hidden.shape
        if auxiliary.ndim != 4 or auxiliary.shape[0] != batch:
            raise ValueError("auxiliary must have shape [batch, channels, H, W]")
        if auxiliary.shape[-2:] != (height, width):
            raise ValueError("Hidden and auxiliary grids must have matching spatial dimensions")
        fused = torch.cat(
            [projected_hidden.reshape(batch, layers * channels, height, width), auxiliary],
            dim=1,
        )
        return self.decoder(fused).squeeze(1)

    def risk_logits(self, map_logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        statistics = masked_map_statistics(torch.sigmoid(map_logits), valid_mask)
        return self.risk_head(statistics).squeeze(1)
