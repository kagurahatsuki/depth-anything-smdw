from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from depth_assignment.token_features import PATCH_SIZE, token_statistics


@dataclass(frozen=True)
class Prediction:
    relative_depth: np.ndarray
    elapsed_seconds: float
    peak_vram_mb: float


@dataclass(frozen=True)
class BatchPrediction:
    relative_depths: list[np.ndarray]
    elapsed_seconds: float
    peak_vram_mb: float


@dataclass(frozen=True)
class PredictionWithEmbedding:
    relative_depth: np.ndarray
    scene_embedding: np.ndarray
    elapsed_seconds: float
    peak_vram_mb: float
    token_features: dict[str, float] | None = None


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


class DepthAnythingRunner:
    def __init__(
        self,
        model_id: str,
        revision: str,
        cache_dir: Path,
        device: str = "auto",
        use_fp16: bool = True,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" and use_fp16 else torch.float32

        self.processor = AutoImageProcessor.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            use_fast=False,
        )
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()

    def predict(self, image: Image.Image) -> Prediction:
        width, height = image.size
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()

        with torch.inference_mode():
            output = self.model(pixel_values=pixel_values).predicted_depth
            resized = functional.interpolate(
                output.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
        else:
            peak_vram_mb = 0.0

        elapsed = time.perf_counter() - started
        relative_depth = resized[0].float().cpu().numpy()
        return Prediction(relative_depth, elapsed, peak_vram_mb)

    def predict_batch(self, images: list[Image.Image]) -> BatchPrediction:
        if not images:
            raise ValueError("At least one image is required")
        sizes = {image.size for image in images}
        if len(sizes) != 1:
            raise ValueError("Batch prediction requires images with identical dimensions")
        width, height = images[0].size
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(pixel_values=pixel_values).predicted_depth
            resized = functional.interpolate(
                output.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
        else:
            peak_vram_mb = 0.0
        elapsed = time.perf_counter() - started
        depths = [depth.float().cpu().numpy() for depth in resized]
        return BatchPrediction(depths, elapsed, peak_vram_mb)

    def predict_with_embedding(
        self,
        image: Image.Image,
        *,
        include_token_features: bool = False,
    ) -> PredictionWithEmbedding:
        width, height = image.size
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True,
            )
            resized = functional.interpolate(
                output.predicted_depth.unsqueeze(1),
                size=(height, width),
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)
            hidden = output.hidden_states[-1][0].float()
            embedding = torch.cat([hidden[0], hidden[1:].mean(dim=0)])
            embedding = embedding / embedding.norm().clamp_min(1e-8)
            tokens = (
                token_statistics(
                    hidden,
                    pixel_values.shape[-2] // PATCH_SIZE,
                    pixel_values.shape[-1] // PATCH_SIZE,
                )
                if include_token_features
                else None
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
        else:
            peak_vram_mb = 0.0
        elapsed = time.perf_counter() - started
        return PredictionWithEmbedding(
            relative_depth=resized[0].float().cpu().numpy(),
            scene_embedding=embedding.cpu().numpy(),
            elapsed_seconds=elapsed,
            peak_vram_mb=peak_vram_mb,
            token_features=tokens,
        )
