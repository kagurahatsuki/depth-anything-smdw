from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def list_images(path: Path) -> list[Path]:
    """Return supported image files in a deterministic order."""
    path = path.resolve()
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {path.suffix}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    return sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def percentile_normalize(
    values: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> np.ndarray:
    """Map finite values to uint8 without letting extreme outliers dominate."""
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.uint8)

    lower, upper = np.percentile(values[finite], [lower_percentile, upper_percentile])
    if upper <= lower:
        return np.zeros(values.shape, dtype=np.uint8)

    normalized = np.zeros(values.shape, dtype=np.float32)
    normalized[finite] = np.clip((values[finite] - lower) / (upper - lower), 0.0, 1.0)
    return np.round(normalized * 255.0).astype(np.uint8)


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    gray = percentile_normalize(depth)
    bgr = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_prediction(
    output_root: Path,
    relative_path: Path,
    image: Image.Image,
    depth: np.ndarray,
    save_comparison: bool = True,
) -> dict[str, str]:
    """Save raw prediction, visualization, and a side-by-side comparison."""
    stem = output_root / relative_path.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)

    raw_path = stem.with_name(f"{stem.name}_depth.npy")
    color_path = stem.with_name(f"{stem.name}_depth.png")
    comparison_path = stem.with_name(f"{stem.name}_comparison.png")

    np.save(raw_path, np.asarray(depth, dtype=np.float32))
    color = colorize_depth(depth)
    Image.fromarray(color).save(color_path)

    rgb = np.asarray(image.convert("RGB"))
    paths = {
        "raw_path": str(raw_path),
        "color_path": str(color_path),
    }
    if save_comparison:
        comparison = np.concatenate([rgb, color], axis=1)
        Image.fromarray(comparison).save(comparison_path)
        paths["comparison_path"] = str(comparison_path)
    return paths

