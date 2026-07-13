from __future__ import annotations

from pathlib import Path
from typing import Mapping

import cv2
import numpy as np


def cv2_read(path: Path, flags: int) -> np.ndarray | None:
    """Read through bytes because cv2.imread mishandles Unicode Windows paths."""
    encoded = np.fromfile(path, dtype=np.uint8)
    if encoded.size == 0:
        return None
    return cv2.imdecode(encoded, flags)


def load_exr_depth(path: Path) -> np.ndarray:
    depth = cv2_read(path, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise RuntimeError(f"Could not read EXR depth: {path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth.astype(np.float32)


def load_ground_truth(
    row: Mapping[str, object], project_root: Path
) -> tuple[np.ndarray, np.ndarray]:
    dataset = str(row["dataset"])
    depth_path = project_root / str(row["depth_path"])
    mask_path = project_root / str(row["mask_path"])

    if dataset == "diode":
        depth = np.load(depth_path).squeeze().astype(np.float32)
        mask = np.load(mask_path).squeeze().astype(bool)
    elif dataset == "cleargrasp":
        depth = load_exr_depth(depth_path)
        mask_image = cv2_read(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_image is None:
            raise RuntimeError(f"Could not read mask: {mask_path}")
        mask = mask_image > 0
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    valid = mask & np.isfinite(depth) & (depth > 0)
    return depth, valid
