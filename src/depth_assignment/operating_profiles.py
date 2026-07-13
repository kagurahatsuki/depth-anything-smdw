from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from depth_assignment.detector_calibration import CalibratedFailureDetector


@dataclass(frozen=True)
class OperatingThresholds:
    instability: float
    scene: float
    transparent_error: float


def load_operating_profile(path: Path, name: str) -> OperatingThresholds:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != 4:
        raise ValueError(f"Unsupported operating-profile version: {payload.get('version')}")
    profiles = payload.get("profiles", {})
    if name not in profiles:
        available = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown operating profile {name!r}; available: {available}")
    thresholds = profiles[name]["thresholds"]
    return OperatingThresholds(
        instability=float(thresholds["instability"]),
        scene=float(thresholds["scene"]),
        transparent_error=float(thresholds["transparent_error"]),
    )


def apply_operating_profile(
    instability: CalibratedFailureDetector,
    scene: CalibratedFailureDetector,
    transparent_error: CalibratedFailureDetector,
    thresholds: OperatingThresholds,
) -> tuple[
    CalibratedFailureDetector,
    CalibratedFailureDetector,
    CalibratedFailureDetector,
]:
    return (
        instability.with_threshold(thresholds.instability),
        scene.with_threshold(thresholds.scene),
        transparent_error.with_threshold(thresholds.transparent_error),
    )
