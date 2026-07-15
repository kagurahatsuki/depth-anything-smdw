from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.v5_detector import resolve_model_path


@dataclass(frozen=True)
class V6Decision:
    transparent_scene_probability: float
    transparent_scene: bool
    ordinary_failure_probability: float | None
    ordinary_failure: bool | None
    selected_model: str
    fallback_applied: bool
    reason: str


@dataclass(frozen=True)
class V6FailureDetector:
    ordinary: CalibratedFailureDetector
    transparent_scene: CalibratedFailureDetector
    v1_model_id: str
    v1_revision: str
    v2_model_id: str
    v2_revision: str

    @classmethod
    def load(cls, config_path: Path) -> V6FailureDetector:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if payload.get("version") != 6:
            raise ValueError(f"Unsupported V6 detector version: {payload.get('version')}")
        models = payload["models"]
        return cls(
            ordinary=CalibratedFailureDetector.load(
                resolve_model_path(config_path, models["ordinary_failure_detector"])
            ),
            transparent_scene=CalibratedFailureDetector.load(
                resolve_model_path(config_path, models["transparent_scene_detector"])
            ),
            v1_model_id=str(models["v1"]["model_id"]),
            v1_revision=str(models["v1"]["revision"]),
            v2_model_id=str(models["v2"]["model_id"]),
            v2_revision=str(models["v2"]["revision"]),
        )

    def decide(
        self,
        scene_features: pd.DataFrame,
        ordinary_features: pd.DataFrame | None,
        *,
        fallback_on_ordinary_failure: bool,
    ) -> V6Decision:
        scene_probability = float(self.transparent_scene.predict_proba(scene_features)[0])
        is_transparent = scene_probability >= self.transparent_scene.threshold
        if is_transparent:
            return V6Decision(
                transparent_scene_probability=scene_probability,
                transparent_scene=True,
                ordinary_failure_probability=None,
                ordinary_failure=None,
                selected_model="v2",
                fallback_applied=True,
                reason="transparent_scene_v2_route",
            )
        if ordinary_features is None:
            raise ValueError("Ordinary scene routing requires V6 detector features")
        failure_probability = float(self.ordinary.predict_proba(ordinary_features)[0])
        failure = failure_probability >= self.ordinary.threshold
        fallback = failure and fallback_on_ordinary_failure
        return V6Decision(
            transparent_scene_probability=scene_probability,
            transparent_scene=False,
            ordinary_failure_probability=failure_probability,
            ordinary_failure=failure,
            selected_model="v2" if fallback else "v1",
            fallback_applied=fallback,
            reason=(
                "ordinary_failure_v2_fallback"
                if fallback
                else "ordinary_v1_failure_warning"
                if failure
                else "ordinary_v1"
            ),
        )
