from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.dual_detector import (
    combine_guarded_rescue_routed_detector_scores,
)
from depth_assignment.semantic_ensemble import StandardizedLogitBlend


def resolve_model_path(config_path: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.is_file():
        return path
    project_relative = config_path.resolve().parent.parent / path
    return project_relative


@dataclass(frozen=True)
class V5Scores:
    gamma: float
    instability: float
    indoor_scene: float
    transparent_scene: float
    transparent_error: float
    failure: float
    reason: str


@dataclass(frozen=True)
class V5FailureDetector:
    gamma: CalibratedFailureDetector
    semantic: CalibratedFailureDetector
    indoor_scene: CalibratedFailureDetector
    scene: CalibratedFailureDetector
    transparent_error: CalibratedFailureDetector
    blend: StandardizedLogitBlend
    instability_threshold: float
    indoor_threshold: float
    gamma_rescue_threshold: float
    scene_threshold: float
    transparent_error_threshold: float

    @classmethod
    def load(cls, config_path: Path) -> V5FailureDetector:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        if payload.get("version") != 5:
            raise ValueError(f"Unsupported V5 detector version: {payload.get('version')}")
        models = payload["models"]
        thresholds = payload["thresholds"]
        return cls(
            gamma=CalibratedFailureDetector.load(
                resolve_model_path(config_path, models["gamma"])
            ),
            semantic=CalibratedFailureDetector.load(
                resolve_model_path(config_path, models["diode_semantic"])
            ),
            indoor_scene=CalibratedFailureDetector.load(
                resolve_model_path(config_path, models["indoor_scene"])
            ),
            scene=CalibratedFailureDetector.load(
                resolve_model_path(config_path, models["transparent_scene"])
            ),
            transparent_error=CalibratedFailureDetector.load(
                resolve_model_path(config_path, models["transparent_error"])
            ),
            blend=StandardizedLogitBlend.from_dict(payload["instability_blend"]),
            instability_threshold=float(thresholds["instability"]),
            indoor_threshold=float(thresholds["indoor_scene"]),
            gamma_rescue_threshold=float(thresholds["gamma_rescue"]),
            scene_threshold=float(thresholds["scene"]),
            transparent_error_threshold=float(thresholds["transparent_error"]),
        )

    def predict(
        self,
        gamma_features: pd.DataFrame,
        scene_features: pd.DataFrame,
        token_features: pd.DataFrame,
    ) -> V5Scores:
        gamma_probability = self.gamma.predict_proba(gamma_features)
        semantic_probability = self.semantic.predict_proba(scene_features)
        instability = float(
            self.blend.predict(gamma_probability, semantic_probability)[0]
        )
        transparent_scene = float(self.scene.predict_proba(scene_features)[0])
        indoor_scene = float(self.indoor_scene.predict_proba(scene_features)[0])
        transparent_frame = pd.concat(
            [scene_features.reset_index(drop=True), token_features.reset_index(drop=True)],
            axis=1,
        )
        transparent_error = float(
            self.transparent_error.predict_proba(transparent_frame)[0]
        )
        failure = float(
            combine_guarded_rescue_routed_detector_scores(
                instability_scores=[instability],
                instability_threshold=self.instability_threshold,
                scene_scores=[transparent_scene],
                scene_threshold=self.scene_threshold,
                transparent_error_scores=[transparent_error],
                transparent_error_threshold=self.transparent_error_threshold,
                indoor_scores=[indoor_scene],
                indoor_threshold=self.indoor_threshold,
                gamma_scores=gamma_probability,
                gamma_rescue_threshold=self.gamma_rescue_threshold,
            )[0]
        )
        scene_flagged = transparent_scene >= self.scene_threshold
        if scene_flagged and transparent_error >= self.transparent_error_threshold:
            reason = "transparent_scene_error"
        elif not scene_flagged and instability >= self.instability_threshold:
            reason = "semantic_gamma_instability"
        elif (
            not scene_flagged
            and indoor_scene >= self.indoor_threshold
            and gamma_probability[0] >= self.gamma_rescue_threshold
        ):
            reason = "indoor_gamma_rescue"
        else:
            reason = "none"
        return V5Scores(
            gamma=float(gamma_probability[0]),
            instability=instability,
            indoor_scene=indoor_scene,
            transparent_scene=transparent_scene,
            transparent_error=transparent_error,
            failure=failure,
            reason=reason,
        )
