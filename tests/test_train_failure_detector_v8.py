from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.train_failure_detector_v8 import (
    feature_names,
    load_training_frame,
)


def test_load_training_frame_merges_scene_features_one_to_one(tmp_path: Path) -> None:
    features = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "image_path": ["a.png", "b.png"],
            "status": ["ok", "ok"],
            "feature_structure_signal": [0.1, 0.2],
            "feature_v2_signal": [0.2, 0.3],
            "feature_dpt_signal": [0.3, 0.4],
        }
    )
    metrics = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "image_path": ["a.png", "b.png"],
            "ordinal_accuracy": [0.9, 0.7],
        }
    )
    scenes = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "feature_scene_000": [1.0, -1.0],
            "feature_scene_001": [0.5, -0.5],
        }
    )
    features_path = tmp_path / "features.csv"
    metrics_path = tmp_path / "metrics.csv"
    scenes_path = tmp_path / "scenes.csv"
    features.to_csv(features_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    scenes.to_csv(scenes_path, index=False)

    frame = load_training_frame(features_path, metrics_path, scenes_path)

    assert len(frame) == 2
    assert frame["high_error"].tolist() == [False, True]
    assert feature_names(frame) == [
        "feature_dpt_signal",
        "feature_scene_000",
        "feature_scene_001",
        "feature_structure_signal",
        "feature_v2_signal",
    ]
    assert np.isfinite(frame[feature_names(frame)].to_numpy()).all()
