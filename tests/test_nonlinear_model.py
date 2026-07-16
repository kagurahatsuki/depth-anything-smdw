from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.nonlinear_model import NonlinearFailureDetector
from depth_assignment.nonlinear_validation import build_estimator, normalize_scores


def test_nonlinear_detector_round_trip(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "feature_a": [-2.0, -1.0, 1.0, 2.0, 3.0, -3.0],
            "feature_b": [0.0, 0.2, 0.8, 1.0, 0.9, 0.1],
        }
    )
    labels = np.asarray([False, False, True, True, True, False])
    estimator = build_estimator(
        "extra_trees",
        {
            "max_features": 1.0,
            "min_samples_leaf": 1,
            "max_depth": 4,
            "n_estimators": 10,
        },
        random_state=7,
    )
    estimator.fit(frame, labels)
    training = estimator.predict_proba(frame)[:, 1]
    _, mean, scale = normalize_scores(training)
    model = NonlinearFailureDetector(
        feature_names=("feature_a", "feature_b"),
        estimator=estimator,
        score_mean=mean,
        score_scale=scale,
        threshold=0.5,
        metadata={"test": True},
    )
    path = tmp_path / "detector.joblib"
    model.save(path)
    loaded = NonlinearFailureDetector.load(path)
    assert np.allclose(model.predict_proba(frame), loaded.predict_proba(frame))
    assert np.array_equal(model.predict(frame), loaded.predict(frame))
