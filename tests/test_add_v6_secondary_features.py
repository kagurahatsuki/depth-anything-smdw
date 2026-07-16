from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.add_v6_secondary_features import (
    extract_secondary_row,
    validate_secondary_predictions,
)


def test_secondary_features_are_prefixed_and_finite(tmp_path: Path) -> None:
    reference_path = tmp_path / "reference.npy"
    candidate_path = tmp_path / "candidate.npy"
    reference = np.arange(48, dtype=np.float32).reshape(6, 8)
    np.save(reference_path, reference)
    np.save(candidate_path, reference * 1.2 + 0.5)

    row = extract_secondary_row(
        {
            "sample_id": "sample",
            "image_path": "image.png",
            "raw_path": reference_path,
        },
        {
            "sample_id": "sample",
            "image_path": "image.png",
            "raw_path": candidate_path,
            "model_id": "secondary",
            "model_revision": "pinned",
        },
        tmp_path,
        prefix="v2",
        seed=7,
    )

    features = {key: value for key, value in row.items() if key.startswith("feature_")}
    assert features
    assert all(key.startswith("feature_v2_") for key in features)
    assert all(np.isfinite(value) for value in features.values())
    assert row["secondary_model_revision"] == "pinned"
    assert row["v2_model_revision"] == "pinned"


def test_secondary_revision_must_match() -> None:
    frame = pd.DataFrame(
        [
            {
                "sample_id": "sample",
                "image_path": "image.png",
                "status": "ok",
                "raw_path": "depth.npy",
                "model_id": "secondary",
                "model_revision": "wrong",
            }
        ]
    )
    with pytest.raises(ValueError, match="unexpected revision"):
        validate_secondary_predictions(frame, "secondary", "pinned")
