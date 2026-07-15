from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.cache_v6_predictions import (
    load_reuse_mapping,
    materialize_cached_row,
    save_raw_prediction,
)


def test_cached_predictions_are_rekeyed_to_strict_manifest(tmp_path: Path) -> None:
    raw_path = tmp_path / "outputs/old/sample.npy"
    raw_path.parent.mkdir(parents=True)
    raw_path.touch()
    source = tmp_path / "results/old.csv"
    source.parent.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "sample_id": "old_id",
                "image_path": "data/image.png",
                "group_id": "old_chunk",
                "status": "ok",
                "raw_path": raw_path.relative_to(tmp_path).as_posix(),
                "elapsed_seconds": 0.5,
            }
        ]
    ).to_csv(source, index=False)

    mapping = load_reuse_mapping([source], tmp_path)
    row = materialize_cached_row(
        {
            "sample_id": "strict_id",
            "image_path": "data/image.png",
            "group_id": "whole_sequence",
            "strict_group_id": "whole_sequence",
        },
        mapping["data/image.png"],
        "model",
        "revision",
    )
    assert row["sample_id"] == "strict_id"
    assert row["group_id"] == "whole_sequence"
    assert row["raw_path"] == raw_path.relative_to(tmp_path).as_posix()
    assert row["model_revision"] == "revision"


def test_raw_prediction_can_be_stored_as_float16(tmp_path: Path) -> None:
    paths = save_raw_prediction(
        tmp_path,
        Path("dataset/scene/sample.png"),
        np.asarray([[1.25, 2.5]], dtype=np.float32),
        "float16",
    )

    saved = np.load(paths["raw_path"])
    assert saved.dtype == np.float16
    assert paths["color_path"] == ""
