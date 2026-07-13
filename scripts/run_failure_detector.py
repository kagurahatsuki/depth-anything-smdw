from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from depth_assignment.failure_detector import disagreement_risk
from depth_assignment.improvements import gamma_correct
from depth_assignment.io import load_rgb
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute self-consistency failure risks.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("baseline_predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    baseline = pd.read_csv(args.baseline_predictions)
    baseline = baseline[baseline["status"] == "ok"]
    keys = ["sample_id", "dataset", "condition"]
    rows = manifest.merge(
        baseline[keys + ["raw_path", "elapsed_seconds"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    runner = DepthAnythingRunner(
        DEFAULT_MODEL,
        DEFAULT_REVISION,
        args.cache_dir,
        device="auto",
        use_fp16=True,
        local_files_only=True,
    )
    output_rows: list[dict[str, object]] = []
    for index, row in rows.iterrows():
        image = load_rgb(Path(row["image_path"]))
        rgb = np.asarray(image)
        baseline_depth = np.load(row["raw_path"])

        flipped_image = Image.fromarray(np.ascontiguousarray(rgb[:, ::-1]))
        flipped = runner.predict(flipped_image)
        flipped_depth = np.ascontiguousarray(flipped.relative_depth[:, ::-1])

        brightness_image = Image.fromarray(gamma_correct(rgb, 0.85))
        brightness = runner.predict(brightness_image)
        risk = disagreement_risk(
            baseline_depth,
            [flipped_depth, brightness.relative_depth],
            seed=args.seed + int(index) * 2,
        )

        sample_dir = args.map_output / str(row["dataset"]) / str(row["sample_id"])
        sample_dir.mkdir(parents=True, exist_ok=True)
        flip_path = sample_dir / "flip_depth.npy"
        brightness_path = sample_dir / "brightness_depth.npy"
        np.save(flip_path, flipped_depth.astype(np.float32))
        np.save(brightness_path, brightness.relative_depth.astype(np.float32))
        output_rows.append(
            {
                **row.to_dict(),
                "risk_score": risk,
                "flip_path": flip_path.as_posix(),
                "brightness_path": brightness_path.as_posix(),
                "detector_elapsed_seconds": flipped.elapsed_seconds + brightness.elapsed_seconds,
            }
        )

    output = pd.DataFrame(output_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(
        output.groupby(["dataset", "split", "domain"])["risk_score"]
        .agg(["count", "mean", "median", "max"])
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()

