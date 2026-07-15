from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from depth_assignment.detector_features import (
    extract_compact_detector_features,
    extract_detector_features,
)
from depth_assignment.improvements import gamma_correct
from depth_assignment.io import load_rgb
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def transformed_predictions(
    runner: DepthAnythingRunner,
    image: Image.Image,
    transform_names: list[str],
) -> tuple[dict[str, np.ndarray], float]:
    rgb = np.asarray(image)
    flipped_image = Image.fromarray(np.ascontiguousarray(rgb[:, ::-1]))
    gamma_image = Image.fromarray(gamma_correct(rgb, 0.85))
    blurred_rgb = cv2.GaussianBlur(rgb, (5, 5), sigmaX=0)
    blurred_image = Image.fromarray(blurred_rgb)

    height, width = rgb.shape[:2]
    reduced = cv2.resize(rgb, (max(32, round(width * 0.65)), max(32, round(height * 0.65))), interpolation=cv2.INTER_AREA)
    resampled_rgb = cv2.resize(reduced, (width, height), interpolation=cv2.INTER_CUBIC)
    resampled_image = Image.fromarray(resampled_rgb)

    transformed_images = {
        "blur": blurred_image,
        "flip": flipped_image,
        "gamma": gamma_image,
        "resample": resampled_image,
    }
    batch = runner.predict_batch([transformed_images[name] for name in transform_names])
    predictions = dict(zip(transform_names, batch.relative_depths, strict=True))
    if "flip" in predictions:
        predictions["flip"] = np.ascontiguousarray(predictions["flip"][:, ::-1])
    return predictions, batch.elapsed_seconds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract region-aware detector features.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("baseline_predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-output", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument(
        "--transform",
        action="append",
        choices=["blur", "flip", "gamma", "resample"],
        help="Repeat to use multiple transforms. Defaults to gamma only.",
    )
    return parser.parse_args()


def write_checkpoint(rows: list[dict[str, object]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)


def main() -> int:
    args = parse_args()
    transform_names = sorted(set(args.transform or ["gamma"]))
    transform_spec = "+".join(transform_names)
    extraction_mode = "extended" if args.extended else "compact"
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
    if len(rows) != len(manifest):
        raise RuntimeError(f"Matched {len(rows)} of {len(manifest)} manifest rows")
    if args.limit is not None:
        rows = rows.head(args.limit)

    output_rows: list[dict[str, object]] = []
    completed_keys: set[tuple[str, str, str]] = set()
    if args.resume and args.output.is_file():
        existing = pd.read_csv(args.output)
        if "transform_spec" not in existing or "extraction_mode" not in existing:
            raise RuntimeError("Existing feature checkpoint predates resumable metadata")
        specs = set(existing["transform_spec"].dropna().astype(str))
        modes = set(existing["extraction_mode"].dropna().astype(str))
        if specs - {transform_spec} or modes - {extraction_mode}:
            raise RuntimeError(
                f"Feature checkpoint configuration mismatch: transforms={specs} modes={modes}"
            )
        existing = existing[existing["status"] == "ok"].copy()
        output_rows = existing.to_dict("records")
        completed_keys = {
            (str(row["sample_id"]), str(row["dataset"]), str(row["condition"]))
            for row in output_rows
        }
        rows = rows[
            ~rows.apply(
                lambda row: (
                    str(row["sample_id"]),
                    str(row["dataset"]),
                    str(row["condition"]),
                )
                in completed_keys,
                axis=1,
            )
        ]
        print(f"resumed={len(output_rows)} remaining={len(rows)}", flush=True)

    runner = DepthAnythingRunner(
        DEFAULT_MODEL,
        DEFAULT_REVISION,
        args.cache_dir,
        device="auto",
        use_fp16=True,
        local_files_only=True,
    )
    processed = 0
    for index, row in rows.iterrows():
        try:
            image = load_rgb(Path(row["image_path"]))
            reference = np.load(row["raw_path"])
            candidates, elapsed = transformed_predictions(runner, image, transform_names)
            feature_started = time.perf_counter()
            if args.extended:
                features, risk_map = extract_detector_features(
                    np.asarray(image), reference, candidates, args.seed + int(index) * 10
                )
            else:
                features, risk_map = extract_compact_detector_features(
                    reference, candidates, args.seed + int(index) * 10
                )
            feature_elapsed = time.perf_counter() - feature_started
            map_path = ""
            if args.map_output:
                sample_directory = args.map_output / str(row["dataset"])
                sample_directory.mkdir(parents=True, exist_ok=True)
                destination = sample_directory / f"{row['sample_id']}.npy"
                np.save(destination, risk_map)
                map_path = destination.as_posix()
            output_rows.append(
                {
                    **row.to_dict(),
                    "status": "ok",
                    "transform_spec": transform_spec,
                    "extraction_mode": extraction_mode,
                    "detector_elapsed_seconds": elapsed,
                    "postprocess_elapsed_seconds": feature_elapsed,
                    "risk_map_path": map_path,
                    **features,
                }
            )
        except Exception as error:
            output_rows.append(
                {
                    **row.to_dict(),
                    "status": "error",
                    "transform_spec": transform_spec,
                    "extraction_mode": extraction_mode,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
        processed += 1
        if processed % args.checkpoint_every == 0:
            write_checkpoint(output_rows, args.output)
            print(f"processed={processed}/{len(rows)} checkpoint={args.output}", flush=True)

    output = pd.DataFrame(output_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    failures = int((output["status"] != "ok").sum())
    feature_count = sum(column.startswith("feature_") for column in output.columns)
    print(f"samples={len(output)} features={feature_count} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
