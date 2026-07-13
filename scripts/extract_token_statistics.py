from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from depth_assignment.io import load_rgb
from depth_assignment.model import DepthAnythingRunner
from depth_assignment.token_features import PATCH_SIZE, token_statistics

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract local DINO patch-token summary features."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--dataset")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    if args.dataset:
        manifest = manifest[manifest["dataset"] == args.dataset].copy()
    runner = DepthAnythingRunner(
        DEFAULT_MODEL,
        DEFAULT_REVISION,
        args.cache_dir,
        device="auto",
        use_fp16=True,
        local_files_only=True,
    )
    rows: list[dict[str, object]] = []
    for _, row in manifest.iterrows():
        try:
            image = load_rgb(Path(row["image_path"]))
            inputs = runner.processor(images=image, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(
                device=runner.device, dtype=runner.dtype
            )
            started = time.perf_counter()
            with torch.inference_mode():
                output = runner.model(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                    return_dict=True,
                )
            features = token_statistics(
                output.hidden_states[-1][0],
                pixel_values.shape[-2] // PATCH_SIZE,
                pixel_values.shape[-1] // PATCH_SIZE,
            )
            rows.append(
                {
                    **row.to_dict(),
                    "status": "ok",
                    "token_elapsed_seconds": time.perf_counter() - started,
                    **features,
                }
            )
        except Exception as error:
            rows.append(
                {
                    **row.to_dict(),
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    failures = int((output["status"] != "ok").sum())
    feature_count = sum(column.startswith("feature_") for column in output)
    print(f"samples={len(output)} token_features={feature_count} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
