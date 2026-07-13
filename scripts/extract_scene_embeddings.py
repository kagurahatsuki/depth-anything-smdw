from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from depth_assignment.io import load_rgb
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frozen DINOv2 scene embeddings.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    runner = DepthAnythingRunner(
        DEFAULT_MODEL,
        DEFAULT_REVISION,
        args.cache_dir,
        device="auto",
        use_fp16=True,
        local_files_only=True,
    )
    output_rows: list[dict[str, object]] = []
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
            hidden = output.hidden_states[-1][0].float()
            embedding = torch.cat([hidden[0], hidden[1:].mean(dim=0)]).cpu().numpy()
            norm = max(float(np.linalg.norm(embedding)), 1e-8)
            embedding = embedding / norm
            features = {
                f"feature_scene_{index:03d}": float(value)
                for index, value in enumerate(embedding)
            }
            output_rows.append(
                {
                    **row.to_dict(),
                    "status": "ok",
                    "embedding_elapsed_seconds": time.perf_counter() - started,
                    **features,
                }
            )
        except Exception as error:
            output_rows.append(
                {
                    **row.to_dict(),
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    output = pd.DataFrame(output_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    failures = int((output["status"] != "ok").sum())
    feature_count = sum(column.startswith("feature_scene_") for column in output.columns)
    print(f"samples={len(output)} scene_features={feature_count} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
