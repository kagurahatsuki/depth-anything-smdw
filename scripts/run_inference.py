from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import pandas as pd
import torch

from depth_assignment.io import list_images, load_rgb, save_prediction
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Depth Anything v1 on images.")
    parser.add_argument("input", type=Path, help="Image file or directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    images = list_images(args.input)
    if not images:
        raise SystemExit(f"No supported images found under {args.input}")

    runner = DepthAnythingRunner(
        model_id=args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        device=args.device,
        use_fp16=not args.no_fp16,
        local_files_only=args.local_files_only,
    )

    input_root = args.input.resolve() if args.input.is_dir() else args.input.resolve().parent
    rows: list[dict[str, object]] = []
    for image_path in images:
        relative_path = image_path.relative_to(input_root)
        try:
            image = load_rgb(image_path)
            prediction = runner.predict(image)
            paths = save_prediction(args.output, relative_path, image, prediction.relative_depth)
            rows.append(
                {
                    "input_path": str(image_path),
                    "status": "ok",
                    "width": image.width,
                    "height": image.height,
                    "elapsed_seconds": prediction.elapsed_seconds,
                    "peak_vram_mb": prediction.peak_vram_mb,
                    **paths,
                }
            )
        except Exception as error:  # Keep batch experiments auditable.
            rows.append(
                {
                    "input_path": str(image_path),
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "manifest.csv", index=False)
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model": args.model,
        "revision": args.revision,
    }
    (args.output / "environment.json").write_text(
        json.dumps(environment, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    failures = sum(row["status"] != "ok" for row in rows)
    print(f"Processed {len(rows)} image(s); failures={failures}; output={args.output}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

