from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import pandas as pd
import torch

from depth_assignment.io import load_rgb, save_prediction
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a model on an experiment manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    if args.split:
        manifest = manifest[manifest["split"] == args.split]
    if args.limit:
        manifest = manifest.head(args.limit)
    if manifest.empty:
        raise SystemExit("Manifest selection is empty")

    runner = DepthAnythingRunner(
        args.model,
        args.revision,
        args.cache_dir,
        device=args.device,
        use_fp16=not args.no_fp16,
        local_files_only=True,
    )
    rows: list[dict[str, object]] = []
    for _, row in manifest.iterrows():
        try:
            image = load_rgb(Path(row["image_path"]))
            prediction = runner.predict(image)
            relative = Path(str(row["dataset"])) / str(row["condition"]) / f"{row['sample_id']}.png"
            paths = save_prediction(
                args.output,
                relative,
                image,
                prediction.relative_depth,
                save_comparison=False,
            )
            rows.append(
                {
                    **row.to_dict(),
                    "status": "ok",
                    "elapsed_seconds": prediction.elapsed_seconds,
                    "peak_vram_mb": prediction.peak_vram_mb,
                    **paths,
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

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "predictions.csv", index=False)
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
    print(f"Processed {len(rows)} samples; failures={failures}; output={args.output}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

