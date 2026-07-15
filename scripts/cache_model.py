from __future__ import annotations

import argparse
from pathlib import Path

from depth_assignment.model import DepthAnythingRunner

MODEL_ID = "LiheYoung/depth-anything-small-hf"
REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and validate a pinned depth model.")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runner = DepthAnythingRunner(
        args.model,
        args.revision,
        args.cache_dir,
        device=args.device,
        use_fp16=not args.no_fp16,
        local_files_only=False,
    )
    print(
        f"Cached {runner.model_id} at revision {args.revision}; "
        f"device={runner.device}; dtype={runner.dtype}"
    )


if __name__ == "__main__":
    main()
