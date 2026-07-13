from __future__ import annotations

from pathlib import Path

from depth_assignment.model import DepthAnythingRunner

MODEL_ID = "LiheYoung/depth-anything-small-hf"
REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def main() -> None:
    runner = DepthAnythingRunner(
        MODEL_ID,
        REVISION,
        Path(".cache/huggingface"),
        device="auto",
        use_fp16=True,
        local_files_only=False,
    )
    print(
        f"Cached {runner.model_id} at revision {REVISION}; "
        f"device={runner.device}; dtype={runner.dtype}"
    )


if __name__ == "__main__":
    main()
