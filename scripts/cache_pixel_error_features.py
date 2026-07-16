from __future__ import annotations

import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from depth_assignment.datasets import load_ground_truth
from depth_assignment.io import load_rgb
from depth_assignment.model import DepthAnythingRunner
from depth_assignment.pixel_error_head import (
    DEFAULT_HIDDEN_INDICES,
    DEFAULT_PROJECTION_DIM,
    DEFAULT_PROJECTION_SEED,
    auxiliary_feature_grid,
    ordinal_error_map,
    project_hidden_states,
    random_orthogonal_projections,
)


MODEL_ID = "LiheYoung/depth-anything-small-hf"
MODEL_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache frozen multi-layer tokens and ordinal-error maps for V10."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("results/detector_v6_baseline_metrics.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v10_pixel_cache"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--projection-dim", type=int, default=DEFAULT_PROJECTION_DIM)
    parser.add_argument("--anchor-count", type=int, default=96)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def stable_sample_seed(sample_id: str) -> int:
    return 20260716 ^ zlib.crc32(sample_id.encode("utf-8"))


def cache_statistics(path: Path) -> dict[str, object]:
    with np.load(path) as cached:
        hidden = cached["hidden"]
        auxiliary = cached["auxiliary"]
        target = cached["target"].astype(np.float32)
        valid = cached["valid"].astype(bool)
    if hidden.ndim != 4 or auxiliary.ndim != 3 or target.shape != valid.shape:
        raise ValueError(f"Invalid cache shapes in {path}")
    values = target[valid]
    top_count = max(1, int(np.ceil(values.size * 0.1)))
    return {
        "cache_path": path.as_posix(),
        "layer_count": hidden.shape[0],
        "projection_dim": hidden.shape[1],
        "grid_height": hidden.shape[2],
        "grid_width": hidden.shape[3],
        "auxiliary_channels": auxiliary.shape[0],
        "valid_tokens": int(valid.sum()),
        "target_mean": float(values.mean()),
        "target_top10_mean": float(np.partition(values, -top_count)[-top_count:].mean()),
        "target_std": float(values.std()),
    }


def write_cache(
    path: Path,
    *,
    hidden: np.ndarray,
    auxiliary: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        hidden=hidden.astype(np.float16),
        auxiliary=auxiliary.astype(np.float16),
        target=target.astype(np.float16),
        valid=valid.astype(np.uint8),
    )
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    metrics = pd.read_csv(args.metrics, low_memory=False)
    frame = metrics[(metrics["dataset"] == "diode") & (metrics["status"] == "ok")].copy()
    frame = frame.sort_values("sample_id").reset_index(drop=True)
    if args.limit is not None:
        frame = frame.head(args.limit).copy()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runner = DepthAnythingRunner(
        MODEL_ID,
        MODEL_REVISION,
        args.cache_dir,
        device="auto",
        use_fp16=True,
        local_files_only=True,
    )
    projections: torch.Tensor | None = None
    rows: list[dict[str, object]] = []
    failures = 0
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc="frozen pixel features"):
        sample_id = str(row["sample_id"])
        cache_path = args.output_dir / f"{sample_id}.npz"
        started = time.perf_counter()
        try:
            if cache_path.exists() and not args.overwrite:
                statistics = cache_statistics(cache_path)
                status = "cached"
            else:
                image = load_rgb(Path(str(row["image_path"])))
                inputs = runner.processor(images=image, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(
                    device=runner.device,
                    dtype=runner.dtype,
                )
                with torch.inference_mode():
                    output = runner.model(
                        pixel_values=pixel_values,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    if projections is None:
                        channel_count = output.hidden_states[0].shape[-1]
                        projections = random_orthogonal_projections(
                            len(DEFAULT_HIDDEN_INDICES),
                            channel_count,
                            args.projection_dim,
                            seed=DEFAULT_PROJECTION_SEED,
                            device=runner.device,
                        )
                    hidden = project_hidden_states(
                        output.hidden_states,
                        pixel_values,
                        projection_dim=args.projection_dim,
                        projections=projections,
                    ).cpu().numpy()
                grid_shape = (hidden.shape[-2], hidden.shape[-1])
                prediction = np.load(Path(str(row["raw_path"]))).squeeze().astype(np.float32)
                depth, ground_truth_valid = load_ground_truth(row, Path("."))
                target, target_valid = ordinal_error_map(
                    prediction,
                    depth,
                    ground_truth_valid,
                    grid_shape,
                    anchor_count=args.anchor_count,
                    seed=stable_sample_seed(sample_id),
                )
                auxiliary = auxiliary_feature_grid(
                    np.asarray(image),
                    prediction,
                    grid_shape,
                )
                write_cache(
                    cache_path,
                    hidden=hidden,
                    auxiliary=auxiliary,
                    target=target,
                    valid=target_valid,
                )
                statistics = cache_statistics(cache_path)
                status = "ok"
            rows.append(
                {
                    "sample_id": sample_id,
                    "domain": row["domain"],
                    "strict_group_id": row["strict_group_id"],
                    "ordinal_accuracy": float(row["ordinal_accuracy"]),
                    "high_error": bool(row["ordinal_accuracy"] < 0.8),
                    "status": status,
                    "elapsed_seconds": time.perf_counter() - started,
                    **statistics,
                }
            )
        except Exception as error:
            failures += 1
            rows.append(
                {
                    "sample_id": sample_id,
                    "domain": row["domain"],
                    "strict_group_id": row["strict_group_id"],
                    "ordinal_accuracy": float(row["ordinal_accuracy"]),
                    "high_error": bool(row["ordinal_accuracy"] < 0.8),
                    "status": "error",
                    "elapsed_seconds": time.perf_counter() - started,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(args.output_dir / "index.partial.csv", index=False)

    index = pd.DataFrame(rows)
    index.to_csv(args.output_dir / "index.csv", index=False)
    partial = args.output_dir / "index.partial.csv"
    if partial.exists():
        partial.unlink()
    print(
        f"samples={len(index)} failures={failures} "
        f"cache_gib={sum(path.stat().st_size for path in args.output_dir.glob('*.npz')) / 1024**3:.3f}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
