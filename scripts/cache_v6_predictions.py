from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.io import load_rgb, save_prediction
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"
DEFAULT_REUSE_SOURCES = (
    Path("results/detector_v2_train_metrics.csv"),
    Path("results/detector_v2_validation_metrics.csv"),
    Path("results/detector_v2_test_metrics.csv"),
    Path("results/detector_v3_audit_metrics.csv"),
)


def resolve_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root / candidate


def load_reuse_mapping(
    sources: list[Path],
    project_root: Path,
) -> dict[str, dict[str, object]]:
    mapping: dict[str, dict[str, object]] = {}
    for source in sources:
        source_path = resolve_path(source, project_root)
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        frame = pd.read_csv(source_path)
        if "status" in frame:
            frame = frame[frame["status"] == "ok"]
        for row in frame.to_dict("records"):
            image_path = str(row["image_path"])
            raw_path = resolve_path(str(row["raw_path"]), project_root)
            if not raw_path.is_file():
                continue
            if image_path in mapping:
                previous = resolve_path(str(mapping[image_path]["raw_path"]), project_root)
                if previous.resolve() != raw_path.resolve():
                    raise RuntimeError(f"Conflicting cached predictions for {image_path}")
                continue
            mapping[image_path] = {
                **row,
                "cache_source": source_path.relative_to(project_root).as_posix(),
            }
    return mapping


def materialize_cached_row(
    manifest_row: dict[str, object],
    cached: dict[str, object],
    model_id: str,
    revision: str,
) -> dict[str, object]:
    return {
        **manifest_row,
        "status": "ok",
        "elapsed_seconds": cached.get("elapsed_seconds", 0.0),
        "peak_vram_mb": cached.get("peak_vram_mb", 0.0),
        "raw_path": cached["raw_path"],
        "color_path": cached.get("color_path", ""),
        "cache_source": cached.get("cache_source", "resume"),
        "model_id": model_id,
        "model_revision": revision,
    }


def write_checkpoint(rows: list[dict[str, object]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)


def save_raw_prediction(
    output_root: Path,
    relative_path: Path,
    depth: np.ndarray,
    storage_dtype: str,
) -> dict[str, str]:
    stem = output_root / relative_path.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    raw_path = stem.with_name(f"{stem.name}_depth.npy")
    dtype = np.float16 if storage_dtype == "float16" else np.float32
    np.save(raw_path, np.asarray(depth, dtype=dtype))
    return {"raw_path": str(raw_path), "color_path": ""}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a complete V6 prediction table while reusing compatible cached outputs."
    )
    parser.add_argument(
        "manifest",
        type=Path,
        nargs="?",
        default=Path("data/processed/detector_v6_manifest.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/detector_v6_baseline"),
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("results/detector_v6_baseline_predictions.csv"),
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--reuse-source", type=Path, action="append")
    parser.add_argument("--no-default-reuse", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N manifest rows for a compatibility smoke test.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Save only the numeric prediction and skip visualization PNGs.",
    )
    parser.add_argument(
        "--storage-dtype",
        choices=("float16", "float32"),
        default="float32",
        help="Numeric storage precision used with --raw-only.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    manifest_path = resolve_path(args.manifest, project_root)
    destination = resolve_path(args.predictions_output, project_root)
    output_dir = resolve_path(args.output_dir, project_root)
    cache_dir = resolve_path(args.cache_dir, project_root)
    manifest = pd.read_csv(manifest_path)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least 1")
        manifest = manifest.head(args.limit).copy()
    if manifest["image_path"].duplicated().any():
        raise RuntimeError("Prediction manifest contains duplicate image paths")

    sources = list(args.reuse_source or [])
    if (
        not args.no_default_reuse
        and args.model == DEFAULT_MODEL
        and args.revision == DEFAULT_REVISION
    ):
        sources = list(DEFAULT_REUSE_SOURCES) + sources
    reusable = load_reuse_mapping(sources, project_root) if sources else {}
    if destination.is_file() and not args.no_resume:
        resumed = pd.read_csv(destination)
        if not resumed.empty:
            incompatible = resumed[
                (resumed.get("model_id", args.model) != args.model)
                | (resumed.get("model_revision", args.revision) != args.revision)
            ]
            if not incompatible.empty:
                raise RuntimeError("Existing V6 checkpoint uses a different model revision")
            resume_mapping = load_reuse_mapping([destination], project_root)
            reusable.update(resume_mapping)

    missing_count = int((~manifest["image_path"].isin(reusable)).sum())
    print(
        f"manifest={len(manifest)} reusable={len(manifest) - missing_count} "
        f"missing={missing_count}"
    )
    runner = None
    if missing_count:
        runner = DepthAnythingRunner(
            args.model,
            args.revision,
            cache_dir,
            device=args.device,
            use_fp16=not args.no_fp16,
            local_files_only=True,
        )

    rows: list[dict[str, object]] = []
    computed = 0
    for manifest_row in manifest.to_dict("records"):
        image_path = str(manifest_row["image_path"])
        cached = reusable.get(image_path)
        if cached is not None:
            rows.append(
                materialize_cached_row(manifest_row, cached, args.model, args.revision)
            )
            continue
        try:
            if runner is None:
                raise RuntimeError("Model runner was not initialized")
            image = load_rgb(resolve_path(image_path, project_root))
            prediction = runner.predict(image)
            relative = (
                Path(str(manifest_row["dataset"]))
                / str(manifest_row["condition"])
                / f"{manifest_row['sample_id']}.png"
            )
            if args.raw_only:
                paths = save_raw_prediction(
                    output_dir,
                    relative,
                    prediction.relative_depth,
                    args.storage_dtype,
                )
            else:
                paths = save_prediction(
                    output_dir,
                    relative,
                    image,
                    prediction.relative_depth,
                    save_comparison=False,
                )
            rows.append(
                {
                    **manifest_row,
                    "status": "ok",
                    "elapsed_seconds": prediction.elapsed_seconds,
                    "peak_vram_mb": prediction.peak_vram_mb,
                    **paths,
                    "cache_source": "computed_v6",
                    "model_id": args.model,
                    "model_revision": args.revision,
                }
            )
        except Exception as error:
            rows.append(
                {
                    **manifest_row,
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "cache_source": "computed_v6",
                    "model_id": args.model,
                    "model_revision": args.revision,
                }
            )
        computed += 1
        if computed % args.checkpoint_every == 0:
            write_checkpoint(rows, destination)
            print(f"computed={computed}/{missing_count} checkpoint={destination}")

    write_checkpoint(rows, destination)
    failures = sum(row["status"] != "ok" for row in rows)
    if len(rows) != len(manifest):
        raise RuntimeError("Prediction output does not cover the complete manifest")
    print(f"samples={len(rows)} newly_computed={computed} failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
