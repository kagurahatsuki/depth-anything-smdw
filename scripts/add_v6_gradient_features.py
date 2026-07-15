from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.gradient_uncertainty import (
    DEFAULT_GRADIENT_LAYERS,
    contextual_gradient_features,
    gradient_uncertainty,
)
from depth_assignment.io import load_rgb
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def resolve_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root / candidate


def extract_gradient_row(
    base_row: dict[str, object],
    runner: DepthAnythingRunner,
    project_root: Path,
    layer_names: tuple[str, ...],
) -> dict[str, object]:
    image = load_rgb(resolve_path(str(base_row["image_path"]), project_root))
    prediction = np.load(resolve_path(str(base_row["raw_path"]), project_root))
    result = gradient_uncertainty(runner, image, layer_names=layer_names)
    context = contextual_gradient_features(
        np.asarray(image), prediction, result.uncertainty_map
    )
    values = {**result.features, **context}
    return {
        **base_row,
        "gradient_model_id": runner.model_id,
        "gradient_model_revision": runner.revision,
        "gradient_layers": ";".join(layer_names),
        "gradient_elapsed_seconds": result.elapsed_seconds,
        "gradient_peak_vram_mb": result.peak_vram_mb,
        **{f"feature_gradient_{name}": value for name, value in values.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add decoder-gradient uncertainty features to a V6 feature table."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/detector_v6_tta_v2_features.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/detector_v6_all_features.csv"),
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--layer", action="append")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    features_path = resolve_path(args.features, project_root)
    destination = resolve_path(args.output, project_root)
    cache_dir = resolve_path(args.cache_dir, project_root)
    base = pd.read_csv(features_path)
    if args.limit is not None:
        base = base.head(args.limit).copy()
    if base["sample_id"].duplicated().any():
        raise ValueError("Base feature table contains duplicate sample IDs")
    layer_names = tuple(args.layer or DEFAULT_GRADIENT_LAYERS)

    resumed: dict[str, dict[str, object]] = {}
    if destination.is_file() and not args.no_resume:
        checkpoint = pd.read_csv(destination)
        if (
            "gradient_model_revision" in checkpoint
            and set(checkpoint["gradient_model_revision"].dropna()) != {args.revision}
        ):
            raise ValueError("Gradient checkpoint uses a different model revision")
        feature_columns = [
            column for column in checkpoint if column.startswith("feature_gradient_")
        ]
        if feature_columns:
            valid = checkpoint[feature_columns].notna().all(axis=1)
            resumed = checkpoint[valid].set_index("sample_id").to_dict("index")

    missing = int((~base["sample_id"].isin(resumed)).sum())
    print(f"samples={len(base)} reusable={len(base) - missing} missing={missing}")
    runner = None
    if missing:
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
    for base_row in base.to_dict("records"):
        sample_id = str(base_row["sample_id"])
        if sample_id in resumed:
            rows.append({"sample_id": sample_id, **resumed[sample_id]})
            continue
        if runner is None:
            raise RuntimeError("Gradient model runner was not initialized")
        rows.append(extract_gradient_row(base_row, runner, project_root, layer_names))
        computed += 1
        if computed % args.checkpoint_every == 0:
            destination.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(destination, index=False)
            print(f"computed={computed}/{missing} total_written={len(rows)}/{len(base)}")

    output = pd.DataFrame(rows)
    gradient_columns = [
        column for column in output if column.startswith("feature_gradient_")
    ]
    if len(output) != len(base) or output["sample_id"].duplicated().any():
        raise RuntimeError("Gradient output does not cover the base table once")
    if not np.isfinite(output[gradient_columns].to_numpy()).all():
        raise RuntimeError("Gradient output contains non-finite features")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    print(
        f"samples={len(output)} newly_computed={computed} "
        f"gradient_features={len(gradient_columns)} output={destination}"
    )


if __name__ == "__main__":
    main()
