from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from depth_assignment.improvements import predict_enhanced
from depth_assignment.io import load_rgb, save_prediction
from depth_assignment.model import DepthAnythingRunner

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"

VARIANTS = {
    "gamma_055": dict(gamma=0.55, use_clahe=False, use_flip_tta=False, use_bilateral=False),
    "gamma_070": dict(gamma=0.70, use_clahe=False, use_flip_tta=False, use_bilateral=False),
    "gamma_085": dict(gamma=0.85, use_clahe=False, use_flip_tta=False, use_bilateral=False),
    "gamma_clahe_070": dict(
        gamma=0.70, use_clahe=True, use_flip_tta=False, use_bilateral=False
    ),
    "fusion_070": dict(gamma=0.70, use_clahe=True, use_flip_tta=True, use_bilateral=False),
    "fusion_bilateral_070": dict(
        gamma=0.70, use_clahe=True, use_flip_tta=True, use_bilateral=True
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run low-light inference ablations.")
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/processed/degradation_manifest.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/improvement_ablation"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--variant", action="append", choices=sorted(VARIANTS))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    manifest = manifest[
        (manifest["split"] == args.split) & manifest["condition"].str.startswith("low_light")
    ]
    variants = args.variant or list(VARIANTS)

    runner = DepthAnythingRunner(
        DEFAULT_MODEL,
        DEFAULT_REVISION,
        args.cache_dir,
        device="auto",
        use_fp16=True,
        local_files_only=True,
    )
    for variant in variants:
        rows: list[dict[str, object]] = []
        settings = VARIANTS[variant]
        variant_root = args.output / args.split / variant
        for _, row in manifest.iterrows():
            try:
                image = load_rgb(Path(row["image_path"]))
                prediction = predict_enhanced(runner, image, **settings)
                relative = Path(str(row["dataset"])) / str(row["condition"]) / f"{row['sample_id']}.png"
                paths = save_prediction(
                    variant_root,
                    relative,
                    image,
                    prediction.relative_depth,
                    save_comparison=False,
                )
                rows.append(
                    {
                        **row.to_dict(),
                        "variant": variant,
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
                        "variant": variant,
                        "status": "error",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
        variant_root.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(variant_root / "predictions.csv", index=False)
        failures = sum(row["status"] != "ok" for row in rows)
        print(f"{variant}: samples={len(rows)} failures={failures}")


if __name__ == "__main__":
    main()

