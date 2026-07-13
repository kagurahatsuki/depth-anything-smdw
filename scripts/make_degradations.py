from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from depth_assignment.degradations import apply_gaussian_blur, apply_gaussian_noise, apply_low_light


CONDITIONS = {
    "low_light_moderate": lambda rgb, seed: apply_low_light(rgb, 1.8),
    "low_light_severe": lambda rgb, seed: apply_low_light(rgb, 2.4),
    "noise_moderate": lambda rgb, seed: apply_gaussian_noise(rgb, 12.0, seed),
    "noise_severe": lambda rgb, seed: apply_gaussian_noise(rgb, 25.0, seed),
    "blur_moderate": lambda rgb, seed: apply_gaussian_blur(rgb, 7),
    "blur_severe": lambda rgb, seed: apply_gaussian_blur(rgb, 13),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate controlled DIODE degradations.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/diode_manifest.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/degradations"))
    parser.add_argument(
        "--output-manifest", type=Path, default=Path("data/processed/degradation_manifest.csv")
    )
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = pd.read_csv(args.manifest)
    rows: list[dict[str, object]] = []
    for row_index, row in source.iterrows():
        image = Image.open(row["image_path"]).convert("RGB")
        rgb = np.asarray(image)
        for condition_index, (condition, transform) in enumerate(CONDITIONS.items()):
            output_path = args.output_root / condition / f"{row['sample_id']}.png"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            transformed = transform(rgb, args.seed + row_index * 10 + condition_index)
            Image.fromarray(transformed).save(output_path)
            new_row = row.to_dict()
            new_row.update(
                {
                    "condition": condition,
                    "source_image_path": row["image_path"],
                    "image_path": output_path.as_posix(),
                }
            )
            rows.append(new_row)

    output = pd.DataFrame(rows).sort_values(["split", "condition", "sample_id"])
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_manifest, index=False)
    print(f"Generated {len(output)} degraded images at {args.output_root}")


if __name__ == "__main__":
    main()
