from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.detector_features import disagreement_features


def resolve_path(path: str | Path, project_root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root / candidate


def validate_secondary_predictions(
    frame: pd.DataFrame,
    expected_model: str | None,
    expected_revision: str | None,
) -> None:
    required = {
        "sample_id",
        "image_path",
        "status",
        "raw_path",
        "model_id",
        "model_revision",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Secondary prediction table is missing columns: {sorted(missing)}")
    if frame["sample_id"].duplicated().any():
        raise ValueError("Secondary prediction table contains duplicate sample IDs")
    if not (frame["status"] == "ok").all():
        raise ValueError("Secondary prediction table contains failed samples")
    if expected_model is not None and set(frame["model_id"]) != {expected_model}:
        raise ValueError("Secondary prediction table uses an unexpected model")
    if expected_revision is not None and set(frame["model_revision"]) != {
        expected_revision
    }:
        raise ValueError("Secondary prediction table uses an unexpected revision")


def extract_secondary_row(
    base_row: dict[str, object],
    secondary_row: dict[str, object],
    project_root: Path,
    prefix: str,
    seed: int,
) -> dict[str, object]:
    if str(base_row["image_path"]) != str(secondary_row["image_path"]):
        raise ValueError(f"Image mismatch for sample {base_row['sample_id']}")
    reference = np.load(resolve_path(str(base_row["raw_path"]), project_root))
    candidate = np.load(resolve_path(str(secondary_row["raw_path"]), project_root))
    started = time.perf_counter()
    values, _ = disagreement_features(reference, candidate, seed=seed)
    elapsed = time.perf_counter() - started
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError(f"Non-finite secondary feature for sample {base_row['sample_id']}")
    provenance = {
        f"{prefix}_model_id": secondary_row["model_id"],
        f"{prefix}_model_revision": secondary_row["model_revision"],
        f"{prefix}_feature_elapsed_seconds": elapsed,
    }
    if prefix == "v2":
        provenance.update(
            {
                "secondary_model_id": secondary_row["model_id"],
                "secondary_model_revision": secondary_row["model_revision"],
                "secondary_feature_elapsed_seconds": elapsed,
            }
        )
    return {
        **base_row,
        **provenance,
        **{f"feature_{prefix}_{name}": value for name, value in values.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add cross-model disagreement features to an existing V6 table."
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("results/detector_v6_tta_features.csv"),
    )
    parser.add_argument("--secondary-predictions", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/detector_v6_tta_v2_features.csv"),
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--prefix", default="v2")
    parser.add_argument("--expected-model")
    parser.add_argument("--expected-revision")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    features_path = resolve_path(args.features, project_root)
    secondary_path = resolve_path(args.secondary_predictions, project_root)
    destination = resolve_path(args.output, project_root)
    base = pd.read_csv(features_path)
    secondary = pd.read_csv(secondary_path)
    validate_secondary_predictions(
        secondary,
        expected_model=args.expected_model,
        expected_revision=args.expected_revision,
    )
    if base["sample_id"].duplicated().any():
        raise ValueError("Base feature table contains duplicate sample IDs")
    if set(base["sample_id"]) != set(secondary["sample_id"]):
        raise ValueError("Base features and secondary predictions cover different samples")

    secondary_rows = secondary.set_index("sample_id").to_dict("index")
    feature_prefix = f"feature_{args.prefix}_"
    resumed: dict[str, dict[str, object]] = {}
    if destination.is_file() and not args.no_resume:
        checkpoint = pd.read_csv(destination)
        feature_columns = [
            column for column in checkpoint if column.startswith(feature_prefix)
        ]
        if feature_columns:
            valid = checkpoint[feature_columns].notna().all(axis=1)
            resumed = checkpoint[valid].set_index("sample_id").to_dict("index")

    rows: list[dict[str, object]] = []
    computed = 0
    for index, base_row in enumerate(base.to_dict("records")):
        sample_id = str(base_row["sample_id"])
        if sample_id in resumed:
            rows.append({"sample_id": sample_id, **resumed[sample_id]})
            continue
        row = extract_secondary_row(
            base_row,
            secondary_rows[sample_id],
            project_root,
            prefix=args.prefix,
            seed=17_003 + index,
        )
        rows.append(row)
        computed += 1
        if computed % args.checkpoint_every == 0:
            destination.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(destination, index=False)
            print(f"computed={computed} total_written={len(rows)}/{len(base)}")

    output = pd.DataFrame(rows)
    if len(output) != len(base) or output["sample_id"].duplicated().any():
        raise RuntimeError("Secondary feature output does not cover the base table once")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    feature_count = sum(column.startswith(feature_prefix) for column in output)
    print(
        f"samples={len(output)} newly_computed={computed} "
        f"secondary_features={feature_count} output={destination}"
    )


if __name__ == "__main__":
    main()
