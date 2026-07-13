from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd


def project_relative(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def sample_round_robin(groups: list[list[Path]], count: int, rng: random.Random) -> list[Path]:
    pools = [list(group) for group in groups]
    for pool in pools:
        rng.shuffle(pool)
    selected: list[Path] = []
    while len(selected) < count and any(pools):
        for pool in pools:
            if pool and len(selected) < count:
                selected.append(pool.pop())
    if len(selected) != count:
        raise RuntimeError(f"Requested {count} samples but found only {len(selected)}")
    return selected


def prepare_diode(
    diode_root: Path,
    output_path: Path,
    project_root: Path,
    seed: int,
    dev_per_domain: int = 6,
    test_per_domain: int = 24,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for domain in ("indoors", "outdoor"):
        by_scan: dict[Path, list[Path]] = defaultdict(list)
        for image_path in sorted((diode_root / domain).rglob("*.png")):
            by_scan[image_path.parent].append(image_path)

        scans = sorted(by_scan)
        rng.shuffle(scans)
        dev_scan_count = max(1, round(len(scans) * 0.2))
        dev_groups = [by_scan[scan] for scan in scans[:dev_scan_count]]
        test_groups = [by_scan[scan] for scan in scans[dev_scan_count:]]
        selections = {
            "dev": sample_round_robin(dev_groups, dev_per_domain, rng),
            "test": sample_round_robin(test_groups, test_per_domain, rng),
        }

        for split, images in selections.items():
            for image_path in images:
                depth_path = image_path.with_name(f"{image_path.stem}_depth.npy")
                mask_path = image_path.with_name(f"{image_path.stem}_depth_mask.npy")
                if not depth_path.is_file() or not mask_path.is_file():
                    raise FileNotFoundError(f"Missing DIODE target for {image_path}")
                rows.append(
                    {
                        "sample_id": image_path.stem,
                        "dataset": "diode",
                        "split": split,
                        "domain": domain,
                        "condition": "clean",
                        "image_path": project_relative(image_path, project_root),
                        "depth_path": project_relative(depth_path, project_root),
                        "mask_path": project_relative(mask_path, project_root),
                        "group_id": project_relative(image_path.parent, project_root),
                    }
                )

    frame = pd.DataFrame(rows).sort_values(["split", "domain", "sample_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def prepare_cleargrasp(
    cleargrasp_root: Path,
    output_path: Path,
    project_root: Path,
    seed: int,
    per_camera: int = 12,
) -> pd.DataFrame:
    rng = random.Random(seed + 1)
    rows: list[dict[str, str]] = []
    for camera in ("d415", "d435"):
        image_paths = sorted(
            (cleargrasp_root / camera).glob("*-transparent-rgb-img.jpg")
        )
        rng.shuffle(image_paths)
        if len(image_paths) < per_camera:
            raise RuntimeError(f"Not enough ClearGrasp samples for camera {camera}")

        for image_path in sorted(image_paths[:per_camera]):
            prefix = image_path.name.removesuffix("-transparent-rgb-img.jpg")
            depth_path = image_path.with_name(f"{prefix}-opaque-depth-img.exr")
            sensor_depth_path = image_path.with_name(f"{prefix}-transparent-depth-img.exr")
            mask_path = image_path.with_name(f"{prefix}-mask.png")
            required = [depth_path, sensor_depth_path, mask_path]
            if not all(path.is_file() for path in required):
                raise FileNotFoundError(f"Missing ClearGrasp target for {image_path}")
            rows.append(
                {
                    "sample_id": f"{camera}_{prefix}",
                    "dataset": "cleargrasp",
                    "split": "test",
                    "domain": camera,
                    "condition": "transparent",
                    "image_path": project_relative(image_path, project_root),
                    "depth_path": project_relative(depth_path, project_root),
                    "sensor_depth_path": project_relative(sensor_depth_path, project_root),
                    "mask_path": project_relative(mask_path, project_root),
                    "group_id": camera,
                }
            )

    frame = pd.DataFrame(rows).sort_values(["domain", "sample_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic experiment manifests.")
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    diode = prepare_diode(
        project_root / "data/raw/diode/val",
        project_root / "data/processed/diode_manifest.csv",
        project_root,
        args.seed,
    )
    cleargrasp = prepare_cleargrasp(
        project_root / "data/raw/cleargrasp/real-test",
        project_root / "data/processed/cleargrasp_manifest.csv",
        project_root,
        args.seed,
    )
    print("DIODE samples:")
    print(diode.groupby(["split", "domain"]).size().to_string())
    print("ClearGrasp samples:")
    print(cleargrasp.groupby(["split", "domain"]).size().to_string())


if __name__ == "__main__":
    main()

