from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd


def project_relative(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def diode_row(
    image_path: Path,
    project_root: Path,
    split: str,
    domain: str,
) -> dict[str, str]:
    depth_path = image_path.with_name(f"{image_path.stem}_depth.npy")
    mask_path = image_path.with_name(f"{image_path.stem}_depth_mask.npy")
    if not depth_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(f"Missing DIODE target for {image_path}")
    return {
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


def prepare_diode_detector_rows(
    project_root: Path,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    existing = pd.read_csv(project_root / "data/processed/diode_manifest.csv")
    train_rows: list[dict[str, str]] = []
    validation_rows: list[dict[str, str]] = []
    rng = random.Random(seed)

    for domain in ("indoors", "outdoor"):
        development_groups = sorted(
            existing[(existing["split"] == "dev") & (existing["domain"] == domain)][
                "group_id"
            ].unique()
        )
        test_groups = set(
            existing[(existing["split"] == "test") & (existing["domain"] == domain)][
                "group_id"
            ].unique()
        )
        if len(development_groups) != 2:
            raise RuntimeError(
                f"Expected exactly two DIODE development scans for {domain}, "
                f"found {len(development_groups)}"
            )
        if set(development_groups) & test_groups:
            raise RuntimeError("DIODE detector training scans overlap the held-out test scans")

        rng.shuffle(development_groups)
        assignments = {
            "detector_train": development_groups[0],
            "detector_validation": development_groups[1],
        }
        for split, group in assignments.items():
            images = sorted((project_root / group).glob("*.png"))
            rows = [diode_row(path, project_root, split, domain) for path in images]
            if split == "detector_train":
                train_rows.extend(rows)
            else:
                validation_rows.extend(rows)

    return train_rows, validation_rows


def cleargrasp_row(
    image_path: Path,
    project_root: Path,
    split: str,
    chunk_id: int,
) -> dict[str, str]:
    prefix = image_path.name.removesuffix("-transparent-rgb-img.jpg")
    depth_path = image_path.with_name(f"{prefix}-opaque-depth-img.exr")
    sensor_depth_path = image_path.with_name(f"{prefix}-transparent-depth-img.exr")
    mask_path = image_path.with_name(f"{prefix}-mask.png")
    if not all(path.is_file() for path in (depth_path, sensor_depth_path, mask_path)):
        raise FileNotFoundError(f"Missing ClearGrasp target for {image_path}")
    return {
        "sample_id": f"d435_val_{prefix}",
        "dataset": "cleargrasp",
        "split": split,
        "domain": "d435",
        "condition": "transparent",
        "image_path": project_relative(image_path, project_root),
        "depth_path": project_relative(depth_path, project_root),
        "sensor_depth_path": project_relative(sensor_depth_path, project_root),
        "mask_path": project_relative(mask_path, project_root),
        "group_id": f"real-val/d435/chunk-{chunk_id:02d}",
    }


def prepare_cleargrasp_detector_rows(
    project_root: Path,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    image_root = project_root / "data/raw/cleargrasp/real-val/d435"
    images = sorted(image_root.glob("*-transparent-rgb-img.jpg"))
    if len(images) < 100:
        raise RuntimeError(f"Expected at least 100 ClearGrasp real-val images, found {len(images)}")

    chunks: dict[int, list[Path]] = {}
    for image_path in images:
        frame_id = int(image_path.name.split("-", maxsplit=1)[0])
        chunks.setdefault(frame_id // 10, []).append(image_path)

    chunk_ids = sorted(chunks)
    random.Random(seed + 1).shuffle(chunk_ids)
    validation_count = max(1, round(len(chunk_ids) * 0.3))
    validation_chunks = set(chunk_ids[:validation_count])

    train_rows: list[dict[str, str]] = []
    validation_rows: list[dict[str, str]] = []
    for chunk_id, chunk_images in sorted(chunks.items()):
        split = "detector_validation" if chunk_id in validation_chunks else "detector_train"
        rows = [
            cleargrasp_row(path, project_root, split, chunk_id) for path in chunk_images
        ]
        if split == "detector_train":
            train_rows.extend(rows)
        else:
            validation_rows.extend(rows)
    return train_rows, validation_rows


def prepare_synthetic_scene_rows(
    project_root: Path,
    seed: int,
    per_object: int = 40,
) -> list[dict[str, str]]:
    root = project_root / "data/raw/cleargrasp/synthetic-val"
    rng = random.Random(seed + 2)
    rows: list[dict[str, str]] = []
    for object_directory in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted((object_directory / "rgb-imgs").glob("*-rgb.jpg"))
        rng.shuffle(images)
        if len(images) < per_object:
            raise RuntimeError(f"Not enough synthetic images in {object_directory}")
        for image_path in sorted(images[:per_object]):
            prefix = image_path.name.removesuffix("-rgb.jpg")
            depth_path = (
                object_directory
                / "depth-imgs-rectified"
                / f"{prefix}-depth-rectified.exr"
            )
            mask_path = (
                object_directory
                / "segmentation-masks"
                / f"{prefix}-segmentation-mask.png"
            )
            if not depth_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(f"Missing synthetic target for {image_path}")
            rows.append(
                {
                    "sample_id": f"synthetic_{object_directory.name}_{image_path.stem}",
                    "dataset": "cleargrasp",
                    "split": "detector_scene_train",
                    "domain": "synthetic",
                    "condition": "transparent",
                    "image_path": project_relative(image_path, project_root),
                    "depth_path": project_relative(depth_path, project_root),
                    "mask_path": project_relative(mask_path, project_root),
                    "group_id": f"synthetic-val/{object_directory.name}",
                }
            )
    return rows


def cleargrasp_test_row(
    image_path: Path,
    project_root: Path,
    split: str,
    domain: str,
) -> dict[str, str]:
    prefix = image_path.name.removesuffix("-transparent-rgb-img.jpg")
    depth_path = image_path.with_name(f"{prefix}-opaque-depth-img.exr")
    sensor_depth_path = image_path.with_name(f"{prefix}-transparent-depth-img.exr")
    mask_path = image_path.with_name(f"{prefix}-mask.png")
    if not all(path.is_file() for path in (depth_path, sensor_depth_path, mask_path)):
        raise FileNotFoundError(f"Missing ClearGrasp target for {image_path}")
    return {
        "sample_id": f"{domain}_{prefix}",
        "dataset": "cleargrasp",
        "split": split,
        "domain": domain,
        "condition": "transparent",
        "image_path": project_relative(image_path, project_root),
        "depth_path": project_relative(depth_path, project_root),
        "sensor_depth_path": project_relative(sensor_depth_path, project_root),
        "mask_path": project_relative(mask_path, project_root),
        "group_id": f"real-test/{domain}",
    }


def prepare_audit_rows(
    project_root: Path,
    seed: int,
    diode_per_scan: int = 10,
) -> list[dict[str, str]]:
    existing_diode = pd.read_csv(project_root / "data/processed/diode_manifest.csv")
    used_diode_paths = set(existing_diode["image_path"])
    diode_rows: list[dict[str, str]] = []
    test_groups = existing_diode[existing_diode["split"] == "test"]
    for group_index, (group, group_rows) in enumerate(
        test_groups.groupby("group_id", sort=True)
    ):
        domain = str(group_rows["domain"].iloc[0])
        candidates = [
            path
            for path in sorted((project_root / group).glob("*.png"))
            if project_relative(path, project_root) not in used_diode_paths
        ]
        if len(candidates) < diode_per_scan:
            raise RuntimeError(f"Not enough unused DIODE images in {group}")
        rng = random.Random(seed + 100 + group_index)
        for image_path in sorted(rng.sample(candidates, diode_per_scan)):
            diode_rows.append(
                diode_row(image_path, project_root, "detector_audit", domain)
            )

    existing_cleargrasp = pd.read_csv(
        project_root / "data/processed/cleargrasp_manifest.csv"
    )
    used_cleargrasp_paths = set(existing_cleargrasp["image_path"])
    cleargrasp_rows: list[dict[str, str]] = []
    for domain in ("d415", "d435"):
        image_root = project_root / f"data/raw/cleargrasp/real-test/{domain}"
        candidates = [
            path
            for path in sorted(image_root.glob("*-transparent-rgb-img.jpg"))
            if project_relative(path, project_root) not in used_cleargrasp_paths
        ]
        cleargrasp_rows.extend(
            cleargrasp_test_row(path, project_root, "detector_audit", domain)
            for path in candidates
        )

    return diode_rows + cleargrasp_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare failure-detector training data.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    diode_train, diode_validation = prepare_diode_detector_rows(project_root, args.seed)
    clear_train, clear_validation = prepare_cleargrasp_detector_rows(project_root, args.seed)
    synthetic_scene_rows = prepare_synthetic_scene_rows(project_root, args.seed)
    audit_rows = prepare_audit_rows(project_root, args.seed)

    outputs = {
        "detector_train_manifest.csv": diode_train + clear_train,
        "detector_validation_manifest.csv": diode_validation + clear_validation,
    }
    diode_test = pd.read_csv(project_root / "data/processed/diode_manifest.csv")
    diode_test = diode_test[diode_test["split"] == "test"]
    cleargrasp_test = pd.read_csv(project_root / "data/processed/cleargrasp_manifest.csv")
    outputs["detector_test_manifest.csv"] = pd.concat(
        [diode_test, cleargrasp_test], ignore_index=True
    ).to_dict("records")
    outputs["detector_scene_train_manifest.csv"] = (
        diode_train + clear_train + synthetic_scene_rows
    )
    outputs["detector_synthetic_manifest.csv"] = synthetic_scene_rows
    outputs["detector_audit_manifest.csv"] = audit_rows

    audit_paths = {row["image_path"] for row in audit_rows}
    development_paths = {
        row["image_path"]
        for filename, rows in outputs.items()
        if filename != "detector_audit_manifest.csv"
        for row in rows
    }
    overlap = sorted(audit_paths & development_paths)
    if overlap:
        raise RuntimeError(f"Audit images overlap development data: {overlap[:3]}")

    output_root = project_root / "data/processed"
    output_root.mkdir(parents=True, exist_ok=True)
    for filename, rows in outputs.items():
        frame = pd.DataFrame(rows).sort_values(["dataset", "domain", "group_id", "sample_id"])
        frame.to_csv(output_root / filename, index=False)
        print(f"{filename}: {len(frame)} samples")
        print(frame.groupby(["dataset", "domain"]).size().to_string())


if __name__ == "__main__":
    main()
