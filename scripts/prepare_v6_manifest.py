from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def project_relative(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def diode_rows(project_root: Path) -> list[dict[str, str]]:
    rows = []
    root = project_root / "data/raw/diode/val"
    for domain in ("indoors", "outdoor"):
        for image_path in sorted((root / domain).glob("scene_*/scan_*/*.png")):
            depth_path = image_path.with_name(f"{image_path.stem}_depth.npy")
            mask_path = image_path.with_name(f"{image_path.stem}_depth_mask.npy")
            if not depth_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(f"Missing DIODE target for {image_path}")
            group_path = image_path.parent.relative_to(root).as_posix()
            rows.append(
                {
                    "sample_id": image_path.stem,
                    "dataset": "diode",
                    "split": "v6_development",
                    "domain": domain,
                    "condition": "clean",
                    "image_path": project_relative(image_path, project_root),
                    "depth_path": project_relative(depth_path, project_root),
                    "mask_path": project_relative(mask_path, project_root),
                    "group_id": f"diode/{group_path}",
                    "strict_group_id": f"diode/{group_path}",
                    "protocol_role": "development_cross_validation",
                }
            )
    return rows


def cleargrasp_rows(project_root: Path) -> list[dict[str, str]]:
    rows = []
    captures = (("real-val", "d435"), ("real-test", "d415"), ("real-test", "d435"))
    for capture, domain in captures:
        root = project_root / f"data/raw/cleargrasp/{capture}/{domain}"
        for image_path in sorted(root.glob("*-transparent-rgb-img.jpg")):
            prefix = image_path.name.removesuffix("-transparent-rgb-img.jpg")
            depth_path = image_path.with_name(f"{prefix}-opaque-depth-img.exr")
            sensor_depth_path = image_path.with_name(f"{prefix}-transparent-depth-img.exr")
            mask_path = image_path.with_name(f"{prefix}-mask.png")
            if not all(path.is_file() for path in (depth_path, sensor_depth_path, mask_path)):
                raise FileNotFoundError(f"Missing ClearGrasp target for {image_path}")
            sample_id = f"{domain}_val_{prefix}" if capture == "real-val" else f"{domain}_{prefix}"
            strict_group_id = f"cleargrasp/{capture}/{domain}"
            rows.append(
                {
                    "sample_id": sample_id,
                    "dataset": "cleargrasp",
                    "split": "v6_development",
                    "domain": domain,
                    "condition": "transparent",
                    "image_path": project_relative(image_path, project_root),
                    "depth_path": project_relative(depth_path, project_root),
                    "sensor_depth_path": project_relative(sensor_depth_path, project_root),
                    "mask_path": project_relative(mask_path, project_root),
                    "group_id": strict_group_id,
                    "strict_group_id": strict_group_id,
                    "protocol_role": "development_cross_validation",
                }
            )
    return rows


def build_manifest(project_root: Path) -> pd.DataFrame:
    frame = pd.DataFrame(diode_rows(project_root) + cleargrasp_rows(project_root))
    if frame.empty:
        raise RuntimeError("V6 manifest is empty")
    for column in ("sample_id", "image_path"):
        duplicated = frame.loc[frame[column].duplicated(keep=False), column].tolist()
        if duplicated:
            raise RuntimeError(f"Duplicate {column} values: {duplicated[:3]}")
    return frame.sort_values(["dataset", "strict_group_id", "sample_id"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the strict grouped V6 development manifest.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/detector_v6_manifest.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    frame = build_manifest(project_root)
    output = args.output if args.output.is_absolute() else project_root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"samples={len(frame)} groups={frame['strict_group_id'].nunique()} output={output}")
    print(frame.groupby(["dataset", "domain", "strict_group_id"]).size().to_string())


if __name__ == "__main__":
    main()
