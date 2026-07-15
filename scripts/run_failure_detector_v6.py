from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from depth_assignment.detector_features import (
    disagreement_features,
    extract_detector_features,
)
from depth_assignment.improvements import gamma_correct
from depth_assignment.io import colorize_depth, list_images, load_rgb, save_prediction
from depth_assignment.model import DepthAnythingRunner
from depth_assignment.v6_detector import V6FailureDetector


def scene_feature_frame(embedding: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                f"feature_scene_{index:03d}": float(value)
                for index, value in enumerate(embedding)
            }
        ]
    )


def transformed_predictions(
    runner: DepthAnythingRunner,
    image: Image.Image,
) -> tuple[dict[str, np.ndarray], float, float]:
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    reduced = cv2.resize(
        rgb,
        (max(32, round(width * 0.65)), max(32, round(height * 0.65))),
        interpolation=cv2.INTER_AREA,
    )
    transformed = {
        "blur": Image.fromarray(cv2.GaussianBlur(rgb, (5, 5), sigmaX=0)),
        "flip": Image.fromarray(np.ascontiguousarray(rgb[:, ::-1])),
        "gamma": Image.fromarray(gamma_correct(rgb, 0.85)),
        "resample": Image.fromarray(
            cv2.resize(reduced, (width, height), interpolation=cv2.INTER_CUBIC)
        ),
    }
    names = sorted(transformed)
    batch = runner.predict_batch([transformed[name] for name in names])
    predictions = dict(zip(names, batch.relative_depths, strict=True))
    predictions["flip"] = np.ascontiguousarray(predictions["flip"][:, ::-1])
    return predictions, batch.elapsed_seconds, batch.peak_vram_mb


def relative_output_path(input_path: Path, image_path: Path) -> Path:
    if input_path.is_file():
        return Path(image_path.name)
    return image_path.resolve().relative_to(input_path.resolve())


def save_artifacts(
    output_root: Path,
    relative_path: Path,
    image: Image.Image,
    selected_depth: np.ndarray,
    v1_depth: np.ndarray,
    v2_depth: np.ndarray,
    risk_map: np.ndarray,
    artifact_mode: str,
) -> dict[str, str]:
    if artifact_mode == "none":
        return {}
    stem = output_root / relative_path.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    risk_path = stem.with_name(f"{stem.name}_risk.npy")
    v1_path = stem.with_name(f"{stem.name}_v1_depth.npy")
    v2_path = stem.with_name(f"{stem.name}_v2_depth.npy")
    np.save(risk_path, np.asarray(risk_map, dtype=np.float32))
    np.save(v1_path, np.asarray(v1_depth, dtype=np.float32))
    np.save(v2_path, np.asarray(v2_depth, dtype=np.float32))
    paths = {
        "risk_map_path": risk_path.as_posix(),
        "v1_depth_path": v1_path.as_posix(),
        "v2_depth_path": v2_path.as_posix(),
    }
    if artifact_mode == "arrays":
        selected_path = stem.with_name(f"{stem.name}_selected_depth.npy")
        np.save(selected_path, np.asarray(selected_depth, dtype=np.float32))
        paths["selected_depth_path"] = selected_path.as_posix()
        return paths

    paths.update(
        {
            f"selected_{key}": value
            for key, value in save_prediction(
                output_root,
                relative_path,
                image,
                selected_depth,
            ).items()
        }
    )
    risk_color_path = stem.with_name(f"{stem.name}_risk.png")
    Image.fromarray(colorize_depth(risk_map)).save(risk_color_path)
    paths["risk_color_path"] = risk_color_path.as_posix()
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the V6 cross-version Depth Anything failure detector."
    )
    parser.add_argument("input", type=Path, help="An image or directory of images.")
    parser.add_argument("--output", type=Path, default=Path("outputs/failure_detector_v6"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("models/failure_detector_v6.json"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--fallback-on-ordinary-failure",
        action="store_true",
        help="Use V2 depth when the ordinary-scene V1 detector fires.",
    )
    parser.add_argument(
        "--artifact-mode",
        choices=("full", "arrays", "none"),
        default="full",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector = V6FailureDetector.load(args.config)
    use_fp16 = not args.no_fp16
    v1_runner = DepthAnythingRunner(
        detector.v1_model_id,
        detector.v1_revision,
        args.cache_dir,
        device=args.device,
        use_fp16=use_fp16,
        local_files_only=True,
    )
    v2_runner = DepthAnythingRunner(
        detector.v2_model_id,
        detector.v2_revision,
        args.cache_dir,
        device=args.device,
        use_fp16=use_fp16,
        local_files_only=True,
    )
    image_paths = list_images(args.input)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least 1")
        image_paths = image_paths[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for index, image_path in enumerate(image_paths):
        started = time.perf_counter()
        try:
            image = load_rgb(image_path)
            v1 = v1_runner.predict_with_embedding(image)
            v2 = v2_runner.predict(image)
            scene_frame = scene_feature_frame(v1.scene_embedding)
            scene_probability = float(
                detector.transparent_scene.predict_proba(scene_frame)[0]
            )
            transparent = scene_probability >= detector.transparent_scene.threshold
            v2_values, v2_risk = disagreement_features(
                v1.relative_depth,
                v2.relative_depth,
                seed=args.seed + index * 10,
            )
            tta_seconds = 0.0
            tta_peak_vram = 0.0
            if transparent:
                decision = detector.decide(
                    scene_frame,
                    None,
                    fallback_on_ordinary_failure=args.fallback_on_ordinary_failure,
                )
                risk_map = v2_risk
            else:
                candidates, tta_seconds, tta_peak_vram = transformed_predictions(
                    v1_runner, image
                )
                features, tta_risk = extract_detector_features(
                    np.asarray(image),
                    v1.relative_depth,
                    candidates,
                    seed=args.seed + index * 10,
                )
                features.update(
                    {f"feature_v2_{name}": value for name, value in v2_values.items()}
                )
                decision = detector.decide(
                    scene_frame,
                    pd.DataFrame([features]),
                    fallback_on_ordinary_failure=args.fallback_on_ordinary_failure,
                )
                risk_map = np.maximum(tta_risk, v2_risk)

            selected_depth = (
                v2.relative_depth if decision.selected_model == "v2" else v1.relative_depth
            )
            relative_path = relative_output_path(args.input, image_path)
            paths = save_artifacts(
                args.output,
                relative_path,
                image,
                selected_depth,
                v1.relative_depth,
                v2.relative_depth,
                risk_map,
                args.artifact_mode,
            )
            rows.append(
                {
                    "image_path": image_path.as_posix(),
                    "status": "ok",
                    "transparent_scene_probability": (
                        decision.transparent_scene_probability
                    ),
                    "transparent_scene": decision.transparent_scene,
                    "ordinary_failure_probability": (
                        decision.ordinary_failure_probability
                    ),
                    "ordinary_failure": decision.ordinary_failure,
                    "selected_model": decision.selected_model,
                    "fallback_applied": decision.fallback_applied,
                    "reason": decision.reason,
                    "v1_seconds": v1.elapsed_seconds,
                    "v2_seconds": v2.elapsed_seconds,
                    "tta_seconds": tta_seconds,
                    "total_seconds": time.perf_counter() - started,
                    "peak_vram_mb": max(
                        v1.peak_vram_mb,
                        v2.peak_vram_mb,
                        tta_peak_vram,
                    ),
                    **paths,
                }
            )
        except Exception as error:
            rows.append(
                {
                    "image_path": image_path.as_posix(),
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "total_seconds": time.perf_counter() - started,
                }
            )

    output = pd.DataFrame(rows)
    output.to_csv(args.output / "detections.csv", index=False)
    successful = output[output["status"] == "ok"]
    failures = len(output) - len(successful)
    summary = {
        "images": len(output),
        "processing_failures": failures,
        "transparent_v2_routes": int(successful["transparent_scene"].sum()),
        "ordinary_images": int((~successful["transparent_scene"]).sum()),
        "ordinary_failures_flagged": int(
            successful["ordinary_failure"].eq(True).sum()
        ),
        "v2_outputs": int((successful["selected_model"] == "v2").sum()),
        "mean_total_seconds": (
            float(successful["total_seconds"].mean()) if len(successful) else None
        ),
        "max_peak_vram_mb": (
            float(successful["peak_vram_mb"].max()) if len(successful) else None
        ),
        "fallback_on_ordinary_failure": args.fallback_on_ordinary_failure,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
