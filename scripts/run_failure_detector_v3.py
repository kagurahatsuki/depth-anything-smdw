from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from depth_assignment.detector_calibration import CalibratedFailureDetector
from depth_assignment.detector_features import extract_compact_detector_features
from depth_assignment.dual_detector import combine_routed_detector_scores
from depth_assignment.improvements import gamma_correct
from depth_assignment.io import colorize_depth, list_images, load_rgb, save_prediction
from depth_assignment.model import DepthAnythingRunner
from depth_assignment.operating_profiles import (
    apply_operating_profile,
    load_operating_profile,
)
from depth_assignment.v5_detector import V5FailureDetector

DEFAULT_MODEL = "LiheYoung/depth-anything-small-hf"
DEFAULT_REVISION = "25216a913fa218ccb7d58cce818d52b728b6c1f6"


def parse_args(
    default_profile_config: Path | None = None,
    default_operating_profile: str = "high_recall",
    default_output: Path = Path("outputs/failure_detector_v3"),
    detector_version: str = "V3",
    default_v5_config: Path | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Run Depth Anything with the calibrated {detector_version} "
            "failure detector."
        )
    )
    parser.add_argument("input", type=Path, help="An image or directory of images.")
    parser.add_argument(
        "--output", type=Path, default=default_output
    )
    parser.add_argument(
        "--instability-model",
        type=Path,
        default=Path("models/failure_detector_v3_instability_final.json"),
    )
    parser.add_argument(
        "--scene-model",
        type=Path,
        default=Path("models/failure_detector_v3_transparent_scene_final.json"),
    )
    parser.add_argument(
        "--transparent-error-model",
        type=Path,
        default=Path("models/failure_detector_v3_transparent_error_final.json"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--profile-config", type=Path, default=default_profile_config)
    parser.add_argument("--v5-config", type=Path, default=default_v5_config)
    parser.add_argument("--operating-profile", default=default_operating_profile)
    parser.add_argument(
        "--artifact-mode",
        choices=["full", "arrays", "none"],
        default="full",
        help="Save visualizations, NumPy arrays only, or scores only.",
    )
    return parser.parse_args()


def scene_feature_frame(embedding: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                f"feature_scene_{index:03d}": float(value)
                for index, value in enumerate(embedding)
            }
        ]
    )


def detector_reason(
    instability_flagged: bool,
    transparent_scene: bool,
    transparent_error: bool,
) -> str:
    reasons = []
    if instability_flagged:
        reasons.append("gamma_instability")
    if transparent_scene and transparent_error:
        reasons.append("transparent_scene_error")
    return "+".join(reasons) if reasons else "none"


def relative_output_path(input_path: Path, image_path: Path) -> Path:
    if input_path.is_file():
        return Path(image_path.name)
    return image_path.resolve().relative_to(input_path.resolve())


def main(
    default_profile_config: Path | None = None,
    default_operating_profile: str = "high_recall",
    default_output: Path = Path("outputs/failure_detector_v3"),
    detector_version: str = "V3",
    default_v5_config: Path | None = None,
) -> int:
    args = parse_args(
        default_profile_config,
        default_operating_profile,
        default_output,
        detector_version,
        default_v5_config,
    )
    if args.profile_config is not None and args.v5_config is not None:
        raise ValueError("--profile-config and --v5-config are mutually exclusive")
    v5_detector = (
        V5FailureDetector.load(args.v5_config)
        if args.v5_config is not None
        else None
    )
    if v5_detector is None:
        instability = CalibratedFailureDetector.load(args.instability_model)
        scene = CalibratedFailureDetector.load(args.scene_model)
        transparent_error = CalibratedFailureDetector.load(
            args.transparent_error_model
        )
        if args.profile_config is not None:
            thresholds = load_operating_profile(
                args.profile_config, args.operating_profile
            )
            instability, scene, transparent_error = apply_operating_profile(
                instability, scene, transparent_error, thresholds
            )
        elif args.operating_profile != "high_recall":
            raise ValueError(
                "--profile-config is required for non-default operating profiles"
            )
    runner = DepthAnythingRunner(
        DEFAULT_MODEL,
        DEFAULT_REVISION,
        args.cache_dir,
        device=args.device,
        use_fp16=not args.no_fp16,
        local_files_only=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    image_paths = list_images(args.input)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least 1")
        image_paths = image_paths[: args.limit]

    rows: list[dict[str, object]] = []
    for index, image_path in enumerate(image_paths):
        started = time.perf_counter()
        try:
            image = load_rgb(image_path)
            baseline = runner.predict_with_embedding(
                image,
                include_token_features=v5_detector is not None,
            )
            gamma_image = Image.fromarray(
                gamma_correct(np.asarray(image), gamma=0.85)
            )
            gamma_prediction = runner.predict(gamma_image)

            feature_started = time.perf_counter()
            features, risk_map = extract_compact_detector_features(
                baseline.relative_depth,
                {"gamma": gamma_prediction.relative_depth},
                seed=args.seed + index * 10,
            )
            feature_seconds = time.perf_counter() - feature_started
            feature_frame = pd.DataFrame([features])
            scene_frame = scene_feature_frame(baseline.scene_embedding)
            if v5_detector is not None:
                if baseline.token_features is None:
                    raise RuntimeError("V5 token features were not produced")
                v5_scores = v5_detector.predict(
                    feature_frame,
                    scene_frame,
                    pd.DataFrame([baseline.token_features]),
                )
                gamma_probability = v5_scores.gamma
                instability_probability = v5_scores.instability
                indoor_scene_probability = v5_scores.indoor_scene
                transparent_scene_probability = v5_scores.transparent_scene
                transparent_error_probability = v5_scores.transparent_error
                failure_probability = v5_scores.failure
                reason = v5_scores.reason
            else:
                instability_probability = float(
                    instability.predict_proba(feature_frame)[0]
                )
                gamma_probability = instability_probability
                indoor_scene_probability = float("nan")
                transparent_scene_probability = float(
                    scene.predict_proba(scene_frame)[0]
                )
                transparent_error_probability = float(
                    transparent_error.predict_proba(scene_frame)[0]
                )
                failure_probability = float(
                    combine_routed_detector_scores(
                        np.array([instability_probability]),
                        instability.threshold,
                        np.array([transparent_scene_probability]),
                        scene.threshold,
                        np.array([transparent_error_probability]),
                        transparent_error.threshold,
                    )[0]
                )
                instability_flagged = (
                    instability_probability >= instability.threshold
                )
                transparent_scene_flagged = (
                    transparent_scene_probability >= scene.threshold
                )
                transparent_error_flagged = (
                    transparent_error_probability >= transparent_error.threshold
                )
                reason = detector_reason(
                    instability_flagged,
                    transparent_scene_flagged,
                    transparent_error_flagged,
                )
            compute_seconds = time.perf_counter() - started

            relative_path = relative_output_path(args.input, image_path)
            artifact_stem = args.output / relative_path.with_suffix("")
            artifact_stem.parent.mkdir(parents=True, exist_ok=True)
            paths: dict[str, str] = {}
            risk_raw_path: Path | None = None
            risk_color_path: Path | None = None
            if args.artifact_mode == "full":
                paths = save_prediction(
                    args.output,
                    relative_path,
                    image,
                    baseline.relative_depth,
                )
                risk_raw_path = artifact_stem.with_name(
                    f"{artifact_stem.name}_risk.npy"
                )
                risk_color_path = artifact_stem.with_name(
                    f"{artifact_stem.name}_risk.png"
                )
                np.save(risk_raw_path, risk_map)
                Image.fromarray(colorize_depth(risk_map)).save(risk_color_path)
            elif args.artifact_mode == "arrays":
                depth_path = artifact_stem.with_name(
                    f"{artifact_stem.name}_depth.npy"
                )
                risk_raw_path = artifact_stem.with_name(
                    f"{artifact_stem.name}_risk.npy"
                )
                np.save(depth_path, baseline.relative_depth)
                np.save(risk_raw_path, risk_map)
                paths["raw_path"] = depth_path.as_posix()

            rows.append(
                {
                    "image_path": image_path.as_posix(),
                    "status": "ok",
                    "operating_profile": args.operating_profile,
                    "failure_probability": failure_probability,
                    "flagged": failure_probability >= 0.5,
                    "reason": reason,
                    "gamma_probability": gamma_probability,
                    "instability_probability": instability_probability,
                    "indoor_scene_probability": indoor_scene_probability,
                    "transparent_scene_probability": transparent_scene_probability,
                    "transparent_error_probability": transparent_error_probability,
                    "depth_path": paths.get("raw_path", ""),
                    "depth_color_path": paths.get("color_path", ""),
                    "comparison_path": paths.get("comparison_path", ""),
                    "risk_map_path": (
                        risk_raw_path.as_posix() if risk_raw_path else ""
                    ),
                    "risk_color_path": (
                        risk_color_path.as_posix() if risk_color_path else ""
                    ),
                    "baseline_embedding_seconds": baseline.elapsed_seconds,
                    "gamma_seconds": gamma_prediction.elapsed_seconds,
                    "feature_seconds": feature_seconds,
                    "compute_seconds": compute_seconds,
                    "total_seconds": time.perf_counter() - started,
                    "peak_vram_mb": max(
                        baseline.peak_vram_mb, gamma_prediction.peak_vram_mb
                    ),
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
    failures = int((output["status"] != "ok").sum())
    successful = output[output["status"] == "ok"]
    summary = {
        "images": int(len(output)),
        "operating_profile": args.operating_profile,
        "processing_failures": failures,
        "failures": failures,
        "flagged": int(successful["flagged"].sum()) if len(successful) else 0,
        "mean_total_seconds": (
            float(successful["total_seconds"].mean()) if len(successful) else None
        ),
        "mean_compute_seconds": (
            float(successful["compute_seconds"].mean()) if len(successful) else None
        ),
        "max_peak_vram_mb": (
            float(successful["peak_vram_mb"].max()) if len(successful) else None
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
