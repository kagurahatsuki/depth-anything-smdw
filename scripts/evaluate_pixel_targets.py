from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

from depth_assignment.datasets import load_ground_truth
from depth_assignment.failure_detector import average_precision, roc_auc
from depth_assignment.grouped_validation import oracle_fpr_at_recall
from depth_assignment.pixel_error_head import ordinal_error_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate token-level ordinal-error supervision against image metrics."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("results/detector_v6_baseline_metrics.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v10_pixel_target_validation"),
    )
    parser.add_argument("--grid-height", type=int, default=37)
    parser.add_argument("--grid-width", type=int, default=49)
    parser.add_argument("--anchor-count", type=int, default=96)
    return parser.parse_args()


def stable_sample_seed(sample_id: str) -> int:
    return 20260716 ^ zlib.crc32(sample_id.encode("utf-8"))


def target_statistics(error_map: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    values = error_map[valid]
    top_count = max(1, int(np.ceil(values.size * 0.1)))
    return {
        "pixel_error_mean": float(values.mean()),
        "pixel_error_top10_mean": float(np.partition(values, -top_count)[-top_count:].mean()),
        "pixel_error_p90": float(np.percentile(values, 90)),
        "pixel_error_std": float(values.std()),
        "pixel_valid_tokens": int(values.size),
    }


def main() -> None:
    args = parse_args()
    metrics = pd.read_csv(args.metrics, low_memory=False)
    frame = metrics[(metrics["dataset"] == "diode") & (metrics["status"] == "ok")].copy()
    rows = []
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc="pixel targets"):
        prediction = np.load(Path(str(row["raw_path"]))).squeeze().astype(np.float32)
        depth, valid = load_ground_truth(row, Path("."))
        error_map, error_valid = ordinal_error_map(
            prediction,
            depth,
            valid,
            (args.grid_height, args.grid_width),
            anchor_count=args.anchor_count,
            seed=stable_sample_seed(str(row["sample_id"])),
        )
        rows.append(
            {
                "sample_id": row["sample_id"],
                "domain": row["domain"],
                "strict_group_id": row["strict_group_id"],
                "ordinal_accuracy": float(row["ordinal_accuracy"]),
                "high_error": bool(row["ordinal_accuracy"] < 0.8),
                **target_statistics(error_map, error_valid),
            }
        )
    samples = pd.DataFrame(rows)
    labels = samples["high_error"].to_numpy(dtype=bool)
    scores = samples["pixel_error_mean"].to_numpy(dtype=np.float64)
    expected_error = 1.0 - samples["ordinal_accuracy"].to_numpy(dtype=np.float64)
    summary = {
        "protocol": "target_sanity_check_no_learned_model",
        "samples": len(samples),
        "positive_samples": int(labels.sum()),
        "grid_shape": [args.grid_height, args.grid_width],
        "anchor_count": args.anchor_count,
        "mean_target_vs_ordinal_error_spearman": float(
            spearmanr(scores, expected_error).statistic
        ),
        "mean_target_vs_ordinal_error_mae": float(np.mean(np.abs(scores - expected_error))),
        "mean_target_failure_roc_auc": roc_auc(labels, scores),
        "mean_target_failure_average_precision": average_precision(labels, scores),
        "mean_target_oracle_fpr_at_recall_95": oracle_fpr_at_recall(labels, scores, 0.95),
        "warning": (
            "This validates the supervision target using ground truth. It is an upper-bound "
            "sanity check, not a deployable detector result."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.output_dir / "samples.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
