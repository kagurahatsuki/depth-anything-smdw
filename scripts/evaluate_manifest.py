from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.datasets import load_ground_truth
from depth_assignment.metrics import evaluate_relative_depth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate relative-depth predictions.")
    parser.add_argument("predictions", type=Path, help="predictions.csv from run_manifest.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    predictions = pd.read_csv(args.predictions)
    predictions = predictions[predictions["status"] == "ok"]
    rows: list[dict[str, object]] = []
    for index, row in predictions.iterrows():
        ground_truth, mask = load_ground_truth(row, project_root)
        prediction = np.load(project_root / row["raw_path"])
        metrics = evaluate_relative_depth(
            prediction,
            ground_truth,
            mask,
            seed=args.seed + int(index),
        )
        rows.append({**row.to_dict(), **metrics})

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    group_columns = ["dataset", "split", "domain", "condition"]
    if "variant" in output.columns:
        group_columns.append("variant")
    summary = (
        output.groupby(group_columns)[
            ["spearman", "ordinal_accuracy", "aligned_inverse_nmae", "aligned_abs_rel"]
        ]
        .agg(["mean", "median", "std"])
        .round(4)
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
