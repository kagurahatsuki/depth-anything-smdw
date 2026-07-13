from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from depth_assignment.metrics import prediction_consistency


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare degraded predictions with clean outputs.")
    parser.add_argument("clean_predictions", type=Path)
    parser.add_argument("candidate_predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clean = pd.read_csv(args.clean_predictions)
    clean = clean[clean["status"] == "ok"].set_index("sample_id")
    candidates = pd.read_csv(args.candidate_predictions)
    candidates = candidates[candidates["status"] == "ok"]

    rows: list[dict[str, object]] = []
    for index, row in candidates.iterrows():
        clean_row = clean.loc[row["sample_id"]]
        reference = np.load(clean_row["raw_path"])
        candidate = np.load(row["raw_path"])
        metrics = prediction_consistency(reference, candidate, seed=args.seed + int(index))
        rows.append({**row.to_dict(), **metrics})

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    summary = (
        output.groupby(["split", "domain", "condition"])[
            ["consistency_spearman", "consistency_nmae"]
        ]
        .agg(["mean", "median", "std"])
        .round(4)
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()

