from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache/matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from depth_assignment.datasets import load_ground_truth
from depth_assignment.metrics import affine_align, resize_prediction

PROJECT_ROOT = Path.cwd()
FIGURE_ROOT = PROJECT_ROOT / "report/figures"
TABLE_ROOT = PROJECT_ROOT / "report/tables"


def image_limits(values: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    valid = values[mask & np.isfinite(values)]
    return tuple(float(value) for value in np.percentile(valid, [2, 98]))  # type: ignore[return-value]


def mask_crop(mask: np.ndarray, padding: int = 48) -> tuple[slice, slice]:
    y_coordinates, x_coordinates = np.where(mask)
    y_start = max(0, int(y_coordinates.min()) - padding)
    y_stop = min(mask.shape[0], int(y_coordinates.max()) + padding + 1)
    x_start = max(0, int(x_coordinates.min()) - padding)
    x_stop = min(mask.shape[1], int(x_coordinates.max()) + padding + 1)
    return slice(y_start, y_stop), slice(x_start, x_stop)


def render_failure_rows(
    frame: pd.DataFrame,
    output_path: Path,
    title: str,
    *,
    zoom_to_mask: bool = False,
) -> None:
    selected = frame.nsmallest(2, "spearman")
    figure, axes = plt.subplots(len(selected), 4, figsize=(11.5, 5.4), constrained_layout=True)
    if len(selected) == 1:
        axes = np.asarray([axes])

    for row_axes, (_, row) in zip(axes, selected.iterrows(), strict=True):
        rgb = np.asarray(Image.open(PROJECT_ROOT / row["image_path"]).convert("RGB"))
        ground_truth, mask = load_ground_truth(row, PROJECT_ROOT)
        prediction = np.load(PROJECT_ROOT / row["raw_path"])
        prediction = resize_prediction(prediction, ground_truth.shape)
        inverse_depth = np.zeros_like(ground_truth)
        inverse_depth[mask] = 1.0 / ground_truth[mask]
        alignment = affine_align(prediction, inverse_depth, mask)
        error = np.zeros_like(ground_truth)
        error[mask] = np.abs(alignment.aligned[mask] - inverse_depth[mask])

        crop = mask_crop(mask) if zoom_to_mask else np.s_[:, :]
        display_mask = mask[crop]
        display_inverse_depth = inverse_depth[crop]
        display_prediction = prediction[crop]
        display_error = error[crop]

        row_axes[0].imshow(rgb)
        if zoom_to_mask:
            row_axes[0].contour(
                mask.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=0.8
            )
        rgb_label = "RGB + transparent mask" if zoom_to_mask else "RGB"
        row_axes[0].set_title(f"{rgb_label}\n{row['sample_id']}", fontsize=8)
        gt_limits = image_limits(inverse_depth, mask)
        row_axes[1].imshow(
            np.ma.masked_where(~display_mask, display_inverse_depth),
            cmap="inferno",
            vmin=gt_limits[0],
            vmax=gt_limits[1],
        )
        crop_label = " (crop)" if zoom_to_mask else ""
        row_axes[1].set_title(f"GT inverse depth{crop_label}", fontsize=8)
        pred_limits = image_limits(prediction, mask)
        row_axes[2].imshow(
            display_prediction,
            cmap="inferno",
            vmin=pred_limits[0],
            vmax=pred_limits[1],
        )
        row_axes[2].set_title(
            f"Prediction{crop_label}\n$\\rho$={row['spearman']:.2f}, ord={row['ordinal_accuracy']:.2f}",
            fontsize=8,
        )
        error_limit = float(np.percentile(error[mask], 95))
        row_axes[3].imshow(
            np.ma.masked_where(~display_mask, display_error),
            cmap="magma",
            vmin=0,
            vmax=error_limit,
        )
        row_axes[3].set_title(f"Aligned error{crop_label}", fontsize=8)
        for axis in row_axes:
            axis.axis("off")

    figure.suptitle(title, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def render_degradation_case(output_path: Path) -> None:
    consistency = pd.read_csv("results/baseline_degradation_consistency.csv")
    worst = consistency[consistency["split"] == "test"].nsmallest(1, "consistency_spearman").iloc[0]
    clean = pd.read_csv("outputs/baseline_diode/predictions.csv").set_index("sample_id").loc[worst["sample_id"]]
    degraded = pd.read_csv("outputs/baseline_degraded/predictions.csv")
    degraded = degraded[
        (degraded["sample_id"] == worst["sample_id"])
        & (degraded["condition"] == worst["condition"])
    ].iloc[0]

    clean_rgb = np.asarray(Image.open(clean["image_path"]).convert("RGB"))
    degraded_rgb = np.asarray(Image.open(degraded["image_path"]).convert("RGB"))
    clean_depth = np.load(clean["raw_path"])
    degraded_depth = resize_prediction(np.load(degraded["raw_path"]), clean_depth.shape)
    valid = np.isfinite(clean_depth) & np.isfinite(degraded_depth)
    alignment = affine_align(degraded_depth, clean_depth, valid)
    difference = np.abs(alignment.aligned - clean_depth)

    figure, axes = plt.subplots(1, 5, figsize=(13, 2.8), constrained_layout=True)
    axes[0].imshow(clean_rgb)
    axes[0].set_title("Clean RGB")
    axes[1].imshow(degraded_rgb)
    axes[1].set_title(str(worst["condition"]).replace("_", " "))
    depth_limits = image_limits(clean_depth, valid)
    axes[2].imshow(clean_depth, cmap="inferno", vmin=depth_limits[0], vmax=depth_limits[1])
    axes[2].set_title("Clean prediction")
    axes[3].imshow(degraded_depth, cmap="inferno", vmin=depth_limits[0], vmax=depth_limits[1])
    axes[3].set_title("Degraded prediction")
    axes[4].imshow(difference, cmap="magma", vmin=0, vmax=float(np.percentile(difference, 98)))
    axes[4].set_title(f"Aligned difference\n$\\rho$={worst['consistency_spearman']:.2f}")
    for axis in axes:
        axis.axis("off")
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def render_summary_bars(output_path: Path) -> pd.DataFrame:
    diode = pd.read_csv("results/baseline_diode_metrics.csv")
    cleargrasp = pd.read_csv("results/baseline_cleargrasp_metrics.csv")
    diode_test = diode[diode["split"] == "test"]
    groups = [
        ("DIODE indoor", diode_test[diode_test["domain"] == "indoors"]),
        ("DIODE outdoor", diode_test[diode_test["domain"] == "outdoor"]),
        ("ClearGrasp", cleargrasp),
    ]
    rows = [
        {
            "group": label,
            "samples": len(frame),
            "spearman": frame["spearman"].mean(),
            "ordinal_accuracy": frame["ordinal_accuracy"].mean(),
        }
        for label, frame in groups
    ]
    summary = pd.DataFrame(rows)

    figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), constrained_layout=True)
    colors = ["#2A9D8F", "#E9C46A", "#E76F51"]
    for axis, metric, title in zip(
        axes,
        ["spearman", "ordinal_accuracy"],
        ["Spearman rank correlation", "Ordinal accuracy"],
        strict=True,
    ):
        bars = axis.bar(summary["group"], summary[metric], color=colors)
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=15)
        axis.bar_label(bars, fmt="%.2f", padding=2)
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)
    return summary


def render_failure_detector(output_path: Path) -> None:
    samples = pd.read_csv("results/failure_detector_samples.csv")
    summary = json.loads(Path("results/failure_detector_summary.json").read_text(encoding="utf-8"))
    threshold = summary["risk_threshold"]
    panels = [
        ("DIODE test", samples[samples["evaluation_group"] == "diode_test"]),
        ("ClearGrasp test", samples[samples["evaluation_group"] == "cleargrasp_test"]),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), constrained_layout=True)
    for axis, (title, frame) in zip(axes, panels, strict=True):
        colors = np.where(frame["high_error"], "#D1495B", "#2A9D8F")
        axis.scatter(frame["risk_score"], frame["ordinal_accuracy"], c=colors, alpha=0.8)
        axis.axvline(threshold, color="#333333", linestyle="--", label="risk threshold")
        axis.axhline(0.8, color="#777777", linestyle=":", label="high-error boundary")
        axis.set_title(title)
        axis.set_xlabel("Self-consistency risk")
        axis.set_ylabel("Ordinal accuracy")
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=7)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def write_tables(summary: pd.DataFrame) -> None:
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_ROOT / "baseline_summary.csv", index=False)

    degraded = pd.read_csv("results/baseline_degraded_metrics.csv")
    degraded_test = degraded[degraded["split"] == "test"]
    degraded_summary = (
        degraded_test.groupby(["domain", "condition"])[
            ["spearman", "ordinal_accuracy", "aligned_inverse_nmae"]
        ]
        .mean()
        .reset_index()
    )
    degraded_summary.to_csv(TABLE_ROOT / "degradation_summary.csv", index=False)

    runtime_frames = [
        pd.read_csv("outputs/baseline_diode/predictions.csv"),
        pd.read_csv("outputs/baseline_cleargrasp/predictions.csv"),
        pd.read_csv("outputs/baseline_degraded/predictions.csv"),
    ]
    runtime = pd.concat(runtime_frames, ignore_index=True)
    payload = {
        "samples": int(len(runtime)),
        "failures": int((runtime["status"] != "ok").sum()),
        "mean_inference_seconds": float(runtime["elapsed_seconds"].mean()),
        "median_inference_seconds": float(runtime["elapsed_seconds"].median()),
        "mean_peak_vram_mb": float(runtime["peak_vram_mb"].mean()),
    }
    (TABLE_ROOT / "runtime_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    failure_detector = json.loads(
        Path("results/failure_detector_summary.json").read_text(encoding="utf-8")
    )
    (TABLE_ROOT / "failure_detector_summary.json").write_text(
        json.dumps(failure_detector, indent=2), encoding="utf-8"
    )

    baseline_low_light = pd.read_csv("results/baseline_degraded_metrics.csv")
    baseline_low_light = baseline_low_light[
        baseline_low_light["condition"].str.startswith("low_light")
    ]
    ablation_rows = []
    for split, frame in baseline_low_light.groupby("split"):
        ablation_rows.append(
            {
                "split": split,
                "variant": "baseline",
                "samples": len(frame),
                "spearman": frame["spearman"].mean(),
                "ordinal_accuracy": frame["ordinal_accuracy"].mean(),
            }
        )
    for path in sorted(Path("results").glob("improvement_*.csv")):
        frame = pd.read_csv(path)
        ablation_rows.append(
            {
                "split": frame["split"].iloc[0],
                "variant": frame["variant"].iloc[0],
                "samples": len(frame),
                "spearman": frame["spearman"].mean(),
                "ordinal_accuracy": frame["ordinal_accuracy"].mean(),
            }
        )
    pd.DataFrame(ablation_rows).sort_values(["split", "variant"]).to_csv(
        TABLE_ROOT / "improvement_summary.csv", index=False
    )

    diode = pd.read_csv("results/baseline_diode_metrics.csv")
    cleargrasp = pd.read_csv("results/baseline_cleargrasp_metrics.csv")
    failure_examples = pd.concat(
        [
            diode[diode["split"] == "test"].nsmallest(2, "spearman"),
            cleargrasp.nsmallest(2, "spearman"),
        ],
        ignore_index=True,
    )
    failure_examples[
        ["dataset", "sample_id", "domain", "condition", "spearman", "ordinal_accuracy"]
    ].to_csv(TABLE_ROOT / "failure_examples.csv", index=False)


def main() -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    diode = pd.read_csv("results/baseline_diode_metrics.csv")
    cleargrasp = pd.read_csv("results/baseline_cleargrasp_metrics.csv")
    render_failure_rows(
        diode[diode["split"] == "test"],
        FIGURE_ROOT / "failure_outdoor.png",
        "Worst DIODE test cases: thin structures and long-range outdoor geometry",
    )
    render_failure_rows(
        cleargrasp,
        FIGURE_ROOT / "failure_transparent.png",
        "Worst ClearGrasp cases: transparent objects are assigned background-like depth",
        zoom_to_mask=True,
    )
    render_degradation_case(FIGURE_ROOT / "degradation_case.png")
    summary = render_summary_bars(FIGURE_ROOT / "baseline_summary.png")
    render_failure_detector(FIGURE_ROOT / "failure_detector.png")
    write_tables(summary)
    print(f"Generated report assets in {FIGURE_ROOT} and {TABLE_ROOT}")


if __name__ == "__main__":
    main()
