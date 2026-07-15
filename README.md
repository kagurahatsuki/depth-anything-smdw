# Depth Anything Failure Analysis

This repository contains a reproducible CVPR 2024 assignment project on
**Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data**. It runs
the pinned Depth Anything V1 Small checkpoint, tests controlled and natural
failure conditions, and adds a self-consistency failure warning mechanism.

## What Was Executed

- 60 deterministic DIODE samples: 12 development and 48 scan-disjoint test images.
- 24 ClearGrasp real test images: 12 each from the D415 and D435 cameras.
- 360 controlled DIODE degradations: two levels each of low light, Gaussian noise,
  and Gaussian blur.
- 444 baseline inferences, all completed without runtime failure.
- Six low-light preprocessing ablations on the development split.
- A failure detector evaluated on DIODE test and ClearGrasp test data.

The full local evidence is stored in `results/`. Compact, trackable summaries are in
`report/tables/`, while report-ready plots are in `report/figures/`. Raw datasets,
cached foundation-model weights, per-sample results, and generated predictions are
ignored by Git because they can be regenerated. The small calibrated detector models
and selected audit summaries are tracked.

## Environment

The executed environment was Windows 10, Python 3.12.13, PyTorch 2.7.0+cu128,
CUDA 12.8, and an NVIDIA GeForce RTX 3070 Laptop GPU with 8 GB VRAM. FP16 inference
was used. The project is locked to the exact Hugging Face model revision
`25216a913fa218ccb7d58cce818d52b728b6c1f6`.

An 8 GB NVIDIA GPU is sufficient for this configuration. CPU inference is supported
but will be slower. Keep at least 15 GB of free disk space for archives, extracted
datasets, the model cache, intermediate predictions, and the Python environment.

## Setup

Install [uv](https://docs.astral.sh/uv/) and run from this directory:

```powershell
uv sync --dev
uv run python scripts/cache_model.py
uv run python scripts/download_datasets.py --extract
uv run python scripts/prepare_manifests.py
uv run python scripts/make_degradations.py
```

The dataset downloader verifies the official DIODE MD5 checksum and archive sizes.
Dataset URLs and expected sizes are fixed in `scripts/download_datasets.py`.

## Baseline And Evaluation

```powershell
uv run python scripts/run_manifest.py data/processed/diode_manifest.csv --output outputs/baseline_diode
uv run python scripts/run_manifest.py data/processed/cleargrasp_manifest.csv --output outputs/baseline_cleargrasp
uv run python scripts/run_manifest.py data/processed/degradation_manifest.csv --output outputs/baseline_degraded

uv run python scripts/evaluate_manifest.py outputs/baseline_diode/predictions.csv --output results/baseline_diode_metrics.csv
uv run python scripts/evaluate_manifest.py outputs/baseline_cleargrasp/predictions.csv --output results/baseline_cleargrasp_metrics.csv
uv run python scripts/evaluate_manifest.py outputs/baseline_degraded/predictions.csv --output results/baseline_degraded_metrics.csv
uv run python scripts/evaluate_consistency.py outputs/baseline_diode/predictions.csv outputs/baseline_degraded/predictions.csv --output results/baseline_degradation_consistency.csv
```

The primary metrics are Spearman rank correlation and ordinal pixel-pair accuracy.
Both are appropriate for relative depth, whose scale and shift are ambiguous. The
aligned error metrics are secondary diagnostics.

## Improvement Experiments

Run all six preprocessing ablations on development data:

```powershell
uv run python scripts/run_improvement_ablation.py --split dev
```

The development-selected `gamma_055` candidate can be run on test data with:

```powershell
uv run python scripts/run_improvement_ablation.py --split test --variant gamma_055
```

Run the self-consistency detector and evaluate its development-calibrated threshold:

```powershell
uv run python scripts/run_failure_detector.py data/processed/diode_manifest.csv outputs/baseline_diode/predictions.csv --output results/failure_detector_diode_scores.csv --map-output outputs/failure_detector_maps
uv run python scripts/run_failure_detector.py data/processed/cleargrasp_manifest.csv outputs/baseline_cleargrasp/predictions.csv --output results/failure_detector_cleargrasp_scores.csv --map-output outputs/failure_detector_maps
uv run python scripts/evaluate_failure_detector.py --diode-scores results/failure_detector_diode_scores.csv --diode-metrics results/baseline_diode_metrics.csv --cleargrasp-scores results/failure_detector_cleargrasp_scores.csv --cleargrasp-metrics results/baseline_cleargrasp_metrics.csv --summary results/failure_detector_summary.json --samples results/failure_detector_samples.csv
```

## V4 Detector Runtime

The current runtime shares the V3 model weights across three calibrated operating
profiles. `balanced` is the default and reduces false alarms while preserving most of
the high-recall behavior:

```powershell
uv run python scripts/run_failure_detector_v4.py path/to/image-or-directory
uv run python scripts/run_failure_detector_v4.py path/to/images --operating-profile high_recall
uv run python scripts/run_failure_detector_v4.py path/to/images --operating-profile low_false_positive --artifact-mode none
```

On the fixed 249-image audit set, `balanced` reduced false positives from 63 to 53,
with precision 0.535, recall 0.897, F1 0.670, and accuracy 0.759. The optional
`low_false_positive` profile reduced false positives to 13, but recall fell to 0.426.
The profile thresholds are reproducibly generated from validation and development
samples by `scripts/build_operating_profiles.py`.

## V5 Recall-Preserving Runtime

V5 combines gamma consistency with a strongly regularized scene-semantic score,
uses a local token-statistics model for transparent scenes, and permits a gamma
rescue only for high-confidence indoor scenes. The rescue threshold is constrained
to an 8% false-positive budget on known-good calibration samples.

```powershell
uv run python scripts/run_failure_detector_v5.py path/to/image-or-directory
uv run python scripts/run_failure_detector_v5.py path/to/images --artifact-mode none
uv run python scripts/evaluate_failure_detector_v5.py
```

On the fixed 249-image audit set, V5 detected 65 of 68 high-error samples and
produced 60 false positives: precision 0.520, recall 0.956, F1 0.674, and accuracy
0.747. Relative to V3 high recall, this is one additional detected failure and three
fewer false positives. The remaining weakness is DIODE indoor coverage, where only
one of three high-error audit samples was detected; the aggregate gain comes mainly
from DIODE outdoor and ClearGrasp samples.

## V6 Cross-Version Runtime

V6 adds output disagreement against the pinned Depth Anything V2 Small revision
`5426e4f0f36572d16453bbda7a8389317b1bef99` and evaluates detector variants with
nested, scan-disjoint group cross-validation. Transparent scenes are routed to V2;
ordinary scenes retain a V1 failure warning, with V2 fallback available explicitly.

```powershell
uv run python scripts/cache_model.py --model depth-anything/Depth-Anything-V2-Small-hf --revision 5426e4f0f36572d16453bbda7a8389317b1bef99
uv run python scripts/run_failure_detector_v6.py path/to/image-or-directory
uv run python scripts/run_failure_detector_v6.py path/to/images --artifact-mode none
uv run python scripts/run_failure_detector_v6.py path/to/images --fallback-on-ordinary-failure
```

On DIODE, the strict outer-fold estimate for `all_tta_v2` is 0.918 ROC AUC,
0.659 average precision, 95.8% recall, and 31.7% false-positive rate. On the complete
ClearGrasp development set, V2 reduces V1 high-error images from 178 to 52. These are
development results, not an independent final-test claim. Rebuild and audit with:

```powershell
uv run python scripts/train_failure_detector_v6.py
uv run python scripts/audit_v6_results.py
```

Generate report figures and verify the implementation:

```powershell
uv run python scripts/make_report_assets.py
uv run pytest
uv run ruff check .
```

## Main Findings

Depth Anything generalized well to ordinary DIODE images and remained stable under
most controlled photometric degradations. The two reproducible limitations were:

1. Transparent objects: ClearGrasp mean Spearman correlation fell to 0.423, with
   some samples producing a negative depth ordering.
2. Long-range outdoor geometry and thin structures: DIODE outdoor mean Spearman
   was 0.800 versus 0.926 indoors, with the worst cases containing branches, sky,
   and repeated distant structure.

Gamma correction did not provide a meaningful test-set depth improvement. The final
improvement is therefore a warning layer, not a claim of better depth maps. On DIODE
test data it achieved ROC AUC 0.726 and recalled 3 of 5 high-error cases. It did not
detect stable transparent-object errors, which is reported as a central limitation.

## Submission Drafts

- `report/report.pdf`: compiled 4--8 page report draft.
- `report/report.tex`: editable report source.
- `AI_USAGE_LOG.md`: generative-AI usage record.
- `report/requirements_checklist.md`: assignment coverage and remaining student actions.

The report contains personal-information and repository-URL placeholders. The student
must replace them, inspect the evidence, and rewrite the draft in their own words before
submission. The assignment explicitly disallows submitting AI-generated prose verbatim.
