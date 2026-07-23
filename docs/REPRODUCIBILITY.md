# Reproducibility Notes

## Scope

The repository tracks source code, compact detector artifacts, summary results, and
machine-readable integrity audits. It intentionally does not track:

- DIODE or ClearGrasp dataset files;
- Hugging Face foundation-model caches;
- generated depth maps and prediction arrays;
- large per-sample feature and metric CSV files;
- course submission documents.

A complete rerun therefore starts by regenerating those local artifacts.

## Environment

```powershell
uv sync --dev
uv run python scripts/cache_model.py
uv run python scripts/cache_model.py `
  --model depth-anything/Depth-Anything-V2-Small-hf `
  --revision 5426e4f0f36572d16453bbda7a8389317b1bef99
uv run python scripts/cache_model.py `
  --model Intel/dpt-hybrid-midas `
  --revision 11eaf7a1cf4bd70740697dbc216f98980c0aeb03
```

All model revisions are also recorded in the trained model metadata under `models/`.

## Data And Manifests

```powershell
uv run python scripts/download_datasets.py --extract
uv run python scripts/prepare_manifests.py
uv run python scripts/make_degradations.py
uv run python scripts/prepare_v6_manifest.py
```

The V6 manifest contains 1,057 unique samples across 23 strict groups. The directly
compared DIODE subset contains 771 samples across 20 groups.

## Feature Pipeline

The expensive feature pipeline is separated into restartable stages:

1. `cache_v6_predictions.py` caches pinned V1 and V2 predictions.
2. `prepare_detector_data.py` and `extract_failure_features_v2.py` build the
   transformation-disagreement features.
3. `add_v6_secondary_features.py` adds V2 and DPT cross-model disagreement.
4. `extract_scene_embeddings.py` creates the 768-dimensional scene representation.
5. `evaluate_failure_detector_v7.py` runs nested group evaluation.
6. `train_failure_detector_v8.py` fits the final deployable artifact.

Every script exposes its paths and restart controls through `--help`. The expected
final local inputs are:

```text
data/processed/detector_v6_manifest.csv
results/detector_v6_baseline_metrics.csv
results/detector_v7_dpt_features.csv
results/detector_v6_scene_embeddings.csv
```

These files are excluded from Git because together with prediction arrays they are
large and reproducible from the official data.

## Strict V8 Evaluation

```powershell
uv run python scripts/evaluate_failure_detector_v7.py `
  --features results/detector_v7_dpt_features.csv `
  --metrics results/detector_v6_baseline_metrics.csv `
  --scene-embeddings results/detector_v6_scene_embeddings.csv `
  --family scene_pca_extra_trees `
  --variant all_tta_v2_dpt_scene `
  --target-recall 0.95 `
  --threshold-strategy positive_quantile_interpolation `
  --output-dir results/v8_scene_pca_quantile

uv run python scripts/train_failure_detector_v8.py
uv run python scripts/audit_v8_results.py
```

The PCA reducer is fitted independently inside every training fold. Threshold
selection is also nested; the held-out group's labels are not used to fit its model,
PCA projection, score calibration, or threshold.

## Verification

Fast code verification:

```powershell
uv run pytest
uv run ruff check .
```

Full artifact verification, after regenerating the ignored local data:

```powershell
uv run python scripts/audit_v6_results.py
uv run python scripts/audit_v7_results.py
uv run python scripts/audit_v8_results.py
```

The tracked `results/v8_integrity_audit.json` records 18 passing checks, including
sample coverage, feature integrity, fold-fitted PCA, nested thresholding, and
independent metric recalculation.
