# SMDW: Failure Detection for Depth Anything

This repository contains the source code and selected reproducibility artifacts for
**Scene-Aware Multi-View Disagreement Warning (SMDW)**, a post-hoc warning layer for
Depth Anything. SMDW estimates whether a relative-depth prediction is likely to have
high ordinal error; it does not modify the underlying depth map.

The course report and generative-AI usage record are maintained separately from this
code repository.

## Method

The final detector combines:

- prediction disagreement under blur, flip, gamma, and resampling views;
- disagreement among pinned Depth Anything V1, Depth Anything V2, and DPT models;
- a scene representation reduced by PCA fitted only on each training fold;
- an ExtraTrees risk model; and
- a positive-quantile threshold selected for approximately 95% recall.

The evaluation label is `ordinal_accuracy < 0.8`. Evaluation uses nested,
scan-disjoint group cross-validation. All reported V6-V8 numbers are development
estimates, not an independent final-test claim.

## Primary Results

The comparable DIODE evaluation contains 771 samples in 20 strict groups.

| Version | ROC AUC | Average precision | Recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| V6 | 0.9183 | 0.6594 | 0.9576 | 0.3170 |
| V7 | 0.9512 | 0.8588 | 0.9576 | 0.2358 |
| SMDW (V8) | 0.9570 | 0.8666 | 0.9576 | 0.2006 |

The values above are recalculated by the tracked integrity audits in `results/`.

## Repository Layout

```text
configs/       Common dataset and baseline-model configuration
docs/          Version history and reproducibility notes
experiments/   Small V6-V8 manifests that point to code and result artifacts
models/        Compact trained detector artifacts and their metadata
results/       Selected summaries, registries, and integrity audits
scripts/       Dataset, feature, training, evaluation, and audit entry points
src/           Reusable Python package
tests/         Unit and regression tests
THIRD_PARTY.md External datasets, models, and redistribution boundaries
```

Raw datasets, foundation-model caches, predictions, and large per-sample CSV files are
excluded because they can be regenerated. The report and AI usage record are also
explicitly excluded.

Third-party datasets and foundation models are downloaded from their official sources
and remain under their respective licenses. This repository does not redistribute
their files or weights; see `THIRD_PARTY.md`.

## Versioning

- `main` contains the cleaned final SMDW code.
- `failure-detector-v3-baseline`, `failure-detector-v4-profiles`, and
  `failure-detector-v5-recall-preserving` preserve the earlier stable stages.
- `detector-v6`, `detector-v7`, and `smdw-v8` mark the directly compared versions.
- `codex/research-v9-v10` preserves later unpromoted experiments outside `main`.

See `docs/VERSION_HISTORY.md` for the mapping and rationale. The versions are stored as
Git history and tags rather than as duplicated copies of the whole project.

## Environment

The executed environment used Windows 10, Python 3.12.13, PyTorch 2.7.0+cu128,
CUDA 12.8, and an NVIDIA GeForce RTX 3070 Laptop GPU with 8 GB VRAM. FP16 inference
was used. CPU execution is supported but substantially slower.

Install [uv](https://docs.astral.sh/uv/) and create the locked environment:

```powershell
uv sync --dev
```

The foundation models are pinned to these revisions:

| Model | Revision |
| --- | --- |
| `LiheYoung/depth-anything-small-hf` | `25216a913fa218ccb7d58cce818d52b728b6c1f6` |
| `depth-anything/Depth-Anything-V2-Small-hf` | `5426e4f0f36572d16453bbda7a8389317b1bef99` |
| `Intel/dpt-hybrid-midas` | `11eaf7a1cf4bd70740697dbc216f98980c0aeb03` |

## Data Preparation

Download and prepare the official datasets:

```powershell
uv run python scripts/cache_model.py
uv run python scripts/download_datasets.py --extract
uv run python scripts/prepare_manifests.py
uv run python scripts/make_degradations.py
uv run python scripts/prepare_v6_manifest.py
```

The downloader verifies the official DIODE checksum. Expect at least 15 GB of free
disk space for datasets, model caches, predictions, and the environment.

## Final Evaluation

After generating the V1/V2/DPT prediction and feature tables described in
`docs/REPRODUCIBILITY.md`, reproduce the strict SMDW evaluation and final artifact:

```powershell
uv run python scripts/evaluate_failure_detector_v7.py `
  --features results/detector_v7_dpt_features.csv `
  --metrics results/detector_v6_baseline_metrics.csv `
  --scene-embeddings results/detector_v6_scene_embeddings.csv `
  --family scene_pca_extra_trees `
  --variant all_tta_v2_dpt_scene `
  --threshold-strategy positive_quantile_interpolation `
  --output-dir results/v8_scene_pca_quantile

uv run python scripts/train_failure_detector_v8.py
uv run python scripts/audit_v8_results.py
```

Run the implementation checks with:

```powershell
uv run pytest
uv run ruff check .
```
