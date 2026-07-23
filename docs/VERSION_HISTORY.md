# Version History

## Repository Policy

The default branch contains the final SMDW implementation. Stable historical stages
are retained with Git tags, not duplicated project directories. This keeps one
maintainable codebase while making every reported V3-V8 stage directly inspectable.

V1 and V2 were exploratory prototypes created before the first stable, audited
baseline. They do not have dedicated public tags. Their surviving components remain
only where later versions depend on them.

## Stable Versions

| Stage | Git reference | Main change | Status |
| --- | --- | --- | --- |
| V3 | `failure-detector-v3-baseline` | First fixed audited failure-detector baseline | Historical |
| V4 | `failure-detector-v4-profiles` | Calibrated high-recall, balanced, and low-FP profiles | Historical |
| V5 | `failure-detector-v5-recall-preserving` | Scene-semantic routing while preserving recall | Historical |
| V6 | `detector-v6` | Strict-group evaluation and V1/V2 disagreement | Report comparison |
| V7 | `detector-v7` | DPT disagreement and calibrated nonlinear ExtraTrees head | Report comparison |
| V8 | `smdw-v8` | Fold-fitted scene PCA and quantile thresholding | Final method |

The small manifests under `experiments/v6`, `experiments/v7`, and `experiments/v8`
identify the corresponding scripts, model artifacts, result summaries, and audits.

## Unpromoted Research

The branch `codex/research-v9-v10` retains the later aggressive detector experiments
and pixel-level error-head work. Those experiments did not supersede V8 under the
strict grouped protocol, so they are not part of the default branch or final method.

## Inspecting A Version

List all stable references:

```powershell
git tag --list
```

Inspect a version without changing the working tree:

```powershell
git show detector-v7
git diff detector-v7..smdw-v8
```

Create a temporary working branch from a historical stage when reproduction requires
its exact scripts:

```powershell
git switch --detach detector-v6
```
