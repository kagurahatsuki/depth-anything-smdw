# Third-Party Resources

This project evaluates publicly released datasets and foundation models through their
official download locations. It does not redistribute dataset samples, source paper
PDFs, report figures, or foundation-model weights.

## Datasets

| Resource | Official source | Stated license | Included here |
| --- | --- | --- | --- |
| DIODE | <https://diode-dataset.org/> | MIT | No |
| ClearGrasp | <https://github.com/Shreeyak/cleargrasp> | Apache-2.0 | No |

The download and manifest scripts store dataset files under ignored local directories.
Tracked result summaries contain aggregate measurements and experiment metadata, not
dataset images or depth maps.

## Foundation Models

| Resource | Official source | Stated license | Included here |
| --- | --- | --- | --- |
| Depth Anything V1 Small | <https://huggingface.co/LiheYoung/depth-anything-small-hf> | Apache-2.0 | No |
| Depth Anything V2 Small | <https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf> | Apache-2.0 | No |
| DPT Hybrid MiDaS | <https://huggingface.co/Intel/dpt-hybrid-midas> | Apache-2.0 | No |

The repository records pinned model revisions and downloads the weights into an
ignored Hugging Face cache. The compact `models/failure_detector_*.json` and
`models/failure_detector_*.joblib` files are detector artifacts trained by this
project; they are not copies of the foundation-model weights.

## Python Dependencies

Python dependencies are declared in `pyproject.toml` and locked in `uv.lock`. They are
installed from their normal package indexes and are not vendored into this repository.
Each dependency remains governed by its own license.

This notice documents provenance and redistribution boundaries. It does not replace or
modify the license terms of any third-party resource.
