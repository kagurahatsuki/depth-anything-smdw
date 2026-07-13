from __future__ import annotations

import torch

PATCH_SIZE = 14


def normalized(values: torch.Tensor) -> torch.Tensor:
    return values / values.norm().clamp_min(1e-8)


def vector_features(prefix: str, values: torch.Tensor) -> dict[str, float]:
    vector = normalized(values.float()).cpu().numpy()
    return {
        f"feature_{prefix}_{index:03d}": float(value)
        for index, value in enumerate(vector)
    }


def token_statistics(
    hidden: torch.Tensor,
    grid_height: int,
    grid_width: int,
) -> dict[str, float]:
    cls = hidden[0].float()
    patches = hidden[1:].float()
    if len(patches) != grid_height * grid_width:
        raise ValueError(
            f"Token grid mismatch: {len(patches)} != {grid_height}x{grid_width}"
        )
    grid = patches.reshape(grid_height, grid_width, -1)
    y_margin = max(1, grid_height // 4)
    x_margin = max(1, grid_width // 4)
    center = grid[y_margin:-y_margin, x_margin:-x_margin].reshape(
        -1, grid.shape[-1]
    )

    normalized_patches = torch.nn.functional.normalize(patches, dim=1)
    normalized_cls = torch.nn.functional.normalize(cls, dim=0)
    salience = normalized_patches @ normalized_cls
    salient_count = max(1, round(len(patches) * 0.20))
    salient = patches[torch.topk(salience, salient_count).indices]

    return {
        **vector_features("token_std", patches.std(dim=0)),
        **vector_features("token_center", center.mean(dim=0)),
        **vector_features("token_salient", salient.mean(dim=0)),
        **vector_features("token_max", patches.max(dim=0).values),
    }
