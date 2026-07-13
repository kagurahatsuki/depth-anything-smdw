import numpy as np

from depth_assignment.improvements import apply_clahe, fuse_depths, gamma_correct


def test_gamma_correct_brightens_dark_image() -> None:
    image = np.full((20, 20, 3), 40, dtype=np.uint8)
    corrected = gamma_correct(image, 0.7)
    assert corrected.mean() > image.mean()


def test_clahe_and_fusion_are_well_formed() -> None:
    image = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    rgb = np.repeat(image[..., None], 3, axis=2)
    enhanced = apply_clahe(rgb)
    assert enhanced.shape == rgb.shape

    first = np.arange(100, dtype=np.float32).reshape(10, 10)
    second = first * 3.0 + 8.0
    fused = fuse_depths([first, second])
    assert fused.shape == first.shape
    assert np.isfinite(fused).all()

