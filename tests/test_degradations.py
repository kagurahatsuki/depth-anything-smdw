import numpy as np

from depth_assignment.degradations import apply_gaussian_blur, apply_gaussian_noise, apply_low_light


def test_degradations_are_deterministic_and_well_formed() -> None:
    image = np.full((20, 20, 3), 128, dtype=np.uint8)
    assert apply_low_light(image, 2.0).mean() < image.mean()

    first = apply_gaussian_noise(image, 12.0, seed=4)
    second = apply_gaussian_noise(image, 12.0, seed=4)
    assert np.array_equal(first, second)
    assert first.dtype == np.uint8

    blurred = apply_gaussian_blur(image, 5)
    assert blurred.shape == image.shape

