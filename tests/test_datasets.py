from pathlib import Path

import cv2
import numpy as np

from depth_assignment.datasets import cv2_read


def test_cv2_read_supports_unicode_paths(tmp_path: Path) -> None:
    directory = tmp_path / "unicode-\u6620\u50cf"
    directory.mkdir()
    path = directory / "mask.png"
    expected = np.arange(25, dtype=np.uint8).reshape(5, 5)
    success, encoded = cv2.imencode(".png", expected)
    assert success
    encoded.tofile(path)

    actual = cv2_read(path, cv2.IMREAD_GRAYSCALE)
    assert actual is not None
    assert np.array_equal(actual, expected)

