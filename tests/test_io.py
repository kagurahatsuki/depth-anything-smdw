from pathlib import Path

import numpy as np
from PIL import Image

from depth_assignment.io import list_images, percentile_normalize, save_prediction


def test_percentile_normalize_handles_constant_and_nonfinite_values() -> None:
    constant = np.full((3, 4), 7.0, dtype=np.float32)
    assert np.array_equal(percentile_normalize(constant), np.zeros((3, 4), dtype=np.uint8))

    values = np.array([[0.0, 1.0], [np.nan, 2.0]], dtype=np.float32)
    normalized = percentile_normalize(values, 0.0, 100.0)
    assert normalized[0, 0] == 0
    assert normalized[1, 1] == 255
    assert normalized[1, 0] == 0


def test_list_images_and_save_prediction(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_path = image_dir / "sample.png"
    Image.new("RGB", (12, 8), color=(80, 120, 160)).save(image_path)
    (image_dir / "ignore.txt").write_text("not an image", encoding="utf-8")

    assert list_images(image_dir) == [image_path]

    depth = np.arange(96, dtype=np.float32).reshape(8, 12)
    output_paths = save_prediction(tmp_path / "outputs", Path("sample.png"), Image.open(image_path), depth)
    assert all(Path(path).is_file() for path in output_paths.values())
    assert np.array_equal(np.load(output_paths["raw_path"]), depth)

