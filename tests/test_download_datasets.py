import hashlib
from pathlib import Path

from scripts.download_datasets import calculate_md5


def test_calculate_md5(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    payload = b"depth-anything-assignment"
    path.write_bytes(payload)
    assert calculate_md5(path, chunk_size=3) == hashlib.md5(payload).hexdigest()  # noqa: S324

