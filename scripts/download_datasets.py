from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm


@dataclass(frozen=True)
class DatasetArchive:
    name: str
    url: str
    filename: str
    expected_size: int
    extract_directory: str
    md5: str | None = None


DATASETS = {
    "diode_val": DatasetArchive(
        name="DIODE validation",
        url="https://diode-dataset.s3.amazonaws.com/val.tar.gz",
        filename="diode_val.tar.gz",
        expected_size=2_774_625_282,
        extract_directory="diode",
        md5="5c895d09201b88973c8fe4552a67dd85",
    ),
    "cleargrasp_test_val": DatasetArchive(
        name="ClearGrasp testing and validation",
        url="https://storage.googleapis.com/cleargrasp/cleargrasp-dataset-test-val.tar",
        filename="cleargrasp_test_val.tar",
        expected_size=1_809_184_768,
        extract_directory="cleargrasp",
    ),
}


def calculate_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to match the publisher's checksum.
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(archive: DatasetArchive, archive_dir: Path) -> Path:
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / archive.filename
    partial = destination.with_suffix(f"{destination.suffix}.part")

    if destination.is_file() and destination.stat().st_size == archive.expected_size:
        print(f"Already downloaded: {destination}")
        return destination

    offset = partial.stat().st_size if partial.is_file() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(archive.url, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            partial.unlink()
            offset = 0
        mode = "ab" if offset else "wb"
        with partial.open(mode) as stream, tqdm(
            total=archive.expected_size,
            initial=offset,
            unit="B",
            unit_scale=True,
            desc=archive.name,
        ) as progress:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    stream.write(chunk)
                    progress.update(len(chunk))

    actual_size = partial.stat().st_size
    if actual_size != archive.expected_size:
        raise RuntimeError(
            f"Size mismatch for {archive.name}: expected {archive.expected_size}, got {actual_size}"
        )
    partial.replace(destination)
    return destination


def verify(archive: DatasetArchive, path: Path) -> None:
    if path.stat().st_size != archive.expected_size:
        raise RuntimeError(f"Unexpected file size: {path}")
    if archive.md5:
        actual_md5 = calculate_md5(path)
        if actual_md5 != archive.md5:
            raise RuntimeError(f"MD5 mismatch for {path}: {actual_md5}")
        print(f"MD5 verified: {path}")


def extract(path: Path, destination: Path) -> None:
    marker = destination / ".extracted"
    if marker.is_file():
        print(f"Already extracted: {destination}")
        return

    temporary = destination.with_name(f"{destination.name}.extracting")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    with tarfile.open(path, "r:*") as archive:
        archive.extractall(temporary, filter="data")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination)
    children = list(temporary.iterdir())
    extracted_root = children[0] if len(children) == 1 and children[0].is_dir() else temporary
    extracted_root.replace(destination)
    if temporary.exists():
        temporary.rmdir()
    marker.write_text("ok\n", encoding="ascii")
    print(f"Extracted: {destination}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public assignment datasets.")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASETS),
        help="Dataset to download; repeat for multiple datasets. Defaults to all.",
    )
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--extract", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selections = args.dataset or list(DATASETS)
    for key in selections:
        archive = DATASETS[key]
        path = download(archive, args.root / "archives")
        verify(archive, path)
        if args.extract:
            extract(path, args.root / archive.extract_directory)


if __name__ == "__main__":
    main()
