from __future__ import annotations

from pathlib import Path

from scripts.prepare_v6_manifest import build_manifest


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_v6_manifest_keeps_capture_sequences_intact(tmp_path: Path) -> None:
    diode_image = tmp_path / "data/raw/diode/val/indoors/scene_1/scan_1/frame.png"
    touch(diode_image)
    touch(diode_image.with_name("frame_depth.npy"))
    touch(diode_image.with_name("frame_depth_mask.npy"))

    for capture, domain in (("real-val", "d435"), ("real-test", "d415"), ("real-test", "d435")):
        root = tmp_path / f"data/raw/cleargrasp/{capture}/{domain}"
        prefix = "000000000"
        touch(root / f"{prefix}-transparent-rgb-img.jpg")
        touch(root / f"{prefix}-opaque-depth-img.exr")
        touch(root / f"{prefix}-transparent-depth-img.exr")
        touch(root / f"{prefix}-mask.png")

    manifest = build_manifest(tmp_path)
    assert manifest["sample_id"].is_unique
    assert manifest["image_path"].is_unique
    assert manifest["strict_group_id"].nunique() == 4
    cleargrasp = manifest[manifest["dataset"] == "cleargrasp"]
    assert set(cleargrasp["strict_group_id"]) == {
        "cleargrasp/real-val/d435",
        "cleargrasp/real-test/d415",
        "cleargrasp/real-test/d435",
    }
