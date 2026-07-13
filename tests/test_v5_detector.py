from __future__ import annotations

from pathlib import Path

from depth_assignment.v5_detector import resolve_model_path


def test_resolve_model_path_uses_project_root(tmp_path: Path) -> None:
    config = tmp_path / "project" / "models" / "v5.json"
    config.parent.mkdir(parents=True)
    resolved = resolve_model_path(config, "models/component.json")
    assert resolved == tmp_path / "project" / "models" / "component.json"
