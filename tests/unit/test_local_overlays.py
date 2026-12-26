"""The per-mower local files: laid over the tracked ones, and never a way to be less careful."""

from __future__ import annotations

import pytest

from backend.src.services.thor_stereo_wiring import load_stereo_config


def test_this_mowers_mount_is_laid_over_the_tracked_one(tmp_path):
    (tmp_path / "stereo.yaml").write_text(
        "mount:\n  height_m: 0.55\n  pitch_down_deg: 12.0\n  front_edge_m: null\n"
    )
    (tmp_path / "stereo.local.yaml").write_text("mount:\n  height_m: 1.5\n  front_edge_m: 2.1\n")

    config = load_stereo_config(tmp_path / "stereo.yaml")
    mount = config.guard.mount

    assert (mount.height_m, mount.pitch_down_deg, mount.front_edge_m) == (1.5, 12.0, 2.1)
    assert config.local_problem is None


@pytest.mark.parametrize(
    "text",
    ["mount:\n  height_m: 1.5\nguard: {enabled: false}\n", "mount: [\n", "mount: {height_m: -1}\n"],
    ids=["another block", "not YAML", "out of range"],
)
def test_a_local_stereo_file_that_cannot_be_used_leaves_the_tracked_one(tmp_path, text):
    (tmp_path / "stereo.yaml").write_text("mount:\n  height_m: 0.55\n")
    (tmp_path / "stereo.local.yaml").write_text(text)

    config = load_stereo_config(tmp_path / "stereo.yaml")

    assert config.guard.enabled is True and config.guard.mount.height_m == 0.55
    assert "stereo.local.yaml" in config.local_problem
