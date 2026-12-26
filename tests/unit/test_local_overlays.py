"""The per-mower local files: laid over the tracked ones, and never a way to be less careful."""

from __future__ import annotations

import pytest

from backend.src.core.config_loader import ConfigLoader
from backend.src.nav.fence_limits import FenceLimits
from backend.src.services import tractor_service
from backend.src.services.thor_link_wiring import ThorLinkConfigError, load_thor_link_settings
from backend.src.services.thor_stereo_wiring import load_stereo_config


@pytest.fixture
def limits_dir(tmp_path, monkeypatch):
    """A config directory with a mower platform that is on and tracked machine sizes."""
    (tmp_path / "limits.yaml").write_text(
        "mower_width_m: 1.82\nmower_length_m: 2.03\nmower_front_m: null\n"
    )
    (tmp_path / "tractor.yaml").write_text("enabled: true\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(tractor_service, "_tractor_service", None)
    return tmp_path


def test_this_mowers_measurements_replace_the_tracked_sizes(limits_dir):
    (limits_dir / "limits.local.yaml").write_text(
        "mower_width_m: 1.7\nmower_length_m: null\nantenna_ahead_m: 0.4\nantenna_right_m: 0.0\n"
    )

    _, limits = ConfigLoader(config_dir=str(limits_dir)).load()
    outline = FenceLimits.load().outline

    assert (limits.mower_width_m, limits.mower_length_m) == (1.7, 2.03)
    assert (outline.width_m, outline.length_m, outline.measured) == (1.7, 2.03, True)
    assert tractor_service.get_tractor_service().enabled is True


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("mower_width_m: 1.7\nmax_speed_mps: 3.0\n", "max_speed_mps"),
        ("mower_width_m: 1.0\n", "mower_width_m"),  # narrower than the deck
        ("mower_width_m: 1.7\n  antenna: [\n", "cannot read"),
    ],
    ids=["another key", "out of range", "not YAML"],
)
def test_a_local_limits_file_that_cannot_be_used_holds_the_platform_off(limits_dir, text, why):
    (limits_dir / "limits.local.yaml").write_text(text)

    _, limits = ConfigLoader(config_dir=str(limits_dir)).load()
    tractor = tractor_service.get_tractor_service()

    # Nothing of the file is used: the tracked sizes apply alone, and the backend comes up.
    assert limits.mower_width_m == FenceLimits.load().outline.width_m == 1.82
    assert tractor.enabled is False
    assert "limits.local.yaml" in tractor.misconfigured and why in tractor.misconfigured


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


def test_this_propertys_link_file_is_laid_over_the_tracked_one(tmp_path):
    (tmp_path / "thor_link.yaml").write_text(
        "enabled: false\nthor_port: 47002\n"
        "geofence: {boundary: [[45.0, -93.0], [45.0, -92.999], [45.001, -92.999]]}\n"
    )
    (tmp_path / "thor_link.local.yaml").write_text(
        "enabled: true\nthor_host: 10.0.0.7\ngeofence: {margin_m: 2.0}\n"
    )

    settings = load_thor_link_settings(tmp_path)

    assert (settings.enabled, settings.thor_host, settings.thor_port) == (True, "10.0.0.7", 47002)
    assert len(settings.geofence.boundary) == 3 and settings.geofence.margin_m == 2.0


@pytest.mark.parametrize(
    "local", ["enabled: true\nthor_host: [10.0.0.7\n", "enabled: true\nthor_port: 70000\n"]
)
def test_a_broken_local_link_file_leaves_the_link_off_and_is_named(tmp_path, local):
    (tmp_path / "thor_link.yaml").write_text("enabled: false\n")
    (tmp_path / "thor_link.local.yaml").write_text(local)

    with pytest.raises(ThorLinkConfigError, match="thor_link.local.yaml") as refused:
        load_thor_link_settings(tmp_path)
    assert "10.0.0.7" not in str(refused.value)
