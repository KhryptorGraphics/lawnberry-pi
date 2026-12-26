"""``scripts/stereo_geometry.py``: one measurement reaches every place, and no file is destroyed.

``config/stereo.yaml`` opens with a warning that every mount value is UNVALIDATED until it is
measured, and each block carries the reasoning for its settings. A ``yaml.safe_load`` /
``safe_dump`` round trip deletes all of it, so the writer edits lines instead. These tests run
it against copies of the real files, so the comments that ship are the ones asserted.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import stereo_geometry  # noqa: E402 - the script is not a package member

STEREO = REPO / "config" / "stereo.yaml"
THOR_LINK = REPO / "config" / "thor_link.yaml"

MEASURED = {
    "height_m": 0.62,
    "pitch_down_deg": 14.5,
    "yaw_deg": -1.25,
    "forward_offset_m": 0.12,
    "right_offset_m": 0.0,
    "front_edge_m": 2.1,
}


@pytest.fixture
def stereo_copy(tmp_path: Path) -> Path:
    target = tmp_path / "stereo.yaml"
    shutil.copyfile(STEREO, target)
    return target


def test_the_comments_and_the_other_blocks_survive(stereo_copy: Path):
    before = stereo_copy.read_text(encoding="utf-8")
    comments = [line for line in before.splitlines() if line.lstrip().startswith("#")]
    assert comments, "the fixture must carry comments, or this test proves nothing"

    stereo_geometry.update_stereo_config(stereo_copy, MEASURED)

    after = stereo_copy.read_text(encoding="utf-8")
    for comment in comments:
        assert comment in after, f"lost comment: {comment}"
    assert "UNVALIDATED" in after
    # The blocks after `mount:` are untouched.
    assert yaml.safe_load(after)["depth"] == yaml.safe_load(before)["depth"]
    assert yaml.safe_load(after)["obstacles"] == yaml.safe_load(before)["obstacles"]


def test_the_mount_block_is_the_measurement(stereo_copy: Path):
    stereo_geometry.update_stereo_config(stereo_copy, MEASURED)
    mount = yaml.safe_load(stereo_copy.read_text(encoding="utf-8"))["mount"]
    assert mount == MEASURED


def test_the_block_keeps_its_indentation(stereo_copy: Path):
    stereo_geometry.update_stereo_config(stereo_copy, MEASURED)
    lines = stereo_copy.read_text(encoding="utf-8").splitlines()
    start = lines.index("mount:")
    for line in lines[start + 1 : start + 1 + len(MEASURED)]:
        assert line.startswith("  ") and not line.startswith("   "), line


def test_writing_twice_is_idempotent(stereo_copy: Path):
    stereo_geometry.update_stereo_config(stereo_copy, MEASURED)
    once = stereo_copy.read_text(encoding="utf-8")
    stereo_geometry.update_stereo_config(stereo_copy, MEASURED)
    assert stereo_copy.read_text(encoding="utf-8") == once


def test_a_local_file_without_a_mount_block_gets_one_and_keeps_what_it_has(tmp_path: Path):
    target = tmp_path / "stereo.local.yaml"
    target.write_text("# this mower\nextra: 1\n", encoding="utf-8")
    stereo_geometry.update_stereo_config(target, MEASURED)
    text = target.read_text(encoding="utf-8")
    assert text.startswith("# this mower\nextra: 1\n")
    assert yaml.safe_load(text) == {"extra": 1, "mount": MEASURED}


def test_the_blank_line_after_the_mount_block_survives(stereo_copy: Path):
    """The block's lines are edited in place, so the separator before `depth:` is not eaten."""
    stereo_geometry.update_stereo_config(stereo_copy, MEASURED)
    text = stereo_copy.read_text(encoding="utf-8")
    assert "\n\ndepth:" in text, "the blank line between the mount block and depth: was lost"


# --- the whole tool: every place that holds the mount ---------------------------------------


@pytest.fixture
def places(tmp_path: Path, stereo_copy: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Copies of every file a mount is held in, and no approach tests."""
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path / "data"))
    thor_link = tmp_path / "thor_link.yaml"
    shutil.copyfile(THOR_LINK, thor_link)
    calibration = tmp_path / "stereo_calibration.yaml"
    calibration.write_text(
        yaml.safe_dump({"K_left": [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]]}),
        encoding="utf-8",
    )
    # As scripts/install_thor_stereo.sh writes the service's settings.
    thor = tmp_path / "config.yaml"
    mount = yaml.safe_load(stereo_copy.read_text(encoding="utf-8"))["mount"]
    thor.write_text(
        yaml.safe_dump({"calibration_file": "c.yaml", "mount": mount, "depth": {}}),
        encoding="utf-8",
    )
    return {"stereo": stereo_copy, "thor-link": thor_link, "calibration": calibration, "thor": thor}


def _run(places: dict[str, Path], *extra: str) -> int:
    return stereo_geometry.main(
        [
            "--stereo",
            str(places["stereo"]),
            "--thor-link",
            str(places["thor-link"]),
            "--calibration",
            str(places["calibration"]),
            "--thor-config",
            str(places["thor"]),
            *extra,
        ]
    )


def _measure(height: str, front: str | None = "2.10") -> list[str]:
    numbers = ["--height-m", height, "--pitch-down-deg", "25", "--yaw-deg", "0"]
    numbers += ["--forward-offset-m", "-0.4", "--right-offset-m", "0"]
    return numbers if front is None else [*numbers, "--front-edge-m", front]


def _local(path: Path) -> Path:
    return path.with_name(f"{path.stem}.local{path.suffix}")


def _held(places: dict[str, Path]) -> dict[str, dict]:
    mount = yaml.safe_load(_local(places["stereo"]).read_text(encoding="utf-8"))["mount"]
    uplink = yaml.safe_load(_local(places["thor-link"]).read_text(encoding="utf-8"))
    return {
        "pi guard": mount,
        "pi uplink": uplink["detections"],
        "thor": yaml.safe_load(places["thor"].read_text(encoding="utf-8"))["mount"],
    }


def test_the_tracked_files_are_left_as_they_are(places):
    """A deploy replaces them: what is measured on this mower goes into the local files."""
    tracked = {name: places[name].read_text(encoding="utf-8") for name in ("stereo", "thor-link")}
    _run(places, *_measure("1.50"))
    assert {name: places[name].read_text(encoding="utf-8") for name in tracked} == tracked
    assert _held(places)["pi guard"]["height_m"] == 1.5
    assert _held(places)["pi uplink"]["height_m"] == 1.5


def test_what_the_local_uplink_file_holds_besides_the_camera_stays(places):
    local = _local(places["thor-link"])
    local.write_text(
        "thor_host: 192.168.0.20  # this property's\n# geofence:\n#   margin_m: null\n",
        encoding="utf-8",
    )
    _run(places, *_measure("1.50"))
    text = local.read_text(encoding="utf-8")
    assert "thor_host: 192.168.0.20  # this property's" in text and "#   margin_m: null" in text
    assert yaml.safe_load(text)["detections"]["height_m"] == 1.5


def test_a_local_stereo_file_the_pi_would_ignore_is_listed(places, capsys):
    _run(places, *_measure("1.50"))
    local = _local(places["stereo"])
    local.write_text(local.read_text(encoding="utf-8") + "guard:\n  enabled: false\n")
    capsys.readouterr()
    assert _run(places, "--show") == 1
    assert "holds guard: the Pi ignores the whole file" in capsys.readouterr().out


def test_a_second_measurement_leaves_no_old_number_anywhere(places, capsys):
    assert _run(places, *_measure("0.55")) == 1
    local = _local(places["thor-link"])
    local.write_text(
        local.read_text(encoding="utf-8").replace(
            "detections:\n", "detections:\n  max_range_m: 12.0  # the operator's\n"
        ),
        encoding="utf-8",
    )
    capsys.readouterr()

    assert _run(places, *_measure("1.40")) == 1

    held = _held(places)
    assert {name: block["height_m"] for name, block in held.items()} == {
        "pi guard": 1.4,
        "pi uplink": 1.4,
        "thor": 1.4,
    }
    assert held["pi guard"] == held["thor"] and held["thor"]["front_edge_m"] == 2.1
    assert "front_edge_m" not in held["pi uplink"], "the uplink's settings do not know it"
    assert held["pi uplink"]["max_range_m"] == 12.0, "what the operator set stays"
    assert "# the operator's" in local.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert "Done" not in out
    assert "restart thor-stereo-sense" in out and "restart lawnberry-backend" in out


def test_without_a_front_edge_it_is_written_empty_and_listed(places, capsys):
    assert _run(places, *_measure("1.50", front=None)) == 1
    assert _held(places)["pi guard"]["front_edge_m"] is None
    assert "--front-edge-m" in capsys.readouterr().out


def test_a_number_left_out_stops_the_run_before_anything_is_written(places):
    before = {name: path.read_text(encoding="utf-8") for name, path in places.items()}
    with pytest.raises(SystemExit):
        _run(places, "--height-m", "1.5", "--pitch-down-deg", "25")
    assert {name: path.read_text(encoding="utf-8") for name, path in places.items()} == before


def test_a_file_that_cannot_take_the_numbers_leaves_every_file_alone(places):
    places["thor"].write_text("calibration_file: c.yaml\n", encoding="utf-8")
    before = {name: path.read_text(encoding="utf-8") for name, path in places.items()}
    with pytest.raises(SystemExit, match="mount"):
        _run(places, *_measure("1.50"))
    assert {name: path.read_text(encoding="utf-8") for name, path in places.items()} == before
    assert not _local(places["stereo"]).exists() and not _local(places["thor-link"]).exists()


def test_the_approach_tests_old_measurements_are_listed(places, tmp_path, capsys):
    site = tmp_path / "data" / "yard_frames" / "approach_site.json"
    site.parent.mkdir(parents=True)
    setup = {"camera_to_front_m": 1.9, "camera_height_m": 1.5, "camera_tilt_deg": 12.0}
    site.write_text(json.dumps({"setup": setup}), encoding="utf-8")
    _run(places, *_measure("1.50"))
    out = capsys.readouterr().out
    assert "1.9 instead of 2.1 metres from camera to front edge" in out
    assert "12.0 instead of" in out and "degrees of tilt" in out
    assert "from the ground to the lens" not in out  # that one is still right
    assert "put the camera on the cart as it is on the mower, then" in out


def _pi(mount: dict, thor_mount: dict | None) -> ThreadingHTTPServer:
    """The running Pi's detector list, as the ai router gives it."""
    guard = {"mount": mount, "thor_mount": thor_mount}
    body = json.dumps({"detectors": [{"id": "thor_stereo", "guard": guard}]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize(
    ("thor_height", "code", "needle"),
    [(1.5, 0, "running Thor"), (0.55, 1, "running Thor (its newest result) differs")],
)
def test_reading_back_shows_what_the_running_sides_use(places, capsys, thor_height, code, needle):
    _run(places, *_measure("1.50"))
    mount = _held(places)["pi guard"]
    pi = _pi(mount, {**mount, "height_m": thor_height})
    capsys.readouterr()
    try:
        assert (
            _run(places, "--show", "--pi-url", f"http://127.0.0.1:{pi.server_address[1]}") == code
        )
    finally:
        pi.shutdown()
    assert needle in capsys.readouterr().out


def test_reading_back_finds_a_place_left_behind(places, capsys):
    _run(places, *_measure("1.50"))
    thor = places["thor"].read_text(encoding="utf-8")
    places["thor"].write_text(thor.replace("height_m: 1.5", "height_m: 0.55"), encoding="utf-8")
    capsys.readouterr()
    assert _run(places, "--show") == 1
    out = capsys.readouterr().out
    assert "height_m 0.55" in out and "differs" in out
