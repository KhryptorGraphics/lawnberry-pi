#!/usr/bin/env python3
"""Write the measured stereo mount into every place that holds it, and read it back.

The Thor places obstacles on the ground from the camera's height, pitch, yaw and offsets and
takes out of its picture what lies behind the mower's front edge; the Pi measures the guard's
distance past that edge and places the Hailo's boxes with the same numbers. They are held in:

* ``config/stereo.yaml`` ``mount``: the Pi's guard, and what ``install_thor_stereo.sh`` copies;
* ``config/thor_link.yaml`` ``detections``: the Pi's uplink (with the field of view);
* ``/home/kp/mower/stereo_sense/config.yaml`` ``mount``: the installed Thor service.

The Pi and the Thor are two computers, so run it on both: it keeps each file's other settings.
It lists what is still to be done and exits 1 while anything is.

Measure with the mower on level ground and the camera mounted as it will run:

* ``--height-m``          lens centre above the ground (tape);
* ``--pitch-down-deg``    optical axis below the horizontal (digital level or phone);
* ``--yaw-deg``           optical axis clockwise from the mower's forward axis (0 if square);
* ``--forward-offset-m``  lens ahead of the GNSS antenna (negative: behind it);
* ``--right-offset-m``    lens right of the GNSS antenna (negative: left of it);
* ``--front-edge-m``      the mower's foremost point ahead of the left lens, along the forward
                          axis: drop a plumb line from each and measure between them on the
                          ground. Left out, it is written empty and the guard gives no verdict.

The field of view is not measured: it is computed from the calibration's ``K_left`` at 640x480,
the frames the detector actually sees. Run after ``scripts/stereo_calibrate.py``:

    python3 scripts/stereo_geometry.py --height-m 1.50 --pitch-down-deg 25 --yaw-deg 0 \\
        --forward-offset-m -0.40 --right-offset-m 0.0 --front-edge-m 2.10

``--show`` writes nothing: it prints what each side will use and, with ``--pi-url``, what the
running Pi and Thor use now; it exits 1 when they differ.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.request
from pathlib import Path

import yaml

#: The frames the Hailo detector analyses (one eye of the composed ``both`` stream).
FRAME_W, FRAME_H = 640, 480
#: Where ``scripts/install_thor_stereo.sh`` puts the service's settings.
THOR_CONFIG = "/home/kp/mower/stereo_sense/config.yaml"
#: The mount keys, in the order the files list them.
MOUNT_KEYS = (
    "height_m",
    "pitch_down_deg",
    "yaw_deg",
    "forward_offset_m",
    "right_offset_m",
    "front_edge_m",
)
#: The keys the uplink's ``detections`` block holds of them (it knows no front edge).
UPLINK_KEYS = MOUNT_KEYS[:-1]
_UPLINK_COMMENTS = {
    "hfov_deg": "computed from the calibration's K_left at 640x480",
    "height_m": "measured: the left lens above the ground",
    "pitch_down_deg": "measured: optical axis below level",
    "yaw_deg": "measured: clockwise from the forward axis",
    "forward_offset_m": "measured: ahead of the GNSS antenna",
    "right_offset_m": "measured: right of the GNSS antenna",
}


def field_of_view(k_left: list[list[float]]) -> tuple[float, float]:
    """(horizontal, vertical) field of view in degrees from the left eye's focal lengths."""
    fx, fy = float(k_left[0][0]), float(k_left[1][1])
    if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0 and fy > 0):
        raise SystemExit(f"K_left has no usable focal lengths: fx={fx!r} fy={fy!r}")
    hfov = math.degrees(2.0 * math.atan(FRAME_W / (2.0 * fx)))
    vfov = math.degrees(2.0 * math.atan(FRAME_H / (2.0 * fy)))
    return hfov, vfov


def load_calibration(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(
            f"{path} does not exist: run scripts/stereo_calibrate.py first (it writes the "
            "intrinsics the field of view is computed from)"
        )
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict) or "K_left" not in data:
        raise SystemExit(
            f"{path} has no K_left: is it a calibration written by stereo_calibrate.py?"
        )
    return data


def _text_of(value: float | None) -> str:
    return "null" if value is None else repr(float(value))


def _with_values(path: Path, block: str, values: dict[str, float | None]) -> str:
    """The file's text with ``values`` in its top-level ``block:``, every other line as it is.

    A ``yaml.safe_load``/``safe_dump`` round trip would be simpler and wrong: it deletes every
    comment in the file, including the one that says these numbers are unvalidated until they
    are measured. So the lines are edited, and the result is parsed back before anybody writes
    it: the block must hold the values, and nothing else in the file may have changed.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if re.match(rf"{block}:\s*(#.*)?$", line)), None
    )
    if start is None:
        raise SystemExit(f"{path} has no '{block}:' block to write")
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t#"):
        end += 1
    keys = [i for i in range(start + 1, end) if re.match(r"\s+\w+\s*:", lines[i])]
    indent = re.match(r"\s*", lines[keys[0]]).group() if keys else "  "
    missing = []
    for key, value in values.items():
        pattern = re.compile(rf"{indent}{key}\s*:[^#\n]*?(\s*#.*)?$")
        for i in keys:
            found = pattern.match(lines[i].rstrip("\n"))
            if found:
                lines[i] = f"{indent}{key}: {_text_of(value)}{found.group(1) or ''}\n"
                break
        else:
            missing.append(f"{indent}{key}: {_text_of(value)}\n")
    after = keys[-1] + 1 if keys else start + 1
    if missing and not lines[after - 1].endswith("\n"):
        lines[after - 1] += "\n"
    lines[after:after] = missing
    updated = "".join(lines)

    before, document = yaml.safe_load(text), yaml.safe_load(updated)
    expected = dict(before or {})
    expected[block] = {**(expected.get(block) or {}), **values}
    if document != expected:
        raise SystemExit(f"{path}: the edited {block} block did not parse back to the measurements")
    return updated


def update_stereo_config(path: Path, mount: dict[str, float | None]) -> None:
    """Write the measured values into the ``mount`` block, keeping every comment."""
    path.write_text(_with_values(path, "mount", mount), encoding="utf-8")


def _uplink_text(path: Path, values: dict[str, float]) -> str:
    """``thor_link.yaml`` with ``values`` in an active ``detections`` block.

    A block that is already active (a second measurement) gets the new numbers and keeps the
    rest; the shipped commented one is swapped for an active one.
    """
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    active = any(re.match(r"detections:\s*(#.*)?$", line) for line in lines)
    start = next((i for i, line in enumerate(lines) if line.strip() == "# detections:"), None)
    if active or start is None:
        return _with_values(path, "detections", values)
    end = start
    while end < len(lines) and lines[end].lstrip().startswith("#"):
        end += 1
    block = ["detections:\n"]
    for key, value in values.items():
        comment = _UPLINK_COMMENTS.get(key)
        block.append(f"  {key}: {_text_of(value)}" + (f"  # {comment}\n" if comment else "\n"))
    block.append("  # Its other keys keep their defaults (services/thor_link_wiring.py).\n")
    updated = "".join(lines[:start] + block + lines[end:])
    if (yaml.safe_load(updated) or {}).get("detections") != values:
        raise SystemExit(f"{path}: the detections block did not parse back to the measurements")
    return updated


def update_thor_link(path: Path, values: dict[str, float]) -> None:
    """Write the measured camera geometry into the Pi's uplink config, keeping the rest."""
    path.write_text(_uplink_text(path, values), encoding="utf-8")


def _block(path: Path, name: str) -> dict | None:
    """The top-level ``name:`` mapping of a YAML file, or None when the file has none."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return None
    except (OSError, yaml.YAMLError) as exc:
        raise SystemExit(f"{path} cannot be read: {exc}") from exc
    block = document.get(name) if isinstance(document, dict) else None
    return block if isinstance(block, dict) else None


def _running(pi_url: str) -> tuple[dict | None, dict | None]:
    """(the Pi guard's mount, the Thor's echoed mount) as the running Pi reports them."""
    url = pi_url.rstrip("/") + "/api/v2/ai/detectors"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            entries = json.load(response)["detectors"]
        guard = next(entry for entry in entries if entry.get("id") == "thor_stereo")["guard"]
    except (OSError, ValueError, KeyError, StopIteration, TypeError) as exc:
        raise SystemExit(f"{url} did not report the stereo guard: {exc!r}") from exc
    if not isinstance(guard, dict) or "mount" not in guard:
        raise SystemExit(f"{url}: the Pi does not report its mount (old backend, or no guard)")
    return guard.get("mount"), guard.get("thor_mount")


def _same(one: object, other: object, tolerance: float = 5e-4) -> bool:
    if one is None or other is None:
        return one is other
    return math.isclose(float(one), float(other), abs_tol=tolerance)


def _show(label: str, values: dict | None, keys: tuple[str, ...]) -> None:
    if values is None:
        print(f"  {label}: none")
        return
    shown = ", ".join(
        f"{key} {'not set' if values.get(key) is None else values[key]}" for key in keys
    )
    print(f"  {label}: {shown}")


def read_back(args: argparse.Namespace) -> list[str]:
    """Print what every side will use; returns what is wrong between them."""
    reference = _block(Path(args.stereo), "mount")
    if reference is None:
        raise SystemExit(f"{args.stereo} has no mount block")
    wrong = []
    print("What each side will use:")
    _show(f"Pi guard, Thor installer ({args.stereo})", reference, MOUNT_KEYS)
    if reference.get("front_edge_m") is None:
        wrong.append("the front edge is not measured: the Pi's guard gives no verdict")

    def compare(label: str, values: dict | None, keys: tuple[str, ...]) -> None:
        _show(label, values, keys)
        differ = [key for key in keys if values and not _same(values.get(key), reference.get(key))]
        if differ:
            wrong.append(f"{label} differs from {args.stereo} in {', '.join(differ)}")

    uplink = _block(Path(args.thor_link), "detections")
    compare(f"Pi uplink ({args.thor_link})", uplink, UPLINK_KEYS)
    if uplink is None:
        wrong.append(f"{args.thor_link} has no active detections block: no box goes up")
    elif Path(args.calibration).is_file():
        fov = field_of_view(load_calibration(Path(args.calibration))["K_left"])
        for key, value in zip(("hfov_deg", "vfov_deg"), fov, strict=True):
            if not _same(uplink.get(key), value, 0.01):
                wrong.append(
                    f"{args.thor_link} {key} {uplink.get(key)} is not the calibration's {value:.2f}"
                )
    if Path(args.thor_config).is_file():
        compare(
            f"Thor service ({args.thor_config})",
            _block(Path(args.thor_config), "mount"),
            MOUNT_KEYS,
        )
    else:
        print(f"  Thor service: {args.thor_config} is not on this computer")
    if args.pi_url:
        pi, thor = _running(args.pi_url)
        compare("running Pi guard", pi, MOUNT_KEYS)
        compare("running Thor (its newest result)", thor, MOUNT_KEYS)
        if thor is None:
            wrong.append("the running Pi holds no result from the Thor that names its mount")
    return wrong


def _still_to_do(args: argparse.Namespace, mount: dict[str, float | None]) -> list[str]:
    """What this run could not do itself."""
    todo = []
    if mount["front_edge_m"] is None:
        todo.append(
            "measure the front edge and run this again with --front-edge-m: until then the "
            "Pi's guard gives no verdict"
        )
    if Path(args.thor_config).is_file():
        todo.append("Thor: sudo systemctl restart thor-stereo-sense (it reads its mount at start)")
    else:
        todo.append(
            f"Thor: {args.thor_config} is not on this computer. On the Thor run this same "
            "command, then sudo systemctl restart thor-stereo-sense (not yet installed: "
            "scripts/install_thor_stereo.sh)"
        )
    todo.append(
        "Pi: unless this is the Pi, run this same command in its checkout (copy "
        f"{args.calibration} there first); then sudo systemctl restart lawnberry-backend"
    )
    site = Path(os.getenv("LAWNBERRY_DATA_DIR") or "/apps/lawnberry-pi/data")
    site = site / "yard_frames" / "approach_site.json"
    try:
        front = json.loads(site.read_text(encoding="utf-8"))["setup"]["camera_to_front_m"]
    except (OSError, ValueError, KeyError, TypeError):
        front = None
    if front is not None and not _same(front, mount["front_edge_m"]):
        todo.append(
            f"the approach tests still use {front} m from camera to front edge ({site}): "
            "scripts/approach_passes.py setup <front edge> <antenna ahead of the camera>"
        )
    todo.append(
        "then check both sides: python3 scripts/stereo_geometry.py --show "
        "--pi-url http://192.168.1.60:8081"
    )
    return todo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--height-m", type=float, help="lens centre above ground")
    parser.add_argument("--pitch-down-deg", type=float, help="optical axis below the horizontal")
    parser.add_argument("--yaw-deg", type=float, help="optical axis clockwise from forward")
    parser.add_argument("--forward-offset-m", type=float, help="lens ahead of the GNSS antenna")
    parser.add_argument("--right-offset-m", type=float, help="lens right of the GNSS antenna")
    parser.add_argument(
        "--front-edge-m", type=float, help="the mower's foremost point ahead of the left lens"
    )
    parser.add_argument("--show", action="store_true", help="only print what each side uses")
    parser.add_argument("--pi-url", help="with --show: ask the running Pi, e.g. http://host:8081")
    parser.add_argument(
        "--calibration", default="config/stereo_calibration.yaml", help="the calibration YAML"
    )
    parser.add_argument("--stereo", default="config/stereo.yaml", help="the stereo config")
    parser.add_argument(
        "--thor-link", default="config/thor_link.yaml", help="the Pi's uplink config"
    )
    parser.add_argument("--thor-config", default=THOR_CONFIG, help="the installed Thor service")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.show:
        wrong = read_back(args)
        for line in wrong:
            print(f"WRONG: {line}")
        return 1 if wrong else 0

    ranges = {
        "height_m": (0.01, 5.0),
        "pitch_down_deg": (0.0, 89.0),
        "yaw_deg": (-180.0, 180.0),
        "forward_offset_m": (-5.0, 5.0),
        "right_offset_m": (-5.0, 5.0),
        "front_edge_m": (0.1, 5.0),
    }
    mount: dict[str, float | None] = {}
    for key, (low, high) in ranges.items():
        value = getattr(args, key)
        option = "--" + key.replace("_", "-")
        if value is None and key != "front_edge_m":
            parser.error(f"{option} is required: a measurement of the mount is all of it")
        if value is not None and not low <= value <= high:
            parser.error(f"{option} must be between {low} and {high}")
        mount[key] = value

    hfov, vfov = field_of_view(load_calibration(Path(args.calibration))["K_left"])
    print(f"field of view {hfov:.2f} deg horizontal, {vfov:.2f} deg vertical (from K_left)")

    # Every text is made before any file is written: a file that cannot take the numbers
    # leaves all of them as they were.
    uplink = {"hfov_deg": round(hfov, 2), "vfov_deg": round(vfov, 2)}
    uplink.update({key: mount[key] for key in UPLINK_KEYS})
    writes = {
        Path(args.stereo): _with_values(Path(args.stereo), "mount", mount),
        Path(args.thor_link): _uplink_text(Path(args.thor_link), uplink),
    }
    if Path(args.thor_config).is_file():
        writes[Path(args.thor_config)] = _with_values(Path(args.thor_config), "mount", mount)
    for path, text in writes.items():
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")

    read_back(args)
    print("Still to do:")
    for line in _still_to_do(args, mount):
        print(f"  - {line}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
