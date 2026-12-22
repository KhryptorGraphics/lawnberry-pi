#!/usr/bin/env python3
"""Verify and publish the two fixed-fit post clamp halves."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from probe_base_station import islands

HERE = Path(__file__).resolve().parent
SCAD = HERE / "post_mount.scad"
CHECK_MESH = HERE.parent / "mounts" / "check_mesh.py"
PRINTS = ("frame_print", "mechanisms_print")


def export(out: Path, part: str, *options: str, empty: bool = False, source: Path = SCAD) -> None:
    args = ["openscad", "--hardwarnings", "-o", str(out), "-D", f'part="{part}"', *options]
    if out.suffix == ".stl":
        args.extend(("--export-format", "binstl"))
    else:
        args[:0] = ["xvfb-run", "-a"]
    result = subprocess.run([*args, str(source)], capture_output=True, text=True, timeout=90)
    log = result.stdout + result.stderr
    if empty:
        valid = result.returncode == 1 and "Current top level object is empty" in log
    else:
        valid = result.returncode == 0 and out.is_file()
    if not valid or "WARNING:" in log or "ERROR:" in log:
        raise RuntimeError(f"{part}: unexpected geometry result:\n{log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="post-mount-") as tmp:
        stage = Path(tmp)
        printed = [(stage / f"post_mount_{part}.stl", part) for part in PRINTS]
        box_probe = stage / "box_probe.scad"
        box_probe.write_text(
            f"use <{SCAD}>\nuse <{HERE / 'base_station_enclosure.scad'}>\n"
            "box_drop_mm = 0;\n"
            # The printed base for this mount: the flat-floor base with the hanger, whose posts
            # stand on its print bed, 11.5 mm under the box floor (2026-12-21).
            "module seated_box() post_box_pose(enclosure_depth_mm())"
            " { base(flat_floor = true); lid(); }\n"
            "intersection() {\n"
            "    post_mount_rigid_seat();\n"
            "    if (box_drop_mm > 0) minkowski() {\n"
            "        intersection() { seated_box(); post_mount_drop_region(); }\n"
            "        translate([-0.001, -0.001, 0.01]) cube([0.002, 0.002, box_drop_mm - 0.01]);\n"
            "    } else translate([0, 0, 0.01]) seated_box();\n"
            "}\n"
        )
        probes = (
            ("pole_probe", ("-D", "probe_post_side_mm=96.65"), True),
            ("pole_probe", ("-D", "probe_post_side_mm=97.05"), False),
            ("seam_probe", (), True),
            ("hold_probe", (), False),
            ("rail_wall_probe", (), True),
            # The old rail position left only 1 mm alongside the socket.
            ("rail_wall_probe", ("-D", "rail_x=outer+1"), False),
            ("lift_hold_probe", (), False),
            ("seat_stop_probe", (), False),
            ("release_probe", (), True),
            ("saddle_probe", (), True),
            ("saddle_keepout_probe", (), True),
        )
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(export, path, part) for path, part in printed]
            jobs.extend(
                pool.submit(export, stage / f"{i}-{part}.stl", part, *options, empty=empty)
                for i, (part, options, empty) in enumerate(probes)
            )
            jobs.append(
                pool.submit(
                    export, stage / "box_probe.stl", "box_probe", empty=True, source=box_probe
                )
            )
            jobs.append(
                pool.submit(
                    export,
                    stage / "box_margin.stl",
                    "box_probe",
                    "-D",
                    "box_rear_clearance_mm=37",
                    empty=True,
                    source=box_probe,
                )
            )
            # The rear posts project past the box wall. Verify that a collar
            # moved into that space actually catches the interference.
            jobs.append(
                pool.submit(
                    export,
                    stage / "box_collision.stl",
                    "box_probe",
                    "-D",
                    "box_rear_clearance_mm=24",
                    source=box_probe,
                )
            )
            jobs.append(
                pool.submit(
                    export,
                    stage / "box_descent.stl",
                    "box_probe",
                    "-D",
                    "box_drop_mm=30",
                    empty=True,
                    source=box_probe,
                )
            )
            jobs.append(
                pool.submit(
                    export,
                    stage / "box_descent_collision.stl",
                    "box_probe",
                    "-D",
                    "box_drop_mm=30",
                    "-D",
                    "box_rear_clearance_mm=24",
                    source=box_probe,
                )
            )
            for job in jobs:
                job.result()
        for path, part in printed:
            subprocess.run(
                [sys.executable, str(CHECK_MESH), str(path), part, "1"], check=True, timeout=30
            )
            if starts := islands(path):
                raise ValueError(f"{part}: unsupported layer starts: {starts}")
            print(f"PASS {part}: no unsupported layer starts")
        outputs = [path for path, _ in printed]
        if not args.no_render:
            for part, suffix in (("assembly", "mounted"), *((p, p) for p in PRINTS)):
                preview = stage / f"prev_post_mount_{suffix}.png"
                export(
                    preview,
                    part,
                    "--viewall",
                    "--autocenter",
                    "--imgsize=1200,900",
                    "--colorscheme=Tomorrow",
                    "--camera=0,0,0,56,0,27,0",
                )
                outputs.append(preview)
        for path in outputs:
            shutil.copyfile(path, HERE / path.name)
    print(
        "PASS square fit, dovetail capture and wall thickness, latch, box descent and mesh checks"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
