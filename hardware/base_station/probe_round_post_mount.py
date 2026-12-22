#!/usr/bin/env python3
"""Verify the round-pole clamp and publish its rear jaws and keys as bed-down STLs.

The front jaw prints as part of the box (base_station_enclosure.scad, "print_round"); here it
closes with each rear jaw round the pole gauge. Its clearances to the box are
probe_base_station.py's.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from probe_base_station import islands
from probe_post_mount import CHECK_MESH, export

HERE = Path(__file__).resolve().parent
SCAD = HERE / "round_post_mount.scad"
# Preserve the original filename labels; gauge dimensions are independent of the CAD source.
SIZES = {"11_5": (10.925, 88.33), "8": (7.60, 61.45)}
PROBES = {
    "pole_clearance": True,
    "pole_contact": False,
    "key_insert": True,
    "key_seated": True,
    "key_locked_left": False,
    "key_locked_right": False,
    "key_draws_jaws": False,
    "key_release": True,
    "key_side_pull_left": False,
    "key_side_pull_right": False,
    "key_side_pull_top_left": False,
    "key_side_pull_top_right": False,
}


def main() -> None:
    with TemporaryDirectory(prefix="round-post-mount-") as tmp:
        stage = Path(tmp)
        probe = stage / "probe.scad"
        probe.write_text(
            f"use <{SCAD}>\n"
            "travel = 0.62;\n"
            "module gauge(extra) translate([0, 52 + diameter_mm / 2, -1])\n"
            "    cylinder(r = diameter_mm / 2 + extra, h = round_collar_h() + 2, $fn = 192);\n"
            'if (part == "pole_clearance" || part == "pole_contact") intersection() {\n'
            "    closed_jaws(size_in, travel);\n"
            '    gauge(part == "pole_clearance" ? 0.015 : 0.25);\n'
            "}\n"
            'else if (part == "key_insert") intersection() {\n'
            "    closed_jaws(size_in, travel);\n"
            "    for (depth = [round_key_depth():7:round_collar_h() - 1])\n"
            "        placed_keys(size_in, depth, angle = 4.5);\n"
            "}\n"
            'else if (part == "key_seated" || part == "key_release"\n'
            '         || part == "key_locked_left" || part == "key_locked_right")\n'
            "intersection() {\n"
            "    closed_jaws(size_in, travel);\n"
            '    sides = part == "key_locked_left" ? [-1] :\n'
            '            part == "key_locked_right" ? [1] : [-1, 1];\n'
            '    placed_keys(size_in, round_key_depth() + (part == "key_seated" ? 0 : 0.8),\n'
            '                angle = part == "key_release" ? 4.5 : 0, sides = sides);\n'
            "}\n"
            'else if (part == "key_side_pull_left" || part == "key_side_pull_right"\n'
            '         || part == "key_side_pull_top_left" || part == "key_side_pull_top_right")\n'
            "intersection() {\n"
            '    side = part == "key_side_pull_left"\n'
            '           || part == "key_side_pull_top_left" ? -1 : 1;\n'
            '    top = part == "key_side_pull_top_left" || part == "key_side_pull_top_right";\n'
            "    closed_jaws(size_in, travel);\n"
            "    translate([side * 0.8, 0, 0]) placed_keys(size_in, angle = 4.5, sides = [side]);\n"
            "    // The rail flanks above the ratchet and pawl, to 1 mm under the top,\n"
            "    // or the top 15 mm alone: the box pulls the jaws apart hardest there.\n"
            "    translate([-100, 0, top ? round_collar_h() - 16 : 30])\n"
            "        cube([200, 180, top ? 15 : round_collar_h() - 31]);\n"
            "}\n"
            'else if (part == "key_draws_jaws") intersection() {\n'
            "    closed_jaws(size_in, travel = 0);\n"
            "    placed_keys(size_in, round_key_depth(), angle = 4.5);\n"
            "}\n",
            encoding="utf-8",
        )
        key_path = stage / "round_post_mount_key_print.stl"
        jaws = [
            (stage / f"round_post_mount_{label}in_rear_print.stl", "rear_print", size)
            for label, (size, _) in SIZES.items()
        ]
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(export, key_path, "key_print", source=SCAD)]
            jobs.extend(
                pool.submit(export, path, part, "-D", f"pole_circumference_in={size}", source=SCAD)
                for path, part, size in jaws
            )
            for size, diameter in SIZES.values():
                for part, empty in PROBES.items():
                    jobs.append(
                        pool.submit(
                            export,
                            stage / f"{size}-{part}.stl",
                            part,
                            "-D",
                            f"size_in={size}",
                            "-D",
                            f"diameter_mm={diameter}",
                            empty=empty,
                            source=probe,
                        )
                    )
            for job in jobs:
                job.result()

        prints = [key_path, *(path for path, _, _ in jaws)]
        for path in prints:
            subprocess.run([sys.executable, str(CHECK_MESH), str(path)], check=True, timeout=30)
            if starts := islands(path):
                raise ValueError(f"{path.stem}: unsupported layer starts: {starts}")
        for path in prints:
            shutil.copyfile(path, HERE / path.name)
        print("PASS both sizes: pole fit, lateral key capture, axial release, meshes")


if __name__ == "__main__":
    main()
