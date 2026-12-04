#!/usr/bin/env python3
"""Reproducible mast-only probe slice including lid/saddle clearance gates.

Intentional partial-suite helper for mast geometry validation only; not part of
the full probe_base_station.py driver. Imports are runtime-resolved from the
sibling probe_base_station module.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from probe_base_station import (  # noqa: E402
    SCAD,
    dock_cases,
    echo_fields,
    islands,
    mast_lever_cases,
    mast_lever_count,
    mast_section_lengths_ok,
    mast_tubes_on_bed,
    scad,
)

CASES = [
    ("exposed socket tops closed", "probe_mast_exposed_tops_closed", (), False),
    ("exposed bottom windows open", "probe_mast_exposed_bottom_windows_open", (), True),
    ("exposed joints seated clear", "probe_mast_joints_seated_clear", (), False),
    ("extension tooth hold 1 mm", "probe_mast_extension_hold_1mm", (), True),
    ("elbow tooth hold 1 mm", "probe_mast_elbow_hold_1mm", (), True),
    ("riser drip seat", "probe_mast_riser_drip_seat", (), False),
    ("hat covers riser from above", "probe_mast_hat_sky_closed", (), False),
    ("hat skirt gap >= 2 mm", "probe_mast_hat_skirt_gap", (), False),
    ("hat seated clear", "probe_mast_hat_seated_clear", (), False),
    ("hat seats on plate", "probe_mast_hat_seated_contact", (), True),
    ("hat hold 0.5 mm", "probe_mast_hat_hold", (), True),
    ("hat tabs pass bumps flexed", "probe_mast_hat_insert_clear", (), False),
    ("hat tabs need flex", "probe_mast_hat_insert_needs_flex", (), True),
    ("hat cable path clear", "probe_mast_hat_cable_path", (), False),
    ("lid clearance", "probe_mast_lid_clear", (), False),
    ("saddle clearance", "probe_mast_saddle_clear", (), False),
    ("ports clearance", "probe_mast_ports_clear", (), False),
]
CASES += [
    ("dock clears the hinge knuckles and pin path", "probe_dock_knuckle_clear", (), False),
    (
        "old wall lugs hit the knuckle keep-out (negative control)",
        "probe_dock_knuckle_old_lugs",
        (),
        True,
    ),
    ("dock channel roof sealed", "probe_dock_roof_sealed", (), False),
    ("latch finger free span clear", "probe_dock_finger_free", (), False),
    ("latch finger root bonded", "probe_dock_finger_rooted", (), True),
    ("latch rabbet floor over lumen", "probe_dock_pocket_floor", (), False),
    ("latch rabbet drains", "probe_dock_pocket_drains", (), False),
]
with TemporaryDirectory() as _tmp:
    _rc, _log = scad(Path(_tmp) / "echo.csg", "print")
DOCK_GATE = echo_fields(_log, "DOCKGATE")
CASES += [(f"dock {n}", "probe_dock_vs_base", d, e) for n, d, e in dock_cases(DOCK_GATE)]
CASES += mast_lever_cases(mast_lever_count())


def _run(item_with_tmp):
    (idx, (name, part, defs, expect_solid)), tmp = item_with_tmp
    rc, log = scad(Path(tmp) / f"{idx}.stl", part, False, (), SCAD, defs)
    solid = rc == 0 and "Top level object is a 3D object" in log
    empty = (
        "top level object is empty" in log.lower()
        or "current top level object is empty" in log.lower()
    )
    passed = solid if expect_solid else empty
    return passed, name, solid, rc, log


if __name__ == "__main__":
    with TemporaryDirectory(prefix="mast-slice-") as tmp:
        items = [(item, tmp) for item in enumerate(CASES)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_run, items))

        failed = 0
        for passed, name, solid, rc, log in results:
            status = "contact" if solid else ("empty" if "empty" in log.lower() else f"rc={rc}")
            tag = "PASS" if passed else "FAIL"
            print(f"{tag} {name}: {status}")
            if not passed:
                print(log[-1500:])
                failed += 1

        stl = BASE / "base_station_mast_print.stl"
        starts = islands(stl)
        print(f"{stl.name}: mid-air starts {len(starts)}")
        assert not starts, f"{len(starts)} mid-air starts"
        assert mast_section_lengths_ok(stl), "tube length check failed"
        assert mast_tubes_on_bed(stl), "tube bed contact check failed"

        total = len(results)
        print(f"\n{total - failed}/{total} mast probes passed")
        if failed:
            sys.exit(1)
