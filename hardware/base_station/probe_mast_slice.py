#!/usr/bin/env python3
"""Run the mast and dock checks without the full enclosure build and sweep."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from probe_base_station import (  # noqa: E402
    SCAD,
    echo_fields,
    mast_dock_cases,
    mast_print_layout_ok,
    scad,
)

CASES = [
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
CASES += mast_dock_cases(echo_fields(_log, "DOCKGATE"))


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
        assert mast_print_layout_ok(stl), "mast print layout failed"

        total = len(results)
        print(f"\n{total - failed}/{total} mast probes passed")
        if failed:
            sys.exit(1)
