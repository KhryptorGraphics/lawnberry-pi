#!/usr/bin/env python3
"""Build and check the porch base-station enclosure (base_station_enclosure.scad).

Usage: python3 probe_base_station.py

1. Exports the print STLs: the enclosure (one print-in-place job, 2 bodies), the 77 x 79 coupon
   box (same rim, seal, hinge, lid relief, clips, a short hanger), the 1.6 mm fit plate, the bore
   gauge, and the mount saddle (full and the small test piece for the coupon).
2. Runs ../mounts/check_mesh.py on them: closed solids, bed contact, printer volume, and for the
   2-body prints the print-in-place gate (gap >= 0.35 mm, no flat overhang over the other body).
3. Sweeps the lid open about the hinge axis in 2-degree steps, measuring closest approach within
   40 mm of the axis and excluding the latch zones (opened by hand first). The hinge must stay clear
   (> 0.3 mm) from 6 degrees until 6 degrees before the base hinge stop. Without the mast installed,
   the base stop must lie past the 180-degree print pose.
4. CSG probes: closed-box contacts/latches, board/plug/jack clearance, hinge lugs clear in print pose,
   mast clearance versus saddle/ports and lid every 2 degrees through 128, then stop contact at 130/132.
5. Island check on every print STL: sliced every 0.2 mm, each region of a layer must overlap the
   layer below. A region that does not starts in mid-air (the PIP gate only checks faces over
   the OTHER body, not a body's own unsupported starts).
6. Full-swing check (probe_swing.py) for the enclosure and coupon without the mast installed: the lid must close
   without touching the base in four hinge-play cases, and again with the clip straps moved outward as they ride their pegs.
7. Mount interface: the hanger stub and the saddle each pass the mesh gate and the island check
   in their print poses; the box drops 30 mm onto the saddle without touching anything but the
   spring leaf; seated, it is clear, and moving it 0.6 mm in +-x, +-y or +z hits solid.
8. Renders the previews.

Exit status 1 if any check fails. Not a substitute for the coupon print: the gate is geometric.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
SCAD = HERE / "base_station_enclosure.scad"
SADDLE = HERE / "mount_saddle.scad"
SWING = HERE / "probe_swing.py"
CHECK_MESH = HERE.parent / "mounts" / "check_mesh.py"
Y_A, Z_A = -7.6, 25.0  # hinge axis (scad: y_a, z_a); checked against the echo
MAST_LID_STOP_DEG = 130  # The installed front carrier physically stops the lid at this angle.
SPACING = 0.15  # surface sample spacing for the sweep


def scad(
    out: Path,
    part: str,
    coupon: bool = False,
    extra: tuple[str, ...] = (),
    src: Path = SCAD,
    defs: tuple[str, ...] = (),
) -> tuple[int, str]:
    for d in defs:
        extra = ("-D", d, *extra)
    if out.suffix == ".stl":  # check_mesh.py reads binary STL; OpenSCAD 2021 defaults to ASCII
        extra = ("--export-format", "binstl", *extra)
    cmd = [
        "openscad",
        "-o",
        str(out),
        "-D",
        f'part="{part}"',
        "-D",
        f"coupon={'true' if coupon else 'false'}",
        *extra,
        str(src),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True)
    return done.returncode, done.stderr


def echo_fields(log: str, key: str) -> dict[str, float]:
    """Numbers after `name=` on the echo line containing `key`."""
    line = next(x for x in log.splitlines() if key in x)
    return {k: float(v) for k, v in re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", line)}


def mast_section_lengths_ok(stl_path: Path) -> bool:
    parts = trimesh.load(stl_path, force="mesh").split(only_watertight=False)
    lengths = sorted(
        float(max(part.extents)) for part in parts if float(max(part.extents)) > 300
    )
    good = len(lengths) == 2 and all(abs(length - 381.0) < 0.1 for length in lengths)
    print(f'{"OK  " if good else "FAIL"} mast tube lengths: {lengths} mm; expected 2 x 381')
    return good


def samples_near_axis(
    mesh: trimesh.Trimesh, r_max: float, latch: tuple[float, float]
) -> np.ndarray:
    c = mesh.triangles_center
    near = np.hypot(c[:, 1] - Y_A, c[:, 2] - Z_A) < r_max
    in_latch = (np.abs(c[:, 0]) > latch[0] + 0.3) & (np.abs(c[:, 1] - latch[1]) < 14)
    sub = mesh.submesh([np.nonzero(near & ~in_latch)[0]], append=True)
    count = int(sub.area / SPACING**2)
    pts, _ = trimesh.sample.sample_surface(sub, count, seed=1)
    return np.vstack([pts, sub.vertices])


# straps moved out as on the pegs, to 20 deg (they are clear of the pegs by 18); then as drawn
FLEX = ["-D", "clip_flex=2.5", "--include-clips", "--min-gap", "0", "--max-deg", "20"]
WIDE = ["--min-deg", "18", "--max-deg", "184", "--step", "2", "--include-clips", "--min-gap", "0"]
# Mount interface CSG probes: (name, box shift, saddle leaf present, expect a solid = contact)
MOUNT_PROBES = [
    ("seated clear", (0, 0, 0.01), True, False),
    ("+x 0.6 held", (0.6, 0, 0.01), True, True),
    ("-x 0.6 held", (-0.6, 0, 0.01), True, True),
    ("+y 0.6 held", (0, 0.6, 0.01), True, True),
    ("-y 0.6 held", (0, -0.6, 0.01), True, True),
    ("+z 0.6 held by the leaf", (0, 0, 0.6), True, True),
    ("+z 0.6 free without the leaf", (0, 0, 0.6), False, False),
]


def islands(stl: Path, layer: float = 0.2) -> list[tuple[float, float, float, float]]:
    """Layer regions that overlap nothing in the layer below: (z, x, y, area)."""
    mesh = trimesh.load(stl)
    # odd offset: planes exactly on a feature boundary give degenerate sections
    zs = np.arange(0.1371, mesh.bounds[1][2], layer)
    sections = mesh.section_multiplane(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], heights=zs)
    found, below = [], None
    for z, sec in zip(zs, sections, strict=True):
        polys = [p.buffer(0) for p in sec.polygons_full] if sec is not None else []
        here = unary_union(polys) if polys else None  # union: hole loops never count
        if here is not None and below is not None:
            for g in getattr(here, "geoms", [here]):
                if g.area > 0.05 and g.intersection(below).area < 0.01:
                    found.append((float(z), g.centroid.x, g.centroid.y, g.area))
        below = here if here is not None else below
    return found


def rotate(points: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    y, z = points[:, 1] - Y_A, points[:, 2] - Z_A
    out = points.copy()
    out[:, 1] = Y_A + y * np.cos(a) - z * np.sin(a)
    out[:, 2] = Z_A + y * np.sin(a) + z * np.cos(a)
    return out


def sweep(base_stl: Path, lid_stl: Path, latch: tuple[float, float], label: str) -> bool:
    base = samples_near_axis(trimesh.load(base_stl), 42.0, latch)
    lid = samples_near_axis(trimesh.load(lid_stl), 40.0, latch)
    tree = cKDTree(base)
    rows, stop = [], 270
    for deg in range(0, 272, 2):
        d, _ = tree.query(rotate(lid, deg), distance_upper_bound=3.0)
        rows.append((deg, float(d.min())))
        if deg >= 6 and d.min() < SPACING:
            stop = deg
            break
    clear = [g for deg, g in rows if 6 <= deg <= stop - 6]
    ok = stop > 184 and bool(clear) and min(clear) > 0.3
    at = dict(rows)
    print(
        f"{'OK  ' if ok else 'FAIL'} sweep {label}: open stop at {stop} deg; "
        f"min gap 6..{stop - 6} deg {min(clear) if clear else float('nan'):.2f} mm (2/90/180 deg: "
        f"{at[2]:.2f}/{at.get(90, float('nan')):.2f}/{at.get(180, float('nan')):.2f} mm)"
    )
    return ok


def insertion(stub_stl: Path, saddle_stl: Path, label: str) -> bool:
    """Drop the hanger stub 30 mm onto the saddle in 0.5 mm steps: deepest penetration."""
    stub, saddle = trimesh.load(stub_stl), trimesh.load(saddle_stl)
    count = int(stub.area / 0.4**2)
    pts = np.vstack([trimesh.sample.sample_surface(stub, count, seed=1)[0], stub.vertices])
    tree = cKDTree(np.vstack([trimesh.sample.sample_surface(saddle, 60000, seed=1)[0]]))
    worst, at = 0.0, 0.0
    for dz in np.arange(30.0, -1e-9, -0.5):
        moved = pts + [0.0, 0.0, dz]
        d, _ = tree.query(moved, distance_upper_bound=2.0)
        near = moved[np.isfinite(d)]
        if len(near) == 0:
            continue
        pen = float(trimesh.proximity.signed_distance(saddle, near).max())
        if pen > worst:
            worst, at = pen, float(dz)
    good = worst <= 0.05
    print(f"{'OK  ' if good else 'FAIL'} insertion {label}: deepest penetration {worst:.2f} mm"
          f" (at {at:.1f} mm above the seat)")
    return good


def main() -> int:
    ok = True
    swing_runs = {  # label: extra arguments to probe_swing.py
        "enclosure": [],
        "coupon": ["--coupon"],
        "enclosure, straps riding the pegs": [*FLEX],
        "coupon, straps riding the pegs": ["--coupon", *FLEX],
        "enclosure, 18 deg to the open stop, straps as drawn": [*WIDE],
        "coupon, 18 deg to the open stop, straps as drawn": ["--coupon", *WIDE],
    }
    swing_pool = ThreadPoolExecutor(max_workers=6)
    swings = {
        label: swing_pool.submit(
            subprocess.run, [sys.executable, str(SWING), *args], capture_output=True, text=True
        )
        for label, args in swing_runs.items()
    }
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        latch = {}
        for coupon in (False, True):
            rc, log = scad(t / f"echo_{coupon}.csg", "print", coupon)
            if rc:
                print(log)
                return 1
            axis = echo_fields(log, "HINGE axis")
            if (axis["y"], axis["z"]) != (Y_A, Z_A):
                print(f"FAIL hinge axis in the scad moved: {axis}; update Y_A, Z_A")
                return 1
            zone = echo_fields(log, "LATCHZONE")
            latch[coupon] = (zone["x"], zone["y"])
            if not coupon:
                print("\n".join(x for x in log.splitlines() if x.startswith("ECHO")))
        exports = {
            HERE / "base_station_print.stl": ("print", False),
            HERE / "base_station_coupon_print.stl": ("print", True),
            HERE / "base_station_fit_plate.stl": ("fit_plate", False),
            HERE / "base_station_bore_gauge.stl": ("bore_gauge", False),
            HERE / "base_station_saddle_print.stl": ("saddle_print", False),
            HERE / "base_station_saddle_test_print.stl": ("saddle_print", True),
            HERE / "base_station_mast_print.stl": ("mast_print", False),
            t / "base.stl": ("base", False),
            t / "lid.stl": ("lid", False),
            t / "cbase.stl": ("base", True),
            t / "clid.stl": ("lid", True),
        }
        probes = {  # name: [(coupon, expect_solid)]
            "probe_closed_clear": [(False, False), (True, False)],
            "probe_closed_contact": [(False, True), (True, True)],
            "probe_latch": [(False, True), (True, True)],
            "probe_ghosts_clear": [(False, False)],
            "probe_ghost_pairs_clear": [(False, False)],
            "probe_mast_saddle_clear": [(False, False)],
            "probe_mast_ports_clear": [(False, False)],
            "probe_mast_lugs_pip_clear": [(False, False)],
        }
        jobs = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for out, (part, coupon) in exports.items():
                src = SADDLE if part == "saddle_print" else SCAD
                jobs[("export", out)] = pool.submit(scad, out, part, coupon, (), src)
            for coupon in (False, True):  # mount interface: stub and saddle meshes, CSG probes
                c = "c" if coupon else ""
                for name, part, defs in [
                    ("stub", "hanger_stub", ()),
                    ("stub_nolug", "hanger_stub", ("stub_lug=false",)),
                    ("saddle", "saddle_at_box", ()),
                    ("saddle_noleaf", "saddle_noleaf_at_box", ()),
                ]:
                    out = t / f"{c}{name}.stl"
                    jobs[("export", out)] = pool.submit(scad, out, part, coupon, (), SCAD, defs)
                for name, shift, leaf, expect in MOUNT_PROBES:
                    out = t / f"mount_{c}{name.replace(' ', '_')}.stl"
                    defs = (f"mount_shift=[{shift[0]},{shift[1]},{shift[2]}]",
                            f"mount_leaf={'true' if leaf else 'false'}")
                    jobs[("probe", "mount " + name, coupon, expect)] = pool.submit(
                        scad, out, "probe_mount", coupon, (), SCAD, defs)
            for name, cases in probes.items():
                for coupon, expect in cases:
                    out = t / f"{name}_{coupon}.stl"
                    jobs[("probe", name, coupon, expect)] = pool.submit(scad, out, name, coupon)
            for angle in range(0, MAST_LID_STOP_DEG, 2):
                out = t / f"probe_mast_lid_{angle}.stl"
                jobs[("probe", f"mast/lid clearance at {angle} deg", False, False)] = pool.submit(
                    scad, out, "probe_mast_lid_clear", False, (), SCAD,
                    (f"mast_lid_test_angle={angle}",),
                )
            for angle in (MAST_LID_STOP_DEG, MAST_LID_STOP_DEG + 2):
                out = t / f"probe_mast_lid_stop_{angle}.stl"
                jobs[("probe", f"mast/lid stop contact at {angle} deg", False, True)] = pool.submit(
                    scad, out, "probe_mast_lid_clear", False, (), SCAD,
                    (f"mast_lid_test_angle={angle}",),
                )
        for key, job in jobs.items():
            rc, log = job.result()
            if key[0] == "export":
                if rc:
                    ok = False
                    print(f"FAIL export {key[1].name}:\n{log}")
                continue
            _, name, coupon, expect = key
            solid = rc == 0
            empty = "top level object is empty" in log
            good = solid if expect else (empty and not solid)
            ok &= good
            what = "solid (contact)" if solid else ("empty" if empty else f"error:\n{log}")
            print(f"{'OK  ' if good else 'FAIL'} {name}{' coupon' if coupon else ''}: {what}")
        for stl, bodies in [
            (HERE / "base_station_print.stl", 2),
            (HERE / "base_station_coupon_print.stl", 2),
            (HERE / "base_station_fit_plate.stl", 1),
            (HERE / "base_station_bore_gauge.stl", 1),
            (HERE / "base_station_saddle_print.stl", 1),
            (HERE / "base_station_saddle_test_print.stl", 1),
            (HERE / "base_station_mast_print.stl", 4),
            (t / "stub.stl", 1),  # the hanger as it prints with the base, floor down
            (t / "cstub.stl", 1),
        ]:
            stl_path, stl = stl, stl.name
            done = subprocess.run(
                [sys.executable, str(CHECK_MESH), str(stl_path), stl, str(bodies)],
                capture_output=True,
                text=True,
            )
            ok &= done.returncode == 0
            print(done.stdout.strip() or done.stderr.strip())
            starts = islands(stl_path)
            ok &= not starts
            print(
                f"{'OK  ' if not starts else 'FAIL'} islands {stl}: {len(starts)} mid-air starts"
                + "".join(
                    f"\n     z {z:.2f} at ({x:.1f}, {y:.1f}) {a:.2f} mm2" for z, x, y, a in starts
                )
            )
        ok &= mast_section_lengths_ok(HERE / "base_station_mast_print.stl")
        ok &= sweep(t / "base.stl", t / "lid.stl", latch[False], "enclosure")
        ok &= sweep(t / "cbase.stl", t / "clid.stl", latch[True], "coupon")
        for c, what in (("", "enclosure"), ("c", "coupon")):
            ok &= insertion(t / f"{c}stub.stl", t / f"{c}saddle_noleaf.stl",
                            f"{what} hanger onto the saddle without its leaf")
            ok &= insertion(t / f"{c}stub_nolug.stl", t / f"{c}saddle.stl",
                            f"{what} hanger without its lug onto the whole saddle")
    for label, job in swings.items():
        done = job.result()
        ok &= done.returncode == 0
        print(f"-- swing: {label}\n{done.stdout.strip() or done.stderr.strip()[-800:]}")
    fit = ("--viewall", "--autocenter")
    views = {  # png: (part, coupon, camera, framing)
        "prev_base_station_closed.png": ("closed", False, "0,0,0,62,0,210,0", fit),
        "prev_base_station_open.png": ("open", False, "0,0,0,62,0,210,0", fit),
        # cut through the right hinge's lid knuckle, seen from -x; --viewall would frame the
        # cutting cube, not the cut
        "prev_base_station_section.png": ("section", False, "-260,58,40,68,58,23", ()),
        # cut through the right antenna tower and its tunnel, seen from the front
        "prev_base_station_tower.png": ("tower_section", False, "102,-220,32,102,68,24", ()),
        "prev_base_station_print.png": ("print", False, "0,0,0,55,0,25,0", fit),
        "prev_base_station_fit_plate.png": ("fit_plate", False, "0,0,0,40,0,20,0", fit),
        "prev_base_station_mast_print.png": ("mast_print", False, "0,0,0,55,0,25,0", fit),
        "prev_base_station_mast_assembly.png": ("mast_assembly", False, "0,0,0,65,0,25,0", fit),
        "prev_base_station_bore_gauge.png": ("bore_gauge", False, "0,0,0,45,0,20,0", fit),
        "prev_base_station_coupon.png": ("print", True, "0,0,0,55,0,25,0", fit),
        # 2026-11-23: a clip cut across (seen from the back), the box on its saddle from behind,
        # a side cut through the relieved back skirt + hanger + saddle, and the saddle print
        "prev_base_station_clip.png": ("clip_section", False, "112,230,22,104,97,24", ()),
        "prev_base_station_mounted.png": ("mounted", False, "0,0,0,70,0,150,0", fit),
        "prev_base_station_relief.png": ("back_section", False, "-170,122,22,3,122,20", ()),
        "prev_base_station_saddle.png": ("saddle_print", False, "0,0,0,55,0,205,0", fit),
        "prev_base_station_saddle_test.png": ("saddle_print", True, "0,0,0,55,0,205,0", fit),
    }
    with ThreadPoolExecutor(max_workers=6) as pool:
        renders = {
            png: pool.submit(
                scad,
                HERE / png,
                part,
                coupon,
                ("--camera=" + cam, *framing, "--imgsize=1400,1000", "--colorscheme=Tomorrow"),
                SADDLE if part == "saddle_print" else SCAD,
            )
            for png, (part, coupon, cam, framing) in views.items()
        }
    for png, job in renders.items():
        rc, log = job.result()
        if rc:
            ok = False
            print(f"FAIL render {png}:\n{log}")
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
