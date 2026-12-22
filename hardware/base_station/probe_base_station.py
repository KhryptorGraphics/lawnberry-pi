#!/usr/bin/env python3
"""Build and check the porch base-station enclosure (base_station_enclosure.scad).

Usage: python3 probe_base_station.py

1. Exports the print STLs: the one-piece round-pole base (the flat-floor base with the round
   clamp's front jaw, for both pole sizes), the flat-floor base with the hanger (for the square
   post's saddle), the lid (top-up, printed on supports) and its hinge pin; the 77 x 79 coupon
   box (same rim, seal, pin hinge, lid relief, clips, an antenna post, a short hanger) as base,
   lid and pin; the no-pad fit plate (the insert the boards stand on), the power box and its cord
   keeper, the bore gauge, the mount saddle (full and coupon), and the GNSS mast. The base with
   the board posts in its floor is built for the checks only.
2. Runs ../mounts/check_mesh.py on them: closed solids, bed contact, printer volume, and for the
   multi-body prints the print-in-place gate (gap >= 0.35 mm, no flat overhang over the other body).
3. Sweeps the lid open about the hinge axis in 2-degree steps, measuring closest approach within
   40 mm of the axis and excluding the latch zones (opened by hand first). The hinge must stay clear
   (> 0.3 mm) from 6 degrees until 6 degrees before the base hinge stop. Without the mast installed,
   the base stop (the lid's leaves on the base front wall) must lie past 184 degrees.
4. CSG probes: closed-box contacts/latches, board/plug/jack clearance, the hinge pin (clear when
   installed, caught 1 mm out and 1 mm in), flush clip edges and free spring relief.
   Antenna posts, on every base: each post's and bridge's footprint reaches the print bed (posts
   lifted to z = 0 leave the flat-floor base's off it: negative control); a column the jack passes
   runs from the bed to under each panel (run into the panel, it hits: negative control); the lid
   opening to 60 deg clears everything behind the back wall.
   No-pad fit plate in the flat-floor base: its footprint drops from above the rim to the floor
   clear of the base; seated, it clears the base, the floor jack and the pass-through; moved
   0.6 mm back, or 0.6 mm sideways once pushed back, it bears on the hanger backing.
   Cable room beside both boards clears the box, lid, ports and the other board, on both bases.
   Power box under the flat-floor base with the hanger and under both round-pole bases: seated
   clear and hung on its seat flanks; the gate and the slot ends hold it; it slides out only
   lifted; lifted over the gate it has its spare (POWERBOX echo) before it meets the slab; it
   clears the mast; the three-outlet cord end and both bricks fit inside; the cord keeper sits
   clear in its hole and is located by it.
   Box-to-mast dock (rail in a floor channel, thumb latch): nothing of it inside any hinge knuckle
   set's span or on the hinge pin's path (the old wall lugs fail this gate: negative control), nor
   in the lid anywhere over its 0-188 deg swing; seated it is clear of the base; it slides in the
   whole way with the latch pressed, but not with the latch at rest; pulled 0.6 mm forward the
   latch holds, and 1 mm down or sideways, or 0.6 mm back, the rail bears; pressed, the latch
   slides out clear. At least 2 mm of floor covers the standard slot; the finger's free span
   clears its rabbet through the full press and its root is bonded; the rabbet keeps a floor over
   the lumen and drains sideways. Both base variants must engage each lip independently.
   Three structural joints must seat and pull apart unbolted, pass aligned bolt gauges, and
   preserve cable clearance. Misaligned gauges must hit the socket walls.
   Mast weather gates: the old release windows are closed and both underside weeps are clear;
   the riser drips clear of the elbow seat. The hat covers the riser from above, keeps a 2 mm
   skirt gap, seats on its plate, catches after 0.2 mm, needs tab flex to pass the bumps, and
   clears the largest duct-sized cable.
   Round-pole base, both sizes: the lid closes on its rim clear of the jaw (with the cut under
   the lid's back skirt removed it hits it, closed and opening: negative controls); the rear jaw,
   both keys' paths from fully above the jaws down to seated, and the pole clear the box, the lid
   and the rear posts' antennas; the post jacks clear the base and the lid; inside, it is the
   flat-floor base, solid for solid.
5. Slice unsupported parts every 0.2 mm to check for mid-air starts. The lids and upright mast
   tubes print with slicer supports; the other three mast parts must pass without supports.
   The mast layout gate also checks upright tube dimensions and bed contact.
   The PIP gate only checks faces over the OTHER body, not a body's own starts.
6. Full-swing check (probe_swing.py) for the enclosure and coupon without the mast installed: the
   lid must close without touching the base in four hinge-play cases, and again with the clip
   straps moved outward as they ride their pegs.
   The release and open-arc runs repeat with the lid at either end of its 0.8 mm axial play:
   released straps are held out by the model's full design travel, and relaxed straps ride
   0.35 mm out where they rest on their pads. The strap offsets must cover the release travel
   the model echoes.
7. Mount interface: the hanger stub and the saddle each pass the mesh gate and the island check
   in their print poses; the box drops 30 mm onto the saddle without touching anything but the
   spring leaf; seated, it is clear, and moving it 0.6 mm in +-x, +-y or +z hits solid. The
   installed mast's and the loaded box's CAD weight and centroid stay within the dead loads the
   mount is sized for: the flat-floor box with the hanger, and the round-pole box less its jaw,
   whose own weight joins the box's in the moment that tips the pole.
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
# The lid's open stop, its leaves on the base front wall (probe_swing.py: 188 deg; the sweep must
# find it past 184). The dock and the mast must clear the lid all the way to it.
LID_SWING_DEG = 188
# The loaded box, beyond its printed parts (solid PETG, 1.27 g/cm3): (what, kg, where), `where`
# naming a box-frame y in the enclosure's LOADPOINTS echo, or the power box's centroid. Antennas
# sit on their jacks; a pigtail counts at whichever end of its route is further forward, so the
# centroid errs ahead. Every mass is ASSUMED and rounded up (README "Measure before printing"); the
# published figures in them are the Orange Pi 4 Pro board, 58 g (reseller listing), and the Intel
# 5300 mini card, 7 g (Intel).
BOX_HARDWARE = (
    ("Orange Pi 4 Pro with heatsink, its HaLow HAT and its own WiFi antenna", 0.14, "opi"),
    ("Intel 5300 on its M.2 adapter", 0.03, "opi"),
    ("Pi Zero 2 W, RTK HAT and HaLow HAT", 0.07, "zero"),
    ("standoffs, screws, seal cord, putty and ties", 0.07, "floor"),
    ("two HaLow antennas with their 300 mm pigtails and jacks", 0.16, "halow"),
    ("three WiFi antennas on the rear posts", 0.12, "rear"),
    ("their 500 mm pigtails and jacks", 0.06, "intel"),
    ("RTK pigtail and floor jack", 0.02, "rtk"),
    ("three-outlet socket end and the two bricks", 0.7, "power_box"),
    ("1.5 m of extension cord hanging from the keeper", 0.2, "cord"),
)
SPACING = 0.15  # surface sample spacing for the sweep
# The round-pole base's sizes: file label -> pole circumference (in), as in ROUND_POST_MOUNT.md.
ROUND_POLES = {"8": 7.60, "11_5": 10.925}


INVALID_RUN = re.compile(
    r"^(?:WARNING: (?:Ignoring unknown|undefined operation)|ERROR:).*$", re.MULTILINE
)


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
    # A stale name resolves to undef with only a warning and can silently drop geometry, and a
    # failed assertion (including an unknown part) still prints "top level object is empty":
    # either would turn a *_clear probe into a vacuous pass. Report them as failed runs instead.
    invalid = INVALID_RUN.findall(done.stderr)
    if invalid:
        return 97, "HARNESS: invalid OpenSCAD run; result rejected\n" + "\n".join(invalid)
    return done.returncode, done.stderr


def echo_fields(log: str, key: str) -> dict[str, float]:
    """Numbers after `name=` on the echo line containing `key`."""
    line = next(x for x in log.splitlines() if key in x)
    return {k: float(v) for k, v in re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", line)}


def mast_print_layout_ok(stl_path: Path) -> bool:
    """Three tubes stand end-down; the elbow, tail fitting and hat print without supports."""
    parts = trimesh.load(stl_path, force="mesh").split(only_watertight=False)
    tubes, low_parts = [], []
    for part in parts:
        if max(part.extents) > 300:
            down = (part.face_normals[:, 2] < -0.99) & (abs(part.triangles_center[:, 2]) < 0.001)
            tubes.append((float(part.extents[2]), float(part.area_faces[down].sum())))
        else:
            low_parts.append(part)
    good = (
        len(parts) == 6
        and len(tubes) == 3
        and all(abs(part.bounds[0, 2]) < 0.001 for part in parts)
        # the extension and the riser are 381 mm; the lower tube, 3 in longer, 457.2 mm
        and all(
            abs(height - expected) < 0.15
            for height, expected in zip(
                sorted(height for height, _ in tubes), (381, 381, 457.2), strict=True
            )
        )
        and all(
            area >= minimum
            for area, minimum in zip(
                sorted(area for _, area in tubes), (275, 850, 890), strict=True
            )
        )
    )
    print(
        f"{'OK  ' if good else 'FAIL'} mast layout: {len(parts)} parts, upright tubes "
        f"(height, bed area) {[(round(h, 2), round(a)) for h, a in sorted(tubes)]}"
    )
    if not good:
        return False
    starts = _layer_islands(trimesh.util.concatenate(low_parts), 0.2)
    print(
        f"{'OK  ' if not starts else 'FAIL'} mast parts without supports: "
        f"{len(starts)} mid-air starts"
    )
    return not starts


def mast_dead_load_ok(stl_path: Path, load: dict[str, float]) -> bool:
    """The mast's CAD weight and centroid must stay within mount_interface.scad's dead load."""
    mesh = trimesh.load(stl_path, force="mesh")
    weight_n = mesh.volume * 1.27e-6 * 9.81  # solid PETG, 1.27 g/cm3
    ahead_mm = -float(mesh.center_mass[1])  # exported with the back wall's outer face at y = 0
    good = weight_n <= load["N"] and ahead_mm <= load["v"]
    print(
        f"{'OK  ' if good else 'FAIL'} mast dead load: {weight_n:.1f} N at {ahead_mm:.0f} mm "
        f"ahead of the back wall; the mount is sized for {load['N']:g} N at {load['v']:g} mm"
    )
    return good


def box_dead_load_ok(
    parts: list[Path],
    power_box: Path,
    keeper: Path,
    depth: float,
    load: dict[str, float],
    points: dict[str, float],
    label: str = "box",
    jaw: Path | None = None,
    pole_v: float = 0.0,
) -> bool:
    """The loaded box's CAD weight and centroid must stay within mount_interface.scad's dead load.

    `parts` (base, lid, plate, pin) and the power box are exported with the box frame's y: the
    printed parts as solid PETG, plus BOX_HARDWARE at the enclosure's LOADPOINTS (`points`).
    `jaw`: the round-pole base's front jaw alone, in the base's frame. It belongs to the clamp, so
    it comes off the base; the box and the jaw together must tip the pole (axis `pole_v` behind
    the back wall) no harder than the rated box would.
    """
    masses, ys = [], []
    for stl in parts:
        mesh = trimesh.load(stl, force="mesh")
        masses.append(mesh.volume * 1.27e-6)
        ys.append(float(mesh.center_mass[1]))
    if jaw is not None:
        jaw_mesh = trimesh.load(jaw, force="mesh")
        jaw_kg, jaw_y = jaw_mesh.volume * 1.27e-6, float(jaw_mesh.center_mass[1])
        ys[0] = (masses[0] * ys[0] - jaw_kg * jaw_y) / (masses[0] - jaw_kg)
        masses[0] -= jaw_kg
    pbox = trimesh.load(power_box, force="mesh")
    points = {**points, "power_box": float(pbox.center_mass[1])}
    masses += [pbox.volume * 1.27e-6, trimesh.load(keeper, force="mesh").volume * 1.27e-6]
    ys += [points["power_box"]] * 2
    for _, m, where in BOX_HARDWARE:
        masses.append(m)
        ys.append(points[where])
    kg = sum(masses)
    ahead_mm = depth - sum(m * y for m, y in zip(masses, ys, strict=True)) / kg
    good = kg * 9.81 <= load["N"] and ahead_mm <= load["v"]
    print(
        f"{'OK  ' if good else 'FAIL'} {label} dead load: {kg:.2f} kg ({kg * 9.81:.1f} N) at "
        f"{ahead_mm:.0f} mm ahead of the back wall, "
        f"{sum(m for _, m, _ in BOX_HARDWARE):.2f} kg of it assumed hardware; the mount is sized "
        f"for {load['N']:g} N at {load['v']:g} mm"
    )
    if jaw is not None:
        behind = jaw_y - depth
        tip = 9.81 * (kg * (ahead_mm + pole_v) + jaw_kg * (pole_v - behind)) / 1000
        rated = load["N"] * (load["v"] + pole_v) / 1000
        good_tip = tip <= rated
        good &= good_tip
        print(
            f"{'OK  ' if good_tip else 'FAIL'} {label} with its jaw ({jaw_kg:.2f} kg, "
            f"{behind:.0f} mm behind the back wall): {tip:.1f} N m about the pole, of the "
            f"{rated:.1f} N m the rated box gives"
        )
    return good


def power_box_cases(drop: float, spare: float) -> list[tuple[str, str, tuple[str, ...], bool]]:
    """Power box and cord keeper probes: (label, part, defines, expect solid).

    The box's gates run on every base it hangs from: the flat-floor base with the hanger and the
    round-pole base for each pole size. `drop` lifts it over the gate; it can rise `spare` more
    before anything meets the slab (POWERBOX echo)."""
    lifted, rest = f"pb_lift={drop + 0.05}", "pb_lift=0.05"
    gates = [
        (
            f"power box clear lifted {drop + spare - 0.05:g} mm (gate lift + spare)",
            "probe_power_box",
            (f"pb_lift={drop + spare - 0.05}",),
            False,
        ),
        (
            f"power box meets the slab lifted {drop + spare + 0.05:g} mm",
            "probe_power_box",
            (f"pb_lift={drop + spare + 0.05}",),
            True,
        ),
        ("power box seated clear", "probe_power_box", (rest,), False),
        ("power box hangs on the seat flanks", "probe_power_box", ("pb_lift=-0.05",), True),
        ("gate holds the power box pulled 1 mm", "probe_power_box", (rest, "pb_dy=-1"), True),
        ("slot ends stop the power box pushed 1 mm", "probe_power_box", (rest, "pb_dy=1"), True),
        ("power box slides in and out lifted", "probe_power_box_path", (lifted,), False),
        ("power box cannot slide out unlifted", "probe_power_box_path", (rest,), True),
    ]
    bases = [("", ())] + [
        (f" (round-pole base, {size} in pole)", (f"pb_pole={size}",))
        for size in ROUND_POLES.values()
    ]
    return [
        (label + where, part, defs + pole, expect)
        for where, pole in bases
        for label, part, defs, expect in gates
    ] + [
        ("cord keeper seated clear", "probe_cord_keeper", (), False),
        ("cord keeper located by the hole", "probe_cord_keeper", ("pb_keep_dx=1",), True),
    ]


def dock_cases(gate: dict[str, float]) -> list[tuple[str, tuple[str, ...], bool]]:
    """probe_dock_vs_base cases: (label, defines, expect solid). `gate` is the DOCKGATE echo."""
    press = f"dock_deg={gate['press']}"
    clear = [
        ("seated clear", ()),
        ("inserts with the latch pressed", (press, f"dock_sweep={gate['insert']}")),
        (
            "releases with the latch pressed",
            ("dock_rail=false", press, f"dock_sweep={gate['release']}"),
        ),
    ]
    # 3 mm forward the resting latch is in the channel's way: insertion needs the press.
    held = [
        ("needs the press to insert", ("dock_rail=false", "dock_shift=[0,-3,0]")),
        ("latch holds pulled 0.6 mm forward", ("dock_rail=false", "dock_shift=[0,-0.6,0]")),
        ("rail stops pushed 0.6 mm back", ("dock_finger=false", "dock_shift=[0,0.6,0]")),
        ("rail holds pulled 1 mm down", ("dock_finger=false", "dock_shift=[0,0,-1]")),
        ("rail holds pushed 1 mm +x", ("dock_finger=false", "dock_shift=[1,0,0]")),
        ("rail holds pushed 1 mm -x", ("dock_finger=false", "dock_shift=[-1,0,0]")),
    ]
    return [(n, d, False) for n, d in clear] + [(n, d, True) for n, d in held]


def mast_dock_cases(gate: dict[str, float]) -> list[tuple[str, str, tuple[str, ...], bool]]:
    """Shared dock, flat-floor and bolted-joint probes for both CAD drivers."""
    flat = ("dock_flat_floor=true",)
    variants = (("standard", ()), ("underfloor", flat))
    motion = dock_cases(gate)
    return [
        *(
            (f"{base} dock {name}", "probe_dock_vs_base", (*variant, *defs), expect)
            for base, variant in variants
            for name, defs, expect in motion
        ),
        *(
            (
                f"{base} dock holds on {side} lip",
                "probe_dock_lip_hold",
                (*defs, f"dock_lip_side={n}"),
                True,
            )
            for base, defs in variants
            for side, n in (("left", -1), ("right", 1))
        ),
        ("underfloor dock roof is continuous", "probe_underfloor_dock_roof", (), False),
        (
            "underfloor mast clears just below the receiver's bearing face",
            "probe_underfloor_mast_vs_base",
            ("dock_shift=[0,0,-0.01]",),
            False,
        ),
        (
            "underfloor receiver bears on the tube when pushed up",
            "probe_underfloor_mast_vs_base",
            ("dock_shift=[0,0,0.01]",),
            True,
        ),
        ("underfloor dock and mast clear the saddle", "probe_mast_saddle_clear", flat, False),
        ("flush underside retains saddle arm seats", "probe_flush_saddle_arm_seats", (), False),
        ("underfloor dock and mast clear the ports", "probe_mast_ports_clear", flat, False),
        *(
            (
                f"underfloor lid {'contacts' if expect else 'clears'} mast at {angle} deg",
                "probe_mast_lid_clear",
                (*flat, f"mast_lid_test_angle={angle}"),
                expect,
            )
            for angle, expect in ((90, False), (128, False), (164, False), (LID_SWING_DEG, False))
        ),
        ("M4 gauges clear all three seated joints", "probe_mast_joint_bolts", (), False),
        ("cable clearance beside all three bolt webs", "probe_mast_joint_cable_clear", (), False),
        ("former release windows closed", "probe_mast_joint_windows_closed", (), False),
        ("horizontal weeps clear with joints seated", "probe_mast_joint_drains_clear", (), False),
        ("all three joints seat clear", "probe_mast_joints_seated_clear", (), False),
        (
            "unbolted joints pull free",
            "probe_mast_joints_seated_clear",
            ("mast_joint_test_gap=1",),
            False,
        ),
        *(
            (
                f"misaligned bolt hits the {name} joint wall",
                "probe_mast_joint_bolts",
                (f"mast_bolt_test_joint={i}", "mast_bolt_test_shift=4"),
                True,
            )
            for i, name in enumerate(("lower-to-extension", "extension-to-elbow", "elbow-to-riser"))
        ),
    ]


def samples_near_axis(
    mesh: trimesh.Trimesh, r_max: float, latch: tuple[float, float], axis: tuple[float, float]
) -> np.ndarray:
    c = mesh.triangles_center
    near = np.hypot(c[:, 1] - axis[0], c[:, 2] - axis[1]) < r_max
    in_latch = (np.abs(c[:, 0]) > latch[0] + 0.3) & (np.abs(c[:, 1] - latch[1]) < 14)
    sub = mesh.submesh([np.nonzero(near & ~in_latch)[0]], append=True)
    count = int(sub.area / SPACING**2)
    pts, _ = trimesh.sample.sample_surface(sub, count, seed=1)
    return np.vstack([pts, sub.vertices])


# straps held out as when released (3.0 mm nominal, 0.3 mm more) until the toe clears the 14.4 mm
# peg (about 22 deg on the coupon), to 26 deg; then relaxed, as drawn, from 24 deg to the open stop
FLEX = ["-D", "clip_flex=3.3", "--include-clips", "--min-gap", "0", "--max-deg", "26"]
WIDE = ["--min-deg", "24", "--max-deg", "184", "--step", "2", "--include-clips", "--min-gap", "0"]
# The same with the lid at either end of its 0.8 mm axial play. The strap the lid slid away from is
# held out by the full 4.1 mm design travel (3.0 + 0.8 axial + 0.3), 0.3 mm clear of the peg tip;
# the other strap sits 0.8 mm further out, toward its antenna. Let go, the first strap rests on its
# pad (0.5 mm gap), bent 0.3 mm out, so the wide run holds both straps 0.35 mm out.
FLEX_AXIAL = [
    "-D",
    "clip_flex=4.1",
    "--include-clips",
    "--min-gap",
    "0",
    "--max-deg",
    "26",
    "--axial",
    "0.8",
]
RELAXED_AXIAL = ["-D", "clip_flex=0.35", "--axial", "0.8"]
WIDE_AXIAL = [*RELAXED_AXIAL, *WIDE]


def clip_flex(args: list[str]) -> float:
    return float(next(a for a in args if a.startswith("clip_flex=")).split("=")[1])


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
    return _layer_islands(trimesh.load(stl), layer)


def _layer_islands(mesh: trimesh.Trimesh, layer: float) -> list[tuple[float, float, float, float]]:
    """Layer regions that overlap nothing in the layer below: (z, x, y, area)."""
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


def rotate(points: np.ndarray, deg: float, axis: tuple[float, float]) -> np.ndarray:
    a = np.radians(deg)
    y, z = points[:, 1] - axis[0], points[:, 2] - axis[1]
    out = points.copy()
    out[:, 1] = axis[0] + y * np.cos(a) - z * np.sin(a)
    out[:, 2] = axis[1] + y * np.sin(a) + z * np.cos(a)
    return out


def sweep(
    base_stl: Path,
    lid_stl: Path,
    latch: tuple[float, float],
    label: str,
    axis: tuple[float, float],
) -> bool:
    base = samples_near_axis(trimesh.load(base_stl), 42.0, latch, axis)
    lid = samples_near_axis(trimesh.load(lid_stl), 40.0, latch, axis)
    tree = cKDTree(base)
    rows, stop = [], 270
    for deg in range(0, 272, 2):
        d, _ = tree.query(rotate(lid, deg, axis), distance_upper_bound=3.0)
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
    print(
        f"{'OK  ' if good else 'FAIL'} insertion {label}: deepest penetration {worst:.2f} mm"
        f" (at {at:.1f} mm above the seat)"
    )
    return good


def main() -> int:
    ok = True
    swing_runs = {  # label: extra arguments to probe_swing.py
        "enclosure": [],
        "coupon": ["--coupon"],
        "enclosure, straps riding the pegs": [*FLEX],
        "coupon, straps riding the pegs": ["--coupon", *FLEX],
        "enclosure, 24 deg to the open stop, straps as drawn": [*WIDE],
        "coupon, 24 deg to the open stop, straps as drawn": ["--coupon", *WIDE],
        "enclosure, straps released, lid at either end of its axial play": [*FLEX_AXIAL],
        "coupon, straps released, lid at either end of its axial play": ["--coupon", *FLEX_AXIAL],
        "enclosure, 24 deg to the open stop, lid at either end of its axial play": [*WIDE_AXIAL],
        "coupon, 24 deg to the open stop, lid at either end of its axial play": [
            "--coupon",
            *WIDE_AXIAL,
        ],
    }
    swing_pool = ThreadPoolExecutor(max_workers=10)
    swings = {
        label: swing_pool.submit(
            subprocess.run, [sys.executable, str(SWING), *args], capture_output=True, text=True
        )
        for label, args in swing_runs.items()
    }
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        latch, axes = {}, {}
        for coupon in (False, True):
            rc, log = scad(t / f"echo_{coupon}.csg", "print", coupon)
            if rc:
                print(log)
                return 1
            axis = echo_fields(log, "HINGE axis")
            axes[coupon] = (axis["y"], axis["z"])
            zone = echo_fields(log, "LATCHZONE")
            latch[coupon] = (zone["x"], zone["y"])
            if not coupon:
                print("\n".join(x for x in log.splitlines() if x.startswith("ECHO")))
                mast_load = echo_fields(log, "MOUNTMAST")
                box_load = echo_fields(log, "MOUNTBOX")
                box_points = echo_fields(log, "LOADPOINTS")
                box_depth = float(re.search(r"BOX outer \S+ x (\S+) x", log).group(1))
                dock_gate = echo_fields(log, "DOCKGATE")
                power_box_fit = echo_fields(log, "POWERBOX")
                release = re.search(r"release (\S+) nominal / (\S+) with allowances", log)
                nominal, design = (float(v) for v in release.groups())
                if clip_flex(FLEX) < nominal + 0.3 - 1e-6 or clip_flex(FLEX_AXIAL) < design - 1e-6:
                    ok = False
                    print(
                        f"FAIL swing strap offsets {clip_flex(FLEX)} / {clip_flex(FLEX_AXIAL)} "
                        f"mm under the model's release travel {nominal} + 0.3 / {design} mm"
                    )
        exports = {
            HERE / "base_station_print_no_risers.stl": ("print_no_risers", False),
            HERE / "base_station_lid_print.stl": ("lid_print", False),
            HERE / "base_station_pin_print.stl": ("pins_print", False),
            HERE / "base_station_coupon_print.stl": ("print", True),
            HERE / "base_station_coupon_lid_print.stl": ("lid_print", True),
            HERE / "base_station_coupon_pin_print.stl": ("pins_print", True),
            HERE / "base_station_fit_plate_no_pad.stl": ("fit_plate_no_pad", False),
            HERE / "base_station_power_box_print.stl": ("power_box_print", False),
            HERE / "base_station_cord_keeper_print.stl": ("cord_keeper_print", False),
            HERE / "base_station_bore_gauge.stl": ("bore_gauge", False),
            HERE / "base_station_saddle_print.stl": ("saddle_print", False),
            HERE / "base_station_saddle_test_print.stl": ("saddle_print", True),
            HERE / "base_station_mast_print.stl": ("mast_print", False),
            t / "base.stl": ("base", False),
            t / "lid.stl": ("lid", False),
            t / "cbase.stl": ("base", True),
            t / "clid.stl": ("lid", True),
            t / "mast_installed.stl": ("mast_installed", False),
        }
        probes = {  # name: [(coupon, expect_solid)]
            "probe_closed_clear": [(False, False), (True, False)],
            "probe_closed_contact": [(False, True), (True, True)],
            "probe_latch": [(False, True), (True, True)],
            "probe_clip_edge_gap": [(False, False), (True, False)],
            "probe_clip_relief_open": [(False, False), (True, False)],
            "probe_ghosts_clear": [(False, False)],
            "probe_ghost_pairs_clear": [(False, False)],
            "probe_keepouts_clear": [(False, False)],
            "probe_plate_ghosts_clear": [(False, False)],
            "probe_power_box_mast_clear": [(False, False)],
            "probe_power_contents_clear": [(False, False)],
            "probe_fit_plate_no_pad": [(False, False)],
            "probe_fit_plate_no_pad_drop_clear": [(False, False)],
            "probe_mast_saddle_clear": [(False, False)],
            "probe_mast_ports_clear": [(False, False)],
            "probe_dock_knuckle_clear": [(False, False)],
            "probe_dock_knuckle_old_lugs": [(False, True)],  # negative control: old wall lugs
            "probe_dock_roof_sealed": [(False, False)],
            "probe_dock_finger_free": [(False, False)],
            "probe_dock_finger_rooted": [(False, True)],
            "probe_dock_pocket_floor": [(False, False)],
            "probe_dock_pocket_drains": [(False, False)],
            "probe_mast_riser_drip_seat": [(False, False)],
            "probe_mast_hat_sky_closed": [(False, False)],
            "probe_mast_hat_skirt_gap": [(False, False)],
            "probe_mast_hat_seated_clear": [(False, False)],
            "probe_mast_hat_seated_contact": [(False, True)],
            "probe_mast_hat_hold": [(False, True)],
            "probe_mast_hat_insert_clear": [(False, False)],
            "probe_mast_hat_insert_needs_flex": [(False, True)],
            "probe_mast_hat_cable_path": [(False, False)],
            "probe_hinge_pin_clear": [(False, False), (True, False)],
            "probe_hinge_pin_hold_1mm": [(False, True), (True, True)],
            "probe_hinge_pin_seat_1mm": [(False, True), (True, True)],
        }
        jobs = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for out, (part, coupon) in exports.items():
                src = SADDLE if part == "saddle_print" else SCAD
                jobs[("export", out)] = pool.submit(scad, out, part, coupon, (), src)
            # The one-piece round-pole base for each pole size, its jaw alone (the dead-load split;
            # its log carries the pole's position) and its probes, the antenna post gates included.
            jaw_jobs = {}
            for label, size in ROUND_POLES.items():
                pole = (f"round_pole_in={size}", "post_probe_base=2")
                out = HERE / f"base_station_round_{label}in_print.stl"
                jobs[("export", out)] = pool.submit(scad, out, "print_round", False, (), SCAD, pole)
                jaw_jobs[label] = pool.submit(
                    scad, t / f"round_jaw_{label}in.stl", "round_jaw", False, (), SCAD, pole
                )
                for name, expect in (
                    ("probe_round_closed_clear", False),
                    ("probe_round_closed_contact", True),
                    ("probe_round_clamp_clear", False),
                    ("probe_round_jacks_clear", False),
                    ("probe_round_inside_added", False),
                    ("probe_round_inside_removed", False),
                    ("probe_posts_on_bed", False),
                    ("probe_post_shafts_open", False),
                    ("probe_lid_swing_back_clear", False),
                ):
                    out = t / f"{name}_{label}in.stl"
                    jobs[("probe", f"{name} ({size} in pole)", False, expect)] = pool.submit(
                        scad, out, name, False, (), SCAD, pole
                    )
            jobs[
                (
                    "probe",
                    "round-pole jaw without its skirt cut hits the lid (negative control)",
                    False,
                    True,
                )
            ] = pool.submit(
                scad,
                t / "probe_round_closed_clear_nonotch.stl",
                "probe_round_closed_clear",
                False,
                (),
                SCAD,
                ("rj_notch=false",),
            )
            # The antenna post gates on the other bases, and the post gates' negative controls.
            for base_id, what, coupons in (
                (0, "standard base", (False, True)),
                (1, "flat-floor base with the hanger", (False,)),
            ):
                for name in (
                    "probe_posts_on_bed",
                    "probe_post_shafts_open",
                    "probe_lid_swing_back_clear",
                ):
                    for coupon in coupons:
                        jobs[("probe", f"{name} ({what})", coupon, False)] = pool.submit(
                            scad,
                            t / f"{name}_{base_id}_{coupon}.stl",
                            name,
                            coupon,
                            (),
                            SCAD,
                            (f"post_probe_base={base_id}",),
                        )
            for label, name, defs in (
                (
                    "posts lifted to z = 0 leave the flat-floor base's footprints off the bed",
                    "probe_posts_on_bed",
                    ("post_probe_base=1", "posts_to_bed=false"),
                ),
                (
                    "the shaft column run 0.5 mm into the panels hits them",
                    "probe_post_shafts_open",
                    ("post_probe_base=2", "post_shaft_gap=-0.5"),
                ),
                (
                    "round-pole jaw without its skirt cut hits the opening lid",
                    "probe_lid_swing_back_clear",
                    ("post_probe_base=2", "rj_notch=false"),
                ),
            ):
                jobs[("probe", f"{label} (negative control)", False, True)] = pool.submit(
                    scad, t / f"{name}_control.stl", name, False, (), SCAD, defs
                )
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
                    defs = (
                        f"mount_shift=[{shift[0]},{shift[1]},{shift[2]}]",
                        f"mount_leaf={'true' if leaf else 'false'}",
                    )
                    jobs[("probe", "mount " + name, coupon, expect)] = pool.submit(
                        scad, out, "probe_mount", coupon, (), SCAD, defs
                    )
            for name, cases in probes.items():
                for coupon, expect in cases:
                    out = t / f"{name}_{coupon}.stl"
                    jobs[("probe", name, coupon, expect)] = pool.submit(scad, out, name, coupon)
            # The no-pad fit plate has fp_c = 0.5 mm all round: moved 0.6 mm back, or 0.6 mm
            # sideways once pushed back, it meets the hanger backing it is notched around.
            for dx, dy in ((0, 0.6), (0.6, 0.4), (-0.6, 0.4)):
                label = f"no-pad fit plate moved ({dx}, {dy}) meets the hanger backing"
                jobs[("probe", label, False, True)] = pool.submit(
                    scad,
                    t / f"probe_fit_plate_no_pad_{dx}_{dy}.stl",
                    "probe_fit_plate_no_pad",
                    False,
                    (),
                    SCAD,
                    (f"fp_shift=[{dx},{dy}]",),
                )
            for i, (label, part, defs, expect) in enumerate(mast_dock_cases(dock_gate)):
                out = t / f"probe_dock_{i}.stl"
                jobs[("probe", label, False, expect)] = pool.submit(scad, out, part, defs=defs)
            pb_cases = power_box_cases(power_box_fit["drop"], power_box_fit["spare"])
            for i, (label, part, defs, expect) in enumerate(pb_cases):
                out = t / f"probe_power_{i}.stl"
                jobs[("probe", label, False, expect)] = pool.submit(scad, out, part, defs=defs)
            for angle in range(0, LID_SWING_DEG + 1, 4):
                out = t / f"probe_dock_lid_{angle}.stl"
                jobs[("probe", f"dock/lid clearance at {angle} deg", False, False)] = pool.submit(
                    scad,
                    out,
                    "probe_dock_lid_clear",
                    False,
                    (),
                    SCAD,
                    (f"mast_lid_test_angle={angle}",),
                )
            # The deeper box's hinge is high above the mast: the lid passes its 46 mm box stop
            # wedge and swings to its open stop clear of the whole mast.
            for angle in range(0, LID_SWING_DEG + 1, 4):
                out = t / f"probe_mast_lid_{angle}.stl"
                jobs[("probe", f"mast/lid clearance at {angle} deg", False, False)] = pool.submit(
                    scad,
                    out,
                    "probe_mast_lid_clear",
                    False,
                    (),
                    SCAD,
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
            *((HERE / f"base_station_round_{label}in_print.stl", 1) for label in ROUND_POLES),
            (HERE / "base_station_print_no_risers.stl", 1),
            (HERE / "base_station_lid_print.stl", 1),
            (HERE / "base_station_pin_print.stl", 1),
            (HERE / "base_station_coupon_print.stl", 1),
            (HERE / "base_station_coupon_lid_print.stl", 1),
            (HERE / "base_station_coupon_pin_print.stl", 1),
            (HERE / "base_station_fit_plate_no_pad.stl", 1),
            (HERE / "base_station_power_box_print.stl", 1),
            (HERE / "base_station_cord_keeper_print.stl", 1),
            (HERE / "base_station_bore_gauge.stl", 1),
            (HERE / "base_station_saddle_print.stl", 1),
            (HERE / "base_station_saddle_test_print.stl", 1),
            (HERE / "base_station_mast_print.stl", 6),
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
            if stl == "base_station_mast_print.stl":
                ok &= mast_print_layout_ok(stl_path)
                continue
            if stl.endswith("lid_print.stl"):  # top-up on supports by design (owner 2026-11-27)
                print(f"SKIP islands {stl}: prints on supports")
                continue
            starts = islands(stl_path)
            ok &= not starts
            print(
                f"{'OK  ' if not starts else 'FAIL'} islands {stl}: {len(starts)} mid-air starts"
                + "".join(
                    f"\n     z {z:.2f} at ({x:.1f}, {y:.1f}) {a:.2f} mm2" for z, x, y, a in starts
                )
            )
        ok &= mast_dead_load_ok(t / "mast_installed.stl", mast_load)
        ok &= box_dead_load_ok(
            [
                HERE / "base_station_print_no_risers.stl",
                HERE / "base_station_lid_print.stl",
                HERE / "base_station_fit_plate_no_pad.stl",
                HERE / "base_station_pin_print.stl",
            ],
            HERE / "base_station_power_box_print.stl",
            HERE / "base_station_cord_keeper_print.stl",
            box_depth,
            box_load,
            box_points,
            "flat-floor box (hanger)",
        )
        for label, size in ROUND_POLES.items():
            rc, log = jaw_jobs[label].result()
            if rc:
                ok = False
                print(f"FAIL export round_jaw_{label}in.stl:\n{log}")
                continue
            ok &= box_dead_load_ok(
                [
                    HERE / f"base_station_round_{label}in_print.stl",
                    HERE / "base_station_lid_print.stl",
                    HERE / "base_station_fit_plate_no_pad.stl",
                    HERE / "base_station_pin_print.stl",
                ],
                HERE / "base_station_power_box_print.stl",
                HERE / "base_station_cord_keeper_print.stl",
                box_depth,
                box_load,
                box_points,
                f"round-pole box ({size} in pole)",
                t / f"round_jaw_{label}in.stl",
                echo_fields(log, "ROUNDJAW")["pole_v"],
            )
        ok &= sweep(t / "base.stl", t / "lid.stl", latch[False], "enclosure", axes[False])
        ok &= sweep(t / "cbase.stl", t / "clid.stl", latch[True], "coupon", axes[True])
        for c, what in (("", "enclosure"), ("c", "coupon")):
            ok &= insertion(
                t / f"{c}stub.stl",
                t / f"{c}saddle_noleaf.stl",
                f"{what} hanger onto the saddle without its leaf",
            )
            ok &= insertion(
                t / f"{c}stub_nolug.stl",
                t / f"{c}saddle.stl",
                f"{what} hanger without its lug onto the whole saddle",
            )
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
        "prev_base_station_section.png": ("section", False, "-400,110,75,68,110,75", ()),
        # cut through the right antenna tower and its tunnel, seen from the front
        "prev_base_station_tower.png": ("tower_section", False, "125,-330,60,125,68,60", ()),
        "prev_base_station_print.png": ("print_round", False, "0,0,0,55,0,205,0", fit),
        "prev_base_station_lid_print.png": ("lid_print", False, "0,0,0,55,0,25,0", fit),
        "prev_base_station_fit_plate.png": ("fit_plate_no_pad", False, "0,0,0,40,0,20,0", fit),
        "prev_base_station_mast_print.png": ("mast_print", False, "135,100,190,55,0,205,1300", ()),
        "prev_base_station_mast_assembly.png": (
            "mast_assembly",
            False,
            "0,-300,175,65,0,25,2100",
            (),
        ),
        # hat and riser top cut at y = 0, seen from -y; the dock from front-left-above, and the
        # same cut 30 mm behind the box front face, seen from the front
        "prev_base_station_mast_hat.png": ("mast_hat_section", False, "0,-260,365,0,0,365", ()),
        "prev_base_station_mast_dock.png": ("mast_dock_view", False, "-230,-220,110,-65,20,-5", ()),
        "prev_base_station_mast_dock_section.png": (
            "mast_dock_section",
            False,
            "-72,-200,-5,-72,30,-5",
            (),
        ),
        "prev_base_station_bore_gauge.png": ("bore_gauge", False, "0,0,0,45,0,20,0", fit),
        "prev_base_station_coupon.png": ("print", True, "0,0,0,55,0,25,0", fit),
        # 2026-11-23: a clip cut across (seen from the back), the box on its saddle from behind,
        # a side cut through the relieved back skirt + hanger + saddle, and the saddle print
        "prev_base_station_clip.png": ("clip_section", False, "130,450,95,130,147,95", ()),
        "prev_base_station_mounted.png": ("mounted", False, "0,0,0,70,0,150,0", fit),
        # 2026-12-21: the round-pole base on its pole with the rear jaw and keys, from behind
        "prev_base_station_round_mounted.png": ("round_mounted", False, "0,0,0,62,0,210,0", fit),
        "prev_base_station_relief.png": ("back_section", False, "-420,224,60,3,224,60", ()),
        # 2026-12-15: the flat-floor base with the boards on the no-pad plate and the power box
        # hung under it (the three-outlet cord end and both bricks in green), seen from below the
        # front
        "prev_base_station_power_box.png": ("power_box_view", False, "0,0,0,100,0,215,0", fit),
        # the same base from above, front edge down: the boards (green) and their cable room (red)
        "prev_base_station_layout.png": (
            "layout",
            False,
            "0,0,0,0,0,0,0",
            (*fit, "--projection=ortho"),
        ),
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
