#!/usr/bin/env python3
"""Build and check the porch base-station enclosure (base_station_enclosure.scad).

Usage: python3 probe_base_station.py

1. Exports the print STLs: the enclosure base, the lid (top-up, printed on supports) and its
   hinge pin; the 77 x 79 coupon box (same rim, seal, pin hinge, lid relief, clips, lid antenna
   port, a short hanger) as base, lid and pin; the 1.6 mm fit plate, the bore gauge, and the mount
   saddle (full and the small test piece for the coupon).
2. Runs ../mounts/check_mesh.py on them: closed solids, bed contact, printer volume, and for the
   multi-body prints the print-in-place gate (gap >= 0.35 mm, no flat overhang over the other body).
3. Sweeps the lid open about the hinge axis in 2-degree steps, measuring closest approach within
   40 mm of the axis and excluding the latch zones (opened by hand first). The hinge must stay clear
   (> 0.3 mm) from 6 degrees until 6 degrees before the base hinge stop. Without the mast installed,
   the base stop must lie past 184 degrees.
4. CSG probes: closed-box contacts/latches, board/plug/jack clearance, the hinge pin (clear when
   installed, caught 1 mm out and 1 mm in), the lid port (rain shadow, drains, cable and service
   access, no bypass with the potted seal), flush clip edges and free spring relief.
   Box-to-mast dock (rail in a floor channel, thumb latch): nothing of it inside any hinge knuckle
   set's span or on the hinge pin's path (the old wall lugs fail this gate: negative control), nor
   in the lid anywhere over its 0-184 deg swing; seated it is clear of the base; it slides in the
   whole way with the latch pressed, but not with the latch at rest; pulled 0.6 mm forward the
   latch holds, and 1 mm down or sideways, or 0.6 mm back, the rail bears; pressed, the latch
   slides out clear. The channel keeps 2 mm of floor under the box's air; the finger's free span
   clears its rabbet through the full press and its root is bonded; the rabbet keeps a floor over
   the lumen and drains sideways.
   Mast weather gates: exposed horizontal sockets have no top window; the riser drips clear of
   the elbow seat; the hat covers the riser from above, keeps a 2 mm skirt gap, seats on its
   plate, catches after 0.2 mm, needs tab flex to pass the bumps, and clears the largest
   duct-sized cable.
   Window levers: closed, each cover pad spans its socket window (open: solid, negative control);
   open, each window keeps a clear release sight line; swung open -> closed the free way they clear
   every host (the wrong way hits); slid along its pin, each lever meets its capture head.
5. Island check on every print STL except the two lids, which print top-up on supports: sliced
   every 0.2 mm, each region of a layer must overlap the layer below. A region that does not
   starts in mid-air (the PIP gate only checks faces over the OTHER body, not a body's own starts).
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
   installed mast's CAD weight and centroid stay within the dead load the mount is sized for.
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
Y_A, Z_A = -8.0, 25.0  # hinge axis (scad: y_a, z_a); checked against the echo
MAST_LID_STOP_DEG = 130  # The installed mast's lid stop physically stops the lid at this angle.
LID_SWING_DEG = 184  # without the mast the base hinge stop lies past this; the dock must clear it
SPACING = 0.15  # surface sample spacing for the sweep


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


def mast_section_lengths_ok(stl_path: Path) -> bool:
    parts = trimesh.load(stl_path, force="mesh").split(only_watertight=False)
    lengths = sorted(float(max(part.extents)) for part in parts if float(max(part.extents)) > 300)
    good = len(lengths) == 3 and all(abs(length - 381.0) < 0.15 for length in lengths)
    print(f"{'OK  ' if good else 'FAIL'} mast tube lengths: {lengths} mm; expected 3 x 381")
    return good


def mast_tubes_on_bed(stl_path: Path, min_area_mm2: float = 14000.0) -> bool:
    """Each 381 mm tube must rest on a full face: no long tube may float above the bed."""
    parts = trimesh.load(stl_path, force="mesh").split(only_watertight=False)
    areas = []
    for part in parts:
        if float(max(part.extents)) <= 300:
            continue
        down = (part.face_normals[:, 2] < -0.99) & (part.triangles_center[:, 2] < 0.05)
        areas.append(round(float(part.area_faces[down].sum())))
    good = len(areas) == 3 and min(areas) >= min_area_mm2
    print(
        f"{'OK  ' if good else 'FAIL'} mast tube bed contact: {sorted(areas)} mm2; "
        f"each >= {min_area_mm2:.0f}"
    )
    return good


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


def mast_lever_count() -> int:
    """Window levers in the installed mast (len(mast_switch_sites), echoed by the scad)."""
    with tempfile.TemporaryDirectory() as tmp:
        rc, log = scad(Path(tmp) / "levers.csg", "pins_print")
    if rc:
        raise RuntimeError(log)
    return int(echo_fields(log, "MASTLEVERS")["n"])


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


def mast_lever_cases(levers: int) -> list[tuple[str, str, tuple[str, ...], bool]]:
    """(label, part, defines, expect_solid): the window-lever gates and their negative controls."""
    return [
        ("closed levers cover their windows", "probe_mast_lever_cover", (), False),
        (
            "open levers leave the cover gate solid",
            "probe_mast_lever_cover",
            ("mast_lever_test_deg=0",),
            True,
        ),
        (
            "open levers keep each window's release sight line clear",
            "probe_mast_lever_open_windows",
            (),
            False,
        ),
        (
            "levers swing open -> closed clear of every host",
            "probe_mast_lever_swing_clear",
            (),
            False,
        ),
        (
            "levers swung the wrong way hit",
            "probe_mast_lever_swing_clear",
            ("mast_lever_swing_sign=-1",),
            True,
        ),
    ] + [
        (
            f"lever {i} slid along its pin meets its capture head",
            "probe_mast_lever_captive",
            (f"mast_lever_test_site={i}",),
            True,
        )
        for i in range(levers)
    ]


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
WIDE_AXIAL = ["-D", "clip_flex=0.35", "--axial", "0.8", *WIDE]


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
                mast_load = echo_fields(log, "MOUNTMAST")
                mast_levers = int(echo_fields(log, "MASTLEVERS")["n"])
                dock_gate = echo_fields(log, "DOCKGATE")
                release = re.search(r"release (\S+) nominal / (\S+) with allowances", log)
                nominal, design = (float(v) for v in release.groups())
                if clip_flex(FLEX) < nominal + 0.3 - 1e-6 or clip_flex(FLEX_AXIAL) < design - 1e-6:
                    ok = False
                    print(
                        f"FAIL swing strap offsets {clip_flex(FLEX)} / {clip_flex(FLEX_AXIAL)} "
                        f"mm under the model's release travel {nominal} + 0.3 / {design} mm"
                    )
        exports = {
            HERE / "base_station_print.stl": ("print", False),
            HERE / "base_station_lid_print.stl": ("lid_print", False),
            HERE / "base_station_pin_print.stl": ("pins_print", False),
            HERE / "base_station_coupon_print.stl": ("print", True),
            HERE / "base_station_coupon_lid_print.stl": ("lid_print", True),
            HERE / "base_station_coupon_pin_print.stl": ("pins_print", True),
            HERE / "base_station_fit_plate.stl": ("fit_plate", False),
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
            "probe_mast_saddle_clear": [(False, False)],
            "probe_mast_ports_clear": [(False, False)],
            "probe_dock_knuckle_clear": [(False, False)],
            "probe_dock_knuckle_old_lugs": [(False, True)],  # negative control: old wall lugs
            "probe_dock_roof_sealed": [(False, False)],
            "probe_dock_finger_free": [(False, False)],
            "probe_dock_finger_rooted": [(False, True)],
            "probe_dock_pocket_floor": [(False, False)],
            "probe_dock_pocket_drains": [(False, False)],
            "probe_mast_exposed_tops_closed": [(False, False)],
            "probe_mast_exposed_bottom_windows_open": [(False, True)],
            "probe_mast_riser_drip_seat": [(False, False)],
            "probe_mast_hat_sky_closed": [(False, False)],
            "probe_mast_hat_skirt_gap": [(False, False)],
            "probe_mast_hat_seated_clear": [(False, False)],
            "probe_mast_hat_seated_contact": [(False, True)],
            "probe_mast_hat_hold": [(False, True)],
            "probe_mast_hat_insert_clear": [(False, False)],
            "probe_mast_hat_insert_needs_flex": [(False, True)],
            "probe_mast_hat_cable_path": [(False, False)],
            "probe_mast_joints_seated_clear": [(False, False)],
            "probe_mast_extension_hold_1mm": [(False, True)],
            "probe_mast_elbow_hold_1mm": [(False, True)],
            "probe_lid_port_sky_closed": [(False, False), (True, False)],
            "probe_lid_port_wind_closed": [(False, False), (True, False)],
            "probe_lid_port_drain_open": [(False, False), (True, False)],
            "probe_lid_port_bore_drains_open": [(False, False), (True, False)],
            "probe_lid_port_deck_bypass": [(False, False), (True, False)],
            "probe_lid_port_seal_bypass": [(False, False), (True, False)],
            "probe_lid_port_service_clear": [(False, False), (True, False)],
            "probe_lid_port_cable_path": [(False, False), (True, False)],
            "probe_lid_port_chamber_walls": [(False, True), (True, True)],
            "probe_hinge_pin_clear": [(False, False), (True, False)],
            "probe_hinge_pin_hold_1mm": [(False, True), (True, True)],
            "probe_hinge_pin_seat_1mm": [(False, True), (True, True)],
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
            for i, (label, part, defs, expect) in enumerate(mast_lever_cases(mast_levers)):
                out = t / f"probe_mast_lever_{i}.stl"
                jobs[("probe", f"mast {label}", False, expect)] = pool.submit(
                    scad, out, part, False, (), SCAD, defs
                )
            jobs[
                (
                    "probe",
                    "lid port wind gate with the old 3 mm drip lip (negative control)",
                    False,
                    True,
                )
            ] = pool.submit(
                scad,
                t / "probe_lid_port_wind_old.stl",
                "probe_lid_port_wind_closed",
                False,
                (),
                SCAD,
                ("lp_curtain=false",),
            )
            jobs[("probe", "lid port unfilled seal well (negative control)", False, True)] = (
                pool.submit(
                    scad,
                    t / "probe_lid_port_unfilled.stl",
                    "probe_lid_port_seal_bypass",
                    False,
                    (),
                    SCAD,
                    ("lp_pot_filled=false",),
                )
            )
            # Dock: seated, inserted and released (pressed latch dragged its whole travel), and
            # retained (latch at rest in the way of insertion; each shift a hold contact).
            for label, defs, expect in dock_cases(dock_gate):
                out = t / f"probe_dock_{label.replace(' ', '_')}.stl"
                jobs[("probe", f"dock {label}", False, expect)] = pool.submit(
                    scad, out, "probe_dock_vs_base", False, (), SCAD, defs
                )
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
            for angle in range(0, MAST_LID_STOP_DEG, 2):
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
            for angle in (MAST_LID_STOP_DEG, MAST_LID_STOP_DEG + 2):
                out = t / f"probe_mast_lid_stop_{angle}.stl"
                jobs[("probe", f"mast/lid stop contact at {angle} deg", False, True)] = pool.submit(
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
            (HERE / "base_station_print.stl", 1),
            (HERE / "base_station_lid_print.stl", 1),
            (HERE / "base_station_pin_print.stl", 1),
            (HERE / "base_station_coupon_print.stl", 1),
            (HERE / "base_station_coupon_lid_print.stl", 1),
            (HERE / "base_station_coupon_pin_print.stl", 1),
            (HERE / "base_station_fit_plate.stl", 1),
            (HERE / "base_station_bore_gauge.stl", 1),
            (HERE / "base_station_saddle_print.stl", 1),
            (HERE / "base_station_saddle_test_print.stl", 1),
            (HERE / "base_station_mast_print.stl", 10),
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
        ok &= mast_section_lengths_ok(HERE / "base_station_mast_print.stl")
        ok &= mast_tubes_on_bed(HERE / "base_station_mast_print.stl")
        ok &= mast_dead_load_ok(t / "mast_installed.stl", mast_load)
        ok &= sweep(t / "base.stl", t / "lid.stl", latch[False], "enclosure")
        ok &= sweep(t / "cbase.stl", t / "clid.stl", latch[True], "coupon")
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
        "prev_base_station_section.png": ("section", False, "-260,58,40,68,58,23", ()),
        # cut through the right antenna tower and its tunnel, seen from the front
        "prev_base_station_tower.png": ("tower_section", False, "102,-220,32,102,68,24", ()),
        "prev_base_station_print.png": ("print", False, "0,0,0,55,0,25,0", fit),
        "prev_base_station_lid_print.png": ("lid_print", False, "0,0,0,55,0,25,0", fit),
        # the lid antenna port cut at x = 0, seen from -x (the cut face)
        "prev_base_station_lid_port.png": ("lid_port_section", False, "-260,15,60,0,15,60", ()),
        "prev_base_station_fit_plate.png": ("fit_plate", False, "0,0,0,40,0,20,0", fit),
        "prev_base_station_mast_print.png": ("mast_print", False, "0,0,0,55,0,25,0", fit),
        "prev_base_station_mast_assembly.png": ("mast_assembly", False, "0,0,0,65,0,25,0", fit),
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
        "prev_base_station_clip.png": ("clip_section", False, "112,330,54,104,97,44", ()),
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
