#!/usr/bin/env python3
# ruff: noqa: E501, B023  (long report lines; the sweep's lambdas are called inside their own loop pass)
"""Build and check the computer-box carrier inset (carrier_inset.scad).

Usage: python3 probe_carrier.py [--no-render] [--set name=value ...]

--set overrides a scad variable for one run, to prove that a check can fail (for example
--set stk_top=170 stands the board stack through the jack shelf). Such a run writes nothing into
this folder.

1. Exports the print STLs: the carrier (one print-in-place job, 4 bodies), the hinge / riser
   coupon (2 bodies) and the thin hole-pattern fit plates.
2. Runs ../check_mesh.py on them: closed solids, bed contact, printer volume and, for the
   multi-body prints, the print-in-place gate (gap >= 0.35 mm, no flat overhang over another body).
3. Island check on every print STL: sliced every 0.2 mm, each region of a layer must overlap the
   layer below (the PIP gate does not look for a body's own mid-air starts).
4. Fold sweep, in the order the carrier is folded: both wings up against the flat back panel, then
   the back panel (wings up) against the base. Each body carries its boards as solid ghosts. At
   every step no sample of one solid may lie inside another, and the hinge zones must keep their
   printed clearance until the stops meet.
5. CSG probes on the folded carrier: inside the real box body and under the closed lid and its
   antenna keep-outs, clear of the glands, the breather, the camera port and the box bolts; boards
   clear of the carrier and of each other; the stops and the lock blocks in contact.
6. Renders the previews.

Exit status 1 if any check fails. The checks are geometric: print the coupon first.
"""

from __future__ import annotations

import os
import re
import shutil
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
SCAD = HERE / "carrier_inset.scad"
CHECK_MESH = HERE.parent / "check_mesh.py"
BODIES = ("base", "back", "wing_p", "wing_m")
WING_SIGN = {"wing_p": 1, "wing_m": -1}
FINE = 0.2  # surface sample spacing in the hinge zones, mm
COARSE = 1.0  # surface sample spacing elsewhere, mm
HINGE_R = 11.0  # a face within this of a hinge axis is a hinge-zone face
NEAR = 1.5  # a coarse sample this close to another solid's samples is tested exactly, mm
TOUCH = 0.25  # the same for a hinge-zone sample, mm
MIN_GAP = 0.3  # hinge zones stay this far apart while a panel swings (printed gaps 0.4 / 0.5)
STOP_ZONE = 12.0  # degrees before the folded pose in which the stop faces close (a panel's edge
# stands 2.5 mm off its axis, so it is 0.3 mm from its stop about 7 degrees before the end)
PENETRATION = 0.05  # a sample this deep inside another solid is a collision, mm
STEP = 3.0  # sweep step, degrees
FLAT = 0.02  # a CSG intersection piece thinner than this is two faces touching, mm
OVERRIDES: dict[str, object] = {}  # --set name=value


def scad(out: Path, defs: dict[str, object], extra: tuple[str, ...] = ()) -> tuple[int, str]:
    if out.suffix == ".stl":  # check_mesh.py reads binary STL; OpenSCAD 2021 defaults to ASCII
        extra = ("--export-format", "binstl", *extra)
    cmd = ["openscad", "-o", str(out)]
    if out.suffix == ".png" and not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", *cmd]
    for key, value in {**defs, **OVERRIDES}.items():
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, str):
            text = f'"{value}"'
        else:
            text = str(value)
        cmd += ["-D", f"{key}={text}"]
    done = subprocess.run([*cmd, *extra, str(SCAD)], capture_output=True, text=True)
    return done.returncode, done.stderr


def echo_fields(log: str, key: str) -> dict[str, float]:
    """Numbers after `name=` on the echo line containing `key`."""
    line = next(x for x in log.splitlines() if key in x)
    return {k: float(v) for k, v in re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", line)}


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


def overlaps(stl: Path) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """(bounding boxes of the solid pieces of a CSG intersection, number of flat pieces).

    Two faces in one plane intersect in a sheet with no thickness: that is contact, not overlap."""
    mesh = trimesh.load(stl)
    real, flat = [], 0
    for piece in mesh.split(only_watertight=False):
        lo, hi = piece.bounds
        if float((hi - lo).min()) > FLAT:
            real.append((lo, hi))
        else:
            flat += 1
    return real, flat


# ---- fold kinematics: the same transforms as fold_back() / fold_wing() in the scad --------------
def rot_x(points: np.ndarray, deg: float, y0: float, z0: float) -> np.ndarray:
    a = np.radians(deg)
    y, z = points[:, 1] - y0, points[:, 2] - z0
    out = points.copy()
    out[:, 1] = y0 + y * np.cos(a) - z * np.sin(a)
    out[:, 2] = z0 + y * np.sin(a) + z * np.cos(a)
    return out


def rot_z(points: np.ndarray, deg: float, x0: float, y0: float) -> np.ndarray:
    a = np.radians(deg)
    x, y = points[:, 0] - x0, points[:, 1] - y0
    out = points.copy()
    out[:, 0] = x0 + x * np.cos(a) - y * np.sin(a)
    out[:, 1] = y0 + x * np.sin(a) + y * np.cos(a)
    return out


class Solid:
    """One closed mesh with its surface samples (rest pose = folded, body coordinates).

    `axes` maps a hinge name to a function giving each point's distance from that hinge axis in
    this solid's rest frame. Faces within HINGE_R of an axis are sampled finely for that hinge."""

    def __init__(self, mesh: trimesh.Trimesh, axes: dict | None = None) -> None:
        self.mesh = mesh
        count = max(int(mesh.area / COARSE**2), 200)
        pts, _ = trimesh.sample.sample_surface(mesh, count, seed=1)
        self.coarse = np.vstack([pts, mesh.vertices])
        self.tree = cKDTree(self.coarse)
        self.zone: dict[str, np.ndarray] = {}
        self.fine: dict[str, tuple[np.ndarray, cKDTree]] = {}
        for key, dist in (axes or {}).items():
            faces = dist(mesh.triangles_center) < HINGE_R
            if not faces.any():
                continue
            self.zone[key] = dist(self.coarse) < HINGE_R - 1.0
            sub = mesh.submesh([np.nonzero(faces)[0]], append=True)
            pts, _ = trimesh.sample.sample_surface(sub, max(int(sub.area / FINE**2), 200), seed=1)
            pts = np.vstack([pts, sub.vertices])
            self.fine[key] = (pts, cKDTree(pts))

    def depth_of(self, points: np.ndarray) -> float:
        """Deepest that any of `points` (given in this solid's rest frame) lies inside it."""
        if not len(points):
            return 0.0
        hit = self.mesh.contains(points)
        if not hit.any():
            return 0.0
        _, dist, _ = trimesh.proximity.closest_point(self.mesh, points[hit])
        return float(dist.max())


def collide(a: Solid, b: Solid, a_to_b, b_to_a, hinge: str | None) -> tuple[float, float]:
    """(deepest penetration, smallest hinge-zone gap) between solid a and solid b.

    a_to_b maps a's rest-frame points into b's rest frame, b_to_a the other way. Only samples
    next to the other solid's surface can be just inside it, so only those are tested exactly.
    `hinge`: the hinge being swung; its zone is measured with the fine samples instead."""
    depth, gap = 0.0, float("inf")
    for src, dst, move in ((a, b, a_to_b), (b, a, b_to_a)):
        pts = move(src.coarse)
        near = dst.tree.query(pts, distance_upper_bound=NEAR)[0] < NEAR
        if hinge in src.zone and hinge in dst.fine:
            near &= ~src.zone[hinge]
        depth = max(depth, dst.depth_of(pts[near]))
    if hinge in a.fine and hinge in b.fine:
        for src, dst, move in ((a, b, a_to_b), (b, a, b_to_a)):
            pts = move(src.fine[hinge][0])
            dist = dst.fine[hinge][1].query(pts, distance_upper_bound=1.0)[0]
            gap = min(gap, float(dist.min()))
            depth = max(depth, dst.depth_of(pts[dist < TOUCH]))
    return depth, gap


def report(label: str, depth: float, at: tuple[float, str], gap: float, last: float) -> bool:
    good = depth <= PENETRATION and gap >= MIN_GAP
    where = f" at {at[0]:.0f} deg ({at[1]})" if depth > 0 else ""
    print(
        f"{'OK  ' if good else 'FAIL'} fold {label}: deepest overlap {depth:.2f} mm{where}; "
        f"hinge zone >= {gap:.2f} mm from flat to {last:.0f} deg"
    )
    return good


def sweep(solids: dict[str, Solid], ghosts: dict[str, list[Solid]], ax: dict[str, float]) -> bool:
    """Wings up against the flat back panel, then the back panel up against the base.

    The folded pose itself (stops closed, faces touching) is the CSG probes' job."""
    y_ab, z_ab, x_aw, y_aw = ax["y_ab"], ax["z_ab"], ax["x_aw"], ax["y_aw"]

    def same(p: np.ndarray) -> np.ndarray:
        return p

    def wing(s: int, a: float):  # wing rest frame -> back panel rest frame, wing at angle a
        return lambda p: rot_z(p, -s * (90.0 - a), s * x_aw, y_aw)

    def unwing(s: int, a: float):
        return lambda p: rot_z(p, s * (90.0 - a), s * x_aw, y_aw)

    def back(a: float):  # back panel rest frame -> base frame, back panel at angle a
        return lambda p: rot_x(p, 90.0 - a, y_ab, z_ab)

    def unback(a: float):
        return lambda p: rot_x(p, -(90.0 - a), y_ab, z_ab)

    ok = True
    angles = np.arange(0.0, 90.0 - STEP / 2, STEP)
    last = float(angles[angles <= 90.0 - STOP_ZONE][-1])
    # Stage 1: each wing swings about its corner axis. The back panel lies flat, so in the back
    # panel's frame the base is rotated back by 90 degrees.
    for name, s in WING_SIGN.items():
        worst_depth, worst_gap, worst_at = 0.0, float("inf"), (0.0, "")
        movers = [(name, solids[name])] + [(f"{name} board", g) for g in ghosts[name]]
        fixed = [("back", solids["back"], same, same)]
        fixed += [("back board", g, same, same) for g in ghosts["back"]]
        fixed += [("base", solids["base"], unback(0.0), back(0.0))]
        fixed += [("base board", g, unback(0.0), back(0.0)) for g in ghosts["base"]]
        for a in angles:
            for m_name, m in movers:
                for f_name, f, to_back, from_back in fixed:
                    depth, gap = collide(
                        m,
                        f,
                        lambda p, a=a, fb=from_back: fb(wing(s, a)(p)),
                        lambda p, a=a, tb=to_back: unwing(s, a)(tb(p)),
                        name if f_name == "back" and m_name == name else None,
                    )
                    if depth > worst_depth:
                        worst_depth, worst_at = depth, (float(a), f"{m_name} / {f_name}")
                    if a <= last:
                        worst_gap = min(worst_gap, gap)
        ok &= report(f"{name} onto the flat back panel", worst_depth, worst_at, worst_gap, last)
    # Stage 2: the back panel swings about the base axis with both wings folded against it.
    worst_depth, worst_gap, worst_at = 0.0, float("inf"), (0.0, "")
    movers = [("back", solids["back"])] + [("back board", g) for g in ghosts["back"]]
    for name in WING_SIGN:
        movers += [(name, solids[name])] + [(f"{name} board", g) for g in ghosts[name]]
    fixed = [("base", solids["base"])] + [("base board", g) for g in ghosts["base"]]
    for a in angles:
        for m_name, m in movers:
            for f_name, f in fixed:
                depth, gap = collide(m, f, back(a), unback(a), "base")
                if depth > worst_depth:
                    worst_depth, worst_at = depth, (float(a), f"{m_name} / {f_name}")
                if a <= last:
                    worst_gap = min(worst_gap, gap)
    ok &= report("back panel + wings onto the base", worst_depth, worst_at, worst_gap, last)
    return ok


def load_solids(tmp: Path, ax: dict[str, float]) -> tuple[dict[str, Solid], dict[str, list[Solid]]]:
    y_ab, z_ab, x_aw, y_aw = ax["y_ab"], ax["z_ab"], ax["x_aw"], ax["y_aw"]
    base_axis = lambda p: np.hypot(p[:, 1] - y_ab, p[:, 2] - z_ab)  # noqa: E731
    wing_axis = {
        n: (lambda p, s=s: np.hypot(p[:, 0] - s * x_aw, p[:, 1] - y_aw))
        for n, s in WING_SIGN.items()
    }
    axes = {
        "base": {"base": base_axis},
        "back": {"base": base_axis, **wing_axis},
        "wing_p": {"base": base_axis, "wing_p": wing_axis["wing_p"]},
        "wing_m": {"base": base_axis, "wing_m": wing_axis["wing_m"]},
    }
    solids, ghosts = {}, {}
    for name in BODIES:
        solids[name] = Solid(trimesh.load(tmp / f"body_{name}.stl"), axes[name])
        path = tmp / f"ghost_{name}.stl"
        ghosts[name] = []
        if path.exists() and path.stat().st_size > 84:
            ghosts[name] = [Solid(part) for part in trimesh.load(path).split(only_watertight=True)]
    return solids, ghosts


EXPORTS = {  # file: (defs, bodies)
    "carrier_inset_print.stl": ({"part": "print"}, 4),
    "carrier_coupon.stl": ({"part": "coupon"}, 2),
    "carrier_fit_plate.stl": ({"part": "fit_plate"}, 1),
}
PROBES = {  # part: expect a solid (contact) rather than empty
    "probe_box_clear": False,
    "probe_lid_clear": False,
    "probe_keepouts_clear": False,
    "probe_bolts_clear": False,
    "probe_bodies_clear": False,
    "probe_boards_clear": False,
    "probe_board_pairs_clear": False,
    "probe_stop_back": True,
    "probe_stop_wing_p": True,
    "probe_stop_wing_m": True,
    "probe_shelf_on_posts": True,
    "probe_seats_on_bosses": True,
    "probe_seated_base": True,
    "probe_seated_back": True,
    "probe_seated_wing_p": True,
    "probe_seated_wing_m": True,
}
_FLAT = {"part": "pose", "a_w": 0, "a_b": 0, "hardware": True}
_FOLDED = {"part": "folded", "hardware": True}
TOP = "0,0,0,0,0,0,0"  # straight down, drawn without perspective
VIEWS = {  # png: (defs, camera)
    "prev_carrier_flat.png": ({"part": "print"}, "0,0,0,38,0,25,0"),
    "prev_carrier_folded.png": ({"part": "folded"}, "0,0,0,62,0,25,0"),
    "prev_carrier_coupon.png": ({"part": "coupon"}, "0,0,0,50,0,25,0"),
    "prev_carrier_fit_plate.png": ({"part": "fit_plate"}, "0,0,0,35,0,20,0"),
    "prev_carrier_folding.png": (
        {"part": "pose", "a_w": 90, "a_b": 40, "hardware": True},
        "0,0,0,62,0,25,0",
    ),
    "prev_carrier_in_box.png": ({"part": "in_box", "hardware": True}, "0,0,0,60,0,25,0"),
    # the loaded carrier from every side: flat (top view first: wiring_overlay.py draws on it)
    "prev_carrier_flat_loaded.png": (_FLAT, TOP),
    "prev_carrier_flat_loaded_front_right.png": (_FLAT, "0,0,0,55,0,25,0"),
    "prev_carrier_flat_loaded_front_left.png": (_FLAT, "0,0,0,55,0,335,0"),
    "prev_carrier_flat_loaded_back_right.png": (_FLAT, "0,0,0,55,0,155,0"),
    "prev_carrier_flat_loaded_back_left.png": (_FLAT, "0,0,0,55,0,205,0"),
    # ... and folded
    "prev_carrier_folded_loaded.png": (_FOLDED, "0,0,0,62,0,25,0"),
    "prev_carrier_folded_loaded_front.png": (_FOLDED, "0,0,0,90,0,0,0"),
    "prev_carrier_folded_loaded_back.png": (_FOLDED, "0,0,0,90,0,180,0"),
    "prev_carrier_folded_loaded_left.png": (_FOLDED, "0,0,0,90,0,270,0"),
    "prev_carrier_folded_loaded_right.png": (_FOLDED, "0,0,0,90,0,90,0"),
    "prev_carrier_folded_loaded_top.png": (_FOLDED, TOP),
    "prev_carrier_folded_loaded_front_left.png": (_FOLDED, "0,0,0,62,0,335,0"),
    "prev_carrier_folded_loaded_back_right.png": (_FOLDED, "0,0,0,62,0,155,0"),
    "prev_carrier_folded_loaded_back_left.png": (_FOLDED, "0,0,0,62,0,205,0"),
}


def main(argv: list[str]) -> int:
    ok = True
    for i, arg in enumerate(argv):
        if arg == "--set":
            name, _, value = argv[i + 1].partition("=")
            try:
                OVERRIDES[name] = float(value)
            except ValueError:
                OVERRIDES[name] = value
    if OVERRIDES:
        print(f"SELF-TEST with {OVERRIDES}: nothing is written to {HERE.name}/")
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        out_dir = tmp if OVERRIDES else HERE
        rc, log = scad(tmp / "echo.csg", {"part": "print"})
        if rc:
            print(log)
            return 1
        print("\n".join(x for x in log.splitlines() if x.startswith("ECHO")))
        ax = echo_fields(log, "AXES")
        jobs = {}
        with ThreadPoolExecutor(max_workers=10) as pool:
            for name, (defs, _) in EXPORTS.items():
                jobs[("export", name)] = pool.submit(scad, out_dir / name, defs)
            for name in BODIES:
                jobs[("body", name)] = pool.submit(
                    scad, tmp / f"body_{name}.stl", {"part": "body", "body": name, "labels": False}
                )
                jobs[("ghost", name)] = pool.submit(
                    scad, tmp / f"ghost_{name}.stl", {"part": "ghost", "body": name}
                )
            for name, expect in PROBES.items():
                jobs[("probe", name, expect)] = pool.submit(
                    scad, tmp / f"{name}.stl", {"part": name, "labels": False}
                )
        for key, job in jobs.items():
            rc, log = job.result()
            if key[0] in ("export", "body"):
                if rc:
                    ok = False
                    print(f"FAIL {key[0]} {key[1]}:\n{log}")
            elif key[0] == "ghost":
                if rc and "top level object is empty" not in log:
                    ok = False
                    print(f"FAIL ghost {key[1]}:\n{log}")
            else:
                _, name, expect = key
                empty = "top level object is empty" in log
                if rc and not empty:
                    ok = False
                    print(f"FAIL {name}: error:\n{log}")
                    continue
                real, flat = ([], 0) if empty else overlaps(tmp / f"{name}.stl")
                good = bool(real) if expect else not real
                ok &= good
                if real:
                    what = f"{len(real)} solid piece{'s' if len(real) > 1 else ''}"
                    if not expect:
                        what += "".join(
                            f"\n     x {a[0]:.1f}..{b[0]:.1f}  y {a[1]:.1f}..{b[1]:.1f}  z {a[2]:.1f}..{b[2]:.1f}"
                            for a, b in real[:8]
                        )
                else:
                    what = "empty" if not flat else f"faces touch only ({flat} flat pieces)"
                print(f"{'OK  ' if good else 'FAIL'} {name}: {what}")
        for name, (_, bodies) in EXPORTS.items():
            done = subprocess.run(
                [sys.executable, str(CHECK_MESH), str(out_dir / name), name, str(bodies)],
                capture_output=True,
                text=True,
            )
            ok &= done.returncode == 0
            print(done.stdout.strip() or done.stderr.strip())
            starts = islands(out_dir / name)
            ok &= not starts
            print(
                f"{'OK  ' if not starts else 'FAIL'} islands {name}: {len(starts)} mid-air starts"
                + "".join(
                    f"\n     z {z:.2f} at ({x:.1f}, {y:.1f}) {a:.2f} mm2"
                    for z, x, y, a in starts[:12]
                )
            )
        solids, ghosts = load_solids(tmp, ax)
        print(
            "boards carried in the sweep: " + ", ".join(f"{k} {len(v)}" for k, v in ghosts.items())
        )
        ok &= sweep(solids, ghosts, ax)
    if "--no-render" not in argv and not OVERRIDES:
        with ThreadPoolExecutor(max_workers=6) as pool:
            renders = {
                png: pool.submit(
                    scad,
                    HERE / png,
                    defs,
                    (
                        "--camera=" + cam,
                        "--viewall",
                        "--autocenter",
                        "--imgsize=1600,1200",
                        "--colorscheme=Tomorrow",
                        *(("--projection=o",) if cam == TOP else ()),
                    ),
                )
                for png, (defs, cam) in VIEWS.items()
            }
        for png, job in renders.items():
            rc, log = job.result()
            if rc:
                ok = False
                print(f"FAIL render {png}:\n{log}")
    print("ALL CHECKS PASS" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
