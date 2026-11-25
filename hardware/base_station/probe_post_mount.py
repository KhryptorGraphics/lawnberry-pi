#!/usr/bin/env python3
"""Build and check the post clamp (post_mount.scad).

Usage: python3 probe_post_mount.py [--no-render]

1. Exports post_mount_print.stl (one job, 4 bodies) and post_mount_coupon_print.stl (5 bodies) and
   runs ../mounts/check_mesh.py (closed solids, printer volume, print-in-place gate: gaps >= 0.35,
   every body on the bed, no flat overhang within 1 mm above another body) and the island check of
   probe_base_station.py (no layer region starts in mid-air).
2. Ghost posts 86 / 89 / 140 / 178 / 181 mm, bar locked on the next tooth, lever closed: nothing
   inside the post, ridge tips of both seat faces on the post planes, the V foot on the post's
   back-right corner within one tooth.
3. Push-bar travel in 1 mm steps over the whole range against frame + gate + open lever; the bar
   always spans the corner block; both end stops hold (captive).
4. Gate swing 0..96 degrees: hinge clear; the hook's barb needs a small push (the detent).
5. Lever swing clear of the block; closed lever clear (CSG); lock CSG probes: whole teeth mesh,
   0.3 mm off or half a tooth off collide, released lever frees the bar.
6. The box (base_station_enclosure.scad base + lid, or a 197 x 117 x 50 block if that export
   fails) on the saddle clears frame, gate, bar and lever in every state; MOUNT_INTERFACE.md
   keep-outs 1, 4, 5; in front of the front bar the frame is exactly the box author's saddle().
7. Renders the previews.

NEG lines are negative controls: states that MUST be caught. Exit status 1 if any check fails or
any control is missed. Geometry only: no load, creep, wear or print-quality claim.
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

HERE = Path(__file__).resolve().parent
SCAD = HERE / "post_mount.scad"
BOX_SCAD = HERE / "base_station_enclosure.scad"
CHECK_MESH = HERE.parent / "mounts" / "check_mesh.py"
sys.path.insert(0, str(HERE))
from probe_base_station import islands  # noqa: E402  (the project's island check)

SP = 0.25  # surface sample spacing, mm
R2 = float(np.sqrt(2.0))
BOX_DO = 117.0  # box back wall outer face (MOUNT_INTERFACE.md)
STATE = {"ok": True}


def report(good: bool, text: str) -> bool:
    STATE["ok"] &= bool(good)
    print(("OK   " if good else "FAIL ") + text)
    return bool(good)


def control(caught: bool, text: str) -> None:
    STATE["ok"] &= bool(caught)
    print(("NEG  caught: " if caught else "FAIL control missed: ") + text)


def scad(out: Path, part: str, defs: dict | None = None, extra: tuple = (), src: Path = SCAD):
    cmd = ["openscad", "-o", str(out), "-D", f'part="{part}"']
    for key, value in (defs or {}).items():
        cmd += ["-D", f"{key}={value}"]
    if out.suffix == ".stl":
        cmd += ["--export-format", "binstl"]
    cmd += [*extra, str(src)]
    if out.suffix == ".png":
        cmd = ["xvfb-run", "-a", *cmd]
    done = subprocess.run(cmd, capture_output=True, text=True)
    return done.returncode, done.stderr


def pts(mesh: trimesh.Trimesh, spacing: float = SP) -> np.ndarray:
    p, _ = trimesh.sample.sample_surface(mesh, max(1000, int(mesh.area / spacing**2)), seed=1)
    return np.vstack([p, mesh.vertices])


def min_dist(tree: cKDTree, points: np.ndarray, reach: float = 2.0) -> float:
    if len(points) == 0:
        return reach
    d, _ = tree.query(points, distance_upper_bound=reach)
    return float(min(d.min(), reach))


class Geo:
    """Numbers echoed by the scad (PMPROBE) and the frame transforms built from them."""

    def __init__(self, log: str):
        line = next(x for x in log.splitlines() if "PMPROBE" in x)
        self.v = {k: float(x) for k, x in re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", line)}
        v = self.v
        self.origin = np.array([(v["uL"] + v["seat"]) / R2, (v["uL"] - v["seat"]) / R2])
        self.ex = np.array([1.0, -1.0]) / R2  # H +X (lever side)
        self.ey = np.array([1.0, 1.0]) / R2  # H +Y (tail)

    def to_h(self, p: np.ndarray) -> np.ndarray:
        rel = p[:, :2] - self.origin
        return np.column_stack([rel @ self.ex, rel @ self.ey, p[:, 2]])

    def yv(self, s: float) -> float:  # V vertex (H frame Y) on the next tooth behind hand-tight
        v = self.v
        return float(np.ceil((R2 * s - v["uL"] + v["rack0"]) / v["p"] - 1e-6) * v["p"] - v["rack0"])

    def move_bar(self, bar: np.ndarray, yv: float, locked: bool) -> np.ndarray:
        out = bar.copy()
        shift = (yv - self.yv(self.v["slo"])) * self.ey - (self.v["seat"] if locked else 0.0) * self.ex
        out[:, :2] += shift
        return out

    def turn_gate(self, gate: np.ndarray, deg: float, push: float = 0.0) -> np.ndarray:
        a = np.radians(deg)
        h = np.array([self.v["hx"], self.v["hy"]])
        rel = gate[:, :2] - h + np.array([push, 0.0])
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out = gate.copy()
        out[:, :2] = rel @ rot.T + h
        return out

    def turn_lever(self, lever: np.ndarray, deg: float) -> np.ndarray:
        a = np.radians(deg)
        h = self.to_h(lever)
        dx, dz = h[:, 0] - self.v["xp"], h[:, 2] - self.v["rb"]
        x = self.v["xp"] + dx * np.cos(a) - dz * np.sin(a)
        z = self.v["rb"] + dx * np.sin(a) + dz * np.cos(a)
        xy = self.origin + np.outer(x, self.ex) + np.outer(h[:, 1], self.ey)
        return np.column_stack([xy, z])


def mesh_gates(stl: Path, bodies: int) -> None:
    done = subprocess.run(
        [sys.executable, str(CHECK_MESH), str(stl), stl.name, str(bodies)], capture_output=True, text=True
    )
    report(done.returncode == 0, (done.stdout.strip() or done.stderr.strip()).replace("OK ", "", 1))
    starts = islands(stl)
    report(not starts, f"islands {stl.name}: {len(starts)} mid-air starts"
           + "".join(f"\n       z {z:.2f} at ({x:.1f}, {y:.1f}) {a:.2f} mm2" for z, x, y, a in starts[:6]))


def ghost_posts(g: Geo, frame, gate, bar, lever_closed) -> None:
    v = g.v
    fixed = np.vstack([frame, gate, lever_closed])
    # locked bar against frame and gate, leaving out the jaw tongue (the bar bends it 1.2 mm: that
    # is the spring) and the lever (its fins mesh the rack: the CSG lock probes cover them)
    hf = g.to_h(frame)
    near = (hf[:, 0] > -45) & (hf[:, 0] < 30) & (hf[:, 1] > -80) & (hf[:, 1] < 45)
    tongue = (hf[:, 0] > -15.5) & (hf[:, 0] < -10.2) & (hf[:, 1] > -23.6) & (hf[:, 1] < 5.2)
    tree = cKDTree(np.vstack([frame[near & ~tongue], gate[::4]]))

    def inside(points: np.ndarray, s: float) -> int:
        e = 0.02
        m = (points[:, 0] > e) & (points[:, 0] < s - e) & (points[:, 1] > e) & (points[:, 1] < s - e)
        return int(m.sum())

    for s in (86, 89, 140, 178, 181):
        yv = g.yv(s)
        s_eff = (yv + v["uL"]) / R2  # where the V vertex really is
        b = g.move_bar(bar, yv, locked=True)
        hit = inside(fixed, s) + inside(b, s)
        seat_y = int(((np.abs(frame[:, 1]) < 0.05) & (frame[:, 0] > 1) & (frame[:, 0] < s - 1)).sum())
        seat_x = int(((np.abs(frame[:, 0]) < 0.05) & (frame[:, 1] > 1) & (frame[:, 1] < min(s, 177) - 1)).sum())
        foot_y = int(((np.abs(b[:, 1] - s_eff) < 0.05) & (b[:, 0] > s_eff - 27) & (b[:, 0] < s_eff - 1)).sum())
        foot_x = int(((np.abs(b[:, 0] - s_eff) < 0.05) & (b[:, 1] > s_eff - 27) & (b[:, 1] < s_eff - 1)).sum())
        slack = s_eff - s
        hbar = g.to_h(b)
        clear = min_dist(tree, b[(hbar[:, 1] > -82) & (hbar[:, 1] < 47)][::2])
        good = (hit == 0 and min(seat_x, seat_y, foot_x, foot_y) > 20
                and -1e-6 <= slack <= v["p"] / R2 + 1e-6 and clear > 0.25)
        report(good, f"post {s} mm: {hit} points inside the post; seat ridge tips on the post planes "
               f"{seat_x}/{seat_y}; foot faces on the corner {foot_x}/{foot_y}; foot stands "
               f"{slack:.2f} mm off each face (next tooth); locked bar to frame and gate {clear:.2f} mm")
    b = g.move_bar(bar, g.yv(140) - 2 * v["p"], locked=True)
    control(inside(b, 140) > 0, "bar two teeth too far in on a 140 mm post is inside the post")


def travel(g: Geo, frame, gate, lever_open, bar) -> None:
    v = g.v
    fixed = np.vstack([frame, gate, lever_open])
    h = g.to_h(fixed)
    crop = fixed[(h[:, 0] > -45) & (h[:, 0] < 60) & (h[:, 1] > -80) & (h[:, 1] < 45)]
    tree = cKDTree(crop)

    bar = bar[::3]  # long straight faces: sparse samples are enough against the dense static set
    hb = g.to_h(bar)
    y0 = g.yv(v["slo"])

    def gap_at(s: float) -> float:
        dy = R2 * s - v["uL"] - y0
        near = (hb[:, 1] + dy > -82) & (hb[:, 1] + dy < 47)
        b = bar[near].copy()
        b[:, :2] += dy * g.ey
        return min_dist(tree, b)

    lo, hi = v["slo"] - 0.5, v["shi"] + 0.5
    steps = np.arange(lo, hi + 0.01, 1.0)
    gaps = [gap_at(float(s)) for s in steps]
    worst = int(np.argmin(gaps))
    spans = all(R2 * s - v["uL"] + v["nose"] <= v["Ya"] and R2 * s - v["uL"] + v["head0"] >= v["Yb"]
                for s in steps)
    report(min(gaps) > 0.3 and spans, f"bar travel {lo:.1f}..{hi:.1f} mm posts in 1 mm steps ({len(steps)} poses): "
           f"closest approach {min(gaps):.2f} mm at {steps[worst]:.1f}; bar spans the block in every pose: {spans}")
    control(gap_at(v["slo"] - 2.0) < 0.1, f"bar pushed in past its tail stop ({v['slo'] - 2:.0f} mm) collides: captive")
    control(gap_at(v["shi"] + 3.5) < 0.1, f"bar pulled out past its foot stop ({v['shi'] + 3.5:.1f} mm) collides: captive")


def gate_swing(g: Geo, frame, gate, others) -> None:
    """Hinge clear all the way; the hook's barb needs the gate eased toward the stub (detent)."""
    v = g.v
    h = np.array([v["hx"], v["hy"]])
    f_hinge = frame[np.hypot(*(frame[:, :2] - h).T) < 32]
    f_hook = frame[(frame[:, 0] > v["xh"] - 22) & (frame[:, 0] < v["xh"] + 34) & (frame[:, 1] > v["W"] - 2)]
    f_rest = frame[(np.hypot(*(frame[:, :2] - h).T) >= 32)
                   & ~((frame[:, 0] > v["xh"] - 22) & (frame[:, 0] < v["xh"] + 34) & (frame[:, 1] > v["W"] - 2))]
    g_hinge = gate[np.hypot(*(gate[:, :2] - h).T) < 30]
    g_hook = gate[(gate[:, 0] > v["xh"] + 4) & (gate[:, 1] > v["W"] + v["Tt"] - 1)]  # tab and strap
    t_hinge, t_hook = cKDTree(f_hinge), cKDTree(f_hook)
    t_rest = cKDTree(np.vstack([f_rest[::4], others[::4]]))
    angles = np.arange(0.0, v["swing"] + 0.01, 2.0)
    hinge = min(min_dist(t_hinge, g.turn_gate(g_hinge, a)) for a in angles)
    rest = min(min_dist(t_rest, g.turn_gate(gate[::4], a), reach=6.0) for a in angles)
    report(hinge > 0.3 and rest > 1.0, f"gate swing 0..{v['swing']:.0f} deg: hinge closest {hinge:.2f} mm; "
           f"everything but hinge and hook stays {rest:.1f} mm or more away")

    fine = np.arange(0.0, 16.01, 0.2)  # include the catch's engagement angle, not just closure

    def hook_gap(push: float, start: float = 0.0) -> float:
        return min(min_dist(t_hook, g.turn_gate(g_hook, a, push)) for a in fine if a >= start)

    need = next((p for p in np.arange(0.0, 2.01, 0.2) if hook_gap(float(p)) > 0.12), None)
    control(hook_gap(0.0) < 0.12, "gate swung without easing it toward the stub hits the hook's barb (the detent)")
    report(need is not None and 0.3 <= need <= 1.3,
           f"hook releases when the gate end is eased {need if need is None else round(float(need), 1)} mm toward "
           f"the stub (hinge play 0.4 + arm flex); limits 0.3..1.3 mm")
    control(hook_gap(-0.4, 1.0) < 0.12, "gate pulled tight (hoop in tension) cannot swing out of the hook")


def lever_swing(g: Geo, frame, lever_open, box) -> None:
    h = g.to_h(frame)
    tree = cKDTree(frame[(h[:, 0] > 4) & (h[:, 0] < 62) & (np.abs(h[:, 1]) < 22)])
    gaps = [min_dist(tree, g.turn_lever(lever_open, float(a))) for a in np.arange(0.0, 75.1, 3.0)]
    report(min(gaps) > 0.3, f"lever swing 0..75 deg: closest approach to the block {min(gaps):.2f} mm")
    tbox = cKDTree(box[::3])
    room = min(min_dist(tbox, g.turn_lever(lever_open[::5], float(a)), reach=400.0) for a in (0, 30, 60, 90))
    report(room > 30, f"lever to box, every lever angle: {room:.0f} mm (hand room; limit 30)")


def box_checks(g: Geo, frame, gate, bar, lever_open, box) -> None:
    v = g.v
    behind = frame[frame[:, 1] > -v["Ts"] - 0.35]  # the clamp proper; the saddle is the box author's
    tree = cKDTree(box)
    gaps = {"frame behind the saddle": min_dist(tree, behind[::10], reach=400.0)}
    for a in (0, 48, 96):
        gaps[f"gate {a} deg"] = min_dist(tree, g.turn_gate(gate[::3], a), reach=400.0)
    for s in (86, 140, 181):
        gaps[f"bar {s}"] = min_dist(tree, g.move_bar(bar[::3], g.yv(s), True), reach=400.0)
    report(min(gaps.values()) > 5.0, "box seated on the saddle, clearance to "
           + ", ".join(f"{k} {d:.1f}" for k, d in gaps.items()) + " mm (limit 5)")
    mine = np.vstack([frame, gate, lever_open, g.turn_lever(lever_open, 90.0)]
                     + [g.move_bar(bar, g.yv(s), True) for s in (86, 181)])
    xb, vv, zb = mine[:, 0] - v["sx"], mine[:, 1] - v["backy"], mine[:, 2] - v["sdtf"]
    r1 = int(((zb > v["rwtop"] + 0.01) & (vv < 12.5)).sum())
    r4 = int(((np.abs(xb) <= 36) & (vv >= 0) & (vv <= 18) & (zb < -v["sdtf"] - 0.01)).sum())
    r5 = int(((vv < -0.01) & (np.abs(xb) > v["sdw"] / 2 + 0.01)).sum())
    report(r1 == 0 and r4 == 0 and r5 == 0, f"MOUNT_INTERFACE keep-outs: rule 1 (drop path, lid skirt) {r1}, "
           f"rule 4 (under the saddle) {r4}, rule 5 (beside the box) {r5} points inside")
    fake = np.array([[v["sx"], v["backy"] + 10.0, v["sdtf"] + v["rwtop"] + 5.0]])
    control(((fake[:, 2] - v["sdtf"] > v["rwtop"] + 0.01) & (fake[:, 1] - v["backy"] < 12.5)).all(),
            "a point 5 mm above the rear wall at v = 10 trips keep-out rule 1")


def jam(g: Geo, meshes: dict) -> None:
    """Zero-preload jam: friction needed, from the clamp's real mass and centre of mass."""
    v = g.v
    arm = v["vback"] + v["Ts"] + 60.0  # box centre in front of the seat face
    rows = []
    for s in (89, 178):
        shift = (g.yv(s) - g.yv(v["slo"])) * g.ey
        vol = sum(m.volume for m in meshes.values())
        ycg = sum(m.volume * (m.center_mass[1] + (shift[1] if n == "bar" else 0.0)) for n, m in meshes.items()) / vol
        for fill, label in ((1.0, "solid"), (0.6, "40 % infill")):
            mass = vol * 1.27e-6 * fill  # kg, PETG 1.27 g/cm3
            d = (1.0 * (arm + s / 2) - mass * (ycg - s / 2)) / (1.0 + mass)
            rows.append((s, label, mass, ycg, d, v["H"] / (2 * d)))
    worst = max(r[5] for r in rows)
    report(worst <= 0.3, "zero-preload jam, friction needed (1 kg box + the clamp's own weight): "
           + "; ".join(f"{s} mm {label} {mass:.2f} kg, centre {ycg:.0f} mm behind the seat face, load "
                       f"{d:.0f} mm in front of the post centre: mu >= {mu:.2f}" for s, label, mass, ycg, d, mu in rows))


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    render = "--no-render" not in sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        rc, log = scad(t / "echo.csg", "lever")
        if rc:
            print(log)
            return 1
        print("\n".join(x for x in log.splitlines() if x.startswith('ECHO: "PM')))
        g = Geo(log)
        exports = {
            HERE / "post_mount_print.stl": (SCAD, "print", {}),
            HERE / "post_mount_coupon_print.stl": (SCAD, "coupon", {}),
            t / "frame.stl": (SCAD, "frame", {}),
            t / "gate.stl": (SCAD, "gate", {}),
            t / "bar.stl": (SCAD, "bar", {}),
            t / "lever.stl": (SCAD, "lever", {}),
            t / "lever_closed.stl": (SCAD, "lever_closed", {}),
            t / "box_base.stl": (BOX_SCAD, "base", {}),
            t / "box_lid.stl": (BOX_SCAD, "lid", {}),
        }
        lock = {  # name: (defs, expect a collision)
            "lever closed on a whole tooth": ({"pm_phi": 90, "pm_bar_dy": 0}, False),
            "lever closed, bar 1 tooth on": ({"pm_phi": 90, "pm_bar_dy": 4.0}, False),
            "lever closed, bar 2 teeth back": ({"pm_phi": 90, "pm_bar_dy": -8.0}, False),
            "lever open, bar anywhere (0)": ({"pm_phi": 0, "pm_bar_dy": 0}, False),
            "lever open, bar anywhere (half tooth)": ({"pm_phi": 0, "pm_bar_dy": 1.0}, False),
            "bar pushed 0.3 mm against the closed lock": ({"pm_phi": 90, "pm_bar_dy": 0.3}, True),
            "bar pulled 0.3 mm against the closed lock": ({"pm_phi": 90, "pm_bar_dy": -0.3}, True),
            "lever closed half a tooth off": ({"pm_phi": 90, "pm_bar_dy": 2.0}, True),
            "lever closed 1.5 teeth off": ({"pm_phi": 90, "pm_bar_dy": 6.0}, True),
            "bar 0.1 mm past fully seated (overlap)": ({"pm_phi": 90, "pm_bar_dy": 0, "pm_probe_dx": -0.1}, True),
        }
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = {out: pool.submit(scad, out, part, defs, (), src) for out, (src, part, defs) in exports.items()}
            lock_jobs = {name: pool.submit(scad, t / f"lock{i}.stl", "lock_probe", defs)
                         for i, (name, (defs, _)) in enumerate(lock.items())}
            csg_jobs = {"closed lever clear of the block (seated on its pins)":
                        (pool.submit(scad, t / "closed.stl", "closed_probe"), t / "closed.stl"),
                        "in front of the front bar the frame is exactly saddle()":
                        (pool.submit(scad, t / "saddle.stl", "saddle_probe"), t / "saddle.stl")}
        box_ok = True
        for out, job in jobs.items():
            rc, log = job.result()
            if rc and out.name.startswith("box_"):
                box_ok = False
            elif rc:
                report(False, f"export {out.name}:\n{log}")
        if not STATE["ok"]:
            return 1
        mesh_gates(HERE / "post_mount_print.stl", 4)
        mesh_gates(HERE / "post_mount_coupon_print.stl", 5)
        meshes = {n: trimesh.load(t / f"{n}.stl") for n in ("frame", "gate", "bar", "lever")}
        jam(g, meshes)
        frame, gate, bar, lever = (pts(meshes[n]) for n in ("frame", "gate", "bar", "lever"))
        lever_closed = pts(trimesh.load(t / "lever_closed.stl"))
        if box_ok:
            box_mesh = trimesh.util.concatenate([trimesh.load(t / "box_base.stl"), trimesh.load(t / "box_lid.stl")])
            lug = box_mesh.bounds[1][1] - BOX_DO
            box_mesh.apply_translation([g.v["sx"], g.v["backy"] - BOX_DO, g.v["sdtf"]])
            print(f"     box = base + lid from {BOX_SCAD.name}; rearmost point {lug:.1f} mm behind its back wall")
        else:
            box_mesh = trimesh.creation.box([197, 117, 50])
            box_mesh.apply_translation([g.v["sx"], g.v["backy"] - 58.5, g.v["sdtf"] + 25])
            print(f"     box = 197 x 117 x 50 block ({BOX_SCAD.name} did not export base/lid)")
        box = pts(box_mesh, 0.5)
        ghost_posts(g, frame, gate, bar, lever_closed)
        travel(g, frame, gate, lever, bar)
        gate_swing(g, frame, gate, np.vstack([lever, g.move_bar(bar, g.yv(181), True)]))
        lever_swing(g, frame, lever, box)
        for name, job in lock_jobs.items():
            rc, log = job.result()
            empty = "top level object is empty" in log
            solid = rc == 0
            if lock[name][1]:
                control(solid, f"lock: {name} collides")
            else:
                report(empty and not solid, f"lock: {name}: {'clear' if empty else 'COLLIDES'}")
        for name, (job, out) in csg_jobs.items():
            rc, log = job.result()
            # coincident faces can leave zero-thickness skins: judge by volume, not by "empty"
            vol = 0.0 if "top level object is empty" in log else abs(float(trimesh.load(out).volume))
            report(vol < 0.05, f"{name}: common/differing volume {vol:.3f} mm3 (limit 0.05)")
        box_checks(g, frame, gate, bar, lever, box)
        tail = g.v["tail"]
        print(f"     tail behind the hoop's outer corner at a 7 in post: {tail:.0f} mm ({tail / 25.4:.1f} in); "
              "the owner was told about 5 in")
    if render:
        top = ("--projection=o", "--imgsize=1200,1200", "--colorscheme=Tomorrow")
        iso = ("--viewall", "--autocenter", "--imgsize=1400,1000", "--colorscheme=Tomorrow")
        closed = {"pm_phi": 90, "pm_box": "false"}
        views = {
            "prev_post_mount_top_089.png": ("assembly", {**closed, "pm_s": 89}, ("--camera=130,120,0,0,0,0,1150", *top)),
            "prev_post_mount_top_140.png": ("assembly", {**closed, "pm_s": 140}, ("--camera=130,120,0,0,0,0,1150", *top)),
            "prev_post_mount_top_178.png": ("assembly", {**closed, "pm_s": 178}, ("--camera=130,120,0,0,0,0,1150", *top)),
            "prev_post_mount_mounted.png": ("assembly", {"pm_phi": 90, "pm_s": 140}, ("--camera=0,0,0,58,0,32,0", *iso)),
            "prev_post_mount_gate_open.png": ("assembly", {"pm_gate": 96, "pm_s": 140, "pm_box": "false"},
                                              ("--camera=0,0,0,48,0,215,0", *iso)),
            "prev_post_mount_print.png": ("print", {}, ("--camera=0,0,0,50,0,25,0", *iso)),
            "prev_post_mount_coupon.png": ("coupon", {}, ("--camera=0,0,0,55,0,25,0", *iso)),
        }
        with ThreadPoolExecutor(max_workers=7) as pool:
            jobs = {png: pool.submit(scad, HERE / png, part, defs, extra) for png, (part, defs, extra) in views.items()}
        for png, job in jobs.items():
            rc, log = job.result()
            report(rc == 0, f"render {png}" + ("" if rc == 0 else f":\n{log}"))
    print("ALL CHECKS PASS" if STATE["ok"] else "CHECKS FAILED")
    return 0 if STATE["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
