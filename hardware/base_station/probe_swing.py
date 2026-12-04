#!/usr/bin/env python3
"""Full-swing interference check for the base-station lid.

Usage: python3 probe_swing.py [--scad FILE] [--coupon] [--min-deg 0] [--max-deg 15] [--step 0.25]
                              [-D name=value ...] [--include-clips] [--min-gap 0.35] [--axial 0]

Why this exists: the hinge sweep in probe_base_station.py samples only the surfaces within
42 mm of the hinge axis, so it never saw the back skirt, which is the part that travels
furthest. The owner's first print caught there (2026-11-23: "the edge of the bottom half of the
enclosure catches").

What it does: exports the base and the lid (closed frame) from the SCAD, turns the lid about the
hinge axis from closed to --max-deg in --step steps, and at every step measures how far any lid
surface point lies INSIDE the base solid. It repeats the swing with the lid displaced by the
hinge's radial play toward the back, toward the front and downward, because the hinge lets the
lid sit anywhere inside its play (the SCAD's clearance allowance, larger than the pin's own play).
With --axial A, every case runs twice instead, with the lid also shifted A mm to either side along
the hinge axis (the knuckles' axial play).

Three lid zones are left out, each for a stated reason:
* the clip zone (outboard of the skirt, by the straps): the straps flex over their pegs by
  design. --include-clips keeps it in; use that with `-D clip_flex=3.3`, which moves the straps
  outward as they are when they ride the pegs, to show that nothing else in the clip binds;
* the plate's underside over the rim: it SITS on the rim/cord when closed (probe_closed_contact
  checks that), so "gap" and "lid pushed down" mean nothing there;
* the knuckles and pin bores: they run at the knuckle clearances by design, and in the three
  displaced cases (the allowance exceeds the notch clearance) they touch by construction. They are
  left out of the gap always and out of the penetration in the displaced cases (the nominal case
  still checks them); a case with an axial shift counts as displaced.

Pass: no penetration deeper than --tol at any angle in any case, and (nominal case
only) an exact clearance of at least --min-gap everywhere else while the lid is moving (>= 1 deg).

A wide run (`--min-deg 24 --max-deg 184 --step 2 --include-clips --min-gap 0`) follows the lid,
straps included as drawn, the rest of the way to its open stop: ribs past the rim, skirt and
straps past the antenna posts.

Exit status 1 on failure. Geometric only: not a substitute for the coupon print.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SPACING = 0.5  # surface sample spacing, mm
NEAR = 2.0  # only lid points this close to the base surface are tested exactly
KEEP = 3000  # ... of those, the closest ones (plus every point the side test puts inside)


def export(scad: Path, out: Path, part: str, coupon: bool, defines: tuple[str, ...] = ()) -> str:
    """Export one part as a binary STL (or .csg for the echo lines); return OpenSCAD's log."""
    cmd = ["openscad", "-o", str(out)]
    if out.suffix == ".stl":
        cmd += ["--export-format", "binstl"]
    cmd += ["-D", f'part="{part}"', "-D", f"coupon={'true' if coupon else 'false'}"]
    for d in defines:
        cmd += ["-D", d]
    done = subprocess.run([*cmd, str(scad)], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"openscad failed for {part}:\n{done.stderr[-2000:]}")
    return done.stderr


def echo_fields(log: str, key: str) -> dict[str, float]:
    """Numbers after `name=` on the echo line containing `key` ({} if there is no such line)."""
    line = next((x for x in log.splitlines() if key in x), "")
    return {k: float(v) for k, v in re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", line)}


def surface_points(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    """Surface samples SPACING apart plus the vertices, and the outward normal at each."""
    count = max(int(mesh.area / SPACING**2), 1000)
    pts, face = trimesh.sample.sample_surface(mesh, count, seed=1)
    return (
        np.vstack([pts, mesh.vertices]),
        np.vstack([mesh.face_normals[face], mesh.vertex_normals]),
    )


def rotate(points: np.ndarray, deg: float, axis: tuple[float, float]) -> np.ndarray:
    """Open the lid by `deg` about the hinge axis (x direction through y, z = axis)."""
    a = np.radians(deg)
    y, z = points[:, 1] - axis[0], points[:, 2] - axis[1]
    out = points.copy()
    out[:, 1] = axis[0] + y * np.cos(a) - z * np.sin(a)
    out[:, 2] = axis[1] + y * np.sin(a) + z * np.cos(a)
    return out


def swing(
    base: trimesh.Trimesh,
    base_tree: cKDTree,
    base_normals: np.ndarray,
    lid_pts: np.ndarray,
    knuckle: np.ndarray,
    axis: tuple[float, float],
    shift: tuple[float, float],
    degs: np.ndarray,
    displaced: bool | None = None,
) -> list[tuple[float, float, np.ndarray, float]]:
    """Per angle: (deg, deepest penetration, where, smallest exact gap outside the knuckles).

    `knuckle` marks the lid points in the knuckle zone; in a displaced case (by default, a non-zero
    radial `shift`) they are left out of the penetration too.
    """
    shifted = shift != (0.0, 0.0) if displaced is None else displaced
    rows = []
    for deg in degs:
        pts = rotate(lid_pts, float(deg), axis)
        pts[:, 1] += shift[0]
        pts[:, 2] += shift[1]
        d, j = base_tree.query(pts, distance_upper_bound=NEAR)
        idx = np.nonzero(np.isfinite(d))[0]
        # cheap side test against the nearest base sample's normal: every point it puts inside
        # the base is then measured exactly, however many closer (but clear) points there are
        behind = np.zeros(len(pts), dtype=bool)
        behind[idx] = (
            np.einsum("ij,ij->i", pts[idx] - base_tree.data[j[idx]], base_normals[j[idx]]) < 0.02
        )
        pen, where, gap = 0.0, np.zeros(3), float("inf")
        # the knuckle zone and the rest are tested separately, so that the many knuckle points
        # (always at the knuckle clearance) cannot crowd the rest out of the KEEP closest
        for zone_is_knuckle in (False, True):
            if zone_is_knuckle and shifted:
                continue  # knuckles touch by construction once the lid is displaced
            sel = idx[knuckle[idx] == zone_is_knuckle]
            if len(sel) == 0:
                continue
            closest = sel[np.argsort(d[sel])[:KEEP]]  # these decide the smallest gap
            sel = np.union1d(closest, sel[behind[sel]][: 6 * KEEP])
            signed = trimesh.proximity.signed_distance(base, pts[sel])  # > 0 inside the base
            worst = int(np.argmax(signed))
            if signed[worst] > pen:
                pen, where = float(signed[worst]), pts[sel][worst]
            if not zone_is_knuckle and (signed <= 0).any():
                gap = float((-signed[signed <= 0]).min())
        rows.append((float(deg), pen, where, gap))
    return rows


def run(
    scad: Path,
    coupon: bool,
    defines: tuple[str, ...] = (),
    include_clips: bool = False,
    max_deg: float = 15.0,
    step: float = 0.25,
    min_deg: float = 0.0,
    tol: float = 0.05,
    min_gap: float = 0.35,
    label: str = "",
    axial: float = 0.0,
) -> bool:
    """Run the swings (four, or eight with an axial shift), one line per case; True if all pass."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        log = export(scad, t / "echo.csg", "print", coupon, defines)
        hinge = echo_fields(log, "HINGE axis")
        axis = (hinge["y"], hinge["z"])
        play = hinge.get("play", 0.7)
        zone = echo_fields(log, "LATCHZONE")
        kz = echo_fields(log, "KNUCKLEZONE")  # absent in the as-printed model
        export(scad, t / "base.stl", "base", coupon, defines)
        export(scad, t / "lid.stl", "lid", coupon, defines)
        base = trimesh.load(t / "base.stl")
        lid = trimesh.load(t / "lid.stl")

    p, _ = surface_points(lid)
    drop = np.zeros(len(p), dtype=bool)
    if not include_clips:
        half = zone.get("w", 28.0) / 2 + 2
        drop |= (np.abs(p[:, 0]) > zone["x"] + 0.3 - (0 if kz else 1.3)) & (
            np.abs(p[:, 1] - zone["y"]) < half
        )
    radial = np.hypot(p[:, 1] - axis[0], p[:, 2] - axis[1])
    if kz:
        on_rim = (
            (np.abs(p[:, 2] - kz["rimz"]) < 0.02)
            & (np.abs(p[:, 0]) < kz["lo"])
            & (p[:, 1] > kz["d0"])
            & (p[:, 1] < kz["d1"])
        )
        drop |= on_rim
        xs = kz["x0"] + kz["hs"] * np.arange(int(kz["n"]))
        near_set = np.abs(p[:, [0]] - xs[None, :]).min(axis=1) < kz["half"] + 1
        # the knuckle barrels and notches, and the knuckle-to-plate leaf's back face, which runs at
        # the knuckle clearance from the base front wall
        leaf_back = (p[:, 1] < kz["d0"] + 0.7) & (p[:, 2] < kz["rimz"]) & (radial < 25.0)
        knuckle = near_set & ((radial < kz["r"] + 1.5) | leaf_back)
    else:  # as-printed model: the old coarse rule
        knuckle = radial < 45.0
    p, knuckle = p[~drop], knuckle[~drop]
    base_pts, base_normals = surface_points(base)
    base_tree = cKDTree(base_pts)
    degs = np.arange(min_deg, max_deg + 1e-9, step)

    radial_cases = {
        "nominal": (0.0, 0.0),
        f"lid {play:.2f} back": (play, 0.0),
        f"lid {play:.2f} forward": (-play, 0.0),
        f"lid {play:.2f} down": (0.0, -play),
    }
    # (name, axial shift along x, radial shift)
    cases = [(name, 0.0, shift) for name, shift in radial_cases.items()]
    if axial:
        cases = [
            (f"{name}, lid {dx:+.1f} axially", dx, shift)
            for dx in (-axial, axial)
            for name, shift in radial_cases.items()
        ]
    label = label or ("coupon" if coupon else "enclosure")
    ok = True
    for name, dx, shift in cases:
        moved = p + [dx, 0.0, 0.0] if dx else p
        rows = swing(
            base,
            base_tree,
            base_normals,
            moved,
            knuckle,
            axis,
            shift,
            degs,
            displaced=bool(dx) or shift != (0.0, 0.0),
        )
        deg, pen, where, _ = max(rows, key=lambda r: r[1])
        moving = [r[3] for r in rows if r[0] >= 1.0]
        gap = min(moving) if moving else float("inf")
        good = pen <= tol
        if name == "nominal":
            good = good and gap >= min_gap
        ok &= good
        print(
            f"{'OK  ' if good else 'FAIL'} swing {label} [{name}]: deepest penetration "
            f"{pen:.2f} mm at {deg:.2f} deg, at x={where[0]:.1f} y={where[1]:.1f} "
            f"z={where[2]:.1f}; smallest moving gap outside the knuckles {gap:.2f} mm",
            flush=True,
        )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scad", type=Path, default=HERE / "base_station_enclosure.scad")
    ap.add_argument("--coupon", action="store_true")
    ap.add_argument("--max-deg", type=float, default=15.0)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--min-deg", type=float, default=0.0, help="start here (wide runs)")
    ap.add_argument("--tol", type=float, default=0.05, help="allowed penetration, mm")
    ap.add_argument("--min-gap", type=float, default=0.35, help="nominal moving clearance, mm")
    ap.add_argument("-D", dest="defines", action="append", default=[], help="OpenSCAD override")
    ap.add_argument("--include-clips", action="store_true")
    ap.add_argument("--axial", type=float, default=0.0, help="lid shift +-A along the hinge")
    args = ap.parse_args()
    ok = run(
        args.scad,
        args.coupon,
        tuple(args.defines),
        args.include_clips,
        args.max_deg,
        args.step,
        args.min_deg,
        args.tol,
        args.min_gap,
        axial=args.axial,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
