"""Render every printable and prove mesh topology plus negative-volume fit checks.

Requires OpenSCAD 2021.01+ and xvfb-run for PNG previews; Python standard library only.
Run from any directory: python hardware/mounts/build_printables.py
Outputs are published only after all mesh/clearance checks pass. No strength/IP claim.

Each published STL also gets a `3mf/<part>.3mf` repackaging of that same mesh, so a slicer
can be fed either file. Hand-made slicer projects left in this directory are only AUDITED
against the published meshes - never rewritten, because they also carry the operator's
print settings - and any mismatch is reported as a warning.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Sleeve set size: the bar sizes the clamp takes. MUST match clamp_bar_od_mm in common.scad;
# an out-of-range index fails loudly there rather than silently building a wrong part.
CLAMP_INSERT_COUNT = 5
PARTS = [
    ("arm_layer_center", "hitch_arm_layer", {"arm_part": "center"}),
    ("arm_layer_left", "hitch_arm_layer", {"arm_part": "left"}),
    ("arm_layer_right", "hitch_arm_layer", {"arm_part": "right"}),
    ("arm_head_left", "hitch_arm_layer", {"arm_part": "head_left"}),
    ("arm_head_right", "hitch_arm_layer", {"arm_part": "head_right"}),
    ("arm_layer_gauge", "hitch_arm_layer", {"arm_part": "gauge"}),
    *[
        (
            f"arm_brace_bar_{side}_{index}",
            "arm_support",
            {"arm_brace_part": f"bar_{index}", "arm_brace_side": side},
        )
        for side in ("left", "right")
        for index in range(3)
    ],
    ("lapbar_clamp_anchor", "lapbar_four_bolt_clamp", {"clamp_part": "anchor"}),
    ("lapbar_clamp_cap", "lapbar_four_bolt_clamp", {"clamp_part": "cap"}),
    *[
        (
            f"lapbar_clamp_insert_{index}",
            "lapbar_four_bolt_clamp",
            {"clamp_part": "insert", "clamp_insert_index": index},
        )
        for index in range(CLAMP_INSERT_COUNT)
    ],
    # Steering pushrods: three prints per rod, print two sets. servo_end and sleeve are
    # print-in-place (tube + captive lever); see LEGACY_BODIES.
    *[
        (f"pushrod_{piece}", "pushrod", {"rod_part": piece})
        for piece in ("servo_end", "sleeve", "inner")
    ],
    *[
        (f"pushrod_gauge_{index}", "pushrod", {"rod_part": "gauge", "rod_gauge_index": index})
        for index in range(3)
    ],
    # Bench coupons for the lock holding test (one each).
    *[
        (f"pushrod_{piece}", "pushrod", {"rod_part": piece})
        for piece in ("joint_coupon", "joint_coupon_spigot", "rack_coupon", "rack_coupon_bar")
    ],
    ("throttle_servo_mount", "throttle_servo_mount", {}),
    ("estop_bracket", "estop_bracket", {}),
    ("estop_contact_cover", "estop_contact_cover", {}),
    ("enclosure_body", "enclosure_body", {}),
    ("hitch_gauge", "enclosure_body", {"body_part": "hitch_gauge"}),
    ("camera_tower_base", "camera_tower", {"tower_part": "base"}),
    ("camera_tower_segment", "camera_tower", {"tower_part": "segment"}),
    ("camera_tower_extension", "camera_tower", {"tower_part": "extension"}),
    ("camera_tower_cap", "camera_tower", {"tower_part": "cap"}),
    ("camera_tower_backing", "camera_tower", {"tower_part": "backing"}),
    ("enclosure_lid", "enclosure_lid", {}),
    *[
        (f"camera_{dispatch}", "camera_mount", {"camera_part": dispatch})
        for dispatch in (
            "pi_housing",
            "pi_bottom",
            "pi_carrier",
            "pi_retainer",
            "pi_lens_insert",
            "pi_face_gasket",
            "pi_floor_gasket",
            "pi_insert_gasket",
            "pi_rim_gasket",
            "pi_lens_gauge",
            "pi_tile_fit_kit",
            "pi_groove_pad_kit",
            "stereo_housing",
            "stereo_bottom",
            "stereo_carrier",
            "stereo_retainer",
            "stereo_lens_insert_left",
            "stereo_lens_insert_right",
            "stereo_face_gasket",
            "stereo_floor_gasket",
            "stereo_insert_gasket_left",
            "stereo_insert_gasket_right",
            "stereo_rim_gasket_left",
            "stereo_rim_gasket_right",
            "stereo_lens_gauge",
            "stereo_tile_fit_kit",
            "stereo_groove_pad_kit",
            "foot",
        )
    ],
    *[
        (f"servo_adapter_{piece}", "servo_pushrod_adapter", {"adapter_part": piece})
        for piece in ("right", "left", "gauge")
    ],
    ("fit_gauge_1", "actuation_fit_gauge", {"gauge": 1}),
    ("fit_gauge_2", "actuation_fit_gauge", {"gauge": 2}),
    ("sensor_carrier", "sensor_carrier", {}),
    ("harness_saddle", "accessory_mounts", {"accessory_part": "harness_saddle"}),
    ("equipment_saddle", "accessory_mounts", {"accessory_part": "equipment_saddle"}),
    ("antenna_deck", "accessory_mounts", {"accessory_part": "antenna_deck"}),
]
# Print-in-place legacy pieces publish several captive bodies in one print. PARTS stays a list of
# (name, source, parameters); a name listed here is gated by mesh_report with that body count (and
# so by the PIP release gate); every other legacy piece must be a single solid.
LEGACY_BODIES: dict[str, int] = {
    "pushrod_servo_end": 2,
    "pushrod_sleeve": 2,
    "pushrod_joint_coupon": 2,
    "pushrod_rack_coupon": 2,
}
# Coloured OpenCSG previews of assemblies.scad scenes for INSTALL.md.
# (name, assembly, full OpenSCAD camera, automatic fit).
# Large CSG clipping solids distort --viewall for the arm scenes; their default
# dimension illustrations use explicit cameras to keep the hardware legible.
VIEWS = [
    ("overview", "overview", "0,560,450,60,0,42,5400", False),
    ("steering_arms", "steering_arms", "0,560,330,62,0,42,3900", False),
    ("arm_layer", "arm_layer", "0,120,220,70,0,35,2200", False),
    ("lapbar_connector", "lapbar_connector", "-355.6,1075,485.23,65,0,35,700", False),
    ("rod_adjustment", "rod_adjustment", "0,0,0,70,0,35,0", True),
    ("estop_station", "estop_station", "0,0,0,60,0,-35,0", True),
    ("enclosure_mounted", "enclosure_mounted", "0,560,450,70,0,42,5400", False),
    ("enclosure_tongue", "enclosure_mounted", "0,450,450,60,0,150,5600", False),
    ("tower_base", "tower_base", "0,0,0,65,0,150,0", True),
    ("tower_full", "tower", "0,0,0,70,0,150,0", True),
    ("enclosure_cutaway", "enclosure", "0,0,0,60,0,30,0", True),
    ("estop_exploded", "estop", "0,0,0,60,0,-40,0", True),
    ("camera_stack", "camera_stack", "0,0,0,70,0,-35,0", True),
    ("camera_pi_exploded", "camera_pi_exploded", "0,0,0,65,0,-35,0", True),
    ("camera_stereo_exploded", "camera_stereo_exploded", "0,0,0,65,0,-35,0", True),
    ("sensor_tilt", "sensor", "0,0,0,60,0,-35,0", True),
    ("servo_adapter", "servo_adapter", "0,0,0,70,0,35,0", True),
]
CHECKS = [
    "body_lid",
    "box_mount_bores",
    "lid_nut_access",
    "throttle_bores",
    "frame_bores",
    "frame_nut_access",
    "arm_layer_hitch_bore",
    "arm_layer_gauge_bores",
    "arm_servo_passages",
    "arm_servo_hardware_access",
    "arm_layer_aux_bores",
    "arm_tower_clearance",
    "arm_joint_bores",
    "arm_layer_root_clearance",
    "arm_plate_clearance",
    "arm_brace_stations",
    "arm_brace_pair_clearance",
    "arm_brace_insertion",
    "arm_brace_bar_fit",
    "arm_brace_bolt_bores",
    "clamp_four_bolts",
    "arm_layer_gland_paths",
    "arm_layer_box_fasteners",
    "arm_layer_box_clearance",
    "clamp_tube_fit",
    "clamp_insert_clear",
    "clamp_pin_bore",
    "rod_end_bores",
    "rod_joint_fit",
    "rod_rack_fit",
    "rod_lever_open_clear",
    "rod_lever_closed_clear",
    "rod_jaw_open_clear",
    "rod_tooth_sweep",
    "rod_clamp_interface",
    "rod_clamp_sweep",
    "rod_servo_sweep",
    "rod_servo_sweep_band",
    "tongue_bore",
    "tongue_aux_bores",
    "tower_wall_bores",
    "tower_brace_bores",
    "tower_foot_bores",
    "tower_port",
    "tower_body_clearance",
    "tower_lid_clearance",
    "tower_joint",
    "tower_cable_path",
    "tower_cap_bores",
    "tower_cap_socket",
    "estop_cover",
    "estop_contacts",
    "estop_bore",
    "camera_bottom_clearance",
    "camera_bottom_service",
    "camera_carrier_fixings",
    "camera_carrier_travel",
    "camera_cassette_insertion",
    "camera_pcb_groove_capacity",
    "camera_bottom_fixings",
    "camera_flange_bores",
    "camera_flange_access",
    "camera_stack_joints",
    "camera_usb_housing_bends",
    "camera_usb_base_bend",
    "camera_fov",
    "camera_material_gauges",
    "sensor_pitch",
    "arm_servo_registration",
    "arm_head_joint_clearance",
    "arm_head_joint_seating_material",
    "servo_adapter_bolt_passages",
    "servo_adapter_hardware_access",
    "servo_adapter_sweep_clearance",
    "servo_adapter_eye_fit",
]

# Contact checks are inverse clearances and MUST succeed for every station
# and both root seats, not merely for any one joint in the assembly.
CONTACT_CHECKS = [
    *(("arm_brace_bar_contact", index) for index in range(3)),
    *(("arm_root_seat_contact", index) for index in range(2)),
    *(("arm_head_joint_seat_contact", index) for index in range(8)),
    *(("clamp_insert_grip", index) for index in range(CLAMP_INSERT_COUNT)),
    *(("camera_bottom_nut_land_contact", index) for index in range(8)),
    *(("camera_carrier_nut_land_contact", index) for index in range(4)),
    *(("camera_flange_land_contact", index) for index in range(16)),
    *(("camera_floor_gasket_contact", index) for index in range(4)),
    *(("camera_face_gasket_contact", index) for index in range(4)),
    *(("camera_insert_gasket_contact", index) for index in range(6)),
    *(("camera_rim_gasket_contact", index) for index in range(3)),
    *(("arm_servo_washer_land_contact", index) for index in range(12)),
    *(("servo_adapter_seat_contact", index) for index in range(2)),
    *(("servo_adapter_washer_land_contact", index) for index in range(12)),
    *(("rod_lever_captive", index) for index in range(4)),
    *(("rod_tooth_engaged", index) for index in range(4)),
    *(("rod_withdraw_blocked", index) for index in range(8)),
    *(("rod_lever_clamp_contact", index) for index in range(2)),
    # The compliant jaw's preload (0 joint spigot, 1 rack bar at nominal): bent >= 1.0 mm closed.
    *(("rod_jaw_preload", index) for index in range(2)),
    *(("rod_span_pin_contact", index) for index in range(4)),
    *(("box_mount_boss_land_contact", index) for index in range(4)),
]


# Per-command cap for every openscad invocation. 240 s was tuned when the check set was smaller;
# the heavier probes (arm_brace_insertion's Minkowski sweep, rod_servo_sweep_band) run concurrently
# on a 4-core Pi and their wall time inflates with contention, so a tight cap fails a good build.
COMMAND_TIMEOUT_S = 600
# Probe runs are independent single-threaded CGAL renders, several of them minutes long, so
# they run concurrently. Two cores stay free for the OS; each render can hold a few GB.
PROBE_WORKERS = max(1, min(6, (os.cpu_count() or 2) - 2))


def run(command: list[str], *, empty: bool = False, timeout_s: int | None = None) -> str:
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout_s or COMMAND_TIMEOUT_S,
        check=False,
    )
    text = result.stdout + result.stderr
    if empty and result.returncode == 1 and "Current top level object is empty" in text:
        if "WARNING:" not in text and "ERROR:" not in text:
            return text
    if result.returncode or "WARNING:" in text or "ERROR:" in text:
        raise RuntimeError(f"Command failed: {command}\n{text}")
    return text


def mesh_report(path: Path, bodies: int = 1) -> dict:
    """Prove an STL is ``bodies`` closed, positive solids that fit the printer.

    ``bodies`` > 1 is a print-in-place piece: one print that leaves the bed as several
    captive bodies. Those are additionally checked by ``pip_gate.pip_report``.
    """
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Missing binary STL: {path}")
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + count * 50 or count == 0:
        raise ValueError(f"Malformed or empty binary STL: {path}")
    vertices: dict[tuple, int] = {}
    edges: dict[tuple[int, int], list] = {}
    parent = list(range(count))
    signed: list[float] = []
    corners: list[tuple] = []

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index in range(count):
        row = struct.unpack_from("<12fH", data, 84 + index * 50)
        points = [tuple(row[start : start + 3]) for start in (3, 6, 9)]
        if not all(math.isfinite(value) for point in points for value in point):
            raise ValueError(f"Nonfinite vertex: {path}")
        ids = [vertices.setdefault(point, len(vertices)) for point in points]
        a, b, c = points
        ab = [b[k] - a[k] for k in range(3)]
        ac = [c[k] - a[k] for k in range(3)]
        cross = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        if sum(value * value for value in cross) < 1e-16:
            raise ValueError(f"Degenerate triangle: {path}, {index}")
        signed.append(
            (
                a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
            )
            / 6
        )
        corners.append((a, b, c))
        for u, v in zip(ids, ids[1:] + ids[:1], strict=True):
            edge = (min(u, v), max(u, v))
            state = edges.setdefault(edge, [0, 0, index])
            state[0] += 1
            state[1] += 1 if u < v else -1
            parent[root(index)] = root(state[2])
    if any(uses != 2 or balance != 0 for uses, balance, _ in edges.values()):
        raise ValueError(f"Nonmanifold edge or inconsistent winding: {path}")
    labels = [root(index) for index in range(count)]
    body_volume: dict[int, float] = {}
    for label, part in zip(labels, signed, strict=True):
        body_volume[label] = body_volume.get(label, 0.0) + part
    components = len(body_volume)
    volume = sum(body_volume.values())
    if components != bodies or any(value <= 0 for value in body_volume.values()):
        noun = "positive connected solid" if bodies == 1 else "positive captive bodies"
        raise ValueError(f"Expected {bodies} {noun}: {path}, {components=}, {volume=}")
    low = [min(point[k] for point in vertices) for k in range(3)]
    high = [max(point[k] for point in vertices) for k in range(3)]
    size = [high[k] - low[k] for k in range(3)]
    if abs(low[2]) > 0.001 or max(size[:2]) > 420.001 or size[2] > 500.001:
        raise ValueError(f"Not bed-zero or exceeds 420x420x500 printer: {path}, {low=}, {size=}")
    report = {
        "triangles": count,
        "connected_solids": components,
        "watertight": True,
        "consistent_winding": True,
        "bounds_mm": [low, high],
        "size_mm": [round(value, 3) for value in size],
        "volume_mm3": round(volume, 3),
        # Raw STL bytes can vary between equivalent exports. This canonical
        # digest ignores triangle/vertex ordering, not changes in triangulation.
        "stl_sha256": hashlib.sha256(data).hexdigest(),
        "mesh_sha256": canonical_mesh_digest(path),
    }
    if bodies > 1:
        import numpy as np  # local import: the legacy build stays standard-library only
        from pip_gate import pip_report

        report.update(pip_report(np.array(corners, dtype=float), np.array(labels)))
    return report


def _remove_stale_profile_exports(
    previous_names: set[str],
    current_names: set[str],
    legacy_names: set[str],
    publish_root: Path,
) -> list[str]:
    """Remove old profile-only part files no longer declared by the catalog."""
    stale_names = previous_names - current_names - legacy_names
    removed = []
    for name in sorted(stale_names):
        if Path(name).name != name:
            raise ValueError(f"Invalid prior profile part name: {name!r}")
        files = (
            publish_root / f"{name}.stl",
            publish_root / f"prev_{name}.png",
            publish_root / "3mf" / f"{name}.3mf",
        )
        found = False
        for path in files:
            if path.is_file() or path.is_symlink():
                path.unlink()
                found = True
        if found:
            removed.append(name)
    return removed


def read_stl_triangles(path: Path) -> list[tuple]:
    """The binary STL's triangles as corner triples, in file order."""
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Missing binary STL: {path}")
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + count * 50 or count == 0:
        raise ValueError(f"Malformed or empty binary STL: {path}")
    return [
        tuple(
            tuple(
                round(value, 5)
                for value in struct.unpack_from("<12fH", data, 84 + index * 50)[start : start + 3]
            )
            for start in (3, 6, 9)
        )
        for index in range(count)
    ]


def canonical_mesh_digest(path: Path) -> str:
    """Digest rounded triangles independent of vertex/triangle ordering.

    Re-tessellating the same surface can change this hash; it is not a
    geometric-equivalence proof. A raw STL hash can also vary for identical
    triangles because the export's byte stream is not reliably stable.
    """
    faces = sorted(tuple(sorted(face)) for face in read_stl_triangles(path))
    payload = ";".join(",".join(f"{x:.4f},{y:.4f},{z:.4f}" for x, y, z in face) for face in faces)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_3mf(source: Path, target: Path) -> None:
    """Repackage a published STL as a 3MF so a slicer opens exactly the shipped mesh.

    3MF addresses the positive octant, so the mesh is shifted by its own negative minimum in
    X and Y; the parts are already bed-zero in Z. Triangle winding and vertex order are kept,
    which makes the output reproducible.
    """
    triangles = read_stl_triangles(source)
    low = [min(corner[axis] for face in triangles for corner in face) for axis in range(3)]
    shift = [-value if value < 0 else 0.0 for value in low]
    index: dict[tuple[float, float, float], int] = {}
    points: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for face in triangles:
        corners = []
        for axis in range(3):
            corner = tuple(round(face[axis][i] + shift[i], 5) for i in range(3))
            if corner not in index:
                index[corner] = len(points)
                points.append(corner)
            corners.append(index[corner])
        faces.append(tuple(corners))
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", source.stem)
    vertices = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in points)
    mesh_faces = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in faces)
    target.parent.mkdir(parents=True, exist_ok=True)

    def member(filename: str) -> zipfile.ZipInfo:
        # A fixed timestamp keeps the package byte-identical across runs, unlike the STL
        # export, so validation.json's hash of it is meaningful.
        info = zipfile.ZipInfo(filename, date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        return info

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(
            member("[Content_Types].xml"),
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package'
            '.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package'
            '.3dmanufacturing-3dmodel+xml"/>'
            "</Types>",
        )
        package.writestr(
            member("_rels/.rels"),
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas'
            '.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
            "</Relationships>",
        )
        package.writestr(
            member("3D/3dmodel.model"),
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com'
            '/3dmanufacturing/core/2015/02">'
            f'<metadata name="Title">{name}</metadata>'
            "<resources>"
            f'<object id="1" type="model" name="{name}"><mesh><vertices>{vertices}</vertices>'
            f"<triangles>{mesh_faces}</triangles></mesh></object>"
            "</resources>"
            '<build><item objectid="1"/></build>'
            "</model>",
        )


def mesh_extent_3mf(path: Path) -> list[float] | None:
    """The per-axis extent of a 3MF's mesh, or None when it holds no vertices."""
    points = []
    with zipfile.ZipFile(path) as package:
        for member in package.namelist():
            if not member.lower().endswith(".model"):
                continue
            text = package.read(member).decode("utf8", "ignore")
            points.extend(
                (float(match.group(1)), float(match.group(2)), float(match.group(3)))
                for match in re.finditer(
                    r'<vertex\s+x="([-\d.eE+]+)"\s+y="([-\d.eE+]+)"\s+z="([-\d.eE+]+)"', text
                )
            )
    if not points:
        return None
    return [
        round(max(point[axis] for point in points) - min(point[axis] for point in points), 3)
        for axis in range(3)
    ]


def audit_print_projects(published: dict[str, list[float]]) -> list[dict]:
    """Compare slicer projects in this directory with the published meshes, read-only."""
    audit = []
    for project in sorted(ROOT.glob("*.3mf")):
        extent = mesh_extent_3mf(project)
        current = published.get(project.stem)
        if extent is None:
            status, detail = "unreadable", "no mesh vertices found"
        elif current is None:
            status, detail = "no_source", "no part of this name is generated by this script"
        elif [round(value, 3) for value in current] == extent:
            status, detail = "current", "matches the published STL"
        else:
            status, detail = "stale", f"project {extent} vs published {current} mm"
        audit.append({"file": project.name, "status": status, "detail": detail})
    return audit


def defines(parameters: dict) -> list[str]:
    return [
        arg for name, value in parameters.items() for arg in ("-D", f"{name}={json.dumps(value)}")
    ]


def annotate_svg(path: Path, title: str, notes: list[str], watermark: str) -> None:
    """Add a text overlay to an OpenSCAD 2D projection.

    OpenSCAD emits geometry only. A drawing that carries no dimension values, no part labels
    and no qualification statement is a silhouette, not an assembly drawing, so this appends a
    notes band below the projected geometry. The band extends the viewBox rather than
    overlapping the section, and the transform is deterministic: the same input gives the same
    bytes.
    """
    text = path.read_text(encoding="utf-8")
    match = re.search(r'viewBox="([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)"', text)
    if not match:
        raise ValueError(f"SVG without a viewBox: {path}")
    vx, vy, vw, vh = (float(value) for value in match.groups())

    band = 4.5 * (len(notes) + 3)
    new_h = vh + band
    text = text.replace(match.group(0), f'viewBox="{vx} {vy} {vw} {new_h}"')
    text = re.sub(r'height="[\d.]+mm"', f'height="{new_h}mm"', text, count=1)

    # White sheet FIRST (behind the geometry). Appending it with the text put it on top and
    # hid the section entirely.
    sheet = (
        f'\n<rect x="{vx:.2f}" y="{vy:.2f}" width="{vw:.2f}" height="{new_h:.2f}" fill="white"/>'
    )
    text = re.sub(r"(<svg\b[^>]*>)", r"\1" + sheet.replace("\\", "\\\\"), text, count=1)

    base = vy + vh
    rows = [
        (base + 5.0, title, 2.6, "bold"),
        (base + 9.5, watermark, 2.1, "bold"),
    ]
    for index, note in enumerate(notes):
        rows.append((base + 13.5 + index * 4.5, note, 1.9, "normal"))

    parts = ['<g font-family="Helvetica, Arial, sans-serif" fill="black">']
    for y, label, size, weight in rows:
        safe = label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        parts.append(
            f'<text x="{vx + 2:.2f}" y="{y:.2f}" font-size="{size}" '
            f'font-weight="{weight}">{safe}</text>'
        )
    parts.append("</g>")
    text = text.replace("</svg>", "\n".join(parts) + "\n</svg>")
    path.write_text(text, encoding="utf-8")


def build_hardware_77603(output_dir: Path | None = None) -> int:
    """Build the 77603 profile, keeping temporary geometry out of the published tree."""
    with tempfile.TemporaryDirectory(prefix=".cad-build-77603-", dir=ROOT) as staging:
        return _build_hardware_77603(Path(staging), output_dir)


def _build_hardware_77603(staging_root: Path, output_dir: Path | None) -> int:
    """Stage and validate the new profile before publishing its artifacts."""
    from hardware_77603_catalog import (  # local import: legacy build must not require it
        BUILD_VOLUME_MM,
        COMPONENT_INVENTORY,
        DRAWING_WATERMARK,
        HORN_RADIUS_MAX_MM,
        HORN_RADIUS_MIN_MM,
        MATERIAL_ASSUMPTIONS,
        PARTS_77603,
        PROBES_77603,
        USABLE_VOLUME_MM,
        VIEWS_77603,
    )

    out = (output_dir or ROOT / "generated_77603").resolve()
    publish_root = ROOT if output_dir is None else out
    if output_dir is not None and out.exists():
        raise SystemExit(f"refusing to overwrite existing output tree: {out}")

    previous_names = set()
    if output_dir is None:
        old_manifest_path = out / "validation.json"
        if old_manifest_path.is_file():
            old_manifest = json.loads(old_manifest_path.read_text())
            previous_names = set(old_manifest.get("parts", {}))
            previous_names.update(old_manifest.get("print_files", {}))

    def render_piece(piece) -> tuple:
        target = staging_root / f"{piece.name}.stl"
        run(
            [
                "openscad",
                "--export-format",
                "binstl",
                "-o",
                str(target),
                *defines(piece.parameters),
                str(ROOT / piece.source),
            ]
        )
        report = mesh_report(target, piece.bodies)
        size = report["size_mm"]
        if (
            size[0] > USABLE_VOLUME_MM[0]
            or size[1] > USABLE_VOLUME_MM[1]
            or size[2] > USABLE_VOLUME_MM[2]
        ):
            raise ValueError(
                f"{piece.name} exceeds the usable {USABLE_VOLUME_MM} mm envelope: {size}"
            )
        report.update(
            source=piece.source,
            parameters=piece.parameters,
            quantity=piece.quantity,
            print_orientation=piece.orientation,
            material_hypothesis=piece.material,
            note=piece.note,
            build_envelope_mm=list(BUILD_VOLUME_MM),
            usable_envelope_mm=list(USABLE_VOLUME_MM),
        )
        print(f"PASS mesh {piece.name}: {size}", flush=True)
        return piece.name, report

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        reports = dict(pool.map(render_piece, PARTS_77603))

    def run_probe(index: int, probe, params: dict) -> dict:
        # One staged file per run: concurrent runs of the same check must not share a path.
        target = staging_root / f"probe_{index:03d}_{probe.check}.stl"
        text = run(
            [
                "openscad",
                "--export-format",
                "binstl",
                "-o",
                str(target),
                # The parameter set carries the implemented check name; Probe.check is
                # only a human-facing label, so the parameter set must win the merge.
                *defines({"check": probe.check, **params}),
                str(ROOT / probe.source),
            ],
            empty=True,
            timeout_s=probe.timeout_s,
        )
        empty = "Current top level object is empty" in text
        if probe.expect == "empty" and not empty:
            raise ValueError(f"interference in check {probe.check} {params}: {text}")
        if probe.expect == "contact" and empty:
            raise ValueError(f"no retention/land in check {probe.check} {params}")
        print(f"PASS probe {probe.check} ({probe.expect}) {params}", flush=True)
        return {"check": probe.check, "expect": probe.expect, "empty": empty}

    runs = [(probe, params) for probe in PROBES_77603 for params in probe.parameter_sets]
    with concurrent.futures.ThreadPoolExecutor(max_workers=PROBE_WORKERS) as pool:
        futures = [
            pool.submit(run_probe, index, probe, params)
            for index, (probe, params) in enumerate(runs)
        ]
        try:
            # Catalog order is kept; the first failure cancels the runs not yet started.
            probes = [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    def render_view(scene) -> str:
        folder = "drawings" if scene.kind == "drawing" else "views"
        if scene.kind == "drawing":
            target = staging_root / f"{scene.name}.svg"
            run(
                [
                    "openscad",
                    "-o",
                    str(target),
                    *defines(scene.parameters),
                    str(ROOT / scene.source),
                ]
            )
            if not target.read_bytes().lstrip().startswith(b"<"):
                raise ValueError(f"Missing SVG drawing {scene.name}")
            variant = str(scene.parameters.get("horn_variant", "?"))
            annotate_svg(
                target,
                title=f"Throttle horn interface, variant {variant} - axonometric view",
                notes=[
                    "Units: millimetres. Axonometric projection; scale is not 1:1.",
                    f"Horn radius band: {HORN_RADIUS_MIN_MM}-{HORN_RADIUS_MAX_MM} mm "
                    "(variant C adjusts continuously in this range)",
                    "Lever capture, inside opening: 31.75 mm left-right x 12.70 mm "
                    "front-back (owner-selected)",
                    "All fits are PROTOTYPE geometry: horn holes, shaft position and lever "
                    "cross-section are unmeasured",
                    "Scale is not 1:1 unless printed at the stated sheet size",
                ],
                watermark=DRAWING_WATERMARK,
            )
        else:
            target = staging_root / f"{scene.name}.png"
            run(
                [
                    "xvfb-run",
                    "-a",
                    "openscad",
                    "-o",
                    str(target),
                    "--imgsize=1200,900",
                    "--projection=p",
                    f"--camera={scene.camera}",
                    "--colorscheme=Tomorrow",
                    *defines(scene.parameters),
                    str(ROOT / scene.source),
                ]
            )
            if not target.read_bytes().startswith(b"\x89PNG"):
                raise ValueError(f"Missing view {scene.name}")
        print(f"PASS {scene.kind} {scene.name}", flush=True)
        # Return the path the artifact will actually have after publishing, relative to
        # the mounts root: drawings stay in generated_77603/drawings, renders become
        # view_<name>.png beside the meshes. Recording "views/x.png" would describe a
        # directory that is never created.
        if folder == "drawings":
            return f"drawings/{target.name}"
        return f"view_{target.name}"

    def render_preview(part) -> str:
        name, source, parameters = part.name, part.source, part.parameters
        target = staging_root / f"prev_{name}.png"
        run(
            [
                "xvfb-run",
                "-a",
                "openscad",
                "-o",
                str(target),
                "--imgsize=1000,800",
                "--autocenter",
                "--viewall",
                "--render",
                "--colorscheme=Tomorrow",
                *defines(parameters),
                str(ROOT / source),
            ]
        )
        if not target.read_bytes().startswith(b"\x89PNG"):
            raise ValueError(f"Missing preview {name}")
        print(f"PASS preview {name}", flush=True)
        return name

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(render_preview, PARTS_77603))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        artifacts = list(pool.map(render_view, VIEWS_77603))

    # Prepare every 3MF in staging before changing any published model.
    print_files = {}
    for name in sorted(reports):
        target = staging_root / "3mf" / f"{name}.3mf"
        write_3mf(staging_root / f"{name}.stl", target)
        print_files[name] = {
            "path": f"3mf/{name}.3mf",
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }

    # Every file a 77603 piece, scene or probe reads, directly or through include/use, so a
    # change anywhere in that closure marks the manifest stale.
    sources = sorted(
        {
            *(p.source for p in PARTS_77603),
            *(v.source for v in VIEWS_77603),
            *(p.source for p in PROBES_77603),
            "throttle_77603/parameters.scad",
            "throttle_77603/printed_joints.scad",
            "pip_rod_joints.scad",
            "control_77603/parameters.scad",
            "control_77603/board_carriers.scad",
            "control_77603/chassis.scad",
            "control_77603/compute_tower.scad",
            "control_77603/cleat_carrier.scad",
            "control_77603/board_refs.scad",
            "control_77603/ina_holder.scad",
            "control_77603/sma_clip.scad",
            "electronics_rail.scad",
            "enclosure_body.scad",
            "enclosure_lid.scad",
            "arm_support.scad",
            "assemblies.scad",
            "camera_mount.scad",
            "camera_stack.scad",
            "camera_tower.scad",
            "estop_bracket.scad",
            "estop_contact_cover.scad",
            "lapbar_four_bolt_clamp.scad",
            "sensor_carrier.scad",
            "servo_pushrod_adapter.scad",
            "build_printables.py",
            "pip_gate.py",
            "hardware_77603_catalog.py",
            "hitch_arm_layer.scad",
            "pushrod.scad",
            "enclosure_common.scad",
            "common.scad",
        }
    )
    manifest = {
        "profile": "hardware_77603",
        "model": "Toro TimeCutter MAX Havoc MyRIDE 60 in, model 77603 (serial unknown)",
        "status": "geometry_generated_not_physically_qualified",
        "artifact_root": ("hardware/mounts" if output_dir is None else str(publish_root)),
        "watermark": DRAWING_WATERMARK,
        "tool": run(["openscad", "--version"]).strip(),
        "build_volume_mm": list(BUILD_VOLUME_MM),
        "usable_envelope_mm": list(USABLE_VOLUME_MM),
        "step_status": (
            "UNAVAILABLE: OpenSCAD 2021.01 has no STEP writer, and FreeCAD's CSG import"
            " meshes hull()/minkowski() (used by common.scad plate()/slot()); no BREP exported"
        ),
        "sources_sha256": {
            source: hashlib.sha256((ROOT / source).read_bytes()).hexdigest() for source in sources
        },
        "parts": reports,
        "print_files": print_files,
        "probes": probes,
        "artifacts": sorted(
            f"generated_77603/{a}" if output_dir is None and a.startswith("drawings/") else a
            for a in artifacts
        ),
        "component_inventory": [
            {"name": n, "quantity": q, "status": s, "role": r} for n, q, s, r in COMPONENT_INVENTORY
        ],
        "material_assumptions": MATERIAL_ASSUMPTIONS,
    }
    (staging_root / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # A custom output directory is isolated; the default keeps the repository's flat layout.
    (out / "drawings").mkdir(parents=True, exist_ok=True)
    (publish_root / "3mf").mkdir(parents=True, exist_ok=True)
    for name in sorted(reports):
        for filename in (f"{name}.stl", f"prev_{name}.png", f"3mf/{name}.3mf"):
            shutil.move(str(staging_root / filename), str(publish_root / filename))
    for artifact in artifacts:
        if artifact.startswith("drawings/"):
            filename = artifact.split("/", 1)[1]
            shutil.move(str(staging_root / filename), str(out / artifact))
        else:
            shutil.move(
                str(staging_root / artifact.removeprefix("view_")), str(publish_root / artifact)
            )
    removed = _remove_stale_profile_exports(
        previous_names,
        set(reports),
        {name for name, _, _ in PARTS},
        publish_root,
    )
    for name in removed:
        print(f"Removed obsolete profile export: {name}", flush=True)
    shutil.move(str(staging_root / "validation.json"), str(out / "validation.json"))
    print(
        f"Published {len(reports)} meshes, {len(print_files)} 3MFs, "
        f"{len(artifacts)} views/drawings and {len(probes)} probes to {out}"
    )
    return 0


def main() -> None:
    with tempfile.TemporaryDirectory(prefix=".cad-build-", dir=ROOT) as temp:
        staging = Path(temp)

        def render(part: tuple) -> tuple:
            name, source, parameters = part
            target = staging / f"{name}.stl"
            run(
                [
                    "openscad",
                    "--export-format",
                    "binstl",
                    "-o",
                    str(target),
                    *defines(parameters),
                    str(ROOT / f"{source}.scad"),
                ]
            )
            report = mesh_report(target, LEGACY_BODIES.get(name, 1))
            report.update(source=f"{source}.scad", parameters=parameters)
            print(f"PASS mesh {name}: {report['size_mm']}", flush=True)
            return name, report

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            reports = dict(pool.map(render, PARTS))

        def clearance(name: str) -> str:
            target = staging / f"check_{name}.stl"
            text = run(
                [
                    "openscad",
                    "--export-format",
                    "binstl",
                    "-o",
                    str(target),
                    "-D",
                    f"check={json.dumps(name)}",
                    str(ROOT / "fit_checks.scad"),
                ],
                empty=True,
            )
            if "Current top level object is empty" not in text:
                raise ValueError(f"Clearance interference in {name}: {text}")
            print(f"PASS clearance {name}", flush=True)
            return name

        # Check each actual pad independently; one contacting bar must not mask
        # another station's gap.
        def contact(item: tuple[str, int]) -> str:
            name, index = item
            label = f"{name}_{index}"
            target = staging / f"check_{label}.stl"
            text = run(
                [
                    "openscad",
                    "--export-format",
                    "binstl",
                    "-o",
                    str(target),
                    "-D",
                    f"check={json.dumps(name)}",
                    "-D",
                    f"contact_station={index}",
                    str(ROOT / "fit_checks.scad"),
                ],
                empty=True,
            )
            if "Current top level object is empty" in text:
                raise ValueError(f"NO CONTACT in {label}: bar does not reach its pad")
            print(f"PASS contact {label}", flush=True)
            return label

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            cleared = list(pool.map(clearance, CHECKS))
            contacted = list(pool.map(contact, CONTACT_CHECKS))

        def preview(part: tuple) -> None:
            name, source, parameters = part
            target = staging / f"prev_{name}.png"
            run(
                [
                    "xvfb-run",
                    "-a",
                    "openscad",
                    "-o",
                    str(target),
                    "--imgsize=1000,800",
                    "--autocenter",
                    "--viewall",
                    "--render",
                    "--colorscheme=Tomorrow",
                    *defines(parameters),
                    str(ROOT / f"{source}.scad"),
                ]
            )
            if not target.read_bytes().startswith(b"\x89PNG"):
                raise ValueError(f"Missing preview {name}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(preview, PARTS))

        def view(item: tuple) -> None:
            name, scene, camera, automatic_fit = item
            target = staging / f"view_{name}.png"
            run(
                [
                    "xvfb-run",
                    "-a",
                    "openscad",
                    "-o",
                    str(target),
                    "--imgsize=1200,900",
                    "--projection=p",
                    f"--camera={camera}",
                    *(["--autocenter", "--viewall"] if automatic_fit else []),
                    "--colorscheme=Tomorrow",
                    "-D",
                    f"assembly={json.dumps(scene)}",
                    str(ROOT / "assemblies.scad"),
                ]
            )
            if not target.read_bytes().startswith(b"\x89PNG"):
                raise ValueError(f"Missing view {name}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(view, VIEWS))
        for name in reports:
            for file in (f"{name}.stl", f"prev_{name}.png"):
                (staging / file).replace(ROOT / file)
        for name, _, _, _ in VIEWS:
            (staging / f"view_{name}.png").replace(ROOT / f"view_{name}.png")
        print_files = {}
        for name in sorted(reports):
            target = ROOT / "3mf" / f"{name}.3mf"
            write_3mf(ROOT / f"{name}.stl", target)
            print_files[name] = {
                "path": f"3mf/{name}.3mf",
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        projects = audit_print_projects(
            {name: report["size_mm"] for name, report in reports.items()}
        )
        for project in projects:
            if project["status"] != "current":
                print(
                    f"WARN print project {project['file']}: "
                    f"{project['status']} - {project['detail']}",
                    flush=True,
                )
        manifest = {
            "tool": run(["openscad", "--version"]).strip(),
            "status": "mesh_and_named_geometry_checks_passed_not_physical_qualification",
            "sources_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(ROOT.glob("*.scad"))
            },
            "parts": reports,
            "print_files": print_files,
            "print_projects": projects,
            "empty_interference_checks": cleared,
            "nonempty_contact_checks": contacted,
        }
        (ROOT / "validation.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stale = sum(1 for project in projects if project["status"] != "current")
        print(
            f"Published {len(reports)} STL/PNG pairs, {len(print_files)} 3MFs, "
            f"{len(VIEWS)} views; {len(cleared)} clearances and {len(contacted)} contacts "
            f"passed." + (f" {stale} print project(s) need attention." if stale else "")
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("legacy", "hardware_77603"),
        default="legacy",
        help="legacy rebuilds existing parts; hardware_77603 publishes beside them",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="hardware_77603 only: publish an isolated flat artifact tree here",
    )
    args = parser.parse_args()
    if args.profile == "legacy":
        main()
    else:
        raise SystemExit(build_hardware_77603(args.output_dir))
