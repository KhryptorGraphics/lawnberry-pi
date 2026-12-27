"""Simulated recordings: a yard with marked spots, an antenna whose RTK position is logged once a
second and a camera that takes five pictures a second; and what it would see of a lawn with a cord.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np

from scripts import approach_passes as ap

ORIGIN = (38.0, -91.0)
SETUP = {
    "camera_to_front_m": 2.10,
    "antenna_ahead_m": 0.25,
    "camera_height_m": 1.5,
    "camera_tilt_deg": 25.0,
}
FRONT_M = 1.85  # so far the front edge is ahead of the antenna


def position(x: float, y: float) -> dict:
    """The latitude and longitude ``x`` m east and ``y`` m north of the origin."""
    north = math.degrees(1 / 6_371_000)
    return {
        "latitude": ORIGIN[0] + y * north,
        "longitude": ORIGIN[1] + x * north / math.cos(math.radians(ORIGIN[0])),
    }


def drive(legs, speed=0.5, state="RTK_FIXED"):
    """Per picture (seconds, antenna) along ``legs`` [(x, y), ...] and the fixes once a second."""
    at, pictures = 0.0, []
    for (x0, y0), (x1, y1) in zip(legs, legs[1:], strict=False):
        length = math.dist((x0, y0), (x1, y1))
        steps = max(1, round(length / speed / 0.2))
        for i in range(steps):
            pictures.append((at, x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps))
            at += 0.2
    fixes = [(t, x, y, state) for t, x, y in pictures[::5]]
    return pictures, fixes


def write_recording(folder, name, legs, placed, spots, day=1, training=False, **how):
    """One round as the yard recorder and ``record`` leave it."""
    root = folder / name
    (root / ap.CAMERA).mkdir(parents=True)
    start = datetime(2027, 4, day, 17, tzinfo=UTC)
    pictures, fixes = drive(legs, **how)
    lines = []
    for n, (at, _, _) in enumerate(pictures):
        gps = None
        if past := [f for f in fixes if f[0] <= at]:
            seen_at, x, y, state = past[-1]
            stamp = (start + timedelta(seconds=seen_at)).isoformat().replace("+00:00", "Z")
            gps = {**position(x, y), "rtk_status": state, "timestamp": stamp}
        file = f"{ap.CAMERA}/{n:06d}.jpg"
        taken = (start + timedelta(seconds=at)).isoformat()
        lines.append(json.dumps({"file": file, "utc": taken, "source_utc": taken, "gps": gps}))
    (root / "frames.jsonl").write_text("\n".join(lines) + "\n")
    note = {
        "setup": SETUP,
        "placed": placed,
        "spots": {s: position(*spots[s]) for place in placed for s in place.split("-")},
        "training": training,
    }
    (root / ap.NOTE).write_text(json.dumps(note))
    return root


def lawn(rng, width=1280, height=960):
    """Grass: blades and tufts in many greens."""
    import cv2

    picture = np.zeros((height, width, 3), np.float32) + (55, 115, 80)  # BGR
    for size, strength in ((0.7, 40), (2.5, 45), (12, 40)):
        noise = cv2.GaussianBlur(rng.normal(size=(height, width)).astype(np.float32), (0, 0), size)
        picture += (noise / noise.std() * strength / 3)[..., None] * np.float32((0.6, 1.0, 0.9))
    return picture


def ground_seen(height_m, tilt_deg, yaw_deg=0.0, width=1280, height=960):
    """Of every pixel the point of the ground it shows, metres right and ahead of the camera.

    From the pixel to the ground, by turning the ray: the other way round than ``find_cord.View``.
    """
    x, y = np.meshgrid(np.arange(width) - width / 2, np.arange(height) - height / 2)
    focal = width / 2 / math.tan(math.radians(ap.HFOV_DEG / 2))
    tilt, yaw = math.radians(tilt_deg), math.radians(yaw_deg)
    down = focal * math.sin(tilt) + y * math.cos(tilt)
    far = height_m / np.maximum(down, 1e-3)  # above the horizon: kilometres away
    right, ahead = x * far, (focal * math.cos(tilt) - y * math.sin(tilt)) * far
    turned = right * math.cos(yaw) + ahead * math.sin(yaw)
    return turned, ahead * math.cos(yaw) - right * math.sin(yaw)


def with_cord(picture, ground, ends, colour=(20, 110, 235), thick_m=0.009):
    """The picture with a cord between ``ends``, and the mask of the pixels it is in. ``colour``
    None: a shadow. It leaves the light of the sky, so blue loses a little less."""
    (x0, y0), (x1, y1) = ends
    length = math.dist(*ends)
    right, ahead = ground
    off = ((right - x0) * (y1 - y0) - (ahead - y0) * (x1 - x0)) / length
    along = ((right - x0) * (x1 - x0) + (ahead - y0) * (y1 - y0)) / length
    wide = np.abs(np.gradient(off, axis=0)) + np.abs(np.gradient(off, axis=1))  # of one pixel
    inside = np.minimum(off + wide / 2, thick_m / 2) - np.maximum(off - wide / 2, -thick_m / 2)
    share = np.clip(inside / np.maximum(wide, 1e-9), 0, 1) * (along >= 0) * (along <= length)
    share = share[..., None]
    there = picture * np.float32((0.55, 0.45, 0.43)) if colour is None else np.float32(colour)
    return picture * (1 - share) + there * share, share[..., 0] > 0.05
