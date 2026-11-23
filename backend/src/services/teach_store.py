"""Disk side of teach-and-repeat: recording files, and writing a result into the map / jobs.

Layout under ``<LAWNBERRY_DATA_DIR>/teach/<recording_id>/``:

- ``header.json``: identity, state, settings, counters. Rewritten atomically
  (temp file + rename) on every state change.
- ``points.jsonl``: one stored point per line, append-only, flushed per point. A
  crash can tear only the line being written; ``read_points`` drops a torn tail
  and trims the file so the next append starts on a clean line.

Nothing here commands the mower. Saving writes data only.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .teach_geometry import LatLon

logger = logging.getLogger(__name__)

HEADER_FILE = "header.json"
POINTS_FILE = "points.jsonl"
_ID_RE = re.compile(r"^[0-9A-Za-z_-]{1,64}$")
# Blade off and the mission default speed: a taught path is a transit until someone decides else.
PATH_WAYPOINT_SPEED = 50


def now_iso() -> str:
    """Current UTC time, ISO 8601."""
    return datetime.now(UTC).isoformat()


def default_root() -> Path:
    """``<LAWNBERRY_DATA_DIR>/teach`` (``./data/teach`` when the variable is unset)."""
    return Path(os.getenv("LAWNBERRY_DATA_DIR", "./data")) / "teach"


def valid_id(recording_id: str) -> bool:
    """Whether the id is safe to use as a directory name."""
    return bool(_ID_RE.match(recording_id))


def new_id() -> str:
    """A sortable, unique recording id."""
    return f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"


class RecordingStore:
    """Reads and writes the recordings under one root directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _dir(self, recording_id: str) -> Path:
        return self.root / recording_id

    def ids(self) -> list[str]:
        """Ids of every recording that has a header, oldest first."""
        if not self.root.is_dir():
            return []
        return sorted(
            p.name
            for p in self.root.iterdir()
            if p.is_dir() and valid_id(p.name) and (p / HEADER_FILE).is_file()
        )

    def write_header(self, header: dict[str, Any]) -> None:
        """Atomically replace the header. Raises ``OSError`` when it cannot be written."""
        directory = self._dir(header["id"])
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / (HEADER_FILE + ".tmp")
        tmp.write_text(json.dumps(header, indent=2))
        os.replace(tmp, directory / HEADER_FILE)

    def read_header(self, recording_id: str) -> dict[str, Any] | None:
        """The header, or None when the recording does not exist or cannot be read."""
        if not valid_id(recording_id):
            return None
        try:
            data = json.loads((self._dir(recording_id) / HEADER_FILE).read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("id") == recording_id else None

    def append_point(self, recording_id: str, point: dict[str, Any]) -> None:
        """Append one stored point and flush it. Raises ``OSError`` on failure."""
        with (self._dir(recording_id) / POINTS_FILE).open("a") as handle:
            handle.write(json.dumps(point, separators=(",", ":")) + "\n")
            handle.flush()

    def read_points(self, recording_id: str, repair: bool = False) -> list[dict[str, Any]]:
        """Every complete stored point. ``repair`` trims a torn last line off the file."""
        path = self._dir(recording_id) / POINTS_FILE
        try:
            raw = path.read_bytes()
        except OSError:
            return []
        points: list[dict[str, Any]] = []
        good = 0  # bytes of the file that hold complete, valid lines
        for line in raw.splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            try:
                point = json.loads(line)
                lat, lon = float(point["lat"]), float(point["lon"])
            except (ValueError, KeyError, TypeError):
                break
            point["lat"], point["lon"] = lat, lon
            points.append(point)
            good += len(line)
        if good < len(raw):
            logger.warning(
                "Teach recording %s: dropped %d torn byte(s) at the end of the track",
                recording_id,
                len(raw) - good,
            )
            if repair:
                with path.open("r+b") as handle:
                    handle.truncate(good)
        return points

    def delete(self, recording_id: str) -> None:
        """Remove a recording's files."""
        if valid_id(recording_id):
            shutil.rmtree(self._dir(recording_id), ignore_errors=True)


# --- the saved map and the job list -------------------------------------------------


def load_map_rings() -> tuple[list[list[LatLon]], list[list[LatLon]], str | None]:
    """(boundary rings, exclusion rings, error) of the saved map, as the mission gate reads it."""
    from ..nav.zone_coverage import load_zone_rings

    try:
        boundaries, exclusions = load_zone_rings()
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        return [], [], str(exc)
    return boundaries, exclusions, None


async def save_zone_to_map(
    kind: str, name: str, recording_id: str, ring: list[LatLon]
) -> dict[str, str]:
    """Add a boundary or exclusion zone to the map configuration; returns ``saved``.

    The zone is ADDED in the ``zones`` format the map editor uses (GeoJSON
    polygon, ``[lng, lat]``, ring repeated at the end). The map route's own PUT is
    not used: its overlap rule refuses any exclusion that lies inside a boundary.
    """
    from ..api.routers import maps

    zone_id = f"teach-{recording_id}"
    coords = [[lon, lat] for lat, lon in ring]
    coords.append(list(coords[0]))
    config = dict(await maps.get_map_configuration(simulate_fallback=None))
    zones = [z for z in (config.get("zones") or []) if z.get("zone_id") != zone_id]
    zones.append(
        {
            "zone_id": zone_id,
            "zone_type": kind,
            "name": name,
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "last_modified": now_iso(),
            "source": "teach",
        }
    )
    config.update(zones=zones, updated_by="teach", updated_at=now_iso())
    maps._save_config(config)  # swallows write errors, so read it back
    stored = (await maps.get_map_configuration(simulate_fallback=None)).get("zones") or []
    if not any(z.get("zone_id") == zone_id for z in stored):
        raise OSError("the map configuration could not be written")
    return {"type": "zone", "id": zone_id, "name": name}


def save_path_as_job(
    name: str, recording_id: str, path: list[LatLon], length_m: float | None
) -> dict[str, str]:
    """Store a taught path as a planning job that carries its waypoints; returns ``saved``.

    The job is data. ``zones`` holds a token that matches no map zone, so the
    planning job's own start route (a coverage mow of the job's zones) finds
    nothing to mow and refuses, instead of mowing every boundary.
    """
    from ..api.routers import planning

    job_id = f"teach-{recording_id}"  # stable, so a repeated save cannot make a second job
    jobs = planning._load_jobs()
    jobs[job_id] = {
        "id": job_id,
        "name": name,
        "schedule": None,
        "zones": [f"teach-path:{recording_id}"],
        "priority": 1,
        "enabled": True,
        "created_at": now_iso(),
        "kind": "taught_path",
        "teach_recording_id": recording_id,
        "length_m": length_m,
        "waypoints": [
            {"lat": lat, "lon": lon, "blade_on": False, "speed": PATH_WAYPOINT_SPEED}
            for lat, lon in path
        ],
    }
    planning._save_jobs(jobs)  # swallows write errors, so read it back
    if job_id not in planning._load_jobs():
        raise OSError("the planning jobs file could not be written")
    return {"type": "job", "id": job_id, "name": name}


__all__ = [
    "RecordingStore",
    "default_root",
    "load_map_rings",
    "new_id",
    "now_iso",
    "save_path_as_job",
    "save_zone_to_map",
    "valid_id",
]
