"""The stored recordings of the teach service: list, read, review, save, delete.

Split out of ``teach_service.py`` (file size); the methods run on ``TeachService``,
under its lock. Saving writes data only: a zone into the map configuration or a
job into the job list. It creates no mission and starts nothing.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from ..core.off_loop import bulk, store
from ..models.teach import TeachKind, TeachState
from . import teach_store
from .teach_review import TrackPoint, review_track
from .teach_store import now_iso

logger = logging.getLogger(__name__)

LIVE_STATES = (TeachState.RECORDING, TeachState.PAUSED)


class TeachConflict(Exception):
    """The request does not fit the current state (HTTP 409). The message is for the operator."""


class TeachNotFound(Exception):
    """No such recording (HTTP 404)."""


class TeachUnsavable(Exception):
    """A save was refused by a blocking problem (HTTP 422)."""

    def __init__(self, review: dict[str, Any]) -> None:
        self.problems = [p for p in review["problems"] if p["blocking"]]
        self.message = "The recording cannot be saved. " + " ".join(
            p["message"] for p in self.problems
        )
        super().__init__(self.message)


def _epoch(stamp: Any) -> float | None:
    try:
        return datetime.fromisoformat(stamp).timestamp()
    except (TypeError, ValueError):
        return None


def track_rows(points: list[dict[str, Any]]) -> list[list[Any]]:
    """Stored points as ``[lat, lon, "fixed" | "float"]`` rows."""
    return [[p["lat"], p["lon"], p.get("q", "fixed")] for p in points]


class TeachLibraryMixin:
    """``list_recordings`` .. ``delete`` for TeachService."""

    def _load(self, recording_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if self._rec is not None and self._rec["id"] == recording_id:
            return self._rec, self._points
        header = self.store.read_header(recording_id)
        if header is None:
            raise TeachNotFound(recording_id)
        return header, self.store.read_points(recording_id)

    @staticmethod
    def _row(header: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": header["id"],
            "kind": header["kind"],
            "name": header["name"],
            "state": header["state"],
            "points": header["points"],
            "float_points": header["float_points"],
            "distance_m": round(header["distance_m"], 3),
            "started_at": header["started_at"],
            "stopped_at": header.get("stopped_at"),
            "saved": header.get("saved"),
        }

    async def list_recordings(self) -> list[dict[str, Any]]:
        """One row per recording on disk, oldest first."""
        await self.startup()
        async with self._lock:
            return await bulk.run(self._rows)

    def _rows(self) -> list[dict[str, Any]]:
        rows = []
        for recording_id in self.store.ids():
            try:
                rows.append(self._row(self._load(recording_id)[0]))
            except (TeachNotFound, KeyError):
                logger.warning("Teach: recording %s is unreadable; not listed", recording_id)
        return rows

    async def get_recording(self, recording_id: str) -> dict[str, Any]:
        """A recording's row plus its whole track."""
        await self.startup()
        async with self._lock:
            header, points = await bulk.run(self._load, recording_id)
            return {**self._row(header), "track": track_rows(points)}

    def _review(
        self, recording_id: str, simplify_tolerance_m: float, close: bool
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        header, points = self._load(recording_id)
        boundaries, exclusions, map_error = teach_store.load_map_rings()
        review = review_track(
            recording_id=recording_id,
            kind=header["kind"],
            state=header["state"],
            track=[
                TrackPoint(p["lat"], p["lon"], p.get("q", "fixed"), _epoch(p.get("t")))
                for p in points
            ],
            simplify_tolerance_m=simplify_tolerance_m,
            close=close,
            boundaries=boundaries,
            exclusions=exclusions,
            map_error=map_error,
            limits=self.limits,
        )
        return header, review

    async def review(
        self, recording_id: str, simplify_tolerance_m: float = 0.10, close: bool = True
    ) -> dict[str, Any]:
        """Simplified geometry, measurements and problems. Changes nothing."""
        await self.startup()
        async with self._lock:
            return (await bulk.run(self._review, recording_id, simplify_tolerance_m, close))[1]

    async def save(
        self,
        recording_id: str,
        simplify_tolerance_m: float = 0.10,
        close: bool = True,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Write a stopped recording into the map (zone) or the job list (path).

        Writes data only: no mission is created, nothing is started, no mode changes.
        """
        await self.startup()
        async with self._lock:
            header, review = await bulk.run(self._review, recording_id, simplify_tolerance_m, close)
            if header["state"] == TeachState.SAVED:
                raise TeachConflict("This recording is already saved.")
            if header["state"] != TeachState.STOPPED:
                raise TeachConflict(
                    f"Cannot save: the recording is {header['state']}. Stop it first."
                )
            if not review["can_save"]:
                raise TeachUnsavable(review)
            geometry = [(lat, lon) for lat, lon in review["geometry"]]
            name = name or header["name"]
            if header["kind"] == TeachKind.PATH:
                saved = await store.run(
                    teach_store.save_path_as_job, name, recording_id, geometry, review["length_m"]
                )
            else:
                saved = await teach_store.save_zone_to_map(
                    header["kind"], name, recording_id, geometry
                )
            header.update(state=TeachState.SAVED.value, saved=saved, updated_at=now_iso())
            await store.run(self.store.write_header, header)
            self._forget(recording_id)
            logger.info(
                "Teach recording %s saved as %s %s", recording_id, saved["type"], saved["id"]
            )
            return {"saved": saved, "review": review}

    async def delete(self, recording_id: str) -> str:
        """Remove a recording's files. What it was saved as (zone or job) is not touched."""
        await self.startup()
        async with self._lock:
            header, _ = await bulk.run(self._load, recording_id)
            if header["state"] in LIVE_STATES:
                raise TeachConflict(
                    f"Cannot delete: the recording is {header['state']}. Use discard, or stop it."
                )
            await store.run(self.store.delete, recording_id)
            self._forget(recording_id)
            return recording_id


__all__ = [
    "LIVE_STATES",
    "TeachConflict",
    "TeachLibraryMixin",
    "TeachNotFound",
    "TeachUnsavable",
    "track_rows",
]
