"""Teach-and-repeat recorder: listens to RTK positions while the operator drives by hand.

It only listens. Nothing in the teach modules sends a command to the mower, and
saving a result writes data only (see ``teach_store.py``).

States: idle -> recording <-> paused -> stopped -> (saved | discarded) -> idle. One
recording is active at a time. Each sample must pass the quality bar
(``teach_quality.judge``); an accepted sample is stored only when it is at least
``min_spacing_m`` from the last stored point. Every state change and every stored
point is on disk before the call returns, and a recording found in state
recording or paused at start-up comes back PAUSED: nothing samples again until
the operator resumes.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.off_loop import store
from ..core.tasks import end_task
from ..models.teach import REJECTION_REASONS, PositionSample, TeachKind, TeachState
from ..nav.geoutils import haversine_m
from . import teach_quality as quality
from . import teach_store
from .teach_library import TeachConflict, TeachLibraryMixin, TeachNotFound, TeachUnsavable
from .teach_quality import PositionProvider, Verdict, finite
from .teach_review import ReviewLimits
from .teach_store import RecordingStore, now_iso

logger = logging.getLogger(__name__)

_LIVE = (TeachState.RECORDING, TeachState.PAUSED)
_ACTIVE = (*_LIVE, TeachState.STOPPED)


class TeachService(TeachLibraryMixin):
    """The recorder. See the module docstring for the rules."""

    def __init__(
        self,
        data_dir: Path | None = None,
        provider: PositionProvider | None = None,
        sample_period_s: float = 0.2,
        float_max_accuracy_m: float = quality.DEFAULT_FLOAT_MAX_ACCURACY_M,
        max_age_s: float = quality.DEFAULT_MAX_AGE_S,
        limits: ReviewLimits | None = None,
    ) -> None:
        self.store = RecordingStore(data_dir or teach_store.default_root())
        self._provider = provider
        self.sample_period_s = sample_period_s  # 0.2 s = 5 Hz
        self.float_max_accuracy_m = float_max_accuracy_m
        self.max_age_s = max_age_s
        self.limits = limits or ReviewLimits()
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._rec: dict[str, Any] | None = None  # header of the active recording
        self._points: list[dict[str, Any]] = []  # its stored points
        self._live: PositionSample | None = None
        self._started = False

    # ------------------------------------------------------------------ lifecycle

    def set_provider(self, provider: PositionProvider | None) -> None:
        """Replace the position provider (the app wires the sensor manager in here)."""
        self._provider = provider

    async def startup(self) -> None:
        """Adopt a recording left active by the previous run. Never resumes sampling.

        Runs once; every public method calls it first, so the service also works
        when the application lifespan did not run.
        """
        if self._started:
            return
        async with self._lock:
            if self._started:
                return
            for recording_id in reversed(await store.run(self.store.ids)):  # newest first
                header = await store.run(self.store.read_header, recording_id)
                if header is None or header.get("state") not in _ACTIVE:
                    continue
                was_live = header["state"] in _LIVE
                if self._rec is not None:
                    if was_live:  # a second live recording cannot exist: close it
                        header.update(state=TeachState.STOPPED.value, stopped_at=now_iso())
                        await store.run(self.store.write_header, header)
                    continue
                self._rec = header
                self._points = await store.run(self.store.read_points, recording_id, repair=True)
                self._recount()
                if was_live:
                    header["state"] = TeachState.PAUSED.value
                    header["resumed_after_restart"] = True
                    await self._persist()
                    logger.warning(
                        "Teach recording %s was active when the backend stopped; it is now "
                        "PAUSED with %d point(s). Resume it to continue.",
                        recording_id,
                        len(self._points),
                    )
            self._started = True

    async def shutdown(self) -> None:
        """Stop sampling. The recording stays on disk and comes back paused."""
        await self._stop_sampling()

    # ------------------------------------------------------------------- sampling

    def _sampling(self) -> bool:
        """Whether the sampling task runs on this event loop (one left on a dead loop does not)."""
        task = self._task
        return (
            task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop()
        )

    def _start_sampling(self) -> None:
        if self._provider is not None and not self._sampling():
            self._task = asyncio.create_task(self._sample_loop())

    async def _stop_sampling(self) -> None:
        running, task, self._task = self._sampling(), self._task, None
        if task is None or not running or task is asyncio.current_task():
            return
        await end_task(task, "Teach sampling")

    async def _read_provider(self) -> PositionSample | None:
        if self._provider is None:
            return None
        try:
            return await self._provider()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a failed read is a missing sample, never a guess
            logger.warning("Teach: position read failed: %s", exc)
            return None

    async def _sample_loop(self) -> None:
        while True:
            await self.ingest(await self._read_provider())
            await asyncio.sleep(self.sample_period_s)

    def _settings(self) -> dict[str, Any]:
        if self._rec is not None:
            return self._rec["settings"]
        return {
            "allow_float": False,
            "min_spacing_m": quality.DEFAULT_MIN_SPACING_M,
            "max_accuracy_m": quality.DEFAULT_MAX_ACCURACY_M,
            "float_max_accuracy_m": self.float_max_accuracy_m,
        }

    def _judge(self, sample: PositionSample | None) -> Verdict:
        settings = self._settings()
        return quality.judge(
            sample,
            allow_float=settings["allow_float"],
            max_accuracy_m=settings["max_accuracy_m"],
            float_max_accuracy_m=settings["float_max_accuracy_m"],
            max_age_s=self.max_age_s,
        )

    async def ingest(self, sample: PositionSample | None) -> str:
        """Judge one sample and, while recording, store or count it.

        Returns what happened: ``stored``, ``skipped_close``, a rejection reason,
        ``storage`` (the disk write failed) or ``not_recording``. The sampling loop
        calls this; tests call it directly.
        """
        async with self._lock:
            self._live = sample
            rec = self._rec
            if rec is None or rec["state"] != TeachState.RECORDING:
                return "not_recording"
            verdict = self._judge(sample)
            if verdict.reason is not None:
                rec["rejected"]["total"] += 1
                rec["rejected"]["reasons"][verdict.reason] += 1
                rec["last_rejection"] = {
                    "reason": verdict.reason,
                    "detail": f"{verdict.cause}: the point was not recorded.",
                    "at": now_iso(),
                }
                return verdict.reason
            assert sample is not None and sample.lat is not None and sample.lon is not None
            lat, lon, at = float(sample.lat), float(sample.lon), finite(sample.t)
            step = 0.0
            if self._points:
                last = self._points[-1]
                step = haversine_m(last["lat"], last["lon"], lat, lon)
                if step < rec["settings"]["min_spacing_m"]:
                    rec["skipped_close"] += 1
                    return "skipped_close"
            point = {
                "i": len(self._points),
                "lat": lat,
                "lon": lon,
                "q": "float" if verdict.quality == "float" else "fixed",
                "acc": finite(sample.accuracy_m),
                # The receiver's own time of the fix when it gave one (the outlier
                # rule judges speed between points), else the time it was stored.
                "t": now_iso() if at is None else datetime.fromtimestamp(at, UTC).isoformat(),
            }
            try:
                await store.run(self.store.append_point, rec["id"], point)
            except OSError as exc:  # not on disk means not recorded
                logger.error("Teach: could not store a point: %s", exc)
                rec["last_rejection"] = {
                    "reason": "storage",
                    "detail": f"The point could not be written to disk ({exc}).",
                    "at": now_iso(),
                }
                return "storage"
            self._points.append(point)
            rec["points"] = len(self._points)
            rec["float_points"] += int(point["q"] == "float")
            rec["distance_m"] += step
            rec["updated_at"] = now_iso()
            return "stored"

    # ---------------------------------------------------------------- transitions

    def _recount(self) -> None:
        """Counters that follow from the stored points; the file is the truth after a crash."""
        rec, pts = self._rec, self._points
        assert rec is not None
        rec["points"] = len(pts)
        rec["float_points"] = sum(1 for p in pts if p.get("q") == "float")
        rec["distance_m"] = sum(
            haversine_m(a["lat"], a["lon"], b["lat"], b["lon"])
            for a, b in zip(pts, pts[1:], strict=False)
        )

    async def _persist(self) -> None:
        assert self._rec is not None
        self._rec["updated_at"] = now_iso()
        await store.run(self.store.write_header, self._rec)

    def _require(self, *states: TeachState, action: str) -> dict[str, Any]:
        rec = self._rec
        if rec is None:
            raise TeachConflict(f"Cannot {action}: there is no recording.")
        if rec["state"] not in states:
            raise TeachConflict(f"Cannot {action}: the recording is {rec['state']}.")
        return rec

    def _forget(self, recording_id: str) -> None:
        if self._rec is not None and self._rec["id"] == recording_id:
            self._rec, self._points = None, []

    async def start_recording(
        self,
        kind: TeachKind | str,
        name: str,
        allow_float: bool = False,
        min_spacing_m: float = quality.DEFAULT_MIN_SPACING_M,
        max_accuracy_m: float = quality.DEFAULT_MAX_ACCURACY_M,
    ) -> dict[str, Any]:
        """Begin a new recording. Refused while another one is active or unsaved."""
        await self.startup()
        async with self._lock:
            if self._rec is not None:
                raise TeachConflict(
                    f"The recording '{self._rec['name']}' is {self._rec['state']}. "
                    "Save or discard it before starting another."
                )
            now = now_iso()
            rec = {
                "id": teach_store.new_id(),
                "kind": TeachKind(kind).value,
                "name": name,
                "state": TeachState.RECORDING.value,
                "started_at": now,
                "updated_at": now,
                "stopped_at": None,
                "settings": {
                    "allow_float": bool(allow_float),
                    "min_spacing_m": float(min_spacing_m),
                    "max_accuracy_m": float(max_accuracy_m),
                    "float_max_accuracy_m": self.float_max_accuracy_m,
                },
                "points": 0,
                "float_points": 0,
                "distance_m": 0.0,
                "skipped_close": 0,
                "rejected": {"total": 0, "reasons": dict.fromkeys(REJECTION_REASONS, 0)},
                "last_rejection": None,
                "resumed_after_restart": False,
                "saved": None,
            }
            await store.run(self.store.write_header, rec)
            self._rec, self._points = rec, []
            self._start_sampling()
        return await self.status()

    async def _transition(
        self, action: str, allowed: tuple[TeachState, ...], new: TeachState | None
    ) -> dict[str, Any]:
        await self.startup()
        async with self._lock:
            rec = self._require(*allowed, action=action)
            if new is None:  # discard
                await store.run(self.store.delete, rec["id"])
                self._forget(rec["id"])
            else:
                rec["state"] = new.value
                rec["resumed_after_restart"] = False
                if new == TeachState.STOPPED:
                    rec["stopped_at"] = now_iso()
                await self._persist()
            if new == TeachState.RECORDING:
                self._start_sampling()
        if new != TeachState.RECORDING:
            await self._stop_sampling()
        return await self.status()

    async def pause(self) -> dict[str, Any]:
        """Stop storing points; the track is kept."""
        return await self._transition("pause", (TeachState.RECORDING,), TeachState.PAUSED)

    async def resume(self) -> dict[str, Any]:
        """Continue the same track."""
        return await self._transition("resume", (TeachState.PAUSED,), TeachState.RECORDING)

    async def stop(self) -> dict[str, Any]:
        """End the track. It is kept for review until it is saved or discarded."""
        return await self._transition("stop", _LIVE, TeachState.STOPPED)

    async def discard(self) -> dict[str, Any]:
        """Delete the active recording and return to idle."""
        return await self._transition("discard", _ACTIVE, None)

    # -------------------------------------------------------------------- reading

    async def status(self, since: int = 0) -> dict[str, Any]:
        """The TeachStatus of the contract; ``track`` holds stored points from index ``since``."""
        await self.startup()
        if self._provider is not None and not self._sampling():
            sample = await self._read_provider()  # no loop running: show the fix as it is now
            async with self._lock:
                self._live = sample
        async with self._lock:
            return quality.status_payload(
                self._rec,
                self._points,
                self._live,
                self._judge(self._live),
                self._settings(),
                since,
            )


_instance: TeachService | None = None


def get_teach_service() -> TeachService:
    """The process-wide teach service (created on first use)."""
    global _instance
    if _instance is None:
        _instance = TeachService()
    return _instance


__all__ = [
    "TeachConflict",
    "TeachNotFound",
    "TeachService",
    "TeachUnsavable",
    "get_teach_service",
]
