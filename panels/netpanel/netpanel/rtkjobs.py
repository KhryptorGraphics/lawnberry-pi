"""Runs base-station actions (see `netpanel.rtkbase`) as background jobs.

Receiver operations take seconds to minutes and the receiver only tolerates
one of them at a time, so exactly one action runs at any moment and a second
one is refused while it does. The status view never waits for a job: it only
reads files and asks systemd/ss, never the receiver.
"""

from __future__ import annotations

import threading
import time
import traceback

from .errors import ConflictError, PanelError, ValidationError


class RtkUnavailable(PanelError):
    status = 503


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


class RtkService:
    def __init__(self, backend, *, unavailable: str = ""):
        self._backend = backend
        self._unavailable = unavailable or "No base-station backend is installed."
        self._lock = threading.Lock()
        self._job: dict | None = None     # the running or most recent job
        self._sequence = 0

    @staticmethod
    def _public(job: dict) -> dict:
        end = job["finished"] if job["finished"] is not None else time.monotonic()
        return {key: job[key] for key in ("id", "action", "label", "state", "output", "error")} | {
            "elapsed": int(end - job["started"])}

    def state(self) -> dict:
        if self._backend is None:
            return {"available": False, "error": self._unavailable, "job": None, "busy": False}
        try:
            status = {**self._backend.status(), "available": True}
        except Exception as exc:  # a broken backend must not take the panel down
            traceback.print_exc()
            status = {"available": True, "error": f"Could not read the base-station status ({_describe(exc)})."}
        with self._lock:
            job = self._job
            return {**status, "job": self._public(job) if job else None,
                    "busy": job is not None and job["state"] == "running"}

    def start(self, action, params: dict) -> dict:
        if self._backend is None:
            raise RtkUnavailable(self._unavailable)
        if not isinstance(action, str):
            raise ValidationError("An action is required.")
        with self._lock:
            if self._job is not None and self._job["state"] == "running":
                raise ConflictError(f"“{self._job['label']}” is still running; wait for it to finish.")
            try:
                plan = self._backend.plan(action, params)
            except self._backend.RtkError as exc:
                raise ValidationError(str(exc)) from None
            self._sequence += 1
            job = self._job = {"id": self._sequence, "action": action, "label": plan["label"], "state": "running",
                               "output": "", "error": "", "started": time.monotonic(), "finished": None}
        # Not a daemon thread: a shutdown waits for the receiver operation to finish.
        threading.Thread(target=self._run, args=(job, plan), name=f"rtk-{action}").start()
        with self._lock:
            return self._public(job)

    def _run(self, job: dict, plan: dict) -> None:
        state, output, error = "done", "", ""
        try:
            output = self._backend.execute(plan)
        except Exception as exc:
            state = "error"
            if isinstance(exc, self._backend.RtkError):
                error = str(exc)  # the command's own message, verbatim
            else:
                traceback.print_exc()
                error = f"Unexpected base-station backend error ({_describe(exc)})."
        with self._lock:
            job.update(state=state, output=output, error=error, finished=time.monotonic())
