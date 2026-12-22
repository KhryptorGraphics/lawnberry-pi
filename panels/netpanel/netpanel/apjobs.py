"""Runs the injected access-point backend without letting it stall or break
the rest of the panel.

The backend (see the `netpanel.ap` contract) is slow (`apply` can take ~30 s)
and is not assumed to be thread-safe, so its calls are serialised. `apply`
runs in a background thread; while it runs, `state()` serves the last known
radio list together with the job's progress.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable

from .errors import ConflictError, PanelError, ValidationError


class ApUnavailable(PanelError):
    status = 503


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


class ApService:
    def __init__(self, backend, *, lock=None, unavailable: str = ""):
        self._backend = backend
        self._unavailable = unavailable or "No access-point backend is installed."
        self._lock = lock if lock is not None else threading.RLock()  # guards the fields below
        self._calls = threading.Lock()  # serialises calls into the backend
        self._running: dict | None = None
        self._jobs: dict[str, dict] = {}  # radio id -> its latest job
        self._sequence = 0
        self._snapshot: dict | None = None
        # Optional callable returning a reason (str) why no apply may start now.
        self.blocker: Callable[[], str | None] | None = None

    def blocking_reason(self) -> str | None:
        with self._lock:
            if self._running is None:
                return None
            return "An access-point change is being applied; wait for it to finish."

    def _refresh(self) -> None:
        radios, relay, errors = [], None, []
        try:
            radios = self._backend.list_radios()
        except Exception as exc:  # a broken backend must not take the panel down
            traceback.print_exc()
            errors.append(f"Could not list the radios ({_describe(exc)}).")
        try:
            relay = self._backend.relay_status()
        except Exception as exc:
            traceback.print_exc()
            errors.append(f"Could not read the LAN relay status ({_describe(exc)}).")
        snapshot = {"radios": radios, "relay": relay, "error": " ".join(errors)}
        with self._lock:
            self._snapshot = snapshot

    def state(self) -> dict:
        if self._backend is None:
            return {"available": False, "error": self._unavailable, "radios": [], "relay": None,
                    "jobs": {}, "busy": False}
        with self._lock:
            busy = self._running is not None
        # While an apply runs (or if one starts right now) keep the last snapshot.
        if not busy and self._calls.acquire(timeout=5):
            try:
                self._refresh()
            finally:
                self._calls.release()
        with self._lock:
            snapshot = self._snapshot or {"radios": [], "relay": None, "error": ""}
            return {
                "available": True,
                **snapshot,
                "jobs": {radio: self._public(job) for radio, job in self._jobs.items()},
                "busy": self._running is not None,
            }

    @staticmethod
    def _public(job: dict) -> dict:
        end = job["finished"] if job["finished"] is not None else time.monotonic()
        return {"id": job["id"], "radio": job["radio"], "state": job["state"],
                "error": job["error"], "elapsed": int(end - job["started"])}

    def apply(self, radio, values) -> dict:
        """Start `backend.apply(radio, values)` in the background and return
        the job. The backend is the authority on the values themselves."""
        if self._backend is None:
            raise ApUnavailable(self._unavailable)
        if not isinstance(radio, str) or not radio:
            raise ValidationError("A radio id is required.")
        if not isinstance(values, dict) or not all(
            value is None or isinstance(value, (bool, int, float, str)) for value in values.values()
        ):
            raise ValidationError("The settings must be an object of simple values.")
        if self._snapshot is None:
            self.state()
        with self._lock:
            if self._running is not None:
                raise ConflictError("Another access-point change is still being applied.")
            reason = self.blocker() if self.blocker else None
            if reason:
                raise ConflictError(reason)
            radios = self._snapshot["radios"] if self._snapshot else []
            if all(not isinstance(r, dict) or r.get("id") != radio for r in radios):
                raise ValidationError("Unknown radio.")
            self._sequence += 1
            job = {"id": self._sequence, "radio": radio, "state": "running", "error": "",
                   "started": time.monotonic(), "finished": None}
            self._running = self._jobs[radio] = job
        # Not a daemon thread: a shutdown waits for the backend to finish.
        threading.Thread(target=self._run, args=(job, values), name=f"ap-apply-{radio}").start()
        with self._lock:
            return self._public(job)

    def _run(self, job: dict, values: dict) -> None:
        state, error = "done", ""
        try:
            with self._calls:
                self._backend.apply(job["radio"], values)
        except Exception as exc:
            state = "error"
            if isinstance(exc, self._backend.ApError):
                error = str(exc)  # user-facing by contract: shown verbatim
            else:
                traceback.print_exc()
                error = f"Unexpected access-point backend error ({_describe(exc)})."
        with self._lock:
            job.update(state=state, error=error, finished=time.monotonic())
            self._running = None
