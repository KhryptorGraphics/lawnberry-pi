"""Background jobs for actions that outlive the request that started them.

Joining a Wi-Fi network or applying HaLow settings can cut the link the browser
is using, so the work runs in a thread and the page polls its outcome (from the
same address once the link is back, or from another one). A job ends in one of:

* succeeded:   the change is in place and was verified.
* rolled_back: the change did not verify and the previous state was restored.
* failed:      the change, or its rollback, could not be carried out.
"""

from __future__ import annotations

import itertools
import threading
import time
import traceback
from collections.abc import Callable

from .errors import ConflictError, PanelError

SUCCEEDED, ROLLED_BACK, FAILED, RUNNING = "succeeded", "rolled_back", "failed", "running"


class Job:
    _ids = itertools.count(1)

    def __init__(self, kind: str, title: str, wall: Callable[[], float]):
        self.id = next(self._ids)
        self.kind = kind
        self.title = title
        self.state = RUNNING
        self.message = ""
        self.steps: list[str] = []
        self._wall = wall
        self.started_at = wall()
        self.finished_at: float | None = None

    def step(self, text: str) -> None:
        self.steps.append(text)

    def finish(self, state: str, message: str) -> None:
        self.state = state
        self.message = message
        self.finished_at = self._wall()

    def public(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "state": self.state,
            "message": self.message,
            "steps": list(self.steps),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def _thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="pi5panel-job", daemon=True).start()


class JobSlot:
    """At most one running job per slot; the last one stays visible after it ends."""

    def __init__(
        self,
        *,
        wall: Callable[[], float] = time.time,
        spawn: Callable[[Callable[[], None]], None] = _thread,
    ):
        self._wall = wall
        self._spawn = spawn
        self._lock = threading.Lock()
        self._job: Job | None = None

    @property
    def busy(self) -> bool:
        job = self._job
        return job is not None and job.state == RUNNING

    def current(self) -> dict | None:
        job = self._job
        return None if job is None else job.public()

    def start(self, kind: str, title: str, work: Callable[[Job], tuple[str, str]]) -> dict:
        """Run `work(job)` in the background. It returns (final state, message); a
        PanelError it raises ends the job as failed with the error's text."""
        with self._lock:
            if self.busy:
                raise ConflictError(f"{self._job.title} is still running.")
            job = self._job = Job(kind, title, self._wall)

        def run() -> None:
            try:
                state, message = work(job)
            except PanelError as exc:
                state, message = FAILED, str(exc)
            except Exception as exc:  # the job reports it; the panel goes on
                traceback.print_exc()
                state, message = FAILED, f"Internal error: {type(exc).__name__}: {exc}"
            job.finish(state, message)

        self._spawn(run)
        return job.public()
