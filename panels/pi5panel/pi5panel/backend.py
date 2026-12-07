"""The LawnBerry backend (FastAPI on 127.0.0.1:8081), read over plain HTTP.

The panel never needs the backend to work: every tab that shows backend data says
when the backend does not answer, or answers with an error, and keeps the rest.
Replies to GET requests are cached for a moment, so several tabs and the Overview
polling together cost the backend one request per path.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, NamedTuple

DEFAULT_URL = "http://127.0.0.1:8081"
MAX_REPLY_BYTES = 4 * 1024 * 1024


class Reply(NamedTuple):
    status: int | None  # HTTP status; None when nothing answered
    data: Any  # the parsed JSON body; None when there is none
    error: str  # "" for a 2xx answer, else what went wrong in one sentence
    fetched_at: float  # wall-clock time of the answer

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300


def urllib_fetch(method: str, url: str, body: bytes | None, timeout: float) -> tuple[int, bytes]:
    """(status, body) for any HTTP answer; OSError when there is none."""
    request = urllib.request.Request(url, data=body, method=method)
    request.add_header("Accept", "application/json")
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, response.read(MAX_REPLY_BYTES + 1)
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.read(MAX_REPLY_BYTES + 1)
    except urllib.error.URLError as exc:
        reason = exc.reason
        raise OSError(getattr(reason, "strerror", None) or str(reason)) from None


def _detail(data: Any) -> str:
    """FastAPI puts its message in `detail`: a string, or a list of validation errors."""
    if isinstance(data, dict):
        detail = data.get("detail", data.get("error"))
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list):
            parts = [str(item.get("msg", item)) for item in detail if isinstance(item, dict)]
            return "; ".join(parts) or json.dumps(detail)[:200]
    return ""


class Backend:
    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        *,
        timeout: float = 4.0,
        fetch: Callable[[str, str, bytes | None, float], tuple[int, bytes]] = urllib_fetch,
        wall: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._fetch = fetch
        self._wall = wall
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Reply]] = {}

    def _request(self, method: str, path: str, payload: Any = None) -> Reply:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        try:
            status, raw = self._fetch(method, self.base_url + path, body, self._timeout)
        except (OSError, ValueError) as exc:
            return Reply(
                None,
                None,
                f"The LawnBerry backend does not answer at {self.base_url} ({exc}).",
                self._wall(),
            )
        if len(raw) > MAX_REPLY_BYTES:
            return Reply(
                status, None, f"The backend's answer to {path} is too large.", self._wall()
            )
        try:
            data = json.loads(raw) if raw else None
        except ValueError:
            data = None
            if 200 <= status < 300:
                return Reply(
                    status, None, f"The backend's answer to {path} is not JSON.", self._wall()
                )
        if 200 <= status < 300:
            return Reply(status, data, "", self._wall())
        detail = _detail(data) or f"HTTP {status}"
        return Reply(
            status, data, f"The backend answered {path} with {status}: {detail}", self._wall()
        )

    def get(self, path: str, *, max_age: float = 1.0) -> Reply:
        now = self._monotonic()
        with self._lock:
            cached = self._cache.get(path)
        if cached is not None and now - cached[0] < max_age:
            return cached[1]
        reply = self._request("GET", path)
        with self._lock:
            self._cache[path] = (self._monotonic(), reply)
        return reply

    def post(self, path: str, payload: Any) -> Reply:
        reply = self._request("POST", path, payload)
        with self._lock:
            self._cache.clear()  # what was read before the change is stale now
        return reply


def section(reply: Reply, wall: float, **extra: Any) -> dict:
    """A backend reply as the panel's API returns it: the data or the error, and its age."""
    return {
        "ok": reply.ok,
        "status": reply.status,
        "error": reply.error,
        "age_s": round(max(0.0, wall - reply.fetched_at), 1),
        **extra,
    }
