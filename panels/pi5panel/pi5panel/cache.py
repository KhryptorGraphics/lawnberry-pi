"""A value that is slow to read (a subprocess), kept for a few seconds."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class Cached(Generic[T]):
    """`get()` returns the result of `read`, calling it again only when the last
    result is older than `ttl` seconds. One caller reads at a time; the others
    wait for that result instead of starting their own read."""

    def __init__(
        self, read: Callable[[], T], ttl: float, *, monotonic: Callable[[], float] = time.monotonic
    ):
        self._read = read
        self._ttl = ttl
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._value: T | None = None
        self._at: float | None = None

    def get(self) -> T:
        with self._lock:
            now = self._monotonic()
            if self._at is None or now - self._at >= self._ttl:
                self._value = self._read()
                self._at = self._monotonic()
            return self._value  # type: ignore[return-value]

    def clear(self) -> None:
        with self._lock:
            self._at = None
