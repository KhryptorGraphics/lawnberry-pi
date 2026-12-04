"""Global rate limiting middleware.

Provides simple token bucket rate limiting across all endpoints with
path-based overrides and exemptions. Defaults are conservative and
configurable via environment variables so production can tune without
code changes.

Safe-direction routes (E-stop, stop-engine, revoke, starter release) are never
rate limited, whatever the configuration: there is no physical E-stop on this
machine, so a 429 on one of them is a stop that did not happen. The same holds
for ``POST /api/v2/nav/mode`` when its body asks for ``EMERGENCY_STOP``.

Each path override has its OWN bucket per client, so driving (lever writes,
the starter keepalive) can neither be starved by, nor starve, the rest of the
dashboard's requests.

Notes:
- The client key is NEVER a header the client writes (``X-Client-Id``...): rotating such a
  header used to mint a fresh bucket per request and let ``_buckets`` grow without bound.
  Every request is counted against the address of its client (``core/peer_address.py``: the TCP
  peer, or what a DECLARED forwarder recorded; IPv6 global unicast per /64).
- The bucket table is bounded: a bucket idle long enough to be full again is indistinguishable
  from a new one and is dropped, and the table never holds more than ``MAX_BUCKETS``.
- In-memory store suitable for single-process deployment on Pi.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass

from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from ..core.peer_address import request_peer_key
from .emergency_paths import is_emergency_stop_scope

# Never rate limited, and not configurable. Exact paths (the mower's stop routes
# and their aliases that still exist); a prefix would also exempt e.g. the clear.
SAFE_DIRECTION_PATHS = frozenset(
    {
        "/api/v2/tractor/emergency-stop",
        "/api/v2/control/emergency",
        "/api/v2/control/emergency-stop",
        "/api/v2/tractor/stop-engine",
        "/api/v2/tractor/revoke",
        "/api/v2/tractor/starter/stop",
    }
)


# One route is a stop only by its body: POST /api/v2/nav/mode with this mode.
# The other modes it sets stay rate limited.
STOP_BY_BODY_PATH = "/api/v2/nav/mode"
STOP_MODE = "EMERGENCY_STOP"


async def _is_stop_by_body(request: Request) -> bool:
    """True for a nav-mode request that asks for the emergency stop. Never raises."""
    if request.url.path.rstrip("/") != STOP_BY_BODY_PATH or request.method != "POST":
        return False
    try:
        # Starlette replays a body read here to the route.
        body = json.loads(await request.body())
        return isinstance(body, dict) and body.get("mode") == STOP_MODE
    except Exception:
        return False


@dataclass
class Bucket:
    tokens: float
    last_refill: float
    # The parameters of the last request that used it: what "full again" means for pruning.
    rate: float = 1.0
    burst: float = 1.0


class GlobalRateLimiter(BaseHTTPMiddleware):
    MAX_BUCKETS = 4096
    PRUNE_INTERVAL_SECONDS = 30.0

    def __init__(
        self,
        app: FastAPI,
        *,
        refill_rate_per_sec: float = 2.0,  # tokens per second
        burst: int = 20,
        exempt_prefixes: Sequence[str] | None = None,
        strict_prefix_overrides: Sequence[tuple[str, float, int]] | None = None,
    ) -> None:
        super().__init__(app)
        self._rate = max(0.1, float(refill_rate_per_sec))
        self._burst = max(1, int(burst))
        self._exempt = tuple(exempt_prefixes or ("/health", "/metrics", "/docs", "/openapi.json"))
        # List of (prefix, rate, burst) to override defaults per path
        self._overrides = tuple(strict_prefix_overrides or ())
        self._buckets: dict[str, Bucket] = {}
        self._last_prune = time.monotonic()

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        # The routed path too, so a root_path prefix cannot hide an E-stop from the exemption.
        if (
            path.rstrip("/") in SAFE_DIRECTION_PATHS
            or is_emergency_stop_scope(request.scope)
            or self._is_exempt(path)
        ):
            return await call_next(request)

        client_key = request_peer_key(request)
        rate, burst = self._rate, self._burst
        override = self._match_override(path)
        if override is not None:
            # One bucket per (client, override): its allowance is its own.
            prefix, rate, burst = override
            client_key = f"{client_key}|{prefix}"

        allowed, retry_after = await self._consume_token(client_key, rate, burst)
        if not allowed and not await _is_stop_by_body(request):
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests"},
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)

    def _is_exempt(self, path: str) -> bool:
        return any(path.startswith(p) for p in self._exempt)

    def _match_override(self, path: str) -> tuple[str, float, int] | None:
        """The longest matching override prefix, so a specific one beats a general one."""
        matches = [o for o in self._overrides if path.startswith(o[0])]
        if not matches:
            return None
        prefix, rate, burst = max(matches, key=lambda o: len(o[0]))
        return (prefix, max(0.1, float(rate)), max(1, int(burst)))

    def _prune(self, now: float) -> None:
        """Drop buckets that are full again, then the least recently used beyond the cap."""
        if (
            len(self._buckets) <= self.MAX_BUCKETS
            and now - self._last_prune < self.PRUNE_INTERVAL_SECONDS
        ):
            return
        self._last_prune = now
        for key, bucket in list(self._buckets.items()):
            if bucket.tokens + (now - bucket.last_refill) * bucket.rate >= bucket.burst:
                del self._buckets[key]
        excess = len(self._buckets) - int(self.MAX_BUCKETS * 0.9)
        if len(self._buckets) > self.MAX_BUCKETS and excess > 0:
            for key in sorted(self._buckets, key=lambda k: self._buckets[k].last_refill)[:excess]:
                del self._buckets[key]

    async def _consume_token(self, key: str, rate: float, burst: int) -> tuple[bool, int]:
        # No await between the read and the write of a bucket, so the event loop already makes
        # this atomic; there is no lock to hold.
        now = time.monotonic()
        self._prune(now)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = Bucket(tokens=float(burst), last_refill=now)
            self._buckets[key] = bucket
        bucket.rate, bucket.burst = rate, float(burst)

        # Refill
        elapsed = now - bucket.last_refill
        if elapsed > 0:
            bucket.tokens = min(float(burst), bucket.tokens + elapsed * rate)
            bucket.last_refill = now

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True, 0

        # Compute Retry-After seconds
        needed = 1.0 - bucket.tokens
        retry_after = int(max(1, needed / rate))
        return False, retry_after


def register_global_rate_limiter(app: FastAPI) -> None:
    """Register the global rate limiter middleware with env-based config."""
    rate = float(os.getenv("GLOBAL_RATE_LIMIT_RATE", "2"))
    burst = int(os.getenv("GLOBAL_RATE_LIMIT_BURST", "20"))
    # Exempt core health/docs and low-risk settings endpoints by default to avoid
    # test flakiness and allow bursty UI saves; can be overridden via env.
    exempt_default = (
        "/health,/metrics,/docs,/openapi.json,/api/v2/settings/maps,/api/v2/camera/stream.mjpeg"
    )
    exempt = os.getenv("GLOBAL_RATE_LIMIT_EXEMPT", exempt_default).split(",")
    override_str = os.getenv("GLOBAL_RATE_LIMIT_OVERRIDES", "")
    overrides: list[tuple[str, float, int]] = []
    if override_str.strip():
        # format: "/api/v2/auth:1:5;/api/v2/ws:5:50"
        parts = [p.strip() for p in override_str.split(";") if p.strip()]
        for p in parts:
            try:
                prefix, rate_s, burst_s = p.split(":")
                overrides.append((prefix, float(rate_s), int(burst_s)))
            except Exception:
                continue

    # Driving allowances, each in its own bucket (the stop routes are not here:
    # SAFE_DIRECTION_PATHS are exempt outright). Tune with GLOBAL_RATE_LIMIT_OVERRIDES.
    manual_overrides = [
        # Lever, throttle, blade, authorize, state: the tractor page sends at most one
        # write per 150 ms (useCommandSender), held sliders re-sent every 500 ms inside
        # the 2 s command-deadman hold. Never below 10/s burst 30, or a refresh is refused
        # and the hold lapses (the mower returns to neutral).
        ("/api/v2/tractor", 10.0, 30),
        # Starter hold keepalive arrives every ~250 ms; the default 2 req/s bucket
        # would starve it and the deadman would cut every crank short.
        ("/api/v2/tractor/starter", 10.0, 30),
    ]
    for prefix, rate_override, burst_override in manual_overrides:
        if not any(existing_prefix == prefix for existing_prefix, *_ in overrides):
            # An allowance, never a restriction: not below the general limit.
            overrides.append((prefix, max(rate_override, rate), max(burst_override, burst)))

    camera_overrides = [
        ("/api/v2/camera/status", 12.0, 36),
        ("/api/v2/camera/frame", 12.0, 36),
        ("/api/v2/camera/start", 4.0, 12),
        ("/api/v2/camera/stop", 4.0, 12),
        ("/api/v2/camera/configuration", 4.0, 12),
        ("/api/v2/camera/statistics", 4.0, 12),
    ]
    for prefix, rate_override, burst_override in camera_overrides:
        if not any(existing_prefix == prefix for existing_prefix, *_ in overrides):
            overrides.append((prefix, rate_override, burst_override))

    app.add_middleware(
        GlobalRateLimiter,
        refill_rate_per_sec=rate,
        burst=burst,
        exempt_prefixes=[s for s in (e.strip() for e in exempt) if s],
        strict_prefix_overrides=overrides,
    )
