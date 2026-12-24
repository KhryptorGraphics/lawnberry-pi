"""Global rate limiting middleware.

Provides simple token bucket rate limiting across all endpoints with
path-based overrides and exemptions. Defaults are conservative and
configurable via environment variables so production can tune without
code changes.

Safe-direction routes (E-stop, stop-engine, revoke) are never
rate limited, whatever the configuration: there is no physical E-stop on this
machine, so a 429 on one of them is a stop that did not happen. The same holds
for ``POST /api/v2/nav/mode`` when its body asks for ``EMERGENCY_STOP``.

Each path override has its OWN bucket per client, unless it names a group: every
override in a group draws on one bucket per client. The tractor command POSTs
(levers, throttle, command, blade, authorize) are one such group, so
driving can neither be starved by, nor starve, the rest of the dashboard's
requests. GET ``/tractor/state`` has its own 30/s bucket (burst 90), so the
20 Hz safety monitor is neither starved by, nor starves, the dashboard or the
command group.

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


# Tractor command POSTs share one bucket per client. Sizing (frontend useCommandSender): every
# lever and throttle write goes through one serial queue, at most one write per 150 ms
# (6.7/s), a held channel re-sent every 500 ms inside the backend's 2 s command deadman. One
# page at its ceiling is ~11/s; 30/s burst 90 leaves room for a second page on the same address
# and for a reload's burst, and still refuses a flood. The stop routes are exempt outright.
TRACTOR_COMMAND_GROUP = "tractor-command"
TRACTOR_COMMAND_PATHS = (
    "/api/v2/tractor/left-lever",
    "/api/v2/tractor/right-lever",
    "/api/v2/tractor/throttle",
    "/api/v2/tractor/command",
    "/api/v2/tractor/blade",
    "/api/v2/tractor/authorize",
)
TRACTOR_COMMAND_RATE = 30.0
TRACTOR_COMMAND_BURST = 90

# The safety monitor polls the read-only state at 20 Hz (50 ms). It gets its own
# bucket so the command group and the dashboard can neither starve it nor be
# starved by it. 30/s leaves headroom over 20 Hz and still refuses a flood.
TRACTOR_STATE_PATH = "/api/v2/tractor/state"
TRACTOR_STATE_RATE = 30.0
TRACTOR_STATE_BURST = 90

# (prefix, rate, burst) has its own bucket; (prefix, rate, burst, group) shares one bucket with
# every override of the same group.
Override = tuple[str, float, int] | tuple[str, float, int, str]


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
        strict_prefix_overrides: Sequence[Override] | None = None,
    ) -> None:
        super().__init__(app)
        self._rate = max(0.1, float(refill_rate_per_sec))
        self._burst = max(1, int(burst))
        self._exempt = tuple(exempt_prefixes or ("/health", "/metrics", "/docs", "/openapi.json"))
        # (prefix, rate, burst, bucket name) to override defaults per path
        self._overrides = tuple(
            (o[0], o[1], o[2], o[3] if len(o) > 3 else o[0]) for o in strict_prefix_overrides or ()
        )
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
            # One bucket per (client, override or group): its allowance is its own.
            name, rate, burst = override
            client_key = f"{client_key}|{name}"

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
        """(bucket name, rate, burst) of the longest matching override prefix, so a specific
        one beats a general one."""
        matches = [o for o in self._overrides if path.startswith(o[0])]
        if not matches:
            return None
        _prefix, rate, burst, name = max(matches, key=lambda o: len(o[0]))
        return (name, max(0.1, float(rate)), max(1, int(burst)))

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


# What one client may ask for in general, per second and at once. Opening a page of the web UI asks
# for about 15 things, so 2/s and 20 (until 2026-12-23) refused parts of the second quick reload.
GENERAL_RATE = 5.0
GENERAL_BURST = 60


def register_global_rate_limiter(app: FastAPI) -> None:
    """Register the global rate limiter middleware with env-based config."""
    rate = float(os.getenv("GLOBAL_RATE_LIMIT_RATE", GENERAL_RATE))
    burst = int(os.getenv("GLOBAL_RATE_LIMIT_BURST", GENERAL_BURST))
    # Exempt core health/docs and low-risk settings endpoints by default to avoid
    # test flakiness and allow bursty UI saves; can be overridden via env.
    exempt_default = (
        "/health,/metrics,/docs,/openapi.json,/api/v2/settings/maps,/api/v2/camera/stream.mjpeg"
    )
    exempt = os.getenv("GLOBAL_RATE_LIMIT_EXEMPT", exempt_default).split(",")
    override_str = os.getenv("GLOBAL_RATE_LIMIT_OVERRIDES", "")
    overrides: list[Override] = []
    if override_str.strip():
        # format: "/api/v2/auth:1:5;/api/v2/ws:5:50"
        parts = [p.strip() for p in override_str.split(";") if p.strip()]
        for p in parts:
            try:
                prefix, rate_s, burst_s = p.split(":")
                overrides.append((prefix, float(rate_s), int(burst_s)))
            except Exception:
                continue

    # Driving allowance: the tractor command POSTs share one bucket per client (sizing at
    # TRACTOR_COMMAND_RATE). The stop routes are not here: SAFE_DIRECTION_PATHS are exempt
    # outright. A GLOBAL_RATE_LIMIT_OVERRIDES entry for one of these paths replaces it (and
    # gives that path its own bucket).
    for prefix in TRACTOR_COMMAND_PATHS:
        if not any(existing[0] == prefix for existing in overrides):
            # An allowance, never a restriction: not below the general limit.
            overrides.append(
                (
                    prefix,
                    max(TRACTOR_COMMAND_RATE, rate),
                    max(TRACTOR_COMMAND_BURST, burst),
                    TRACTOR_COMMAND_GROUP,
                )
            )

    # The safety monitor polls the read-only state at 20 Hz (50 ms). Give it its
    # own bucket, so it neither starves nor is starved by the command group or
    # the dashboard. 30/s leaves headroom over 20 Hz and still refuses a flood.
    if not any(existing[0] == TRACTOR_STATE_PATH for existing in overrides):
        overrides.append(
            (
                TRACTOR_STATE_PATH,
                max(TRACTOR_STATE_RATE, rate),
                max(TRACTOR_STATE_BURST, burst),
            )
        )

    camera_overrides: list[Override] = [
        ("/api/v2/camera/status", 12.0, 36),
        ("/api/v2/camera/frame", 12.0, 36),
        # The Alta's NPU detector fetches a frame per inference (5 Hz, docs/alta-npu-detections.md);
        # the general limit leaves no room for a second reader on the same address.
        ("/api/v2/camera/npu-frame", 12.0, 36),
        # The stereo view polls its status and may take single frames like the CSI ones; a
        # stream is one request however long it runs (a reconnect is the repeat), and it is the
        # one that costs: not exempt like the CSI stream, and the router caps how many run.
        ("/api/v2/camera/stereo/status", 12.0, 36),
        ("/api/v2/camera/stereo/frame", 12.0, 36),
        ("/api/v2/camera/stereo/stream.mjpeg", 2.0, 10),
        ("/api/v2/camera/start", 4.0, 12),
        ("/api/v2/camera/stop", 4.0, 12),
        ("/api/v2/camera/configuration", 4.0, 12),
        ("/api/v2/camera/statistics", 4.0, 12),
        # The Thor's stereo results arrive at the stream's rate (5 Hz) from the Alta's relay.
        # Same allowance as the other sensor-ingest paths, so a healthy layer is never 429'd.
        ("/api/v2/ai/thor/stereo", 12.0, 36),
    ]
    for override in camera_overrides:
        if not any(existing[0] == override[0] for existing in overrides):
            overrides.append(override)
    live_read_overrides: list[Override] = [
        # An allowance, never a restriction: like the command group, these are raised by an
        # env-configured budget and never lowered below it. Literal values here would pin a
        # 60-token bucket regardless of GLOBAL_RATE_LIMIT_BURST, which is how the suite's
        # deliberately unlimited budget would start refusing sensor reads it used to allow.
        ("/api/v2/sensors", max(20.0, rate), max(60, burst)),
    ]
    for override in live_read_overrides:
        if not any(existing[0] == override[0] for existing in overrides):
            overrides.append(override)

    app.add_middleware(
        GlobalRateLimiter,
        refill_rate_per_sec=rate,
        burst=burst,
        exempt_prefixes=[s for s in (e.strip() for e in exempt) if s],
        strict_prefix_overrides=overrides,
    )
