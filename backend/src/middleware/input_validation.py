"""Input validation middleware.

Enforces basic constraints before handlers run:
- Content-Type must be application/json for modifying methods
- Maximum body size limit (a backstop: ``middleware/body_limit.py`` is registered together with
  this middleware, right outside it, and refuses an oversized body BEFORE any of it is buffered)
- Rejects invalid JSON payloads early with clear errors

The E-stop POSTs (``middleware/emergency_paths.py``) are never refused here: a stop request
with an odd content type or an oversized body must still stop the machine.

Note: Detailed schema validation remains with FastAPI/Pydantic models.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable

from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from .body_limit import (
    DEFAULT_MAX_BODY_BYTES,
    MAX_BODY_ENV,
    env_int,
    register_body_limit_middleware,
)
from .emergency_paths import is_emergency_stop_path


class InputValidationMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: FastAPI,
        *,
        max_body_bytes: int = 1_000_000,
        skip_prefixes: Iterable[str] | None = None,
    ) -> None:
        super().__init__(app)
        self._max_body = max(1024, int(max_body_bytes))
        self._skip = tuple(skip_prefixes or ("/health", "/metrics", "/docs", "/openapi.json"))

    async def dispatch(self, request: Request, call_next) -> Response:
        path = request.url.path
        if is_emergency_stop_path(request.scope.get("path", "")) or any(
            path.startswith(p) for p in self._skip
        ):
            return await call_next(request)

        if request.method in {"POST", "PUT", "PATCH"}:
            body = await request.body()
            if len(body) > self._max_body:
                return JSONResponse(status_code=413, content={"detail": "Payload too large"})

            if body:
                # Only enforce the JSON contract when a body is actually present.
                # Body-less modifying requests are legitimate (e.g. the safety
                # emergency-stop endpoint) and must not be rejected with 415.
                content_type = (request.headers.get("Content-Type") or "").lower()
                if "application/json" not in content_type:
                    return JSONResponse(
                        status_code=415,
                        content={"detail": "Content-Type must be application/json"},
                    )
                try:
                    payload = json.loads(body.decode("utf-8"))
                except Exception:
                    return JSONResponse(status_code=400, content={"detail": "Invalid JSON payload"})
                forwarded_body = json.dumps(payload).encode("utf-8")
            else:
                forwarded_body = b""

            # Re-provide the (already consumed) body to downstream handlers.
            async def receive() -> dict:
                return {"type": "http.request", "body": forwarded_body}

            request._receive = receive  # type: ignore[attr-defined]

        return await call_next(request)


def register_input_validation_middleware(app: FastAPI, *, body_limit: bool = True) -> None:
    """Add the validation middleware and, unless ``body_limit=False``, the body bound around it.

    ``body_limit=False`` is for an app that registers ``register_body_limit_middleware`` itself
    as its OUTERMOST middleware (``main.py``): then no middleware at all, this one included,
    ever sees an unbounded body.
    """
    max_body = env_int(MAX_BODY_ENV, DEFAULT_MAX_BODY_BYTES)
    skip = os.getenv("INPUT_VALIDATION_SKIP", "/health,/metrics,/docs,/openapi.json")
    app.add_middleware(
        InputValidationMiddleware,
        max_body_bytes=max_body,
        skip_prefixes=[s.strip() for s in skip.split(",") if s.strip()],
    )
    if body_limit:
        # Added second, so it is the OUTER one: a body is bounded before this middleware reads it.
        register_body_limit_middleware(app)
