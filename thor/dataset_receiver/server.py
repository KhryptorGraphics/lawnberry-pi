"""The HTTP surface: three routes over :class:`~.receiver.Receiver`, on the stdlib server.

``ThreadingHTTPServer`` rather than a framework on purpose: this runs on the Thor next to the
stereo service, and the transfer needs nothing a framework provides - three paths, fixed
headers, and a body that is either a chunk or a small JSON object. Nothing here is exposed
beyond the LAN, and the optional API key is a shared secret, not an authentication scheme.
"""

from __future__ import annotations

import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .config import ReceiverConfig
from .receiver import ChunkHeaders, Receiver, RequestError

logger = logging.getLogger("dataset_receiver")

CHUNK_PATH = "/api/upload/chunk"
FINALIZE_PATH = "/api/upload/finalize"
HEALTH_PATH = "/health"


def make_handler(receiver: Receiver) -> type[BaseHTTPRequestHandler]:
    """A request handler bound to one :class:`Receiver` (one per server)."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "lawnberry-dataset-receiver/1"
        #: The Pi's uploader sends `Authorization: Bearer`; `X-Api-Key` is the same secret.
        protocol_version = "HTTP/1.1"

        # ------------------------------------------------------------- verbs

        def do_PUT(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's naming
            self._dispatch("PUT")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def _dispatch(self, method: str) -> None:
            try:
                self._authorise()
                if method == "PUT" and self.path == CHUNK_PATH:
                    self._put_chunk()
                elif method == "POST" and self.path == FINALIZE_PATH:
                    self._finalize()
                elif method == "GET" and self.path == HEALTH_PATH:
                    self._json(HTTPStatus.OK, receiver.health())
                else:
                    raise RequestError(HTTPStatus.NOT_FOUND, f"{method} {self.path} is not a route")
            except RequestError as exc:
                self._json(exc.status, {"detail": exc.detail})
            except Exception:  # noqa: BLE001 - one bad request must not stop the server
                logger.exception("Unhandled error answering %s %s", method, self.path)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"detail": "internal error"})

        # ------------------------------------------------------------ routes

        def _put_chunk(self) -> None:
            headers = ChunkHeaders.parse(self.headers, index=_chunk_index(self.headers))
            body = self._body()
            receiver.put_chunk(headers, body)
            self._json(HTTPStatus.OK, {"ok": True, "chunk": headers.index})

        def _finalize(self) -> None:
            # The uploader sends {"task_id", "session_id"} in the body, but every value the
            # finalize needs is also in a header, so the body is read and not relied on.
            self._json_body(required=False)
            headers = ChunkHeaders.parse(self.headers)
            result = receiver.finalize(headers)
            self._json(
                HTTPStatus.OK,
                {**result, "session_id": headers.session_id, "task_id": headers.task_id},
            )

        # ------------------------------------------------------------- parts

        def _authorise(self) -> None:
            key = receiver.config.api_key
            if not key:
                return
            supplied = self.headers.get("X-Api-Key") or ""
            authorization = self.headers.get("Authorization") or ""
            if authorization.lower().startswith("bearer "):
                supplied = supplied or authorization[7:].strip()
            if supplied != key:
                raise RequestError(HTTPStatus.FORBIDDEN, "a valid api key is required")

        def _body(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length") or "")
            except ValueError:
                raise RequestError(
                    HTTPStatus.LENGTH_REQUIRED, "Content-Length is required"
                ) from None
            if length <= 0:
                raise RequestError(HTTPStatus.BAD_REQUEST, "the body is empty")
            return self.rfile.read(length)

        def _json_body(self, *, required: bool = True) -> dict[str, Any]:
            if not required and not (self.headers.get("Content-Length") or "").strip():
                return {}
            raw = self._body()
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                raise RequestError(HTTPStatus.BAD_REQUEST, "the body is not JSON") from None
            if not isinstance(parsed, dict):
                raise RequestError(HTTPStatus.BAD_REQUEST, "the body must be a JSON object")
            return parsed

        def _json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        # -------------------------------------------------------------- logs

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.debug("%s - %s", self.address_string(), format % args)

    return Handler


def _chunk_index(headers: Any) -> int:
    try:
        index = int(headers.get("X-Chunk-Index") or "")
    except ValueError:
        raise RequestError(HTTPStatus.BAD_REQUEST, "X-Chunk-Index must be an integer") from None
    if index < 0:
        raise RequestError(HTTPStatus.BAD_REQUEST, "X-Chunk-Index must not be negative")
    return index


def build_server(config: ReceiverConfig) -> ThreadingHTTPServer:
    """A server ready to ``serve_forever()`` (``port 0`` picks a free port, for tests)."""
    receiver = Receiver(config)
    server = ThreadingHTTPServer((config.listen_host, config.listen_port), make_handler(receiver))
    server.daemon_threads = True
    logger.info(
        "Receiving sessions into %s on %s:%d%s",
        config.dest_dir,
        config.listen_host,
        server.server_address[1],
        " (api key required)" if config.api_key else "",
    )
    return server


__all__ = [
    "CHUNK_PATH",
    "FINALIZE_PATH",
    "HEALTH_PATH",
    "build_server",
    "make_handler",
]
