"""Sign and forward the Thor's result to the Pi.

The Thor never holds the link key: it posts plain JSON to this relay over Wi-Fi, and the relay
-- which already has ``/etc/lawnberry/link.env`` -- signs the exact bytes with HMAC-SHA256 and
sends them on over the cable from the Alta's end of it. The Pi accepts the result only from that
address and only with a matching tag, so a host on either side cannot inject a "clear path".
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import logging
import urllib.parse
from pathlib import Path
from typing import Any

from .config import RelayConfig

logger = logging.getLogger(__name__)

KEY_ENV = "LAWNBERRY_CONTROLLER_LINK_KEY"
SIGNATURE_HEADER = "X-Link-Signature"
#: The Pi's body limit for a result (``config/stereo.yaml`` ``result.max_body_bytes``).
MAX_BODY_BYTES = 65536
#: The status the Pi answers with when it accepted a result.
ACCEPTED = 202


class LinkKeyError(ValueError):
    """The link key is missing, malformed, or the wrong length."""


def load_key(path: str | Path) -> bytes:
    """The 32-byte link key from ``LAWNBERRY_CONTROLLER_LINK_KEY=`` in ``path``."""
    file = Path(path)
    try:
        text = file.read_text(encoding="utf-8")
    except OSError as exc:
        raise LinkKeyError(f"{file} cannot be read: {exc}") from exc
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        if name.strip() != KEY_ENV:
            continue
        raw = value.strip().strip('"').strip("'")
        try:
            key = bytes.fromhex(raw)
        except ValueError as exc:
            raise LinkKeyError(
                f"{KEY_ENV} in {file} is not hex (expected 64 hex characters)"
            ) from exc
        if len(key) != 32:
            raise LinkKeyError(
                f"{KEY_ENV} in {file} decodes to {len(key)} bytes, not 32 "
                "(generate one with `openssl rand -hex 32`)"
            )
        return key
    raise LinkKeyError(f"{file} has no {KEY_ENV} line")


def signature(key: bytes, body: bytes) -> str:
    """The tag the Pi checks: HMAC-SHA256 of the exact body bytes, hex."""
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def post_result(config: RelayConfig, key: bytes, body: bytes) -> tuple[int, bytes]:
    """POST ``body`` to the Pi, signed, from the Alta's address; (status, reply body)."""
    parts = urllib.parse.urlsplit(config.pi_result_url)
    path = parts.path + (f"?{parts.query}" if parts.query else "")
    connection = http.client.HTTPConnection(
        parts.hostname,
        parts.port or 80,
        timeout=config.result_timeout_s,
        source_address=(config.source_address, 0),
    )
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={
                SIGNATURE_HEADER: signature(key, body),
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        response = connection.getresponse()
        return response.status, response.read(4096)
    finally:
        connection.close()


def reject_reason(
    config: RelayConfig, client_ip: str, length: int | None
) -> tuple[int, str] | None:
    """(status, reason) when this POST must not be forwarded at all, else None."""
    if client_ip != config.thor_address:
        return 403, f"results are accepted from {config.thor_address} only, not {client_ip}"
    if length is None:
        return 411, "Content-Length is required"
    if length > MAX_BODY_BYTES:
        return 413, f"{length} bytes is over the {MAX_BODY_BYTES}-byte limit"
    return None


def forward_result(
    config: RelayConfig, key: bytes, body: bytes, client_ip: str
) -> tuple[int, dict[str, Any]]:
    """Forward one result; (downstream status, JSON answer).

    200 means the Pi accepted it (202); anything else is 502 with what the Pi said, so the Thor's
    log carries the Pi's own reason rather than "failed".
    """
    reason = reject_reason(config, client_ip, len(body))
    if reason is not None:
        status, detail = reason
        logger.warning("Refused a result from %s: %s", client_ip, detail)
        return status, {"ok": False, "error": detail}
    try:
        status, reply = post_result(config, key, body)
    except (OSError, http.client.HTTPException) as exc:
        logger.warning("Could not reach the Pi at %s: %s", config.pi_result_url, exc)
        return 502, {"ok": False, "error": f"the Pi could not be reached: {exc}"}
    if status == ACCEPTED:
        return 200, {"ok": True, "status": status}
    detail = reply.decode("utf-8", "replace")[:300]
    logger.info("The Pi refused a result (%s): %s", status, detail)
    return 502, {"ok": False, "status": status, "error": detail or "no reason given"}


__all__ = [
    "ACCEPTED",
    "KEY_ENV",
    "LinkKeyError",
    "MAX_BODY_BYTES",
    "SIGNATURE_HEADER",
    "forward_result",
    "load_key",
    "post_result",
    "reject_reason",
    "signature",
]
