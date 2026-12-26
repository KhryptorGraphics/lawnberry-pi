"""The property this machine is deployed at: ``/etc/lawnberry/site.env``.

One file per property, the same on every machine there, not in git (``config/site.env.example``).
Plain ``KEY=value`` lines, ``#`` comments, values may be in double quotes. Every key is optional:
without the file or a key the built-in value applies (the first property's), so an update changes
nothing there. A line that cannot be used is logged and ignored, never an error at start. The panels
and installers read the file with a few lines of their own; this is the reader of the backend and of
this checkout's scripts, which is why it imports the standard library only.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)

SITE_FILE = "/etc/lawnberry/site.env"
#: Another path for the file (tests).
SITE_FILE_ENV = "LAWNBERRY_SITE_FILE"

#: A mower's name goes into file names and into the receiver's folder names.
MOWER_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_ADDRESS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}")
_LINE_RE = re.compile(r"([A-Z][A-Z0-9_]*)\s*=\s*(.*)")


@dataclass(frozen=True)
class Site:
    """The keys the backend and the scripts use; the defaults are the first property's."""

    #: MOWER_NAME: what recordings, uploads and captured frames carry; None when not named.
    mower_name: str | None = None
    #: GPU_HOST_NAME: what the dashboard calls the GPU machine.
    gpu_host_name: str = "Thor"
    #: PI_ADDRESS, on the house network.
    pi_address: str = "192.168.1.60"
    #: ALTA_ADDRESS: the Alta on the house network, which relays the stereo pictures.
    alta_address: str = "192.168.1.63"
    #: The address in ALTA_ACCESS_POINT: the board that serves the Alta and carries the RTK base.
    alta_access_point_address: str = "192.168.1.16"


def _value(text: str) -> str | None:
    """What follows ``=``, without quotes and comment; None when it cannot be read."""
    if text.startswith('"'):
        value, quote, rest = text[1:].partition('"')
        rest = rest.strip()
        return value if quote and (not rest or rest.startswith("#")) else None
    # A "#" after white space starts a comment.
    return re.split(r"(?:^|\s)#", text, maxsplit=1)[0].strip()


def read_site(path: str) -> Site:
    """The file at ``path``; a missing or unreadable file is the built-in values."""
    try:
        with open(path, "rb") as fh:
            lines = fh.read().splitlines()
    except FileNotFoundError:
        return Site()
    except OSError as exc:
        logger.warning("Cannot read %s (%s): using the built-in values", path, exc.strerror)
        return Site()

    values: dict[str, str] = {}
    for number, raw in enumerate(lines, 1):
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        value = _value(match[2]) if match else None
        if value is None or "\ufffd" in value:
            logger.warning("%s line %d cannot be read: ignored", path, number)
        elif value:
            values[match[1]] = value

    found: dict[str, str] = {}

    def take(key: str, field: str, value: str, usable: bool) -> None:
        if usable:
            found[field] = value
        else:
            logger.warning("%s: %s is not usable: ignored", path, key)

    if name := values.get("MOWER_NAME"):
        take("MOWER_NAME", "mower_name", name, bool(MOWER_NAME_RE.fullmatch(name)))
    if name := values.get("GPU_HOST_NAME"):
        take("GPU_HOST_NAME", "gpu_host_name", name, len(name) <= 40 and name.isprintable())
    for key, field in (("PI_ADDRESS", "pi_address"), ("ALTA_ADDRESS", "alta_address")):
        if address := values.get(key):
            take(key, field, address, bool(_ADDRESS_RE.fullmatch(address)))
    if access_point := values.get("ALTA_ACCESS_POINT"):
        parts = [part.strip() for part in access_point.split(",")]
        address = parts[1] if len(parts) == 3 else ""
        take(
            "ALTA_ACCESS_POINT",
            "alta_access_point_address",
            address,
            bool(_ADDRESS_RE.fullmatch(address)),
        )
    return Site(**found)


_read_once = lru_cache(maxsize=8)(read_site)


def site() -> Site:
    """This machine's property, read once per file path (a change needs a restart)."""
    return _read_once(os.getenv(SITE_FILE_ENV) or SITE_FILE)


__all__ = ["MOWER_NAME_RE", "SITE_FILE", "SITE_FILE_ENV", "Site", "read_site", "site"]
