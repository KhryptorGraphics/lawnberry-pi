"""The site file, ``/etc/lawnberry/site.env``: this property's addresses and names.

Plain ``KEY=value`` lines, ``#`` comments, values may be in double quotes; ``LAWNBERRY_SITE_FILE``
names another file. Every key is optional: without the file or a key the panel keeps what it has
built in. A line that cannot be used is logged and ignored, never an error at start.
"""

from __future__ import annotations

import os
import re
import sys

SITE_FILE = "/etc/lawnberry/site.env"

_LINE = re.compile(r"([A-Z][A-Z0-9_]*)\s*=\s*(.*)")
_ADDRESS = re.compile(r"[0-9]{1,3}(?:\.[0-9]{1,3}){3}")


def _warn(text: str) -> None:
    print(f"altapanel: {text}", file=sys.stderr)


def _value(text: str) -> str | None:
    """What follows ``=``, without quotes and comment; None when it cannot be read."""
    if text.startswith('"'):
        value, quote, rest = text[1:].partition('"')
        rest = rest.strip()
        return value if quote and (not rest or rest.startswith("#")) else None
    return re.split(r"(?:^|\s)#", text, maxsplit=1)[0].strip()      # "#" after white space: a comment


def read_site(path: str | None = None) -> dict[str, str]:
    """The keys the file sets; {} without it."""
    path = path or os.environ.get("LAWNBERRY_SITE_FILE") or SITE_FILE
    try:
        with open(path, encoding="utf-8", errors="replace") as source:
            lines = source.read().splitlines()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        _warn(f"cannot read {path} ({exc.strerror or exc}): using the built-in values")
        return {}
    site = {}
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.fullmatch(line)
        value = _value(match[2]) if match else None
        if value is None or "\ufffd" in value:
            _warn(f"{path} line {number} cannot be read: ignored")
        elif value:
            site[match[1]] = value
    return site


def address(site: dict[str, str], key: str, built_in: str) -> str:
    """The address ``key`` holds; ``built_in`` without a usable one."""
    value = site.get(key)
    if value is None:
        return built_in
    if _ADDRESS.fullmatch(value):
        return value
    _warn(f"{key} is not usable: ignored")
    return built_in


def access_point(site: dict[str, str], key: str, built_in: tuple[str, str]) -> tuple[str, str]:
    """(name, address) of the access point ``key`` describes as ``name,address,SSID``; the built-in
    name when it has none."""
    value = site.get(key)
    if value is None:
        return built_in
    parts = [part.strip() for part in value.split(",")]
    if len(parts) == 3 and _ADDRESS.fullmatch(parts[1]):
        return parts[0] or built_in[0], parts[1]
    _warn(f"{key} is not name,address,SSID: ignored")
    return built_in
