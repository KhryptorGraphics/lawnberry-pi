"""Atomic writes of system files, and reads that tell a missing file from an unreadable one."""

from __future__ import annotations

import os
import tempfile


def write_atomic(path: str, payload: bytes, mode: int = 0o600) -> None:
    """Replace `path` atomically with `payload` and the given permissions."""
    directory = os.path.dirname(path) or "."
    fd, temporary = tempfile.mkstemp(
        dir=directory, prefix="." + os.path.basename(path) + "-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), mode)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def read_optional(path: str) -> bytes | None:
    """The file's bytes; None when it does not exist (OSError for anything else)."""
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def read_text(path: str) -> str:
    """The file's text, or "" when it cannot be read (for /proc and /sys values)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""
