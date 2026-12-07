"""Atomic writes of root-only files."""

from __future__ import annotations

import os
import tempfile


def write_private(path: str, payload: bytes) -> None:
    """Replace `path` atomically with a root-only (0600) file."""
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), prefix="." + os.path.basename(path) + "-",
                                     suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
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
