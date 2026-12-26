"""The receiving half of the Pi's recording upload (``backend/src/services/thor_uploader.py``).

The Pi PUTs one part per ``config.chunk_size`` (1 MiB) and then POSTs a finalize; nothing on
the Thor ever answered that, so a session queued on the Pi went nowhere. This is that answer,
kept to the standard library so the Thor needs no new dependency for the transfer itself.

The wire contract is the Pi's, not a design of its own - the header names, the
``Authorization: Bearer`` form and the finalize body all come from the uploader:

* ``PUT /api/upload/chunk`` with ``X-Session-ID``, ``X-Task-ID``, ``X-SHA256``,
  ``X-Total-Chunks``, ``X-Chunk-Index``, ``X-Compressed`` (and ``X-Total-Size``,
  ``X-Chunk-Size``, which are advisory).
* ``POST /api/upload/finalize`` with the same session/task/hash headers and a JSON body
  ``{"session_id": ..., "task_id": ...}``.
* ``GET /health``.

A named mower also sends ``X-Mower-Name``: its sessions land in ``<dest>/<name>/``, so that two
mowers' data can be joined without two files of one name. Without the header (an older Pi, or a
mower with no name) a session lands in ``<dest>`` itself.

**The hash covers the file the Pi hashed, which is the uncompressed one.** The uploader
computes ``sha256`` over the recording and then, when LZ4 is available, streams *compressed*
chunks. So the parts are concatenated, decompressed, and only then hashed - verifying the
compressed bytes against that digest would reject every compressed upload.

Every id that reaches a path is validated against :data:`_SAFE_ID` (the mower's name against the
stricter :data:`_SAFE_MOWER`) first: they come from request headers, so without that check
``X-Session-ID: ../../etc`` would write outside the destination directory.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any

from .config import ReceiverConfig

logger = logging.getLogger("dataset_receiver")

#: A session or task id: what the Pi generates, and nothing that can leave the destination.
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
#: A mower's name (``MOWER_NAME`` in its site.env): a folder name, never a path or a dot file.
_SAFE_MOWER = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")

#: One MiB is the Pi's chunk size; this is the ceiling for one part, not the session.
MAX_CHUNK_BYTES = 8 * 1024 * 1024

_READ_BYTES = 1024 * 1024


class RequestError(ValueError):
    """A request the receiver refuses, with the status to answer it with."""

    def __init__(self, status: HTTPStatus, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass(frozen=True, slots=True)
class ChunkHeaders:
    """The chunk/finalize headers, already parsed and validated."""

    session_id: str
    task_id: str
    sha256: str
    total_chunks: int
    compressed: bool
    index: int | None = None
    mower: str | None = None

    @classmethod
    def parse(cls, headers: Any, *, index: int | None = None) -> ChunkHeaders:
        """Read the headers, refusing a missing or unusable one with a 400."""
        session = _safe_id(headers.get("X-Session-ID"), "X-Session-ID")
        task = _safe_id(headers.get("X-Task-ID"), "X-Task-ID")
        digest = (headers.get("X-SHA256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise RequestError(HTTPStatus.BAD_REQUEST, "X-SHA256 must be 64 hex characters")
        total = _positive_int(headers.get("X-Total-Chunks"), "X-Total-Chunks")
        mower = headers.get("X-Mower-Name")
        if mower is not None and not _SAFE_MOWER.fullmatch(mower):
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "X-Mower-Name must be 1-64 characters of [a-z0-9-] and start alphanumerically",
            )
        return cls(
            session_id=session,
            task_id=task,
            sha256=digest,
            total_chunks=total,
            compressed=_truthy(headers.get("X-Compressed")),
            index=index,
            mower=mower,
        )


def _safe_id(value: str | None, name: str) -> str:
    if not value or not _SAFE_ID.match(value):
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            f"{name} must be 1-64 characters of [A-Za-z0-9._-] and start alphanumerically",
        )
    return value


def _positive_int(value: str | None, name: str) -> int:
    try:
        number = int(value or "")
    except ValueError:
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{name} must be an integer") from None
    if number <= 0:
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{name} must be positive")
    return number


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes")


class Receiver:
    """Where parts land and what finalize does with them."""

    def __init__(self, config: ReceiverConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------ paths

    def session_dir(self, headers: ChunkHeaders) -> Path:
        return self.config.destination / headers.session_id / headers.task_id

    def part_path(self, headers: ChunkHeaders) -> Path:
        assert headers.index is not None  # parse() sets it for chunk requests
        return self.session_dir(headers) / f"{headers.index}.part"

    # ------------------------------------------------------------------ chunk

    def put_chunk(self, headers: ChunkHeaders, data: bytes) -> None:
        """Store one part; 409 when that index is already present with other bytes."""
        if not data:
            raise RequestError(HTTPStatus.BAD_REQUEST, "the chunk body is empty")
        if len(data) > MAX_CHUNK_BYTES:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "chunk larger than 8 MiB")
        assert headers.index is not None
        if headers.index >= headers.total_chunks:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                f"X-Chunk-Index {headers.index} is outside X-Total-Chunks {headers.total_chunks}",
            )
        if self._stored_bytes(headers) + len(data) > self.config.max_bytes:
            raise RequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"the session would exceed max_bytes ({self.config.max_bytes})",
            )
        directory = self.session_dir(headers)
        directory.mkdir(parents=True, exist_ok=True)
        target = self.part_path(headers)
        if target.exists():
            if target.read_bytes() == data:
                return  # a retry of a part that already landed: the Pi's resume support
            raise RequestError(
                HTTPStatus.CONFLICT,
                f"chunk {headers.index} is already stored with different bytes",
            )
        temporary = directory / f"{headers.index}.part.tmp"
        temporary.write_bytes(data)
        os.replace(temporary, target)

    def _stored_bytes(self, headers: ChunkHeaders) -> int:
        directory = self.session_dir(headers)
        if not directory.is_dir():
            return 0
        return sum(part.stat().st_size for part in directory.glob("*.part"))

    # --------------------------------------------------------------- finalize

    def finalize(self, headers: ChunkHeaders) -> dict[str, Any]:
        """Join the parts, decompress, verify, and keep one ``.msgpack`` per session."""
        directory = self.session_dir(headers)
        missing = [i for i in range(headers.total_chunks) if not (directory / f"{i}.part").exists()]
        if missing:
            raise RequestError(
                HTTPStatus.CONFLICT,
                f"{len(missing)} of {headers.total_chunks} parts are missing (first: {missing[0]})",
            )
        self.config.destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.config.destination) as work:
            joined = Path(work) / "joined.bin"
            with joined.open("wb") as out:
                for index in range(headers.total_chunks):
                    with (directory / f"{index}.part").open("rb") as part:
                        shutil.copyfileobj(part, out, _READ_BYTES)
            payload = joined
            if headers.compressed:
                payload = Path(work) / "payload.bin"
                _decompress(joined, payload)
            digest, size = _hash_file(payload)
            if digest != headers.sha256:
                # The parts are kept: a mismatch is a transport fault the Pi can retry.
                raise RequestError(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    f"sha256 mismatch: the parts hash to {digest}, the uploader said "
                    f"{headers.sha256}",
                )
            folder = self.config.destination / (headers.mower or "")
            folder.mkdir(exist_ok=True)
            target = folder / f"{headers.session_id}.msgpack"
            os.replace(payload, target)
        shutil.rmtree(directory, ignore_errors=True)
        _prune_empty(directory.parent)
        logger.info(
            "Session %s received%s (%d bytes, %d parts%s)",
            headers.session_id,
            f" from {headers.mower}" if headers.mower else "",
            size,
            headers.total_chunks,
            ", lz4" if headers.compressed else "",
        )
        return {"ok": True, "bytes": size, "path": str(target)}

    # ----------------------------------------------------------------- health

    def health(self) -> dict[str, Any]:
        destination = self.config.destination
        sessions = 0
        if destination.is_dir():
            # A session still being received; a mower's folder holds finished ones.
            sessions = sum(
                1
                for entry in destination.iterdir()
                if entry.is_dir() and not any(entry.glob("*.msgpack"))
            )
        return {"ok": True, "sessions": sessions, "free_bytes": _free_bytes(destination)}


def _decompress(source: Path, target: Path) -> None:
    """LZ4-frame decompress ``source`` into ``target``, streaming."""
    try:
        import lz4.frame
    except ImportError:  # pragma: no cover - the Thor installs lz4 with the receiver
        raise RequestError(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            "this upload is lz4-compressed and the receiver has no lz4 module",
        ) from None
    with source.open("rb") as raw, target.open("wb") as out:
        with lz4.frame.open(raw, "rb") as decompressing:
            shutil.copyfileobj(decompressing, out, _READ_BYTES)


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_READ_BYTES), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return 0


def _prune_empty(directory: Path) -> None:
    try:
        directory.rmdir()
    except OSError:
        pass


__all__ = [
    "MAX_CHUNK_BYTES",
    "ChunkHeaders",
    "Receiver",
    "RequestError",
]
