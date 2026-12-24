"""The files of the perimeter recorder.

One document per recording, ``{"session": {...}, "frames": [...]}``, as MessagePack or, where that
is not installed, as JSON without pictures. It is written and read one frame at a time. A frame with
its pictures is about 6 MB, so a recording kept in memory would be over the unit's limit in seconds,
and packing or parsing it in one call would hold the event loop from a thread too
(``core/off_loop.py``).

The session block stands first, but its frame count and end are known last: room is kept for it.
"""

from __future__ import annotations

import json
import logging
import os
import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from fastapi.encoders import jsonable_encoder

from ..models.mower_data_frame import HAS_MSGPACK, MowerDataFrame, RecordingSession

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: A file on its way to being a recording. Never listed; the next recording clears away old ones.
_PART = ".part"
#: Room for the session block: a name, the notes, a path and what was missing.
_HEAD_BYTES = 32768
#: The disk is made to keep up. Without this a recording could leave so much unwritten that the
#: E-stop latch, which is synced to the same disk, would have to wait for it.
_SYNC_BYTES = 8 << 20


class SessionFile:
    """A recording that is being written. It gets its name when it is whole, never before."""

    def __init__(self, folder: Path, session: RecordingSession) -> None:
        for left_behind in folder.glob(f"*{_PART}"):
            left_behind.unlink(missing_ok=True)
        self.path = folder / f"{session.session_id}{'.msgpack' if HAS_MSGPACK else '.json'}"
        self.frames = 0
        self._head = _msgpack_head if HAS_MSGPACK else _json_head
        self._row = _msgpack_row if HAS_MSGPACK else _json_row
        self._end = _HEAD_BYTES
        self._synced = 0
        self._part = self.path.with_name(self.path.name + _PART)
        head = self._head(session, 0)
        self._file = open(self._part, "wb", buffering=0)  # noqa: SIM115 - closed in finish/discard
        self._write(head)

    def _write(self, data: bytes) -> None:
        left = memoryview(data)
        while left:
            left = left[self._file.write(left) :]

    def add(self, frame: MowerDataFrame) -> None:
        """Write one frame. After an error the frames before it are still good."""
        frame.frame_id = self.frames
        row = self._row(frame, first=self.frames == 0)
        self._file.seek(self._end)
        self._write(row)
        self._end += len(row)
        self.frames += 1
        if self._end - self._synced >= _SYNC_BYTES:
            os.fsync(self._file.fileno())
            self._synced = self._end

    def finish(self, session: RecordingSession) -> None:
        """Put the recording at ``path``: all of it, or an error and nothing."""
        head = self._head(session, self.frames)
        self._file.truncate(self._end)  # what an interrupted frame left
        self._file.seek(self._end)
        self._write(b"" if HAS_MSGPACK else b"]}")
        self._file.seek(0)
        self._write(head)
        os.fsync(self._file.fileno())  # the name must not outlive the content in a power cut
        self._file.close()
        os.replace(self._part, self.path)

    def discard(self) -> None:
        self._file.close()
        self._part.unlink(missing_ok=True)


def _msgpack_head(session: RecordingSession, frames: int) -> bytes:
    """Three entries: the session, what fills the room up, and the frames that follow."""
    import msgpack

    packer = msgpack.Packer(use_bin_type=True)
    front = b"".join(
        (
            packer.pack_map_header(3),
            packer.pack("session"),
            packer.pack(session.to_dict()),
            packer.pack("room"),
        )
    )
    back = packer.pack("frames") + struct.pack(">BI", 0xDD, frames)  # array 32
    room = _room(len(front) + 5 + len(back))
    return front + struct.pack(">BI", 0xC6, room) + bytes(room) + back  # bin 32


def _msgpack_row(frame: MowerDataFrame, first: bool) -> bytes:
    import msgpack

    return msgpack.Packer(use_bin_type=True).pack(frame.to_dict(include_images=True))


def _json_head(session: RecordingSession, _frames: int) -> bytes:
    head = f"{_JSON_HEAD}{json.dumps(session.to_dict())}{_JSON_FRAMES}".encode()
    return head + b" " * _room(len(head))


def _json_row(frame: MowerDataFrame, first: bool) -> bytes:
    return f"{'' if first else ', '}{json.dumps(frame.to_dict(include_images=False))}".encode()


def _room(used: int) -> int:
    if used > _HEAD_BYTES:
        raise ValueError(f"the recording's name and notes take {used} of {_HEAD_BYTES} bytes")
    return _HEAD_BYTES - used


# ---- reading -------------------------------------------------------------------------------------


def list_sessions(folder: Path) -> list[dict[str, Any]]:
    """The session blocks of all recordings, newest first."""
    sessions = []
    for path in folder.glob("*.*"):
        try:
            if path.suffix == ".msgpack" and HAS_MSGPACK:
                with open(path, "rb") as f:
                    sessions.append(_msgpack_parts(f)[0])
            elif path.suffix == ".json":
                sessions.append(_json_session(path))
        except Exception as e:
            logger.warning(f"Failed to read session {path}: {e}")
    return sorted(sessions, key=lambda s: s.get("start_time", ""), reverse=True)


def read_session(folder: Path, session_id: str, use: Callable[..., _T]) -> _T | None:
    """``use(session, frames, count)``; ``count`` is None where only the frames tell it."""
    path = folder / f"{session_id}.msgpack"
    if HAS_MSGPACK and path.exists():
        with open(path, "rb") as f:
            session, count, unpacker = _msgpack_parts(f)
            return use(session, (unpacker.unpack() for _ in range(count)), count)
    path = folder / f"{session_id}.json"
    if path.exists():
        return use(*_json_parts(path.read_text(encoding="utf-8")), None)
    return None


def counted(
    session: dict[str, Any], frames: Iterator[dict[str, Any]], count: int | None
) -> dict[str, Any]:
    if count is None:
        count = sum(1 for _ in frames)
    return {"session": session, "frame_count": count}


def as_json(session: dict[str, Any], frames: Iterator[dict[str, Any]], _count: int | None) -> bytes:
    """The recording as JSON. Of a picture only its shape: JSON has no place for it."""
    rows = ", ".join([json.dumps(jsonable_encoder(_without_pictures(f))) for f in frames])
    return f"{_JSON_HEAD}{json.dumps(session)}{_JSON_FRAMES}{rows}]}}".encode()


def _without_pictures(frame: dict[str, Any]) -> dict[str, Any]:
    return {
        **{k: v for k, v in frame.items() if not isinstance(v, np.ndarray)},
        **{f"{k}_shape": list(v.shape) for k, v in frame.items() if isinstance(v, np.ndarray)},
    }


def _msgpack_parts(f: Any) -> tuple[dict[str, Any], int, Any]:
    """(session, number of frames, unpacker that stands at the first frame)."""
    import msgpack

    unpacker = msgpack.Unpacker(f, raw=False)
    session = None
    for _ in range(unpacker.read_map_header()):
        key = unpacker.unpack()
        if key == "frames" and session is not None:
            return session, unpacker.read_array_header(), unpacker
        value = unpacker.unpack()
        if key == "session":
            session = value
    raise ValueError("not a recording")


_JSON = json.JSONDecoder()
_JSON_HEAD = '{"session": '
_JSON_FRAMES = ', "frames": ['


def _json_session(path: Path) -> dict[str, Any]:
    """The session block. Reads the frames only when the file is not as we write it."""
    with open(path, encoding="utf-8") as f:
        head = f.read(_HEAD_BYTES)
        if head.startswith(_JSON_HEAD):
            try:
                session, end = _JSON.raw_decode(head, len(_JSON_HEAD))
            except ValueError:
                pass
            else:
                if head.startswith(_JSON_FRAMES, end):
                    return session
        return json.loads(head + f.read()).get("session", {})


def _json_parts(text: str) -> tuple[dict[str, Any], Iterator[dict[str, Any]]]:
    """The session block and its frames, one at a time."""
    if text.startswith(_JSON_HEAD):
        session, end = _JSON.raw_decode(text, len(_JSON_HEAD))
        if text.startswith(_JSON_FRAMES, end):
            return session, _json_frames(text, end + len(_JSON_FRAMES))
    data = json.loads(text)  # somebody else wrote it
    return data.get("session", {}), iter(data.get("frames", []))


def _json_frames(text: str, at: int) -> Iterator[dict[str, Any]]:
    while True:
        while text[at] in " ,":
            at += 1
        if text[at] == "]":
            return
        frame, at = _JSON.raw_decode(text, at)
        yield frame


__all__ = ["SessionFile", "as_json", "counted", "list_sessions", "read_session"]
