#!/usr/bin/env python3
"""Save camera frames while the mower is driven around the yard, as detector training data.

The camera service owns the cameras. This script asks it for frames over its IPC socket, the
same newline-delimited JSON protocol ``backend/src/services/camera_ipc_client.py`` speaks:
``get_frame`` for the Pi camera and ``get_stereo_frame`` for the USB stereo pair. Each JPEG is
written as received, with no re-encoding. From ``backend.src`` it imports only ``core.site``
(standard library): importing the services package loads some sixty modules and writes ``logs/``
into the working directory, and a capture tool running next to the live backend should do neither.

A frame is skipped when it is the same source frame as the last one saved from that camera, or
when its dHash is within ``--dedup-bits`` of that frame (a parked or slow mower adds nothing).
Every saved frame gets one line in ``frames.jsonl``: capture time, camera, file, size, SHA-256,
dHash, the source frame id and time, and the newest reading of the backend's
``/api/v2/sensors/gps/status`` as served (accuracy source, correction age, ...) with its age;
``null`` when the backend reports no fix. Nothing is filled in.

The pictures show the yard, anyone in it and where it is, so the session directory and every
file are owner-only (0700 / 0600). Each session directory is created exclusively (a second
capture started in the same second gets ``<session>-1``), and every file is written through a
fresh temporary file created exclusively and never through a symlink, then renamed into place.
A JPEG is written before its index line, so every line in ``frames.jsonl`` names a complete
file; a crash can leave at most one JPEG without a line, which consumers ignore.
``session.json`` is rewritten every 30 s with the counts, so a crash keeps them too.

Run on the Pi as the service user, from the deployment root, with the backend's venv:

    .venv/bin/python scripts/capture_yard_frames.py                       # until Ctrl-C
    .venv/bin/python scripts/capture_yard_frames.py --minutes 30 --interval 0.5
    .venv/bin/python scripts/capture_yard_frames.py --cameras picam,stereo_left,stereo_right

Writes ``<out-root>/<session>/<camera>/<session>_<camera>_<n>.jpg``, ``frames.jsonl`` and
``session.json`` (arguments, counts, errors by cause, silent cameras, stop reason). A session is
named by its UTC start, after the mower's name (``MOWER_NAME``, ``/etc/lawnberry/site.env``) when
it has one, so that two mowers' pictures can be joined. Stops after
``--minutes``, on SIGINT or SIGTERM, when free disk space falls below ``--min-free-gb``, before a
frame would take the session past ``--max-gb``, or when no selected camera has produced a new
frame for ``--give-up-s`` seconds (a camera that keeps returning its cached last frame counts as
silent). A camera that falls silent while another still works is reported in the status line and
in ``session.json``. So is a left lens that sees nothing (covered, too dark, too bright), and at
once when that begins; the labelling leaves such pictures out. Read-only towards the mower: it
sends no motion, blade or camera-setting command.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import shutil
import signal
import socket
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.src.core.site import site  # noqa: E402
from yard_perception.blind import LEFT_LENS_BLIND, sees_nothing  # noqa: E402

CAMERAS = ("picam", "stereo_left", "stereo_right")
DEFAULT_DATA_DIR = "/apps/lawnberry-pi/data"
GPS_URL = "http://127.0.0.1:8081/api/v2/sensors/gps/status"
IPC_LIMIT = 8 * 1024 * 1024  # a base64 stereo pair exceeds asyncio's 64 KB readline default
IPC_TIMEOUT_S = 5.0
STEREO_MAX_AGE_S = 1.0
STATUS_EVERY_S = 30.0
MAX_ERROR_KINDS = 50  # distinct error messages kept in session.json; repeats are counted


def dhash(gray: np.ndarray) -> int:
    """64-bit difference hash of a 2-D grey image: 8 rows of 9 block means, left > right bits."""
    h, w = gray.shape
    if h < 8 or w < 9:
        raise ValueError(f"image {w}x{h} is smaller than the 9x8 hash grid")
    rows = np.linspace(0, h, 9).astype(int)
    cols = np.linspace(0, w, 10).astype(int)
    grid = np.array(
        [
            [gray[rows[r] : rows[r + 1], cols[c] : cols[c + 1]].mean() for c in range(9)]
            for r in range(8)
        ]
    )
    bits = (grid[:, :-1] > grid[:, 1:]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def jpeg_dhash(jpeg: bytes) -> int:
    """dHash of a JPEG, decoded at 1/8 scale in grey (a few ms on the Pi)."""
    import cv2

    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if gray is None:
        raise ValueError("not a decodable JPEG")
    return dhash(gray)


def lens_blind(jpeg: bytes) -> bool:
    """Whether a picture of the stereo camera's left eye holds nothing to see (a covered lens)."""
    import cv2

    return sees_nothing(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE))


class Deduper:
    """Per camera: refuse a frame already saved, or one that looks like the last saved frame."""

    def __init__(self, bits: int) -> None:
        self.bits = bits
        self.last: dict[str, tuple[str, int]] = {}

    def verdict(self, camera: str, frame_id: str, hash_: int) -> str | None:
        """None to save; otherwise the reason to skip (``same_frame`` or ``duplicate``)."""
        previous = self.last.get(camera)
        if previous is None:
            return None
        if previous[0] == frame_id:
            return "same_frame"
        if hamming(previous[1], hash_) <= self.bits:
            return "duplicate"
        return None

    def saved(self, camera: str, frame_id: str, hash_: int) -> None:
        self.last[camera] = (frame_id, hash_)


class Liveness:
    """Per camera: when it last produced a NEW source frame. Its cached frame again is not new."""

    def __init__(self, cameras: list[str], now: float) -> None:
        self.fresh_at = dict.fromkeys(cameras, now)
        self.seen: dict[str, str] = {}

    def saw(self, camera: str, frame_id: str, now: float) -> None:
        if self.seen.get(camera) != frame_id:
            self.seen[camera] = frame_id
            self.fresh_at[camera] = now

    def silent_s(self, now: float) -> float:
        """Seconds since ANY selected camera produced a new frame."""
        return now - max(self.fresh_at.values())

    def silent_cameras(self, now: float, give_up_s: float) -> list[str]:
        return [c for c, t in self.fresh_at.items() if now - t >= give_up_s]


def stop_reason(
    *,
    elapsed_s: float,
    minutes: float,
    free_bytes: int,
    min_free_gb: float,
    session_bytes: int,
    max_gb: float,
    silent_s: float,
    give_up_s: float,
    stopping: bool,
) -> str | None:
    """Why the capture must stop now, or None. Checked once per capture round."""
    if stopping:
        return "signal"
    if minutes and elapsed_s >= minutes * 60:
        return "time"
    if free_bytes < min_free_gb * 1e9:
        return "disk_free"
    if session_bytes >= max_gb * 1e9:
        return "session_size"
    if silent_s >= give_up_s:
        return "camera_silent"
    return None


def make_session_dir(out_root: Path, now: datetime, mower: str | None = None) -> tuple[str, Path]:
    """Create ``<out_root>/[<mower>-]<UTC second>[-n]`` exclusively and owner-only; never reuse
    one."""
    out_root.mkdir(parents=True, exist_ok=True)
    base = now.strftime("%Y%m%dT%H%M%SZ")
    if mower:
        base = f"{mower}-{base}"
    for n in range(1000):
        session = base if n == 0 else f"{base}-{n}"
        root = out_root / session
        try:
            root.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return session, root
    raise RuntimeError(f"no free session name under {out_root} for {base}")


def write_atomic(path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``path`` through a fresh owner-only temporary file, then rename it.

    The temporary file is created with O_EXCL | O_NOFOLLOW, so nothing planted at its name can
    redirect the write; the rename replaces a symlink at ``path`` instead of writing through it.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


async def ipc(sock_path: str, command: str, **extra) -> dict:
    """One command to the camera service; its answer (pushed frame lines are skipped)."""
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_unix_connection(sock_path, limit=IPC_LIMIT), IPC_TIMEOUT_S
        )
    except (OSError, TimeoutError) as exc:
        return {"status": "error", "error": f"camera socket unavailable: {exc}"}
    try:
        writer.write(json.dumps({"command": command, **extra}).encode() + b"\n")
        await writer.drain()
        deadline = time.monotonic() + IPC_TIMEOUT_S
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {"status": "error", "error": "camera IPC timed out"}
            line = await asyncio.wait_for(reader.readline(), remaining)
            if not line:
                return {"status": "error", "error": "camera service closed the connection"}
            message = json.loads(line)
            if message.get("type") != "frame":
                return message
    except (OSError, TimeoutError, ValueError) as exc:
        return {"status": "error", "error": f"camera IPC error: {exc}"}
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass


async def fetch(sock_path: str, cameras: list[str], quality: int) -> tuple[list[dict], list[str]]:
    """The newest frame of each requested camera: ``{camera, frame_id, source_utc, jpeg}``."""
    frames, errors = [], []
    if "picam" in cameras:
        r = await ipc(sock_path, "get_frame")
        data = r.get("data") or {}
        meta = data.get("metadata") or {}
        ok = r.get("status") == "success" and bool(data.get("data"))
        if ok and meta.get("format", "jpeg") == "jpeg":
            frames.append(
                {
                    "camera": "picam",
                    "frame_id": str(meta.get("frame_id")),
                    "source_utc": meta.get("timestamp"),
                    "width": meta.get("width"),
                    "height": meta.get("height"),
                    "jpeg": base64.b64decode(data["data"]),
                }
            )
        else:
            errors.append(f"picam: {r.get('error') or 'no JPEG frame'}")
    eyes = [c.removeprefix("stereo_") for c in cameras if c.startswith("stereo_")]
    if eyes:
        r = await ipc(sock_path, "get_stereo_frame", eyes=eyes, quality=quality)
        data = r.get("data") or {}
        if r.get("status") == "success" and (data.get("age_s") or 0) <= STEREO_MAX_AGE_S:
            for eye in eyes:
                if data.get(eye):
                    frames.append(
                        {
                            "camera": f"stereo_{eye}",
                            "frame_id": str(data.get("frame_id")),
                            "source_utc": data.get("timestamp"),
                            "age_s": data.get("age_s"),
                            "jpeg": base64.b64decode(data[eye]),
                        }
                    )
                else:
                    errors.append(f"stereo_{eye}: the camera service sent no {eye} eye")
        else:
            reason = r.get("error") or f"frame {data.get('age_s')} s old"
            errors.append(f"stereo: {reason}")
    return frames, errors


class Gps:
    """The newest reading of the backend's GNSS endpoint, polled in a thread once a second.

    A response without a fix clears the reading, so frames carry ``gps: null`` instead of an old
    position; a failed request keeps the last reading, whose ``gps_age_s`` then grows.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.reading: dict | None = None
        self.at = 0.0

    def poll_once(self) -> None:
        with urllib.request.urlopen(self.url, timeout=2) as resp:
            last = json.load(resp).get("last_reading")
        has_fix = (
            isinstance(last, dict)
            and last.get("latitude") is not None
            and last.get("longitude") is not None
        )
        self.reading = last if has_fix else None
        self.at = time.monotonic()

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.to_thread(self.poll_once)
            except Exception:  # the backend may be restarting; frames carry the age instead
                pass
            try:
                await asyncio.wait_for(stop.wait(), 1.0)
            except TimeoutError:
                pass

    def snapshot(self) -> tuple[dict | None, float | None]:
        if self.reading is None:
            return None, None
        return self.reading, round(time.monotonic() - self.at, 2)


def count(table: dict[str, int], key: str, limit: int = MAX_ERROR_KINDS) -> None:
    """Count ``key`` in ``table``; past ``limit`` distinct keys, new ones go under ``other``."""
    if key not in table and len(table) >= limit:
        key = "other"
    table[key] = table.get(key, 0) + 1


async def capture(a: argparse.Namespace) -> int:
    os.umask(0o077)  # every directory and file this run creates is owner-only
    mower = site().mower_name
    session, root = make_session_dir(a.out_root, datetime.now(UTC), mower)
    for camera in a.cameras:
        (root / camera).mkdir(mode=0o700)
    record = {
        "schema": "yard-frames/1",
        "session": session,
        "host": socket.gethostname(),
        "mower": mower,
        "started_utc": datetime.now(UTC).isoformat(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "running": True,
        "saved": dict.fromkeys(a.cameras, 0),
        "skipped": {},
        "errors": {},
        "silent_cameras": [],
        "session_bytes": 0,
    }

    def save_record() -> None:
        record["updated_utc"] = datetime.now(UTC).isoformat()
        write_atomic(root / "session.json", json.dumps(record, indent=2).encode())

    save_record()
    print(f"capturing {', '.join(a.cameras)} every {a.interval} s into {root}", flush=True)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # HUP: the login was lost
        loop.add_signal_handler(sig, stop.set)
    gps = Gps(a.gps_url)
    gps_task = asyncio.create_task(gps.run(stop))
    dedup = Deduper(a.dedup_bits)
    start = last_report = time.monotonic()
    live = Liveness(a.cameras, start)
    max_bytes = a.max_gb * 1e9
    session_bytes = 0
    last_error = None
    reason = None
    with (root / "frames.jsonl").open("a", encoding="utf-8") as index:
        while not reason:
            round_start = time.monotonic()
            reason = stop_reason(
                elapsed_s=round_start - start,
                minutes=a.minutes,
                free_bytes=shutil.disk_usage(root).free,
                min_free_gb=a.min_free_gb,
                session_bytes=session_bytes,
                max_gb=a.max_gb,
                silent_s=live.silent_s(round_start),
                give_up_s=a.give_up_s,
                stopping=stop.is_set(),
            )
            if reason:
                break
            frames, errors = await fetch(str(a.socket), a.cameras, a.stereo_quality)
            now = time.monotonic()
            for message in errors:
                count(record["errors"], message)
                last_error = message
            fix, fix_age = gps.snapshot()
            for f in frames:
                cam = f["camera"]
                live.saw(cam, f["frame_id"], now)
                try:
                    hash_ = jpeg_dhash(f["jpeg"])
                except ValueError:
                    count(record["errors"], f"{cam}: undecodable JPEG")
                    continue
                why = dedup.verdict(cam, f["frame_id"], hash_)
                # Before the copies are skipped: the hash of plain black is that of some yards too.
                if cam == "stereo_left" and why != "same_frame" and lens_blind(f["jpeg"]):
                    if LEFT_LENS_BLIND not in record["errors"]:  # at once: the drive has just begun
                        print(LEFT_LENS_BLIND, flush=True)
                    count(record["errors"], LEFT_LENS_BLIND)
                    last_error = LEFT_LENS_BLIND
                if why:
                    count(record["skipped"], f"{cam}:{why}")
                    continue
                if session_bytes + len(f["jpeg"]) > max_bytes:
                    reason = "session_size"  # stop before the frame that would cross the limit
                    break
                n = record["saved"][cam]
                rel = f"{cam}/{session}_{cam}_{n:06d}.jpg"
                write_atomic(root / rel, f["jpeg"])
                dedup.saved(cam, f["frame_id"], hash_)
                record["saved"][cam] = n + 1
                session_bytes += len(f["jpeg"])
                line = {
                    "file": rel,
                    "camera": cam,
                    "utc": datetime.now(UTC).isoformat(),
                    "source_frame_id": f["frame_id"],
                    "source_utc": f.get("source_utc"),
                    "bytes": len(f["jpeg"]),
                    "sha256": hashlib.sha256(f["jpeg"]).hexdigest(),
                    "dhash": f"{hash_:016x}",
                    "gps": fix,
                    "gps_age_s": fix_age,
                }
                if f.get("width"):
                    line["width"], line["height"] = f["width"], f["height"]
                index.write(json.dumps(line) + "\n")
            index.flush()
            record["silent_cameras"] = live.silent_cameras(now, a.give_up_s)
            if now - last_report >= STATUS_EVERY_S:
                last_report = now
                record["session_bytes"] = session_bytes
                save_record()
                rtk = "none" if fix is None else fix.get("rtk_status")
                silent = ",".join(record["silent_cameras"]) or "none"
                print(
                    f"{(now - start) / 60:5.1f} min  saved {record['saved']}  "
                    f"{session_bytes / 1e6:.0f} MB  skipped {sum(record['skipped'].values())}  "
                    f"silent {silent}  gps {rtk}  last error {last_error or 'none'}",
                    flush=True,
                )
            if not reason:
                try:
                    await asyncio.wait_for(stop.wait(), max(0.0, a.interval - (now - round_start)))
                except TimeoutError:
                    pass
    stop.set()
    await gps_task
    record.update(
        running=False,
        stopped_utc=datetime.now(UTC).isoformat(),
        stop_reason=reason,
        session_bytes=session_bytes,
    )
    save_record()
    print(f"stopped ({reason}): saved {record['saved']}, {session_bytes / 1e6:.0f} MB in {root}")
    return 0 if reason in ("signal", "time") else 1


def main(argv: list[str] | None = None) -> int:
    data_dir = Path(os.getenv("LAWNBERRY_DATA_DIR") or DEFAULT_DATA_DIR)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-root", type=Path, default=data_dir / "yard_frames")
    ap.add_argument("--socket", type=Path, default=data_dir / "lawnberry-camera.sock")
    ap.add_argument(
        "--cameras", default="picam,stereo_left", help=f"comma-separated, from {', '.join(CAMERAS)}"
    )
    ap.add_argument("--interval", type=float, default=0.5, help="seconds between capture rounds")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this long (0: never)")
    ap.add_argument("--stereo-quality", type=int, default=92, help="JPEG quality, 10-95")
    ap.add_argument(
        "--dedup-bits",
        type=int,
        default=4,
        help="skip a frame within this many dHash bits of the last one saved",
    )
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    ap.add_argument(
        "--max-gb", type=float, default=20.0, help="stop before the session passes this"
    )
    ap.add_argument(
        "--give-up-s",
        type=float,
        default=60.0,
        help="stop when no selected camera has produced a new frame for this long",
    )
    ap.add_argument("--gps-url", default=GPS_URL)
    a = ap.parse_args(argv)
    a.cameras = [c.strip() for c in a.cameras.split(",") if c.strip()]
    unknown = sorted(set(a.cameras) - set(CAMERAS))
    if unknown or not a.cameras:
        ap.error(f"--cameras takes {', '.join(CAMERAS)}; got {unknown or 'nothing'}")
    if not 10 <= a.stereo_quality <= 95:
        ap.error("--stereo-quality must be 10-95 (the camera service's range)")
    if a.interval <= 0:
        ap.error("--interval must be positive")
    if not a.socket.exists():
        print(
            f"no camera service socket at {a.socket}: is the camera service running?",
            file=sys.stderr,
        )
        return 2
    return asyncio.run(capture(a))


if __name__ == "__main__":
    raise SystemExit(main())
