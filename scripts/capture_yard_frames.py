#!/usr/bin/env python3
"""Save camera frames while the mower is driven around the yard, as detector training data.

The camera service owns the cameras. This script asks it for frames over its IPC socket, the
same newline-delimited JSON protocol ``backend/src/services/camera_ipc_client.py`` speaks:
``get_frame`` for the Pi camera and ``get_stereo_frame`` for the USB stereo pair. Each JPEG is
written as received, with no re-encoding. It imports nothing from ``backend.src``: importing the
services package loads some sixty modules and writes ``logs/`` into the working directory, and a
capture tool running next to the live backend should do neither.

A frame is skipped when it is the same source frame as the last one saved from that camera, or
when its dHash is within ``--dedup-bits`` of that frame (a parked or slow mower adds nothing).
Every saved frame gets one line in ``frames.jsonl``: capture time, camera, file, size, SHA-256,
dHash, the source frame id and time, and the newest GNSS reading from the backend's
``/api/v2/sensors/gps/status``, with its age (``null`` when there is none; nothing is filled in).

Run on the Pi as the service user, from the deployment root, with the backend's venv:

    .venv/bin/python scripts/capture_yard_frames.py                       # until Ctrl-C
    .venv/bin/python scripts/capture_yard_frames.py --minutes 30 --interval 0.5
    .venv/bin/python scripts/capture_yard_frames.py --cameras picam,stereo_left,stereo_right

Writes ``<out-root>/<session>/<camera>/<session>_<camera>_<n>.jpg``, ``frames.jsonl`` and
``session.json`` (arguments, counts, stop reason). Stops after ``--minutes``, on SIGINT or
SIGTERM, when free disk space falls below ``--min-free-gb``, when the session passes
``--max-gb``, or when the camera service has answered nothing for ``--give-up-s`` seconds.
Read-only towards the mower: it sends no motion, blade or camera-setting command.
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

CAMERAS = ("picam", "stereo_left", "stereo_right")
DEFAULT_DATA_DIR = "/apps/lawnberry-pi/data"
GPS_URL = "http://127.0.0.1:8081/api/v2/sensors/gps/status"
IPC_LIMIT = 8 * 1024 * 1024  # a base64 stereo pair exceeds asyncio's 64 KB readline default
IPC_TIMEOUT_S = 5.0
STEREO_MAX_AGE_S = 1.0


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
            reason = r.get("error") or f"frame {data.get('age_s')} s old"
            errors.append(f"stereo: {reason}")
    return frames, errors


class Gps:
    """The newest reading of the backend's GNSS endpoint, polled in a thread once a second."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.reading: dict | None = None
        self.at = 0.0

    def poll_once(self) -> None:
        with urllib.request.urlopen(self.url, timeout=2) as resp:
            last = json.load(resp).get("last_reading")
        if isinstance(last, dict) and last.get("latitude") is not None:
            keys = (
                "latitude",
                "longitude",
                "altitude",
                "heading",
                "speed",
                "rtk_status",
                "accuracy",
                "satellites",
                "timestamp",
            )
            self.reading = {k: last.get(k) for k in keys}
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


def write_atomic(path: Path, payload: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


async def capture(a: argparse.Namespace) -> int:
    session = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = a.out_root / session
    for camera in a.cameras:
        (root / camera).mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "yard-frames/1",
        "session": session,
        "host": socket.gethostname(),
        "started_utc": datetime.now(UTC).isoformat(),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "saved": dict.fromkeys(a.cameras, 0),
        "skipped": {},
        "errors": 0,
    }
    write_atomic(root / "session.json", json.dumps(record, indent=2).encode())
    print(f"capturing {', '.join(a.cameras)} every {a.interval} s into {root}", flush=True)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    gps = Gps(a.gps_url)
    gps_task = asyncio.create_task(gps.run(stop))
    dedup = Deduper(a.dedup_bits)
    start = last_answer = last_report = time.monotonic()
    session_bytes = 0
    reason = None
    with (root / "frames.jsonl").open("a", encoding="utf-8") as index:
        while True:
            round_start = time.monotonic()
            reason = stop_reason(
                elapsed_s=round_start - start,
                minutes=a.minutes,
                free_bytes=shutil.disk_usage(root).free,
                min_free_gb=a.min_free_gb,
                session_bytes=session_bytes,
                max_gb=a.max_gb,
                silent_s=round_start - last_answer,
                give_up_s=a.give_up_s,
                stopping=stop.is_set(),
            )
            if reason:
                break
            frames, errors = await fetch(str(a.socket), a.cameras, a.stereo_quality)
            if frames:
                last_answer = time.monotonic()
            record["errors"] += len(errors)
            fix, fix_age = gps.snapshot()
            for f in frames:
                cam = f["camera"]
                try:
                    hash_ = jpeg_dhash(f["jpeg"])
                except ValueError:
                    record["errors"] += 1
                    continue
                why = dedup.verdict(cam, f["frame_id"], hash_)
                if why:
                    key = f"{cam}:{why}"
                    record["skipped"][key] = record["skipped"].get(key, 0) + 1
                    continue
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
            now = time.monotonic()
            if now - last_report >= 30:
                last_report = now
                rtk = "none" if fix is None else fix.get("rtk_status")
                print(
                    f"{(now - start) / 60:5.1f} min  saved {record['saved']}  "
                    f"{session_bytes / 1e6:.0f} MB  skipped {sum(record['skipped'].values())}  "
                    f"errors {record['errors']}  gps {rtk}",
                    flush=True,
                )
            try:
                await asyncio.wait_for(stop.wait(), max(0.0, a.interval - (now - round_start)))
            except TimeoutError:
                pass
    stop.set()
    await gps_task
    record.update(
        stopped_utc=datetime.now(UTC).isoformat(),
        stop_reason=reason,
        session_bytes=session_bytes,
    )
    write_atomic(root / "session.json", json.dumps(record, indent=2).encode())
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
    ap.add_argument("--max-gb", type=float, default=20.0, help="stop when the session reaches this")
    ap.add_argument(
        "--give-up-s",
        type=float,
        default=60.0,
        help="stop when the camera service has sent no frame for this long",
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
