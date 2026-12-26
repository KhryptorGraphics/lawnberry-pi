"""What is actually deployed, and the one action that needs a privilege.

The ops page answers four questions an operator cannot answer from the other pages: which model
each host is running, whether the stereo calibration exists and how good it is, what data has
accumulated, and when the last backup was taken.

Everything here is read-only except ``POST /backup``, which is **off by default**: it runs a
root-owned script and is refused unless ``OPS_ALLOW_PRIVILEGED=1``; while operator auth is on it
needs a login too. The backend's unit grants no privileges for it, so enabling it means changing
the deployment on purpose.

Nothing on this router can move the mower. The tilt cutoff and the deadman run on the same event
loop, so every file read, hash and command here goes to a thread (``core/off_loop.py``).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import yaml
from fastapi import APIRouter, Depends, HTTPException

from ...core.off_loop import Lane
from ...core.site import site
from ..deps import require_operator_auth

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ops"])

#: The one environment switch this router reads. Unset, the privileged action is refused.
PRIVILEGED_ENV = "OPS_ALLOW_PRIVILEGED"
BACKUP_SCRIPT = "scripts/backup_system.sh"
BACKUP_UNIT = "lawnberry-backup.timer"
#: A calibration whose RMS reprojection error is above this is not usable for obstacle ranges.
MAX_CALIBRATION_RMS = 0.5
#: The Alta's report is not readable from the Pi: it is said in words rather than guessed.
ALTA_MODEL_NOTE = "reported by the Alta panel, not readable from the Pi"

BACKUP_TIMEOUT_S = 600.0

#: Only starts a backup and never waits for one: Python waits for this thread before it can end.
_WORK = Lane("ops")


def _config_dir() -> Path:
    return Path(os.getenv("LAWNBERRY_CONFIG_DIR") or "config")


def _data_dir() -> Path:
    return Path(os.getenv("LAWNBERRY_DATA_DIR") or "data")


def _repo_root() -> Path:
    """The checkout the backend runs from (its config and scripts live here)."""
    return Path(__file__).resolve().parents[4]


def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _iso(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, UTC).isoformat(timespec="seconds")


def _newest(paths: list[Path]) -> float | None:
    """The newest modification time; a file deleted since it was listed does not count."""
    times = []
    for path in paths:
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            continue
    return max(times, default=None)


def _hef_entry() -> dict[str, Any]:
    """The Pi's detector: the resolved HEF, its sidecar tag and class count, and its hash."""
    from ...drivers.ai.hailo_driver import HailoDriver
    from ...drivers.ai.yolo26 import load_detector_spec, spec_path_for

    configured = os.getenv("LAWNBERRY_DETECTOR_HEF") or HailoDriver.default_model_path("detector")
    path = Path(configured)
    resolved = path.resolve() if path.exists() else path
    entry: dict[str, Any] = {
        "host": "pi5",
        "kind": "hailo-hef",
        "path": str(resolved),
        "link": str(path) if path != resolved else None,
        "present": resolved.is_file(),
        "sha256": _sha256(resolved),
        "model": None,
        "classes": None,
        "state": "missing",
    }
    if not resolved.is_file():
        entry["detail"] = f"{resolved} does not exist: no detector is deployed"
        return entry
    try:
        spec = load_detector_spec(path)
    except (OSError, ValueError) as exc:
        entry["state"] = "no sidecar"
        entry["detail"] = f"{spec_path_for(path)} is not usable: {exc}"
        return entry
    entry.update(
        model=spec.tag,
        classes=len(spec.class_names),
        state="deployed",
        detail=f"sidecar {spec_path_for(path).name}",
    )
    return entry


def _thor_entry() -> dict[str, Any]:
    """The Thor's report of its own layer, or why there is none."""
    from ...services.thor_stereo_service import get_thor_stereo_service

    try:
        status = get_thor_stereo_service().status()
    except Exception as exc:  # noqa: BLE001 - the inventory must render without the Thor
        return {"host": "thor", "state": "unknown", "detail": f"{type(exc).__name__}: {exc}"}
    return {
        "host": "thor",
        "kind": "stereo-depth",
        "state": "online" if status.get("online") else "offline",
        "model": status.get("model"),
        "classes": None,
        "calibration_id": status.get("calibration_id"),
        "age_ms": status.get("age_ms"),
        "depth_valid": status.get("depth_valid"),
        "path": None,
    }


def _calibration_block() -> dict[str, Any]:
    """The stereo calibration and the mount it was measured with (the local file over it)."""
    from ...services.thor_stereo_wiring import load_stereo_config

    calibration_path = _config_dir() / "stereo_calibration.yaml"
    block: dict[str, Any] = {
        "path": str(calibration_path),
        "present": calibration_path.is_file(),
        "rms": None,
        "baseline_m": None,
        "created_at": None,
        "mount": None,
        "detail": None,
    }
    if calibration_path.is_file():
        try:
            data = yaml.safe_load(calibration_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            block["detail"] = f"{calibration_path} cannot be read: {exc}"
        else:
            block.update(
                rms=data.get("rms"),
                baseline_m=data.get("baseline_m"),
                created_at=data.get("created_at"),
            )
    else:
        block["detail"] = (
            f"{calibration_path} does not exist: run scripts/stereo_calibrate.py on the "
            f"{site().gpu_host_name}"
        )
    config = load_stereo_config(_config_dir() / "stereo.yaml")
    block["mount"] = _mount_from_file(_config_dir() / "stereo.yaml")
    # As the guard reads it: a misspelled or refused value is no value there either.
    block["front_edge_measured"] = config.guard.mount.front_edge_m is not None
    block["guard_enabled"] = bool(config.guard.enabled)
    block["guard_min_score"] = float(config.guard.min_score)
    block["local_problem"] = config.local_problem
    block["detail"] = block["detail"] or config.local_problem
    return block


def _mount_from_file(path: Path) -> dict[str, Any] | None:
    """The mount block as written: the tracked file's, with the local file's over it."""
    from ...services.thor_stereo_wiring import read_local_mount

    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        document = None
    mount = document.get("mount") if isinstance(document, dict) else None
    tracked = mount if isinstance(mount, dict) else None
    local, _ = read_local_mount(path)
    return {**(tracked or {}), **local} if local else tracked


def _datasets_block() -> dict[str, Any]:
    data = _data_dir()
    recordings_dir = data / "recordings"
    recordings = [p for p in recordings_dir.glob("*") if p.suffix in (".msgpack", ".json")]
    captures = (
        sorted((data / "captures").glob("*/manifest.json")) if (data / "captures").is_dir() else []
    )
    return {
        "recordings": len(recordings),
        "newest_recording_at": _iso(_newest(recordings)),
        "captures": len(captures),
        "newest_capture_at": _iso(_newest(captures)),
        "root": str(data),
    }


def _backup_block() -> dict[str, Any]:
    backups = _repo_root() / "backups"
    # Not their checksum files, nor what a restore saved there before it replaced it
    entries = list(backups.glob("lawnberry-backup-*.tar.gz"))
    return {
        "path": str(backups),
        "newest_at": _iso(_newest(entries)),
        "count": len(entries),
        "timer": BACKUP_UNIT,
        "next_run": _timer_next_run(),
        "privileged": os.getenv(PRIVILEGED_ENV) == "1",
    }


def _timer_next_run() -> str | None:
    """``systemctl show`` on the backup timer; ``None`` when systemd cannot answer."""
    try:
        result = subprocess.run(
            ["systemctl", "show", "--property=NextElapseUSecRealtime", "--value", BACKUP_UNIT],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = result.stdout.decode(errors="replace").strip()
    # `n/a` and an empty string mean the timer is not scheduled.
    return value if value and value.lower() != "n/a" else None


def _read_inventory() -> dict[str, Any]:
    """Everything of the inventory that comes from the disk or from a command."""
    return {
        "models": [_hef_entry()],
        "calibration": _calibration_block(),
        "datasets": _datasets_block(),
        "backup": _backup_block(),
    }


@router.get("/inventory")
async def inventory() -> dict[str, Any]:
    """What is deployed, measured, captured and backed up. Read-only and unprivileged."""
    document = await _WORK.run(_read_inventory)
    document["gpu_host_name"] = site().gpu_host_name
    # The Thor's entry is the service's state in memory, which the loop writes: read it here.
    document["models"] += [
        _thor_entry(),
        {
            "host": "alta",
            "kind": "npu-tflite",
            "state": "not readable",
            "model": None,
            "classes": None,
            "path": None,
            "detail": ALTA_MODEL_NOTE,
        },
    ]
    return document


@router.post("/backup", dependencies=[Depends(require_operator_auth)])
async def backup() -> dict[str, Any]:
    """Run the backup script. Refused unless the deployment opted in."""
    if os.getenv(PRIVILEGED_ENV) != "1":
        raise HTTPException(status_code=403, detail=f"{PRIVILEGED_ENV} is not enabled")
    process, log = await _WORK.run(_start_backup)
    try:
        async with asyncio.timeout(BACKUP_TIMEOUT_S):
            while (code := process.poll()) is None:
                await asyncio.sleep(0.1)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503, detail=f"the backup did not end within {BACKUP_TIMEOUT_S:.0f} s"
        ) from exc
    finally:
        if process.poll() is None:  # too slow, or the backend is ending
            process.kill()
    last_line = await _WORK.run(_last_line, log)
    if code != 0:
        logger.warning("Backup failed (%s): %s", code, last_line or "")
    return {"ok": code == 0, "exit": code, "last_line": last_line}


def _start_backup() -> tuple[subprocess.Popen[bytes], IO[bytes]]:
    """The running script and the file its output goes to."""
    script = _repo_root() / BACKUP_SCRIPT
    if not script.is_file():
        raise HTTPException(status_code=503, detail=f"{script} does not exist")
    try:
        log = tempfile.TemporaryFile()
        return subprocess.Popen(["bash", str(script)], stdout=log, stderr=subprocess.STDOUT), log
    except OSError as exc:
        raise HTTPException(status_code=503, detail=f"the backup did not run: {exc}") from exc


def _last_line(log: IO[bytes]) -> str | None:
    with log:
        log.seek(0)
        lines = log.read().decode(errors="replace").strip().splitlines()
    return lines[-1] if lines else None


@router.post("/calibration/check", dependencies=[Depends(require_operator_auth)])
async def calibration_check() -> dict[str, Any]:
    """Whether the stereo layer can place an obstacle, and what is missing when it cannot.

    ``ready`` needs all four: a calibration file, an RMS within the usable range, the mower's
    measured front edge (without it the stereo guard gives no verdict), and an active
    ``detections`` block in ``config/thor_link.yaml`` or its local file (the Pi's uplink
    geometry). A local file that is not used is a problem too. It runs nothing.
    """
    calibration, (detections, link_problem) = await _WORK.run(
        lambda: (_calibration_block(), _detections_block())
    )
    problems: list[str] = []
    if not calibration["present"]:
        problems.append("no calibration file")
    rms = calibration["rms"]
    if calibration["present"] and (not isinstance(rms, int | float) or rms > MAX_CALIBRATION_RMS):
        problems.append(f"rms {rms!r} is above {MAX_CALIBRATION_RMS}")
    if not calibration["front_edge_measured"]:
        problems.append(
            "the mower's front edge is not measured, so the stereo guard gives no verdict "
            "(mount.front_edge_m in config/stereo.local.yaml)"
        )
    if calibration["local_problem"]:
        problems.append(calibration["local_problem"])
    if link_problem:
        problems.append(link_problem)
    elif not detections:
        problems.append("config/thor_link.yaml has no active detections block")
    return {
        "calibration": calibration,
        "detections_active": detections,
        "ready": not problems,
        "problems": problems,
    }


def _detections_block() -> tuple[bool, str | None]:
    """(``thor_link.yaml`` or its local file holds a ``detections:`` block, why they cannot be
    read)."""
    from ...services.thor_link_wiring import ThorLinkConfigError, thor_link_document

    try:
        return "detections" in thor_link_document(_config_dir()), None
    except ThorLinkConfigError as exc:
        return False, str(exc)


__all__ = ["PRIVILEGED_ENV", "router"]
