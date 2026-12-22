"""systemd units the panel shows, and the few it may restart."""

from __future__ import annotations

import threading
import time

from .errors import CommandError, ConflictError, ValidationError

# Always listed (marked "not installed" when absent), in this order.
CORE_UNITS = (
    "altapanel.service",
    "halow-client.service",
    "halow-watchdog.service",
    "halow-overlay.service",
    "alta-i2c-ao.service",
    "systemd-networkd.service",
    "ssh.service",
)
# Further units listed when they exist on this machine.
UNIT_PATTERNS = ("halow*", "alta*", "wpa_supplicant*", "lawnberry*", "glances.service", "systemd-timesyncd.service",
                 "chrony.service", "gpsd.service")
RESTARTABLE = ("halow-client.service", "halow-watchdog.service")
LOG_LINES = 40
# systemd 249 (Ubuntu 22.04) has no --timestamp=unix: the monotonic stamp is
# converted with this machine's own clocks instead.
_PROPERTIES = ("Id,Description,LoadState,ActiveState,SubState,Result,NRestarts,"
               "StateChangeTimestampMonotonic,UnitFileState")


def parse_show(text: str) -> list[dict]:
    """`systemctl show U1 U2 ...` prints one block of KEY=VALUE lines per unit."""
    blocks, current = [], {}
    for line in text.splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
                current = {}
            continue
        key, sep, value = line.partition("=")
        if sep:
            current[key] = value
    if current:
        blocks.append(current)
    return blocks


def unit_status(props: dict, now: float | None = None, monotonic: float | None = None) -> dict:
    """One unit's status; `now`/`monotonic` are the wall and CLOCK_MONOTONIC
    times (seconds) the properties were read at."""
    stamp = props.get("StateChangeTimestampMonotonic", "")
    since = None
    if stamp.isdigit() and int(stamp) > 0 and now is not None and monotonic is not None:
        since = int(now - (monotonic - int(stamp) / 1e6))
    restarts = props.get("NRestarts", "")
    unit = props.get("Id", "")
    loaded = props.get("LoadState", "")
    return {
        "unit": unit,
        "description": props.get("Description", ""),
        "installed": loaded not in ("", "not-found"),
        "state": props.get("ActiveState") or "unknown",
        "sub_state": props.get("SubState", ""),
        "result": props.get("Result", ""),
        "enabled": props.get("UnitFileState", ""),
        "since": since,
        "restarts": int(restarts) if restarts.isdigit() else None,
        "restartable": unit in RESTARTABLE,
    }


class Services:
    def __init__(self, runner):
        self._run = runner
        self._lock = threading.Lock()

    def status(self, units) -> list[dict]:
        units = list(units)
        if not units:
            return []
        result = self._run(["systemctl", "show", *units, "--property=" + _PROPERTIES], timeout=15)
        now, monotonic = time.time(), time.monotonic()
        found = {}
        for props in parse_show(result.stdout):
            status = unit_status(props, now, monotonic)
            found[status["unit"]] = status
        # A unit that does not exist still gets a block (LoadState=not-found); this covers a failed call.
        return [found.get(unit) or unit_status({"Id": unit, "LoadState": "not-found"}) for unit in units]

    def units(self) -> list[str]:
        result = self._run(["systemctl", "list-units", "--all", "--plain", "--no-legend", "--no-pager",
                            *UNIT_PATTERNS], timeout=15)
        extra = []
        for line in result.stdout.splitlines():
            fields = line.split()
            if fields and fields[0] not in CORE_UNITS and fields[0] not in extra:
                extra.append(fields[0])
        return list(CORE_UNITS) + sorted(extra)

    def state(self) -> dict:
        return {"units": self.status(self.units()), "restartable": list(RESTARTABLE)}

    def log(self, units, lines: int = LOG_LINES) -> list[str]:
        argv = ["journalctl", "--no-pager", "--quiet", "--output", "short-iso", "--lines", str(lines)]
        for unit in units:
            argv += ["--unit", unit]
        result = self._run(argv, timeout=15)
        return result.stdout.splitlines()[-lines:] if result.returncode == 0 else []

    def unit_log(self, unit) -> dict:
        if not isinstance(unit, str) or unit not in self.units():
            raise ValidationError("Unknown unit.")
        return {"unit": unit, "log": self.log([unit])}

    def restart(self, unit) -> dict:
        if unit not in RESTARTABLE:
            raise ValidationError("Only the HaLow client units can be restarted from the panel.")
        if not self._lock.acquire(blocking=False):
            raise ConflictError("Another restart is still running.")
        try:
            self._run(["systemctl", "reset-failed", unit], timeout=15)
            result = self._run(["systemctl", "restart", unit], timeout=90)
        finally:
            self._lock.release()
        if result.returncode != 0:
            raise CommandError(result.stderr.strip() or f"systemctl restart {unit} failed (exit {result.returncode}).")
        return {"ok": True, "unit": unit}
