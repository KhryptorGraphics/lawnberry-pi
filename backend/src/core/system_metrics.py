"""Host metrics for the ``system.performance`` and ``system.connectivity`` topics.

Standard library only (psutil is not a dependency of this project). Every
function returns ``None`` when the value cannot be read: a missing number is
reported as missing, never replaced by a made-up one.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

_START_MONOTONIC = time.monotonic()
_last_cpu: tuple[int, int] | None = None  # (idle jiffies, total jiffies)


def uptime_seconds() -> float:
    """Seconds since this backend process started."""
    return round(time.monotonic() - _START_MONOTONIC, 1)


def cpu_usage_percent(stat_path: str = "/proc/stat") -> float | None:
    """CPU busy share since the previous call (None on the first call)."""
    global _last_cpu
    try:
        fields = [int(x) for x in Path(stat_path).read_text().splitlines()[0].split()[1:]]
    except (OSError, ValueError, IndexError):
        return None
    idle, total = fields[3] + (fields[4] if len(fields) > 4 else 0), sum(fields)
    previous, _last_cpu = _last_cpu, (idle, total)
    if previous is None or total <= previous[1]:
        return None
    return round(100.0 * (1.0 - (idle - previous[0]) / (total - previous[1])), 1)


def memory_usage_percent(meminfo_path: str = "/proc/meminfo") -> float | None:
    try:
        info = {
            line.split(":")[0]: int(line.split()[1])
            for line in Path(meminfo_path).read_text().splitlines()
            if ":" in line
        }
        return round(100.0 * (1.0 - info["MemAvailable"] / info["MemTotal"]), 1)
    except (OSError, ValueError, KeyError, IndexError, ZeroDivisionError):
        return None


def disk_usage_percent(path: str = "/") -> float | None:
    try:
        usage = shutil.disk_usage(path)
        return round(100.0 * usage.used / usage.total, 1)
    except (OSError, ZeroDivisionError):
        return None


def cpu_temperature_c(zone_path: str = "/sys/class/thermal/thermal_zone0/temp") -> float | None:
    try:
        return round(int(Path(zone_path).read_text().strip()) / 1000.0, 1)
    except (OSError, ValueError):
        return None


def wireless_signal(wireless_path: str = "/proc/net/wireless") -> tuple[str | None, int | None]:
    """(interface, signal level in dBm) of the first wireless interface the kernel reports."""
    try:
        rows = Path(wireless_path).read_text().splitlines()[2:]
        iface, _status, _link, level, *_ = rows[0].split()
        return iface.rstrip(":"), int(float(level))
    except (OSError, ValueError, IndexError):
        return None, None


def performance_payload() -> dict[str, object]:
    return {
        "cpu_usage_percent": cpu_usage_percent(),
        "memory_usage_percent": memory_usage_percent(),
        "disk_usage_percent": disk_usage_percent(),
        "temperature_c": cpu_temperature_c(),
        "source": "host",
        "simulated": False,
    }
