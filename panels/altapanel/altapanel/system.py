"""Host facts for the Overview tab, read from /proc and /sys only."""

from __future__ import annotations

import glob
import os
import platform
import socket
import threading
import time


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def _cpu_times(stat_text: str) -> tuple[int, int] | None:
    """(busy, total) jiffies from the aggregate line of /proc/stat."""
    for line in stat_text.splitlines():
        fields = line.split()
        if fields and fields[0] == "cpu":
            try:
                values = [int(value) for value in fields[1:]]
            except ValueError:
                return None
            if len(values) < 4:
                return None
            idle = values[3] + (values[4] if len(values) > 4 else 0)   # idle + iowait
            total = sum(values[:8])                                      # guest time is already in user
            return total - idle, total
    return None


def parse_meminfo(text: str) -> dict:
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[name] = int(parts[0]) * 1024
    total = values.get("MemTotal", 0)
    available = values.get("MemAvailable", values.get("MemFree", 0))
    swap_total = values.get("SwapTotal", 0)
    return {
        "total": total,
        "available": available,
        "used_percent": round(100 * (total - available) / total, 1) if total else None,
        "swap_total": swap_total,
        "swap_used": swap_total - values.get("SwapFree", 0) if swap_total else 0,
    }


def parse_os_release(text: str) -> str:
    for line in text.splitlines():
        name, _, value = line.partition("=")
        if name == "PRETTY_NAME":
            return value.strip().strip('"')
    return ""


class SystemInfo:
    """`root` prefixes every /proc and /sys path (tests point it at a fixture tree)."""

    def __init__(self, root: str = "/", *, clock=time.monotonic):
        self.root = root
        self._clock = clock
        self._lock = threading.Lock()
        self._last_cpu: tuple[int, int] | None = None

    def _path(self, path: str) -> str:
        return os.path.join(self.root, path.lstrip("/"))

    def _cpu_percent(self) -> float | None:
        """Busy share since the previous call (the first call: since boot)."""
        sample = _cpu_times(_read(self._path("/proc/stat")))
        if sample is None:
            return None
        with self._lock:
            previous, self._last_cpu = self._last_cpu, sample
        busy, total = sample
        if previous and total > previous[1]:
            busy, total = busy - previous[0], total - previous[1]
        return round(100 * busy / total, 1) if total else None

    def _temperatures(self) -> list[dict]:
        zones = []
        for zone in sorted(glob.glob(self._path("/sys/class/thermal/thermal_zone*"))):
            raw = _read(os.path.join(zone, "temp")).strip()
            if raw.lstrip("-").isdigit():
                zones.append({"name": _read(os.path.join(zone, "type")).strip() or os.path.basename(zone),
                              "celsius": round(int(raw) / 1000, 1)})
        return zones

    def _cpu_clusters(self) -> list[dict]:
        clusters = []
        for policy in sorted(glob.glob(self._path("/sys/devices/system/cpu/cpufreq/policy*"))):
            cur = _read(os.path.join(policy, "scaling_cur_freq")).strip()
            top = _read(os.path.join(policy, "cpuinfo_max_freq")).strip()
            cpus = _read(os.path.join(policy, "related_cpus")).split()
            if cur.isdigit():
                clusters.append({"cpus": cpus, "mhz": int(cur) // 1000,
                                 "max_mhz": int(top) // 1000 if top.isdigit() else None})
        return clusters

    def _disks(self) -> list[dict]:
        disks = []
        for mount in ("/",):
            try:
                info = os.statvfs(self._path(mount))
            except OSError:
                continue
            total = info.f_blocks * info.f_frsize
            free = info.f_bavail * info.f_frsize
            used = total - info.f_bfree * info.f_frsize
            disks.append({"mount": mount, "total": total, "used": used, "free": free,
                          "used_percent": round(100 * used / (used + free), 1) if used + free else None})
        return disks

    def overview(self) -> dict:
        uptime = _read(self._path("/proc/uptime")).split()
        load = _read(self._path("/proc/loadavg")).split()
        try:
            load_avg = [float(value) for value in load[:3]]
        except ValueError:
            load_avg = []
        return {
            "hostname": socket.gethostname(),
            "model": _read(self._path("/proc/device-tree/model")).strip("\x00\n "),
            "os": parse_os_release(_read(self._path("/etc/os-release"))),
            "kernel": platform.release(),
            "python": platform.python_version(),
            "uptime_s": int(float(uptime[0])) if uptime else None,
            "load": load_avg,
            "cpus": os.cpu_count(),
            "cpu_percent": self._cpu_percent(),
            "cpu_clusters": self._cpu_clusters(),
            "temperatures": self._temperatures(),
            "memory": parse_meminfo(_read(self._path("/proc/meminfo"))),
            "disks": self._disks(),
        }
