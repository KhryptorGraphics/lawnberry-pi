"""Host facts (/proc and /sys), time synchronisation, the journal's size, reboot and shutdown."""

from __future__ import annotations

import glob
import os
import platform
import re
import socket
import threading
import time

from .errors import CommandError, ValidationError
from .files import read_text
from .runner import failure_text

# Typed confirmation for the two power actions: the operator types the word.
POWER_ACTIONS = {"reboot": "reboot", "shutdown": "poweroff"}
SOC_ZONE = "cpu-thermal"
_JOURNAL_SIZE = re.compile(r"take up ([\d.]+\s*[KMGT]?)i?B?\b", re.IGNORECASE)
_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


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
            idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle + iowait
            total = sum(values[:8])  # guest time is already in user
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


def parse_key_values(text: str) -> dict[str, str]:
    """KEY=VALUE lines (`timedatectl show`, `systemctl show`); the first of duplicates wins."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key and key not in values:
            values[key.strip()] = value.strip()
    return values


def parse_journal_usage(text: str) -> int | None:
    """Bytes from `journalctl --disk-usage` ("... take up 4.0G in the file system.")."""
    match = _JOURNAL_SIZE.search(text)
    if not match:
        return None
    number = match.group(1).replace(" ", "")
    unit = number[-1].upper() if number[-1].isalpha() else ""
    try:
        value = float(number.rstrip("KMGTkmgt"))
    except ValueError:
        return None
    return int(value * _UNITS[unit])


class SystemInfo:
    """`root` prefixes every /proc and /sys path (tests point it at a fixture tree)."""

    def __init__(self, root: str = "/"):
        self.root = root
        self._lock = threading.Lock()
        self._last_cpu: tuple[int, int] | None = None

    def _path(self, path: str) -> str:
        return os.path.join(self.root, path.lstrip("/"))

    def _cpu_percent(self) -> float | None:
        """Busy share since the previous call (the first call: since boot)."""
        sample = _cpu_times(read_text(self._path("/proc/stat")))
        if sample is None:
            return None
        with self._lock:
            previous, self._last_cpu = self._last_cpu, sample
        busy, total = sample
        if previous and total > previous[1]:
            busy, total = busy - previous[0], total - previous[1]
        return round(100 * busy / total, 1) if total else None

    def temperatures(self) -> list[dict]:
        zones = []
        for zone in sorted(glob.glob(self._path("/sys/class/thermal/thermal_zone*"))):
            raw = read_text(os.path.join(zone, "temp")).strip()
            if raw.lstrip("-").isdigit():
                name = read_text(os.path.join(zone, "type")).strip() or os.path.basename(zone)
                zones.append({"name": name, "celsius": round(int(raw) / 1000, 1)})
        return zones

    def _cpu_clusters(self) -> list[dict]:
        clusters = []
        for policy in sorted(glob.glob(self._path("/sys/devices/system/cpu/cpufreq/policy*"))):
            cur = read_text(os.path.join(policy, "scaling_cur_freq")).strip()
            top = read_text(os.path.join(policy, "cpuinfo_max_freq")).strip()
            cpus = read_text(os.path.join(policy, "related_cpus")).split()
            if cur.isdigit():
                clusters.append(
                    {
                        "cpus": cpus,
                        "mhz": int(cur) // 1000,
                        "max_mhz": int(top) // 1000 if top.isdigit() else None,
                    }
                )
        return clusters

    def _throttled(self) -> dict | None:
        """The firmware's under-voltage and throttling flags (Raspberry Pi only)."""
        raw = read_text(self._path("/sys/devices/platform/soc/soc:firmware/get_throttled"))
        raw = raw.strip()
        if not raw:
            return None
        try:
            value = int(raw, 16)
        except ValueError:
            return None
        return {
            "raw": raw,
            "under_voltage_now": bool(value & 0x1),
            "throttled_now": bool(value & 0x4),
            "under_voltage_since_boot": bool(value & 0x10000),
            "throttled_since_boot": bool(value & 0x40000),
        }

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
            disks.append(
                {
                    "mount": mount,
                    "total": total,
                    "used": used,
                    "free": free,
                    "used_percent": round(100 * used / (used + free), 1) if used + free else None,
                }
            )
        return disks

    def overview(self) -> dict:
        uptime = read_text(self._path("/proc/uptime")).split()
        load = read_text(self._path("/proc/loadavg")).split()
        try:
            load_avg = [float(value) for value in load[:3]]
        except ValueError:
            load_avg = []
        temperatures = self.temperatures()
        soc = next((t["celsius"] for t in temperatures if t["name"] == SOC_ZONE), None)
        if soc is None and temperatures:
            soc = max(t["celsius"] for t in temperatures)
        return {
            "hostname": socket.gethostname(),
            "model": read_text(self._path("/proc/device-tree/model")).strip("\x00\n "),
            "os": parse_os_release(read_text(self._path("/etc/os-release"))),
            "kernel": platform.release(),
            "python": platform.python_version(),
            "uptime_s": int(float(uptime[0])) if uptime else None,
            "load": load_avg,
            "cpus": os.cpu_count(),
            "cpu_percent": self._cpu_percent(),
            "cpu_clusters": self._cpu_clusters(),
            "temperatures": temperatures,
            "soc_celsius": soc,
            "throttled": self._throttled(),
            "memory": parse_meminfo(read_text(self._path("/proc/meminfo"))),
            "disks": self._disks(),
        }


class Power:
    """Time synchronisation, the journal, and the typed-confirmation reboot and shutdown."""

    def __init__(self, runner, *, hostname=socket.gethostname, wall=time.time):
        self._run = runner
        self._hostname = hostname
        self._wall = wall
        self._lock = threading.Lock()

    def details(self) -> dict:
        timedate = self._run(["timedatectl", "show"], timeout=10)
        values = parse_key_values(timedate.stdout) if timedate.returncode == 0 else {}
        daemons = self._run(
            ["systemctl", "is-active", "systemd-timesyncd.service", "chrony.service"], timeout=10
        ).stdout.split()
        usage = self._run(["journalctl", "--disk-usage"], timeout=15)
        boot = self._run(["journalctl", "--list-boots", "--no-pager", "-q"], timeout=15)
        return {
            "time": {
                "available": timedate.returncode == 0,
                "error": "" if timedate.returncode == 0 else failure_text(timedate, "timedatectl"),
                "timezone": values.get("Timezone", ""),
                "ntp_enabled": values.get("NTP") == "yes" if values else None,
                "synchronized": values.get("NTPSynchronized") == "yes" if values else None,
                "local_time": values.get("TimeUSec", ""),
                "rtc_in_local_tz": values.get("LocalRTC") == "yes" if values else None,
                "daemon": next(
                    (
                        name
                        for name, state in zip(
                            ("systemd-timesyncd", "chrony"), daemons, strict=False
                        )
                        if state == "active"
                    ),
                    "",
                ),
            },
            "journal": {
                "bytes": parse_journal_usage(usage.stdout + usage.stderr),
                "boots": len(boot.stdout.splitlines()) if boot.returncode == 0 else None,
            },
            "kernel": platform.release(),
            "hostname": self._hostname(),
            "actions": sorted(POWER_ACTIONS),
            "read_at": self._wall(),
        }

    def act(self, action, typed) -> dict:
        """Reboot or shut down after the operator typed the action's name."""
        if action not in POWER_ACTIONS:
            raise ValidationError("Choose reboot or shutdown.")
        if not isinstance(typed, str) or typed.strip().lower() != action:
            raise ValidationError(f'Type "{action}" to confirm.')
        if not self._lock.acquire(blocking=False):
            raise CommandError("A power action is already in progress.")
        try:
            result = self._run(["systemctl", POWER_ACTIONS[action]], timeout=30)
        finally:
            self._lock.release()
        if result.returncode != 0:
            raise CommandError(failure_text(result, f"systemctl {POWER_ACTIONS[action]}"))
        verb = "rebooting" if action == "reboot" else "shutting down"
        return {"ok": True, "message": f"The Pi is {verb}."}
