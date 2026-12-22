"""The Alta link tab: the direct Ethernet cable to the Libre Alta (eth0, 10.73.56.0/30)
and the controller heartbeat that runs over it, as the backend reports it.

Pings run in a background thread and are cached; a page load never waits for them.
They are bound to eth0 (`ping -I eth0`), so a missing cable cannot hide behind
another route to the Alta.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time

from .backend import section
from .errors import CommandError
from .files import read_text

INTERFACE = "eth0"
PEER = "10.73.56.2"
PING_EVERY_S = 10.0
_LOSS = re.compile(r"(\d+) packets transmitted, (\d+) (?:packets )?received")
_RTT = re.compile(r"= ([\d.]+)/([\d.]+)/([\d.]+)/")


def parse_ping(result) -> dict:
    """`ping` output -> {ok, sent, received, loss_pct, rtt_min_ms, rtt_ms, rtt_max_ms, error}."""
    loss = _LOSS.search(result.stdout)
    rtt = _RTT.search(result.stdout)
    if not loss:
        text = (result.stderr or result.stdout).strip().splitlines()
        return {
            "ok": False,
            "sent": None,
            "received": None,
            "loss_pct": None,
            "rtt_min_ms": None,
            "rtt_ms": None,
            "rtt_max_ms": None,
            "error": text[-1] if text else "ping failed",
        }
    sent, received = int(loss.group(1)), int(loss.group(2))
    return {
        "ok": received > 0,
        "sent": sent,
        "received": received,
        "loss_pct": round(100 * (sent - received) / sent) if sent else None,
        "rtt_min_ms": float(rtt.group(1)) if rtt else None,
        "rtt_ms": float(rtt.group(2)) if rtt else None,
        "rtt_max_ms": float(rtt.group(3)) if rtt else None,
        "error": "" if received else "no reply",
    }


def _trim_controllers(data) -> dict | None:
    """The parts of /api/v2/controllers this tab shows."""
    if not isinstance(data, dict):
        return None
    keep = ("authority", "estop_latched", "simulated", "local", "peer", "heartbeat", "failover")
    trimmed = {key: data.get(key) for key in keep}
    failover = trimmed.get("failover")
    if isinstance(failover, dict):
        trimmed["failover"] = {k: v for k, v in failover.items() if k != "documented_response"}
    return trimmed


class AltaLink:
    def __init__(
        self,
        runner,
        backend,
        *,
        sys_root: str = "/sys",
        interface: str = INTERFACE,
        peer: str = PEER,
        wall=time.time,
        monotonic=time.monotonic,
        start_thread=True,
    ):
        self._run = runner
        self._backend = backend
        self._sys = sys_root
        self.interface = interface
        self.peer = peer
        self._wall = wall
        self._monotonic = monotonic
        self._start_thread = start_thread
        self._lock = threading.Lock()
        self._ping: dict | None = None
        self._measured_at = -PING_EVERY_S
        self._busy = False

    def _base(self) -> str:
        return os.path.join(self._sys, "class/net", self.interface)

    def carrier(self) -> dict:
        """Whether eth0 exists, is up, and sees the cable."""
        base = self._base()
        if not os.path.isdir(base):
            return {"present": False, "carrier": None, "operstate": "", "speed_mbps": None}
        carrier = read_text(os.path.join(base, "carrier")).strip()
        speed = read_text(os.path.join(base, "speed")).strip()
        return {
            "present": True,
            "carrier": carrier == "1" if carrier in ("0", "1") else None,
            "operstate": read_text(os.path.join(base, "operstate")).strip(),
            "speed_mbps": int(speed) if speed.isdigit() else None,
        }

    def measure(self) -> dict:
        argv = [
            "ping",
            "-n",
            "-q",
            "-c",
            "5",
            "-i",
            "0.2",
            "-W",
            "1",
            "-I",
            self.interface,
            self.peer,
        ]
        return {**parse_ping(self._run(argv, timeout=8)), "measured_at": self._wall()}

    def _refresh(self) -> None:
        try:
            result = self.measure()
        except Exception as exc:  # the tab shows the failure; the panel goes on
            result = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "measured_at": self._wall(),
            }
        with self._lock:
            self._ping = result
            self._measured_at = self._monotonic()
            self._busy = False

    def ping(self) -> dict:
        """The cached result; a refresh starts in the background when it is due."""
        with self._lock:
            due = self._monotonic() - self._measured_at >= PING_EVERY_S
            start = due and not self._busy
            if start:
                self._busy = True
        if start:
            if self._start_thread:
                threading.Thread(target=self._refresh, name="alta-ping", daemon=True).start()
            else:
                self._refresh()
        with self._lock:
            result, busy = self._ping, self._busy
        if result is None:
            return {"measuring": True}
        return {**result, "measuring": busy}

    def addresses(self) -> list[str]:
        result = self._run(["ip", "-j", "-4", "addr", "show", "dev", self.interface], timeout=10)
        try:
            entries = json.loads(result.stdout) if result.returncode == 0 else []
        except ValueError:
            entries = []
        return [
            f"{a['local']}/{a.get('prefixlen', '')}"
            for entry in entries
            if isinstance(entry, dict)
            for a in entry.get("addr_info") or []
            if isinstance(a, dict) and "local" in a
        ]

    def state(self) -> dict:
        wall = self._wall()
        reply = self._backend.get("/api/v2/controllers")
        return {
            "interface": self.interface,
            "peer": self.peer,
            **self.carrier(),
            "addresses": self.addresses(),
            "ping": self.ping(),
            "controllers": section(
                reply, wall, data=_trim_controllers(reply.data) if reply.ok else None
            ),
            "read_at": wall,
        }

    def summary(self) -> dict:
        wall = self._wall()
        reply = self._backend.get("/api/v2/controllers")
        data = reply.data if reply.ok and isinstance(reply.data, dict) else {}
        return {
            **self.carrier(),
            "ping": self.ping(),
            "controllers": section(
                reply,
                wall,
                peer=(data.get("peer") or {}).get("status"),
                failover=(data.get("failover") or {}).get("state"),
            ),
        }

    def rearm(self) -> dict:
        reply = self._backend.post("/api/v2/controllers/rearm", {"operator_confirmed": True})
        if not reply.ok:
            raise CommandError(reply.error)
        failover = (reply.data or {}).get("failover") if isinstance(reply.data, dict) else None
        state = (failover or {}).get("state", "unknown")
        return {"ok": True, "message": f"Re-arm accepted; the failover state is {state}."}
