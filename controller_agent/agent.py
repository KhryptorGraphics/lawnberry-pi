"""The backup controller's heartbeat daemon: socket, timing, status file, re-arm, logging.

OBSERVE-ONLY. On a latched fault the agent records and logs what the design
says it would do (``outputs.fault_response``) and commands nothing.

One thread, one UDP socket. Intervals use the monotonic clock; the wall clock
appears only as a label in the status file and the log.

The fault latch is kept in ``LATCH_FILE`` in the state directory (``state_dir``,
which outlives a restart and a reboot; the status directory does not), written
atomically on every latch edge (set or cleared), with the Pi's rules: the
in-memory latch comes first and a write error is logged and never prevents it;
no file means clear; an unreadable or malformed file means come up LATCHED.
"""

from __future__ import annotations

import json
import os
import secrets
import select
import socket
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from . import outputs
from .config import AgentConfig
from .protocol import (
    PROTOCOL_VERSION,
    PeerStatus,
    PeerSupervisor,
    Role,
    State,
    pack,
    unpack,
)

STATUS_FILE = "status.json"
REARM_REQUEST_FILE = "rearm-request.json"
REARM_RESULT_FILE = "rearm-result.json"
LATCH_FILE = "fault-latch.json"  # {"active": bool, "reason": str | null}
UNREADABLE_LATCH_REASON = "persisted latch unreadable"  # the same words as the Pi

BIND_RETRY_FIRST_MS = 1000  # doubles after every failed bind
BIND_RETRY_MAX_MS = 5000
SEND_FAILURES_BEFORE_REBIND = 5  # consecutive; the socket is then reopened
STATUS_REWRITE_MS = 1000  # the status file is also rewritten on every change
LOG_REPEAT_MS = 10_000  # a repeating event is logged at most this often
_MAX_DATAGRAMS_PER_WAKE = 64


def monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json_atomic(path: str, payload: dict[str, Any]) -> None:
    """Write ``payload`` so a reader sees the old file or the new one, never a partial one."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


class Agent:
    """Heartbeat exchange, peer classification and failover state for the backup role."""

    def __init__(
        self,
        cfg: AgentConfig,
        key: bytes,
        *,
        clock_ms: Callable[[], int] = monotonic_ms,
        boot_id: int | None = None,
        log_stream: Any = None,
    ) -> None:
        self.cfg = cfg
        self._key = key
        self._clock_ms = clock_ms
        self._log_stream = log_stream if log_stream is not None else sys.stderr
        now = clock_ms()
        self.started_ms = now
        self.sup = PeerSupervisor(
            Role.BACKUP,
            boot_id if boot_id else (secrets.randbits(32) or 1),  # 0 means "no peer seen"
            now,
            cfg.period_ms,
            cfg.lost_after_missed,
            cfg.late_after_missed,
        )
        self.sock: socket.socket | None = None
        self.error: str | None = None
        self.send_errors = 0
        self.would_do: list[dict[str, Any]] = []
        self.last_rearm: dict[str, Any] | None = None
        self._send_failures = 0
        self._bind_delay_ms = BIND_RETRY_FIRST_MS
        self._next_bind_ms = now
        self._seen_state = self.sup.state  # before the restore, so a restored latch is an edge
        self._seen_peer = self.sup.peer_status(now)
        self._status_due_ms = now
        self._log_last: dict[str, int] = {}
        self._log_suppressed: dict[str, int] = {}
        self._latch_path = os.path.join(cfg.state_dir, LATCH_FILE)
        self._latch_saved = self._restore_latch(now)

    # -- persisted fault latch -------------------------------------------------------
    def _restore_latch(self, now: int) -> tuple[bool, str | None] | None:
        """Come up latched if the previous run ended latched. Returns what the file holds.

        Fails SAFE: no file means clear; a file that cannot be read or is not a
        well-formed ``{"active": bool}`` means latched, and None so it is rewritten.
        """
        try:
            with open(self._latch_path, encoding="utf-8") as fh:
                saved = json.load(fh)
            active = saved["active"]
            if not isinstance(active, bool):
                raise ValueError(f"non-boolean 'active': {active!r}")
            reason = saved.get("reason")
        except FileNotFoundError:
            return (False, None)
        except Exception as exc:  # OSError, bad JSON, wrong shape: all fail safe
            self.sup.latch(UNREADABLE_LATCH_REASON, now)
            self.log("latch_unreadable", path=self._latch_path, error=repr(exc))
            return None
        if active:
            self.sup.latch(reason if isinstance(reason, str) and reason else "unknown", now)
            self.log("latch_restored", reason=self.sup.fault_reason)
        return (active, self.sup.fault_reason)

    def _save_latch(self) -> None:
        """Write the latch on an edge (set or cleared). Never raises; errors are logged."""
        view = (self.sup.state is State.FAULT_LATCHED, self.sup.fault_reason)
        if view == self._latch_saved:
            return
        self._latch_saved = view
        try:
            write_json_atomic(self._latch_path, {"active": view[0], "reason": view[1]})
        except Exception as exc:
            self.log("latch_write_failed", path=self._latch_path, error=repr(exc))

    # -- logging ---------------------------------------------------------------------
    def log(self, event: str, *, repeating: bool = False, **fields: Any) -> None:
        """One JSON log line. ``repeating`` events are limited to one per LOG_REPEAT_MS."""
        if repeating:
            now = self._clock_ms()
            last = self._log_last.get(event)
            if last is not None and now - last < LOG_REPEAT_MS:
                self._log_suppressed[event] = self._log_suppressed.get(event, 0) + 1
                return
            self._log_last[event] = now
            suppressed = self._log_suppressed.pop(event, 0)
            if suppressed:
                fields["suppressed_since_last"] = suppressed
        line = {"ts": _utc_now(), "event": event, "authority": outputs.AUTHORITY, **fields}
        try:
            print(json.dumps(line), file=self._log_stream, flush=True)
        except (OSError, ValueError):
            pass  # a closed or full log pipe must not stop the heartbeat

    # -- socket ----------------------------------------------------------------------
    def open_socket(self) -> socket.socket:
        """A non-blocking UDP socket bound to the local link address.

        No SO_REUSEADDR: a second agent on the same address and port must fail to bind.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind((self.cfg.local_address, self.cfg.port))
            sock.setblocking(False)
        except OSError:
            sock.close()
            raise
        return sock

    def _try_bind(self, now: int) -> None:
        try:
            self.sock = self.open_socket()
        except OSError as exc:
            self.error = f"cannot bind {self.cfg.local_address}:{self.cfg.port}: {exc}"
            self._next_bind_ms = now + self._bind_delay_ms
            self.log("bind_failed", repeating=True, error=self.error, retry_ms=self._bind_delay_ms)
            self._bind_delay_ms = min(self._bind_delay_ms * 2, BIND_RETRY_MAX_MS)
            return
        self.error = None
        self._send_failures = 0
        self._bind_delay_ms = BIND_RETRY_FIRST_MS
        self.log(
            "socket_bound",
            local=f"{self.cfg.local_address}:{self.cfg.port}",
            peer=f"{self.cfg.peer_address}:{self.cfg.port}",
            transport=self.cfg.transport,
        )

    def _drop_socket(self, now: int, why: str) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        self.error = why
        self._next_bind_ms = now + self._bind_delay_ms
        self.log("socket_reopen", repeating=True, error=why)

    def _receive_ready(self) -> None:
        """Drain the datagrams that are waiting (bounded, so a flood cannot starve the cycle)."""
        for _ in range(_MAX_DATAGRAMS_PER_WAKE):
            if self.sock is None:
                return
            try:
                data, addr = self.sock.recvfrom(2048)
            except (BlockingIOError, InterruptedError):
                return
            except OSError as exc:
                self._drop_socket(self._clock_ms(), f"receive failed: {exc}")
                return
            self.handle_datagram(data, addr[0], self._clock_ms())

    def handle_datagram(self, data: bytes, source_ip: str, now: int) -> bool:
        """Feed one received datagram to the supervisor. False if it was rejected."""
        message = unpack(data, self._key) if source_ip == self.cfg.peer_address else None
        if message is None:
            self.sup.reject()
            self.log("datagram_rejected", repeating=True, source=source_ip, length=len(data))
            return False
        accepted = self.sup.receive(message, now)
        if not accepted:
            self.log("heartbeat_rejected", repeating=True, sequence=message.sequence)
        self._note_changes(now)
        return accepted

    # -- one heartbeat cycle ---------------------------------------------------------
    def cycle(self, now: int) -> None:
        """Supervise the peer, answer a re-arm request, send one heartbeat, publish status."""
        if self.sock is None and now >= self._next_bind_ms:
            self._try_bind(now)
        self.sup.tick(now)
        self._answer_rearm(now)
        if self.sock is not None:
            packet = pack(self.sup.next_heartbeat(now), self._key)
            try:
                self.sock.sendto(packet, (self.cfg.peer_address, self.cfg.port))
                self._send_failures = 0
                self.error = None
            except OSError as exc:
                self.send_errors += 1
                self._send_failures += 1
                self.error = f"send failed: {exc}"
                self.log("send_failed", repeating=True, error=self.error)
                if self._send_failures >= SEND_FAILURES_BEFORE_REBIND:
                    self._drop_socket(now, f"{self.error}; reopening the socket")
        self._note_changes(now)
        if now >= self._status_due_ms:
            self.write_status(now)

    def _note_changes(self, now: int) -> None:
        """Log state and peer-status edges; on a new latch, record the would-be response."""
        changed = False
        state = self.sup.state
        if state is not self._seen_state:
            changed = True
            self.log(
                "failover_state",
                state=state.value,
                previous=self._seen_state.value,
                reason=self.sup.fault_reason,
            )
            self._seen_state = state
            self._save_latch()
            if state is State.FAULT_LATCHED:
                self.would_do = outputs.fault_response(self.sup.fault_reason or "unknown")
                for action in self.would_do:
                    self.log("would_do", **action)
            else:
                self.would_do = []
        peer = self.sup.peer_status(now)
        if peer is not self._seen_peer:
            changed = True
            self.log(
                "peer_status",
                # ok <-> late can flap on a marginal link; an edge into or out of lost never hides
                repeating=PeerStatus.LOST not in (peer, self._seen_peer),
                status=peer.value,
                previous=self._seen_peer.value,
                age_ms=self.sup.age_ms(now),
            )
            self._seen_peer = peer
        if changed:
            self.write_status(now)

    # -- re-arm ----------------------------------------------------------------------
    def _answer_rearm(self, now: int) -> None:
        """Decide a re-arm request left by ``--rearm`` and publish the verdict."""
        path = os.path.join(self.cfg.status_dir, REARM_REQUEST_FILE)
        try:
            with open(path, encoding="utf-8") as fh:
                request = json.load(fh)
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            request = None
        try:
            os.unlink(path)
        except OSError as exc:
            self.log("rearm_request_stuck", repeating=True, error=str(exc))
            return
        if not isinstance(request, dict):
            request = {}
        outcome, message = self.rearm(now, operator_confirmed=request.get("operator_confirmed"))
        self.last_rearm = {
            "nonce": str(request.get("nonce", ""))[:64],
            "outcome": outcome,
            "message": message,
            "at": _utc_now(),
        }
        self.log("rearm", outcome=outcome, message=message)
        try:
            write_json_atomic(os.path.join(self.cfg.status_dir, REARM_RESULT_FILE), self.last_rearm)
        except OSError as exc:
            self.log("status_write_failed", repeating=True, error=str(exc))
        self._note_changes(now)
        self.write_status(now)

    def rearm(self, now: int, *, operator_confirmed: Any) -> tuple[str, str]:
        """Deliberate human re-arm. Returns (rearmed | not_latched | refused, plain message)."""
        sup = self.sup
        if operator_confirmed is not True:
            return "refused", "the request does not carry an operator confirmation"
        if sup.state is not State.FAULT_LATCHED:
            return "not_latched", f"nothing is latched (state {sup.state.value})"
        if sup.peer_status(now) is PeerStatus.LOST:
            age = sup.age_ms(now)
            seen = "never heard" if age is None else f"last heartbeat {age} ms ago"
            return "refused", f"the peer is still lost ({seen}, lost at {sup.lost_after_ms} ms)"
        if not sup.rearm(operator_confirmed=True, now_ms=now):
            return "refused", "the peer does not hear this controller yet"
        return (
            "rearmed",
            "fault latch cleared; state peer_validated (nothing on the machine changed)",
        )

    # -- status ----------------------------------------------------------------------
    def status(self, now: int, *, running: bool = True) -> dict[str, Any]:
        """The status document: every heartbeat field plus the local supervision state."""
        sup, peer, cfg = self.sup, self.sup.peer, self.cfg
        age = sup.age_ms(now)
        latched = sup.state is State.FAULT_LATCHED
        return {
            "schema": 1,
            "running": running,
            "authority": outputs.AUTHORITY,
            "written_at": _utc_now(),
            "written_unix": time.time(),
            "pid": os.getpid(),
            "local": {
                "role": sup.role.value,
                "name": cfg.local_name,
                "boot_id": f"{sup.boot_id:08x}",
                "uptime_s": round((now - self.started_ms) / 1000, 1),
            },
            "failover": {
                "state": sup.state.value,
                "since_age_s": round(max(0, now - sup.state_since_ms) / 1000, 1),
                "reason": sup.fault_reason,
                "rearm_required": latched,
                "action_taken": "none",
                "would_do": self.would_do,
            },
            "peer": {
                "role": sup.peer_role.value,
                "name": cfg.peer_name,
                "status": sup.peer_status(now).value,
                "last_seen_age_ms": age,
                "missed_heartbeats": None if age is None else age // sup.period_ms,
                "received": peer.received,
                "rejected": peer.rejected,
                "sequence": peer.last_sequence if peer.received else None,
                "boot_id": None if peer.boot_id is None else f"{peer.boot_id:08x}",
                "reported_state": peer.reported_state.value if peer.reported_state else None,
                "reported_fault_bits": peer.reported_fault_bits,
                "hears_us": peer.hears_us if peer.received else None,
            },
            "heartbeat": {
                "state": "running" if self.sock is not None and not self.error else "error",
                "error": self.error,
                "transport": cfg.transport,
                "designed_transport": cfg.transport in ("ethernet", "halow"),
                "local_address": cfg.local_address,
                "peer_address": cfg.peer_address,
                "port": cfg.port,
                "protocol_version": PROTOCOL_VERSION,
                "period_ms": sup.period_ms,
                "late_after_ms": sup.late_after_ms,
                "lost_after_ms": sup.lost_after_ms,
                "sent": sup.sequence,
                "send_errors": self.send_errors,
                "fault_bits_sent": 0,
            },
            "last_rearm": self.last_rearm,
        }

    def write_status(self, now: int, *, running: bool = True) -> None:
        self._status_due_ms = now + STATUS_REWRITE_MS
        try:
            write_json_atomic(
                os.path.join(self.cfg.status_dir, STATUS_FILE), self.status(now, running=running)
            )
        except OSError as exc:
            self.log("status_write_failed", repeating=True, error=str(exc))

    # -- main loop -------------------------------------------------------------------
    def _wake_ms(self, now: int, next_cycle: int) -> int:
        """When to wake next: at the next cycle, or the moment the peer would be lost.

        Looking at the peer only once per cycle adds up to a whole period to the detection,
        which then exceeds the 0.7 s of owner ruling R25.
        """
        last = self.sup.peer.last_rx_ms
        if last is None or last + self.sup.lost_after_ms <= now:
            return next_cycle
        return min(next_cycle, last + self.sup.lost_after_ms)

    def run(self, stop: threading.Event) -> None:
        """Run until ``stop`` is set. Sleeps between cycles; never spins."""
        cfg = self.cfg
        self.log(
            "agent_started",
            role="backup",
            boot_id=f"{self.sup.boot_id:08x}",
            transport=cfg.transport,
            period_ms=cfg.period_ms,
            lost_after_ms=self.sup.lost_after_ms,
        )
        if cfg.transport == "wifi-bench":
            self.log("bench_transport", detail="WiFi is a bench test, not the designed link")
        next_cycle = self._clock_ms()
        try:
            while not stop.is_set():
                # First of all: after a stall, a heartbeat that is waiting must not count as lost.
                self._receive_ready()
                now = self._clock_ms()
                if now >= next_cycle:
                    self.cycle(now)
                    next_cycle += cfg.period_ms
                    if next_cycle <= now:  # the process was stalled: do not send a burst
                        next_cycle = now + cfg.period_ms
                else:
                    self.sup.tick(now)
                    self._note_changes(now)
                wait_s = max(1, self._wake_ms(now, next_cycle) - self._clock_ms()) / 1000
                if self.sock is None:
                    stop.wait(wait_s)
                    continue
                try:
                    select.select([self.sock], [], [], wait_s)
                except (OSError, ValueError) as exc:
                    self._drop_socket(self._clock_ms(), f"socket failed: {exc}")
        finally:
            if self.sock is not None:
                self.sock.close()
                self.sock = None
            self.write_status(self._clock_ms(), running=False)
            self.log("agent_stopped")
