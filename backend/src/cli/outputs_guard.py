"""The outputs guard: ends a backend that hangs with an output off its safe state, and writes the
safe outputs at once.

Owner ruling R25 gives 0.7 s to notice a fault and 1.2 s to the safe state, the levers' travel of
up to 0.5 s included (R26). So the safe pulses must be written 0.7 s after the fault. systemd's own
watchdog cannot do that: it may fire 0.25 s late, and the program it then starts has to load first.
This process waits with everything loaded.

The backend (:class:`GuardLink`) connects over a local socket before it drives anything and sends
the outputs it is going to drive, their safe values (``safe_outputs.outputs_of``) and the limit
(``outputs_guard_timeout_ms`` in ``config/limits.yaml``). Then its event loop sends a beat every
``service_manager.BEAT_S``, which says whether an output is or may be off its safe state. That
arms the guard. When the beats then stop for the limit, or the connection ends, the guard kills the
backend (it holds the relay pins, and a thread of it might still write a pulse) and writes the safe
outputs. A backend that ends on purpose parks its outputs and says goodbye: nothing is armed then.

Every beat is answered. A guard that ended closes the connection; one that hangs keeps it open but
answers nothing, and either way the backend knows (:meth:`GuardLink.refusal`): it stops the mower
itself and refuses to authorise until a guard answers again.

The writes happen in a child process: a hung bus never holds the guard, and the pins are free
again when the child ends. The guard itself opens neither the bus nor a pin.

``systemd/lawnberry-outputs-guard.service`` runs it. The backend's unit has its own watchdog and
``safe_outputs.py`` behind this, for when both processes fail at once.
"""

from __future__ import annotations

import ctypes
import json
import os
import select
import signal
import socket
import struct
import sys
import time
from typing import Any

#: How long the killed backend may take to be gone before the outputs are written all the same.
#: They are written again once it is gone, so that the last pulse on the chip is the safe one.
DEATH_S = 0.1
#: ... and how long that second write waits for it.
GONE_S = 10.0
#: The guard tells systemd that it is alive this often (WatchdogSec of its unit).
ALIVE_S = 1.0

_libc = ctypes.CDLL(None, use_errno=True)

SOCKET_ENV = "LAWNBERRY_OUTPUTS_GUARD"
DEFAULT_SOCKET = "/run/lawnberry-outputs-guard/socket"
IN_USE, IDLE, GOODBYE, ANSWER = b"1", b"0", b"goodbye", b"."


def socket_path() -> str:
    return os.environ.get(SOCKET_ENV) or DEFAULT_SOCKET


# ---- the backend's end --------------------------------------------------------------------------


class GuardLink:
    """The backend's connection to the guard. Nothing here waits or raises: it runs on the loop."""

    def __init__(self, outputs: dict[str, Any], limit_s: float) -> None:
        self._record = json.dumps({"outputs": outputs, "limit_s": limit_s}).encode()
        self._limit_s = limit_s
        self._path = socket_path()
        self._sock: socket.socket | None = None
        self._unanswered_since: float | None = None
        self._heard = False
        self._why = "not connected yet"

    def beat(self, in_use: bool) -> None:
        """Send one beat, connecting first if need be."""
        try:
            if self._sock is None:
                self._connect()
            self._take_answers()
            if self._sock is not None:
                self._send(IN_USE if in_use else IDLE)
        except OSError as exc:
            self._drop(exc)

    def refusal(self) -> str | None:
        """Why the guard would not stop this process if it hung now; None when it would."""
        try:
            self._take_answers()
        except OSError as exc:
            self._drop(exc)
        since = self._unanswered_since
        if self._sock is None:
            return f"the outputs guard is not running ({self._why})"
        if not self._heard or (since is not None and time.monotonic() - since > self._limit_s):
            return "the outputs guard does not answer"
        return None

    def goodbye(self) -> None:
        """This process ends on purpose and its outputs are parked."""
        try:
            if self._sock is not None:
                self._send(GOODBYE)
        except OSError:
            pass
        self._drop(OSError("this backend is stopping"))

    def _connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_NONBLOCK)
        try:
            sock.connect(self._path)
        except OSError:
            sock.close()
            raise
        self._sock = sock
        self._send(self._record)

    def _send(self, message: bytes) -> None:
        assert self._sock is not None
        if self._unanswered_since is None:
            self._unanswered_since = time.monotonic()
        try:
            self._sock.send(message)
        except BlockingIOError:  # it reads nothing any more: the missing answer tells
            pass

    def _take_answers(self) -> None:
        while self._sock is not None:
            try:
                if not self._sock.recv(16):
                    raise ConnectionResetError("it ended")
            except BlockingIOError:
                return
            self._heard, self._unanswered_since = True, None

    def _drop(self, why: OSError) -> None:
        if self._sock is not None:
            self._sock.close()
        self._sock, self._heard, self._unanswered_since = None, False, None
        self._why = why.strerror or str(why)


# ---- the guard ----------------------------------------------------------------------------------


#: The same numbers on every architecture. Python offers these calls only when it was built on a
#: new enough system, and the one in the virtual environment here was not.
_PIDFD_SEND_SIGNAL, _PIDFD_OPEN = 424, 434


def _syscall(number: int, *args: int) -> int:
    result = _libc.syscall(ctypes.c_long(number), *(ctypes.c_long(arg) for arg in args))
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


class _Backend:
    """One connected backend."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        size = struct.calcsize("3i")
        credentials = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, size)
        self.pid, self.uid, _gid = struct.unpack("3i", credentials)
        self.pidfd = _syscall(_PIDFD_OPEN, self.pid, 0)
        self.outputs: dict[str, Any] | None = None
        self.limit_s = 0.0
        self.in_use = False
        self.heard_at = time.monotonic()

    @property
    def armed(self) -> bool:
        return self.in_use and self.outputs is not None

    def read(self) -> bool:
        """Take what it sent and answer it; False when it is gone."""
        heard = False
        while True:
            try:
                message = self.sock.recv(65536)
            except BlockingIOError:
                break
            except ConnectionResetError:
                continue  # it closed without reading our last answer; its goodbye comes next
            except OSError:
                return False
            if not message:
                return False
            if message in (IN_USE, IDLE, GOODBYE):
                self.in_use = message == IN_USE
            else:
                record = json.loads(message)
                self.outputs, self.limit_s = record["outputs"], float(record["limit_s"])
            heard = True
        if heard:
            self.heard_at = time.monotonic()
            try:
                self.sock.send(ANSWER)
            except OSError:
                pass  # full (it reads nothing) or gone: its next beat, or the missing one, tells
        return True

    def kill(self) -> None:
        try:
            _syscall(_PIDFD_SEND_SIGNAL, self.pidfd, signal.SIGKILL, 0, 0)
        except ProcessLookupError:
            pass

    def gone_within(self, seconds: float) -> bool:
        """Whether the process has ended (every thread of it: none can write any more)."""
        return bool(select.select([self.pidfd], [], [], seconds)[0])

    def close(self) -> None:
        self.sock.close()
        os.close(self.pidfd)


class Guard:
    def __init__(self, path: str) -> None:
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_NONBLOCK)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        self.listener.bind(path)
        os.chmod(path, 0o600)
        self.listener.listen(4)
        self.backends: dict[int, _Backend] = {}

    def wait(self) -> None:
        """One turn: hear what was sent, then see who is silent. The order matters: beats that
        came while this process was held up count."""
        now = time.monotonic()
        waits = [b.heard_at + b.limit_s - now for b in self.backends.values() if b.armed]
        timeout = max(0.0, min([ALIVE_S, *waits]))
        readable, _, _ = select.select([self.listener, *self.backends], [], [], timeout)
        for fd in readable:
            if fd is self.listener:
                self._accept()
                continue
            backend = self.backends[fd]
            try:
                there = backend.read()
            except (ValueError, KeyError, TypeError) as exc:  # never answered: it sees no guard
                print(f"outputs guard: unreadable message from {backend.pid}: {exc!r}")
                there = False
            if not there:
                self._gone(backend, "its connection ended with an output in use")
        now = time.monotonic()
        for backend in list(self.backends.values()):
            if backend.armed and now - backend.heard_at >= backend.limit_s:
                silent = (now - backend.heard_at) * 1000
                self._gone(backend, f"its event loop sent nothing for {silent:.0f} ms")

    def _accept(self) -> None:
        sock, _ = self.listener.accept()
        sock.setblocking(False)
        try:
            backend = _Backend(sock)
        except OSError:  # ended meanwhile
            sock.close()
            return
        if backend.uid not in (os.getuid(), 0):
            backend.close()
            return
        self.backends[sock.fileno()] = backend

    def _gone(self, backend: _Backend, why: str) -> None:
        del self.backends[backend.sock.fileno()]
        if backend.armed:
            backend.kill()
            if os.fork() == 0:
                try:
                    write_safe(backend, why)
                    sys.stdout.flush()
                finally:
                    os._exit(0)
        backend.close()


def write_safe(backend: _Backend, why: str) -> None:
    """The safe outputs of a backend that was just killed, the last write being the safe one."""
    from .safe_outputs import make_safe

    assert backend.outputs is not None
    started = time.monotonic()
    gone = backend.gone_within(DEATH_S)
    done, failed = make_safe(backend.outputs)
    took = (time.monotonic() - started) * 1000
    if not gone:  # a transfer of it was still under way and may have landed after ours
        gone = backend.gone_within(GONE_S)
        done, failed = make_safe(backend.outputs)
    said = [
        f"backend {backend.pid} killed, {why}",
        f"{', '.join(done) or 'nothing'} in {took:.0f} ms",
    ]
    if failed:
        said.append(f"NOT CONFIRMED: {'; '.join(failed)}")
    if not gone:
        said.append("the backend still has not ended")
    print("outputs guard: " + "; ".join(said))


def _stay_in_memory() -> None:
    """Never wait for the swap file on the SD card (LimitMEMLOCK of the unit allows it)."""
    everything = 1 | 2  # MCL_CURRENT | MCL_FUTURE
    if _libc.mlockall(everything) != 0:
        print(f"outputs guard: memory not locked: {os.strerror(ctypes.get_errno())}")


def main() -> int:
    # Loaded now, so that nothing has to be read from the disk when it counts. lgpio is not: it
    # starts a thread, and the child would be a copy of a process with threads.
    import smbus2  # noqa: F401

    from ..core.service_manager import notify
    from ..drivers.actuators import tractor_actuators  # noqa: F401
    from . import safe_outputs  # noqa: F401

    signal.signal(signal.SIGCHLD, signal.SIG_IGN)  # the children are nobody's to wait for
    _stay_in_memory()
    guard = Guard(socket_path())
    notify("READY=1")
    while True:
        notify("WATCHDOG=1")
        guard.wait()


if __name__ == "__main__":
    sys.exit(main())
