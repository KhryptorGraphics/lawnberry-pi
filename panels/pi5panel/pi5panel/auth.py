"""Admin password storage, the first-run setup code, in-memory sessions and login throttling."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
from collections.abc import Callable

AUTH_FILE = "auth.json"
SETUP_CODE_FILE = "setup-code"
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 1024
SESSION_IDLE_SECONDS = 12 * 3600
# No 0/O or 1/I/l: the code is read off a terminal and typed into a phone.
SETUP_CODE_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
SETUP_CODE_LENGTH = 10

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _HASH_BYTES, _SALT_BYTES = 1 << 14, 8, 1, 32, 16


def _derive(password: str, salt: bytes, n: int, r: int, p: int, size: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8", "surrogatepass"), salt=salt, n=n, r=r, p=p, dklen=size
    )


def _write_private(directory: str, path: str, text: str) -> None:
    """Replace `path` with a root-only (0600) file, durably."""
    os.makedirs(directory, mode=0o700, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=".pi5panel-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    handle_dir = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(handle_dir)
    finally:
        os.close(handle_dir)


class PasswordStore:
    """The salted scrypt hash of the admin password in STATE_DIR/auth.json."""

    def __init__(self, state_dir: str):
        self.state_dir = state_dir
        self.path = os.path.join(state_dir, AUTH_FILE)

    def exists(self) -> bool:
        return os.path.exists(self.path)

    def generation(self) -> tuple[int, int] | None:
        """Identifies the current password file; changes whenever the
        password is set again. None when there is no password file."""
        try:
            info = os.stat(self.path)
        except OSError:
            return None
        return (info.st_ino, info.st_mtime_ns)

    @staticmethod
    def check_length(password: str) -> None:
        if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
            raise ValueError(
                f"the password must be {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_LENGTH} "
                "characters long"
            )

    def set(self, password: str) -> None:
        self.check_length(password)
        salt = secrets.token_bytes(_SALT_BYTES)
        record = {
            "algorithm": "scrypt",
            "n": _SCRYPT_N,
            "r": _SCRYPT_R,
            "p": _SCRYPT_P,
            "salt": salt.hex(),
            "hash": _derive(password, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _HASH_BYTES).hex(),
        }
        _write_private(self.state_dir, self.path, json.dumps(record) + "\n")

    def load(self) -> dict:
        """Read the stored record; OSError if unreadable, ValueError if malformed."""
        with open(self.path, encoding="utf-8") as handle:
            record = json.load(handle)
        try:
            if record["algorithm"] != "scrypt":
                raise ValueError("unsupported algorithm")
            loaded = {
                "n": int(record["n"]),
                "r": int(record["r"]),
                "p": int(record["p"]),
                "salt": bytes.fromhex(record["salt"]),
                "hash": bytes.fromhex(record["hash"]),
            }
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed {AUTH_FILE}") from exc
        if not loaded["salt"] or not loaded["hash"]:
            raise ValueError(f"malformed {AUTH_FILE}")
        return loaded

    def verify(self, password: str) -> bool:
        try:
            record = self.load()
            candidate = _derive(
                password, record["salt"], record["n"], record["r"], record["p"], len(record["hash"])
            )
        except (OSError, ValueError):
            return False
        return hmac.compare_digest(candidate, record["hash"])


class SetupCode:
    """The one-time code that lets the first-run page set the admin password.

    It exists only while there is no password. It is written to STATE_DIR/setup-code
    (root, 0600) and never shown by the panel, so only someone who can read that file
    on the Pi (`sudo cat /etc/pi5panel/setup-code`) can claim a fresh install."""

    def __init__(self, state_dir: str):
        self.state_dir = state_dir
        self.path = os.path.join(state_dir, SETUP_CODE_FILE)
        self._lock = threading.Lock()

    def ensure(self) -> None:
        """Create the code if there is none yet (an existing one is kept across restarts)."""
        with self._lock:
            if os.path.exists(self.path):
                return
            code = "".join(secrets.choice(SETUP_CODE_ALPHABET) for _ in range(SETUP_CODE_LENGTH))
            _write_private(self.state_dir, self.path, code + "\n")

    def verify(self, code: str) -> bool:
        try:
            with open(self.path, encoding="utf-8") as handle:
                stored = handle.read().strip()
        except OSError:
            return False
        given = "".join(code.split()).upper()
        return bool(stored) and hmac.compare_digest(given.encode(), stored.encode())

    def discard(self) -> None:
        with self._lock:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass


class SessionTable:
    """Random session tokens with an idle timeout. Only token digests are kept."""

    def __init__(
        self,
        *,
        idle: float = SESSION_IDLE_SECONDS,
        limit: int = 64,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._idle = idle
        self._limit = limit
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, list] = {}  # digest -> [last seen, password generation]

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()

    def create(self, generation) -> str:
        token = secrets.token_urlsafe(32)
        now = self._clock()
        with self._lock:
            expired = [d for d, (seen, _) in self._sessions.items() if now - seen >= self._idle]
            for digest in expired:
                del self._sessions[digest]
            while len(self._sessions) >= self._limit:
                del self._sessions[min(self._sessions, key=lambda d: self._sessions[d][0])]
            self._sessions[self._digest(token)] = [now, generation]
        return token

    def check(self, token: str | None, generation) -> bool:
        """True if the token is a live session for the current password;
        refreshes its idle timer."""
        if not token or generation is None:
            return False
        digest = self._digest(token)
        now = self._clock()
        with self._lock:
            session = self._sessions.get(digest)
            if session is None:
                return False
            if now - session[0] >= self._idle or session[1] != generation:
                del self._sessions[digest]
                return False
            session[0] = now
            return True

    def destroy(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._sessions.pop(self._digest(token), None)


class LoginThrottle:
    """Per-client lockout: after FREE_FAILURES consecutive wrong passwords the
    client is locked out for 30 s, doubling with each further failure up to
    15 minutes. A success, or 15 minutes without failures, resets the count."""

    FREE_FAILURES = 5
    BASE_LOCKOUT = 30.0
    MAX_LOCKOUT = 900.0
    FORGET_AFTER = 900.0
    MAX_CLIENTS = 4096

    def __init__(self, *, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._clients: dict[str, list] = {}  # client -> [failures, locked until, last failure]

    def retry_after(self, client: str) -> int:
        """Whole seconds the client still has to wait; 0 if it may try."""
        now = self._clock()
        with self._lock:
            entry = self._clients.get(client)
            if entry is None:
                return 0
            if now < entry[1]:
                return int(entry[1] - now) + 1
            if now - entry[2] >= self.FORGET_AFTER:
                del self._clients[client]
            return 0

    def failure(self, client: str) -> None:
        now = self._clock()
        with self._lock:
            if client not in self._clients and len(self._clients) >= self.MAX_CLIENTS:
                self._prune(now)
            entry = self._clients.setdefault(client, [0, 0.0, now])
            if now - entry[2] >= self.FORGET_AFTER:
                entry[0] = 0
            entry[0] += 1
            entry[2] = now
            excess = entry[0] - self.FREE_FAILURES
            if excess >= 0:
                entry[1] = now + min(self.BASE_LOCKOUT * 2**excess, self.MAX_LOCKOUT)

    def success(self, client: str) -> None:
        with self._lock:
            self._clients.pop(client, None)

    def _prune(self, now: float) -> None:
        stale = [
            c for c, e in self._clients.items() if now >= e[1] and now - e[2] >= self.FORGET_AFTER
        ]
        for client in stale:
            del self._clients[client]
        if len(self._clients) >= self.MAX_CLIENTS:
            del self._clients[min(self._clients, key=lambda c: self._clients[c][2])]
