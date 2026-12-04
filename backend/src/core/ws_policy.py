"""WebSocket resource bounds: how many sockets a client may hold and how much one socket may cost.

Every socket costs a descriptor, a slot in the telemetry fan-out and, without bounds, an unbounded
amount of memory (one socket sending 330 000 ``subscribe`` frames with distinct 1 kB topic names
grew the backend from 241 MiB to 612 MiB; the unit's cap is 512 MiB) and CPU, on the event loop
that also carries the E-stop handler. The limits below are constants on purpose (the unit's
memory and descriptor budget does not change with a typo in ``.env``):

* :class:`WsRegistry` counts the open sockets, in total and per client, and refuses one over
  budget (the route answers 503 with ``Retry-After``). The client is its address
  (``core/peer_address.py``: the TCP peer, or what a DECLARED forwarder recorded). Who may open a
  socket at all is ``api/routers/auth.py``'s business; this module only bounds what an admitted
  client can spend.
* :class:`HandshakeLimiter` is a token bucket per client (2 a second, burst 20) consulted BEFORE
  any credential is looked at: a refused handshake never holds a slot, so without it nothing
  bounded how many of them one peer could make (670 a second from one LAN address, each with its
  own WARNING line). An empty bucket is a 429 with ``Retry-After``. :class:`RefusalLog` keeps the
  refusals out of the journal: at most one line per peer a minute, saying how many it stands
  for, and a hard ceiling on lines per minute in all.
* :class:`MessageBudget` bounds the frames one socket may send (``MESSAGE_RATE_HZ`` sustained,
  ``MESSAGE_BURST`` peak); a frame over ``MAX_MESSAGE_BYTES`` or over budget ends the socket
  (1009 / 1008). Topic names must pass :func:`valid_topic` and one socket holds at most
  ``MAX_TOPICS_PER_CLIENT`` of them (``api/routers/telemetry.py``).

Standard library only.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Connections: all sockets, and per client address. The UI opens one socket per channel per tab.
MAX_WS_CLIENTS = 32
MAX_WS_PER_PEER = 8

# Frames: a subscribe frame is ~60 bytes; the UI sends ~12 of them in a burst after a reconnect.
MAX_MESSAGE_BYTES = 4096
MESSAGE_RATE_HZ = 20.0
MESSAGE_BURST = 40
# Subscriptions: topic names are short dotted words (``telemetry.power``, ``telemetry/updates``).
MAX_TOPIC_LENGTH = 64
MAX_TOPICS_PER_CLIENT = 32
_TOPIC_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/-]*")
# A client that cannot take a frame within this long is dropped instead of stalling the fan-out
# every other client shares.
SEND_TIMEOUT_S = 2.0

# Handshakes, whatever their outcome: a token bucket per client, sized like the HTTP limiter's
# default (2 a second, burst 20) because the UI opens at most three sockets per (re)connect and
# reconnects with a back-off.
HANDSHAKE_RATE_HZ = 2.0
HANDSHAKE_BURST = 20
MAX_HANDSHAKE_KEYS = 4096
HANDSHAKE_PRUNE_INTERVAL_S = 30.0
# Log lines about refused handshakes: one per peer per interval, at most this many in all.
REFUSAL_LOG_INTERVAL_S = 60.0
MAX_REFUSAL_LOG_KEYS = 256
MAX_REFUSAL_LOG_LINES = 30


def valid_topic(topic: object) -> bool:
    """A topic name a client may subscribe to: short, printable, no whitespace or control codes."""
    return (
        isinstance(topic, str)
        and 0 < len(topic) <= MAX_TOPIC_LENGTH
        and _TOPIC_PATTERN.fullmatch(topic) is not None
    )


class WsLimitError(Exception):
    """No more sockets may be opened right now; ``scope`` names the budget that is full."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        super().__init__(f"WebSocket connection limit reached ({scope})")


@dataclass(eq=False)
class WsSlot:
    """One admitted socket's place in the budget; hand it back with :meth:`WsRegistry.release`."""

    peer: str
    released: bool = False


class HandshakeLimiter:
    """A token bucket per key for WebSocket handshakes: ``rate_hz`` sustained, ``burst`` peak.

    The same shape as ``middleware/rate_limiting.py``'s table, and bounded the same way: a bucket
    that has refilled to its burst is indistinguishable from a new one and is dropped, and a
    table that reaches ``max_keys`` loses its least recently used buckets first, so it never
    holds more than ``max_keys`` keys whatever the keys are. ``clock`` is injectable.
    """

    def __init__(
        self,
        *,
        rate_hz: float = HANDSHAKE_RATE_HZ,
        burst: int = HANDSHAKE_BURST,
        max_keys: int = MAX_HANDSHAKE_KEYS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate = max(0.001, float(rate_hz))
        self._burst = float(max(1, int(burst)))
        self._max_keys = max(1, int(max_keys))
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, list[float]] = {}  # key -> [tokens, last use]
        self._last_prune = clock()

    def __len__(self) -> int:
        return len(self._buckets)

    def allow(self, key: str) -> int | None:
        """``None`` if a handshake from ``key`` may go on (and spends the token), else the whole
        seconds (at least 1) after which one may."""
        now = self._clock()
        with self._lock:
            if (
                now - self._last_prune >= HANDSHAKE_PRUNE_INTERVAL_S
                or len(self._buckets) >= self._max_keys
            ):
                self._prune(now)
            bucket = self._buckets.pop(key, None)  # re-inserted below: the dict is in recency order
            if bucket is None:
                bucket = [self._burst, now]
            else:
                bucket[0] = min(self._burst, bucket[0] + max(0.0, now - bucket[1]) * self._rate)
                bucket[1] = now
            self._buckets[key] = bucket
            if bucket[0] >= 1.0:
                bucket[0] -= 1.0
                return None
            return max(1, math.ceil((1.0 - bucket[0]) / self._rate))

    def _prune(self, now: float) -> None:
        self._last_prune = now
        for key, (tokens, stamp) in list(self._buckets.items()):
            if tokens + max(0.0, now - stamp) * self._rate >= self._burst:
                del self._buckets[key]
        if len(self._buckets) >= self._max_keys:
            keep = self._max_keys - max(1, self._max_keys // 10)
            for key in list(self._buckets)[: len(self._buckets) - keep]:  # least recently used
                del self._buckets[key]


@dataclass
class _RefusalState:
    last_line_at: float = -math.inf
    pending: int = 0


class RefusalLog:
    """Keeps a flood of refused handshakes out of the journal.

    :meth:`note` counts one refusal for a key (a peer) and says whether a log line is due: the
    key's first refusal, then at most one per ``interval_s``, and never more than ``max_lines``
    lines per interval for all keys together (a client that rotates its addresses gets no more
    lines than one that does not). The number it returns is how many refusals that line stands
    for, so nothing is hidden, only summed. The table is bounded: past ``max_keys`` the oldest
    key is forgotten first. ``clock`` is injectable.
    """

    def __init__(
        self,
        *,
        interval_s: float = REFUSAL_LOG_INTERVAL_S,
        max_keys: int = MAX_REFUSAL_LOG_KEYS,
        max_lines: int = MAX_REFUSAL_LOG_LINES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._interval = float(interval_s)
        self._max_keys = max(1, int(max_keys))
        self._max_lines = max(1, int(max_lines))
        self._clock = clock
        self._lock = threading.Lock()
        self._keys: dict[str, _RefusalState] = {}
        self._window_start = clock()
        self._window_lines = 0

    def __len__(self) -> int:
        return len(self._keys)

    def note(self, key: str) -> int | None:
        """Count one refusal; ``None`` = stay quiet, else write ONE line that stands for N."""
        now = self._clock()
        with self._lock:
            if now - self._window_start >= self._interval:
                self._window_start, self._window_lines = now, 0
            state = self._keys.get(key)
            if state is None:
                if len(self._keys) >= self._max_keys:
                    self._keys.pop(next(iter(self._keys)))
                state = self._keys[key] = _RefusalState()
            state.pending += 1
            if now - state.last_line_at < self._interval or self._window_lines >= self._max_lines:
                return None
            state.last_line_at = now
            self._window_lines += 1
            stands_for, state.pending = state.pending, 0
            return stands_for


class WsRegistry:
    """Counts the live sockets and refuses the ones over budget.

    Sockets are counted per client address and in total. State is a handful of integers, bounded
    by ``max_total`` live slots; release is idempotent (a handler's ``finally`` may run twice).
    The registry also owns the handshake budget (:attr:`handshakes`) and the refusal log
    (:attr:`refusals`), so a test that swaps in a fresh registry starts with fresh buckets.
    """

    def __init__(
        self,
        *,
        max_total: int = MAX_WS_CLIENTS,
        max_per_peer: int = MAX_WS_PER_PEER,
        handshakes: HandshakeLimiter | None = None,
        refusals: RefusalLog | None = None,
    ) -> None:
        self.max_total = max_total
        self.max_per_peer = max_per_peer
        self.handshakes = handshakes if handshakes is not None else HandshakeLimiter()
        self.refusals = refusals if refusals is not None else RefusalLog()
        self._lock = threading.Lock()
        self._total = 0
        self._by_peer: Counter[str] = Counter()
        self.refused: Counter[str] = Counter()

    def check_handshake(self, key: str) -> int | None:
        """``None`` if a handshake from ``key`` may go on, else the seconds it must wait."""
        retry_after = self.handshakes.allow(key)
        if retry_after is not None:
            with self._lock:
                self.refused["handshake"] += 1
        return retry_after

    def acquire(self, *, peer: str) -> WsSlot:
        """Take a slot, or raise :class:`WsLimitError` naming the full budget."""
        with self._lock:
            if self._total >= self.max_total:
                scope = "total"
            elif self._by_peer[peer] >= self.max_per_peer:
                scope = "peer"
            else:
                self._total += 1
                self._by_peer[peer] += 1
                return WsSlot(peer=peer)
            self.refused[scope] += 1
            raise WsLimitError(scope)

    def release(self, slot: WsSlot) -> None:
        """Give a slot back (idempotent)."""
        with self._lock:
            if slot.released:
                return
            slot.released = True
            self._total -= 1
            self._by_peer[slot.peer] -= 1
            if self._by_peer[slot.peer] <= 0:
                del self._by_peer[slot.peer]

    def reset_budgets(self) -> None:
        """Refill every handshake bucket and forget the refusal log and counters (tests).

        Open sockets are NOT forgotten: a slot that is still taken is a handler that has not
        handed it back, and that must stay visible.
        """
        with self._lock:
            self.handshakes = HandshakeLimiter()
            self.refusals = RefusalLog()
            self.refused.clear()

    def snapshot(self) -> dict[str, object]:
        """Gauges and refusal counters for diagnostics."""
        with self._lock:
            return {
                "open": self._total,
                "peers": len(self._by_peer),
                "max_total": self.max_total,
                "refused": dict(self.refused),
            }


class MessageBudget:
    """A token bucket for the frames one socket may send (``rate_hz`` sustained, ``burst`` peak)."""

    def __init__(
        self,
        rate_hz: float = MESSAGE_RATE_HZ,
        burst: int = MESSAGE_BURST,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate = float(rate_hz)
        self._burst = float(burst)
        self._clock = clock
        self._tokens = float(burst)
        self._stamp = clock()

    def allow(self) -> bool:
        """``True`` if one more frame may be handled now (and spends the token)."""
        now = self._clock()
        self._tokens = min(self._burst, self._tokens + max(0.0, now - self._stamp) * self._rate)
        self._stamp = now
        if self._tokens < 1.0:
            return False
        self._tokens -= 1.0
        return True


# The one registry every WebSocket route admits through (``api/routers/telemetry.py``).
ws_registry = WsRegistry()
