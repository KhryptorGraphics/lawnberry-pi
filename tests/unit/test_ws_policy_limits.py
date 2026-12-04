"""WebSocket resource bounds (SEC20-02 bounds half, SEC3-09): the handshake budget, the refusal
log, the connection registry and the per-socket frame budget.

``core/ws_policy.py`` is standard-library only, so everything here runs against an injected clock.
The end-to-end behaviour (the real app and its routes) is in
``tests/integration/test_ws_admission_limits.py``.
"""

from __future__ import annotations

import pytest

from backend.src.core import ws_policy
from backend.src.core.ws_policy import (
    HANDSHAKE_BURST,
    MAX_TOPIC_LENGTH,
    HandshakeLimiter,
    MessageBudget,
    RefusalLog,
    WsLimitError,
    WsRegistry,
    valid_topic,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# ---- the handshake bucket


def _limiter(clock: Clock, **kwargs) -> HandshakeLimiter:
    return HandshakeLimiter(clock=clock, **kwargs)


def test_a_new_key_may_burst_then_is_refused_with_a_retry_after():
    clock = Clock()
    limiter = _limiter(clock)
    allowed = [limiter.allow("ip:1.2.3.4") for _ in range(HANDSHAKE_BURST)]
    assert allowed == [None] * 20, "the shipped burst is 20"
    retry = limiter.allow("ip:1.2.3.4")
    assert retry == 1, "an empty bucket refills a token in half a second: wait the whole second"


def test_the_bucket_refills_two_tokens_a_second_and_no_more_than_the_burst():
    clock = Clock()
    limiter = _limiter(clock)
    for _ in range(20):
        assert limiter.allow("k") is None
    assert limiter.allow("k") is not None
    clock.now += 1.0  # two tokens
    assert [limiter.allow("k") for _ in range(3)] == [None, None, 1]
    clock.now += 3600.0  # never more than the burst, however long it was idle
    assert [limiter.allow("k") for _ in range(22)].count(None) == 20


def test_retry_after_is_the_wait_for_one_token():
    clock = Clock()
    limiter = _limiter(clock, rate_hz=0.25, burst=2)
    assert limiter.allow("k") is None and limiter.allow("k") is None
    assert limiter.allow("k") == 4, "0.25 tokens a second: four seconds for one token"
    clock.now += 3.0
    assert limiter.allow("k") == 1


def test_keys_do_not_share_a_bucket():
    clock = Clock()
    limiter = _limiter(clock)
    for _ in range(25):
        limiter.allow("session:junk-sender")
    assert limiter.allow("session:operator") is None
    assert limiter.allow("ip:other-peer") is None


def test_the_table_never_holds_more_than_the_cap_whatever_the_keys():
    clock = Clock()
    limiter = _limiter(clock, max_keys=50)
    for n in range(2000):
        limiter.allow(f"ip:10.9.{n // 250}.{n % 250}")
        clock.now += 0.001
        assert len(limiter) <= 50
    assert len(limiter) > 0


def test_a_flood_of_keys_does_not_unlock_a_key_that_is_being_limited():
    """Eviction is least-recently-used: the key that keeps asking is the freshest one, so a flood
    of other keys (at one instant: no token refills meanwhile) cannot flush it to a full bucket."""
    clock = Clock()
    limiter = _limiter(clock, max_keys=50)
    for _ in range(20):
        limiter.allow("ip:attacker")
    for n in range(500):
        limiter.allow(f"ip:10.9.{n // 250}.{n % 250}")
        assert limiter.allow("ip:attacker") is not None, n


def test_a_bucket_that_is_full_again_is_forgotten():
    clock = Clock()
    limiter = _limiter(clock)
    for n in range(100):
        limiter.allow(f"ip:10.0.0.{n}")
    assert len(limiter) == 100
    clock.now += 600.0  # every bucket has refilled to its burst: indistinguishable from new
    limiter.allow("ip:late")
    assert len(limiter) == 1


def test_the_shipped_handshake_budget_is_two_a_second_burst_twenty():
    assert (ws_policy.HANDSHAKE_RATE_HZ, ws_policy.HANDSHAKE_BURST) == (2.0, 20)
    assert ws_policy.MAX_HANDSHAKE_KEYS <= 8192


def test_the_registry_counts_refused_handshakes_and_owns_its_own_buckets():
    clock = Clock()
    registry = WsRegistry(handshakes=HandshakeLimiter(clock=clock, burst=2))
    assert registry.check_handshake("k") is None and registry.check_handshake("k") is None
    assert registry.check_handshake("k") is not None
    assert registry.snapshot()["refused"] == {"handshake": 1}
    assert WsRegistry().check_handshake("k") is None, "another registry starts with full buckets"


# ---- the refusal log


def test_one_line_per_peer_per_interval_saying_how_many_refusals_it_stands_for():
    clock = Clock()
    log = RefusalLog(clock=clock, interval_s=60.0)
    assert log.note("ip:1.2.3.4") == 1, "the first refusal of a peer is logged at once"
    assert [log.note("ip:1.2.3.4") for _ in range(299)] == [None] * 299
    clock.now += 59.0
    assert log.note("ip:1.2.3.4") is None
    clock.now += 2.0
    assert log.note("ip:1.2.3.4") == 301, "300 hidden + this one: nothing is lost, only summed"
    assert log.note("ip:1.2.3.4") is None


def test_a_second_peer_has_its_own_line():
    clock = Clock()
    log = RefusalLog(clock=clock)
    assert log.note("ip:1.2.3.4") == 1
    assert log.note("ip:5.6.7.8") == 1


def test_a_flood_of_distinct_peers_is_capped_in_lines_per_interval():
    """A client that rotates its addresses must not be able to turn per-peer limiting into one
    line per attempt."""
    clock = Clock()
    log = RefusalLog(clock=clock, interval_s=60.0, max_lines=30)
    lines = [log.note(f"ip:10.0.{n // 250}.{n % 250}") for n in range(1000)]
    assert sum(1 for stands_for in lines if stands_for is not None) == 30
    clock.now += 61.0
    assert log.note("ip:10.0.0.0") is not None, "a new interval has lines again"


def test_the_refusal_log_table_is_bounded():
    clock = Clock()
    log = RefusalLog(clock=clock, max_keys=40, max_lines=10_000)
    for n in range(500):
        log.note(f"ip:10.0.{n // 250}.{n % 250}")
        assert len(log) <= 40


def test_a_suppressed_count_survives_the_global_cap():
    """A line held back by the per-interval ceiling is not forgotten: the count rides on the next
    line that is allowed."""
    clock = Clock()
    log = RefusalLog(clock=clock, interval_s=60.0, max_lines=1)
    assert log.note("a") == 1
    assert log.note("b") is None  # over the ceiling, but counted
    assert log.note("b") is None
    clock.now += 61.0
    assert log.note("b") == 3


# ---- the connection budget


def test_registry_counts_per_peer_and_in_total():
    reg = WsRegistry(max_total=4, max_per_peer=2)
    a1 = reg.acquire(peer="ip:1")
    a2 = reg.acquire(peer="ip:1")
    with pytest.raises(WsLimitError) as err:
        reg.acquire(peer="ip:1")
    assert err.value.scope == "peer"
    b1 = reg.acquire(peer="ip:2")  # another client is unaffected
    b2 = reg.acquire(peer="ip:2")
    with pytest.raises(WsLimitError) as err:
        reg.acquire(peer="ip:3")
    assert err.value.scope == "total"
    reg.release(a1)
    reg.release(a1)  # idempotent: a handler's finally may run twice
    assert reg.snapshot()["open"] == 3
    c1 = reg.acquire(peer="ip:3")
    assert reg.snapshot()["open"] == 4
    for slot in (a2, b1, b2, c1):
        reg.release(slot)
    assert reg.snapshot() == {
        "open": 0,
        "peers": 0,
        "max_total": 4,
        "refused": {"peer": 1, "total": 1},
    }


def test_registry_state_does_not_leak_released_keys():
    reg = WsRegistry(max_total=100, max_per_peer=10)
    slots = [reg.acquire(peer=f"ip:{n}") for n in range(20)]
    for slot in slots:
        reg.release(slot)
    assert reg._by_peer == {} and reg._total == 0


def test_the_shipped_limits_are_small_and_ordered():
    assert 0 < ws_policy.MAX_WS_PER_PEER <= ws_policy.MAX_WS_CLIENTS
    assert ws_policy.MAX_WS_CLIENTS <= 64  # the unit's descriptor and memory budget
    assert ws_policy.MAX_MESSAGE_BYTES == 4096
    assert (ws_policy.MESSAGE_RATE_HZ, ws_policy.MESSAGE_BURST) == (20.0, 40)


# ---- the per-socket frame budget


def test_message_budget_allows_a_burst_then_the_sustained_rate():
    now = [0.0]
    budget = MessageBudget(rate_hz=10.0, burst=5, clock=lambda: now[0])
    assert [budget.allow() for _ in range(7)] == [True] * 5 + [False] * 2
    now[0] += 0.25  # 2.5 tokens
    assert [budget.allow() for _ in range(3)] == [True, True, False]
    now[0] += 100.0  # never more than the burst
    assert [budget.allow() for _ in range(7)] == [True] * 5 + [False] * 2


def test_a_reconnect_resubscribe_burst_fits_the_budget():
    """The UI re-subscribes ~12 topics in a burst after every reconnect."""
    budget = MessageBudget(clock=lambda: 0.0)
    assert all(budget.allow() for _ in range(15))


# ---- topic names


@pytest.mark.parametrize(
    ("topic", "ok"),
    [
        ("telemetry.power", True),
        ("telemetry/updates", True),
        ("system.safety", True),
        ("jobs.progress", True),
        ("a", True),
        ("a" * MAX_TOPIC_LENGTH, True),
        ("a" * (MAX_TOPIC_LENGTH + 1), False),
        ("", False),
        (" telemetry", False),
        ("tele metry", False),
        ("tele\nmetry", False),
        (".hidden", False),
        ("-dash", False),
        ("emoji\U0001f600", False),
        ("x\x00y", False),
        (None, False),
        (7, False),
        (b"telemetry.power", False),
    ],
)
def test_valid_topic(topic, ok):
    assert valid_topic(topic) is ok
