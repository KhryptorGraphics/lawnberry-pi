"""A stop must end neutral however long the bus stalls (review 3, item 1). SIM / fake bus only.

Every test drives the REAL ``PCA9685Driver`` (its writer thread) over a fake
``smbus2`` whose writes can stall, and asserts the LAST pulse that landed on
each channel. Buses that never stall hid these defects three times.
"""

import asyncio
import threading
import time

import pytest
from yielding_bus import LEFT, RIGHT, SAFE_TICKS, retire, stalling_service

from backend.src.models.tractor_control import EngineState
from backend.src.safety.estop_handler import (
    estop_active,
    levers_neutral_or_estop,
    trigger_emergency_stop,
)

STALLS = (0.3, 1.3, 2.5, 4.0)
# Every stop path, and what it must leave neutral.
STOPS = {
    "emergency_stop": (lambda s: s.emergency_stop(), SAFE_TICKS),
    "trigger_emergency_stop": (lambda s: trigger_emergency_stop("test"), SAFE_TICKS),
    "safe_stop": (lambda s: s.safe_stop("test"), SAFE_TICKS),
    "stop_engine": (lambda s: s.stop_engine(), SAFE_TICKS),
    "revoke_and_stop": (lambda s: s.revoke_and_stop(), SAFE_TICKS),
    "park": (lambda s: s.park(), SAFE_TICKS),
    "levers_neutral_or_estop": (
        lambda s: levers_neutral_or_estop(s, "test"),
        {LEFT: SAFE_TICKS[LEFT], RIGHT: SAFE_TICKS[RIGHT]},
    ),
    "single_lever_neutral": (lambda s: s.set_left_lever(0.0), {LEFT: SAFE_TICKS[LEFT]}),
}


@pytest.fixture
def rig(monkeypatch):
    svc, chip = stalling_service(monkeypatch)
    svc.stop_retry_interval_s = 0.1
    yield svc, chip
    retire(svc, chip)


async def _driving(svc) -> None:
    assert (await svc.set_levers(0.9, 0.9))["status"] == "ok"
    assert (await svc.set_throttle(0.8))["status"] == "ok"


async def _settled(svc, chip, quiet_s: float = 0.4, limit_s: float = 8.0) -> None:
    """Wait until nothing has landed for ``quiet_s`` and no stop is pending."""
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        last = chip.landed[-1][0] if chip.landed else 0.0
        if time.monotonic() - last >= quiet_s and not svc.stop_pending:
            return
        await asyncio.sleep(0.05)


def _cases():
    for name in STOPS:
        for stall_s in STALLS:
            yield pytest.param(name, stall_s, False, id=f"{name}-{stall_s}s")
    for name in ("trigger_emergency_stop", "safe_stop", "park"):
        for stall_s in STALLS:
            yield pytest.param(name, stall_s, True, id=f"{name}-{stall_s}s-tick-cancelled")


@pytest.mark.parametrize(("stop", "stall_s", "cancel_tick"), list(_cases()))
async def test_neutral_is_the_last_pulse_however_long_the_bus_stalls(
    rig, stop, stall_s, cancel_tick
):
    svc, chip = rig
    call, safe = STOPS[stop]
    await _driving(svc)
    chip.stall(stall_s)
    tick = asyncio.ensure_future(svc.set_levers(0.5, 0.5))  # its first write stalls in flight
    await asyncio.sleep(0.05)

    started = time.monotonic()
    stopping = asyncio.ensure_future(call(svc))
    await asyncio.sleep(0)
    if cancel_tick:
        tick.cancel()  # what the latch / a pause does to the mission's tick
    await stopping
    assert time.monotonic() - started < max(stall_s + 0.5, 2.9)  # the caller is never held up
    await asyncio.gather(tick, return_exceptions=True)
    await _settled(svc, chip)

    last = chip.last()
    assert {ch: last.get(ch) for ch in safe} == safe, f"last pulses {last}"
    assert not svc.stop_pending
    mark = len(chip.landed)
    await asyncio.sleep(0.3)
    late = [(ch, t) for _, ch, t in chip.landed[mark:] if SAFE_TICKS[ch] != t]
    assert late == [], f"non-safe pulses after the stop: {late}"


async def test_a_partial_stop_is_unconfirmed_refuses_motion_and_clears_when_the_bus_is_back(
    rig, caplog
):
    svc, chip = rig
    await _driving(svc)
    stalled = chip.stall()
    tick = asyncio.ensure_future(svc.set_throttle(0.6))
    await asyncio.sleep(0.05)

    with caplog.at_level("ERROR"):
        failed = await svc.safe_stop("test")
        assert set(failed) == {"left_lever", "right_lever", "throttle"}
        assert svc.stop_unconfirmed and svc.state.authorized  # a safe stop does not revoke
        blocked = svc.get_state().interlocks
        gate = next(i for i in blocked if i.id == "stop_confirmed")
        assert gate.met is False and "left_lever" in gate.detail
        for command in (svc.set_levers(0.5, 0.5), svc.set_throttle(0.5), svc.engage_blade(True)):
            assert (await command)["status"] == "rejected"
        assert (await svc.start_crank())["status"] == "rejected"
        await asyncio.sleep(1.5)  # the background retry keeps saying so
    assert sum("still NOT CONFIRMED" in r.getMessage() for r in caplog.records) >= 2

    stalled.set()
    await asyncio.gather(tick, return_exceptions=True)
    await _settled(svc, chip)
    assert chip.last() == SAFE_TICKS
    assert not svc.stop_unconfirmed
    assert next(i for i in svc.get_state().interlocks if i.id == "stop_confirmed").met
    assert (await svc.set_levers(0.5, 0.5))["status"] == "ok"  # motion is accepted again


async def test_a_motion_write_queued_before_the_stop_is_never_written_after_it(rig):
    svc, chip = rig
    await _driving(svc)
    stalled = chip.stall()
    first = asyncio.ensure_future(svc.set_throttle(0.6))  # in flight, stalled
    await asyncio.sleep(0.05)
    queued = asyncio.ensure_future(svc.set_levers(0.5, 0.5))  # queued behind it
    await asyncio.sleep(0.05)

    requested = time.monotonic()
    await svc.safe_stop("test")
    stalled.set()
    await asyncio.gather(first, queued, return_exceptions=True)
    await _settled(svc, chip)

    after = [(ch, t) for ch, t in chip.since(requested) if ch in (LEFT, RIGHT)]
    assert after and all(t == SAFE_TICKS[ch] for ch, t in after), after
    assert chip.last() == SAFE_TICKS
    assert queued.result()["status"] == "rejected"


async def test_a_cancelled_caller_does_not_leave_the_stop_gate_shut(rig):
    svc, chip = rig
    await _driving(svc)
    stalled = chip.stall()
    tick = asyncio.ensure_future(svc.set_levers(0.5, 0.5))
    await asyncio.sleep(0.05)
    caller = asyncio.ensure_future(svc.safe_stop("test"))
    await asyncio.sleep(0.1)
    caller.cancel()  # a mission task cancelled while its stop is running
    stalled.set()
    await asyncio.gather(caller, tick, return_exceptions=True)
    await _settled(svc, chip)
    assert chip.last() == SAFE_TICKS
    assert not svc.stop_pending
    assert (await svc.set_levers(0.5, 0.5))["status"] == "ok"


@pytest.mark.parametrize("via", ["safe_stop", "stop_engine"])
async def test_a_command_issued_while_a_stop_runs_loses_one_issued_after_it_is_accepted(rig, via):
    """r13: every bus write takes 1 ms; the operator's command starts at many offsets."""
    svc, chip = rig
    chip.write_s = 0.001
    for offset in [i * 0.0004 for i in range(20)]:
        svc._state.engine = EngineState.RUNNING
        await _driving(svc)
        stop = asyncio.ensure_future(getattr(svc, via)())
        await asyncio.sleep(offset)
        # Ask the service, not the caller's future: the stop is confirmed a moment before its
        # future resolves, and a command in that gap is a new command after the stop.
        during = svc.stop_pending
        result = await svc.set_levers(0.6, 0.6)
        await stop
        await asyncio.sleep(0.02)
        if during:
            assert result["status"] == "rejected", (offset, result)
            assert (chip.last()[LEFT], chip.last()[RIGHT]) == (307, 307), offset
        else:
            assert result["status"] == "ok"  # a new command, after the stop was confirmed


async def test_stop_engine_reports_a_stop_that_was_not_confirmed(rig):
    svc, chip = rig
    await _driving(svc)
    stalled = chip.stall()
    tick = asyncio.ensure_future(svc.set_levers(0.5, 0.5))
    await asyncio.sleep(0.05)
    result = await svc.stop_engine()
    assert result["status"] == "partial" and "left_lever" in result["failed"]
    assert result["engine"] == "off"

    import httpx

    from backend.src.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/api/v2/tractor/stop-engine", json={})
        assert resp.status_code == 500 and "left_lever" in resp.json()["detail"]
        state = (await client.get("/api/v2/tractor/state")).json()
        assert state["stop_unconfirmed"] is True
    stalled.set()
    await asyncio.gather(tick, return_exceptions=True)
    await _settled(svc, chip)
    assert chip.last() == SAFE_TICKS


@pytest.mark.parametrize(
    "call",
    [lambda s: levers_neutral_or_estop(s, "navigation"), lambda s: s.set_left_lever(0.0)],
    ids=["levers_neutral_or_estop", "single_lever_neutral"],
)
async def test_a_neutral_on_a_hung_bus_returns_and_escalates_to_the_estop(rig, call):
    """r19: the write never returns; the neutral must not hang and the E-stop must fire."""
    svc, chip = rig
    await svc.set_levers(0.5, 0.5)
    chip.stall()
    hung = asyncio.ensure_future(svc.set_throttle(0.8))
    await asyncio.sleep(0.05)

    result = await asyncio.wait_for(call(svc), 3.5)
    assert estop_active()
    assert result is False or result["status"] == "partial"
    # Running or unconfirmed: the command deadman may have started this stop first (its own
    # neutral hung too), so the stop can still be in flight when the call returns.
    assert svc.stop_pending
    chip.release()
    await asyncio.gather(hung, return_exceptions=True)
    await _settled(svc, chip)
    assert chip.last() == SAFE_TICKS and not svc.stop_unconfirmed


async def test_a_hung_write_does_not_keep_the_process_alive(rig):
    svc, chip = rig
    chip.stall()
    hung = asyncio.ensure_future(svc.set_throttle(0.8))
    await asyncio.sleep(0.05)
    writers = [t for t in threading.enumerate() if t.name.startswith("pca9685")]
    assert writers and all(t.daemon for t in writers)
    hung.cancel()


async def test_park_waits_a_bounded_time_for_a_slow_neutral_to_land(rig):
    svc, chip = rig
    await _driving(svc)
    chip.stall(1.3)
    tick = asyncio.ensure_future(svc.set_levers(0.5, 0.5))
    await asyncio.sleep(0.05)
    started = time.monotonic()
    assert await svc.park() == []  # confirmed before the process goes away
    assert time.monotonic() - started < 2.9  # main.py bounds the park at 3 s
    assert chip.last() == SAFE_TICKS
    await asyncio.gather(tick, return_exceptions=True)
