"""Command deadman for the zero-turn mower (SF-08).

A lever/throttle command is only in force for a bounded hold. If the client disappears (browser
tab closed, HaLow link dropped, nav loop wedged) nothing refreshes it, and the service itself must
return the levers to neutral and the throttle to idle: the machine must not keep driving on a
command nobody is still making. On this line D3 makes the software stop path the only one.
Faults are injected at the PCA9685 write.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from _tractor_fakes import alta_heard

from backend.src.models.tractor_control import EngineState, TractorCommand
from backend.src.safety.estop_handler import estop_active
from backend.src.services import tractor_service
from backend.src.services.tractor_attestation import attestation_sentence
from backend.src.services.tractor_service import TractorControlService

LEFT, THROTTLE, RIGHT = 0, 1, 2  # default PCA9685 channels


class RecordingPCA9685:
    """PCA9685 test double that records every pulse and can fail or stall on cue."""

    def __init__(self) -> None:
        self.writes: list[tuple[int, int]] = []
        self.fail_channels: set[int] = set()
        self.delay_s: dict[int, float] = {}

    async def initialize(self) -> None:
        pass

    async def set_pwm_us(self, channel: int, us: int) -> int:
        if channel in self.fail_channels:
            raise OSError("simulated I2C bus fault")
        delay = self.delay_s.get(channel, 0.0)
        if delay and us != 1500:
            await asyncio.sleep(delay)
        self.writes.append((channel, us))
        return us

    def last_us(self, channel: int) -> int | None:
        for ch, us in reversed(self.writes):
            if ch == channel:
                return us
        return None

    def count(self) -> int:
        return len(self.writes)


@pytest.fixture
def svc_factory():
    def make(**deadman) -> tuple[TractorControlService, RecordingPCA9685]:
        config = {"enabled": True}
        if deadman:
            config["command_deadman"] = deadman
        svc = alta_heard(TractorControlService(config=config))
        rec = RecordingPCA9685()
        svc._pca9685 = rec
        svc.authorize()
        svc.state.engine = EngineState.RUNNING  # the crank is not what these tests are about
        return svc, rec

    return make


# ------------------------------- expiry ---------------------------------


async def test_the_shipped_default_hold_is_half_a_second(svc_factory):
    svc, _rec = svc_factory()
    assert (svc.default_hold_s, svc.max_hold_s) == (0.5, 2.0)
    assert (await svc.set_levers(0.5, 0.5))["hold_ms"] == 500


async def test_lever_command_returns_to_neutral_when_nobody_refreshes_it(svc_factory):
    svc, rec = svc_factory(default_hold_ms=80, max_hold_ms=300)

    result = await svc.set_levers(0.8, 0.6)

    assert result["status"] == "ok" and result["hold_ms"] == 80
    assert svc.state.moving is True
    assert rec.last_us(LEFT) == 1900 and rec.last_us(RIGHT) == 1800

    await asyncio.sleep(0.3)

    assert svc.state.left_lever == 0.0 and svc.state.right_lever == 0.0
    assert svc.state.moving is False
    # The *outputs* went neutral, not just the bookkeeping.
    assert rec.last_us(LEFT) == 1500 and rec.last_us(RIGHT) == 1500


async def test_a_refreshed_command_stays_in_force_then_lapses_when_the_client_stops(svc_factory):
    svc, rec = svc_factory(default_hold_ms=120, max_hold_ms=300)

    # A client that keeps re-sending inside the hold (nav at 5 Hz, the page's hold re-send)...
    for _ in range(12):
        await svc.set_levers(0.5, 0.5)
        await asyncio.sleep(0.04)
        assert svc.state.left_lever == pytest.approx(0.5), "refreshed command must not lapse"

    # ...then vanishes: no more commands, the machine must stop on its own.
    await asyncio.sleep(0.35)
    assert svc.state.left_lever == 0.0 and svc.state.right_lever == 0.0
    assert rec.last_us(LEFT) == 1500


async def test_duration_ms_is_honoured_and_clamped_to_the_configured_maximum(svc_factory):
    svc, rec = svc_factory(default_hold_ms=400, max_hold_ms=500)

    short = await svc.set_levers(0.5, 0.5, duration_ms=40)
    assert short["hold_ms"] == 40
    await asyncio.sleep(0.2)  # well past 40 ms but well inside the 400 ms default
    assert svc.state.left_lever == 0.0, "a client-requested short hold must be honoured"

    huge = await svc.set_levers(0.5, 0.5, duration_ms=60_000)
    assert huge["hold_ms"] == 500, "a client cannot ask for more than the configured maximum"
    default = await svc.set_levers(0.5, 0.5)
    assert default["hold_ms"] == 400


async def test_a_single_lever_command_carries_its_hold(svc_factory):
    svc, _rec = svc_factory(default_hold_ms=400, max_hold_ms=500)

    reply = await svc.set_left_lever(0.5, duration_ms=50)

    assert reply["hold_ms"] == 50
    await asyncio.sleep(0.2)
    assert svc.state.left_lever == 0.0


async def test_throttle_returns_to_idle_independently_of_the_levers(svc_factory):
    svc, rec = svc_factory(default_hold_ms=400, max_hold_ms=800)

    await svc.set_levers(0.5, 0.5)  # 400 ms hold
    thr = await svc.set_throttle(0.9, duration_ms=50)
    assert thr["hold_ms"] == 50 and svc.state.throttle == pytest.approx(0.9)

    await asyncio.sleep(0.2)
    assert svc.state.throttle == 0.0, "throttle hold expired -> idle"
    assert rec.last_us(THROTTLE) == 1000  # default calibration us_min = idle
    assert svc.state.left_lever == pytest.approx(0.5), "levers have their own, longer hold"

    await asyncio.sleep(0.4)
    assert svc.state.left_lever == 0.0


async def test_apply_honours_the_commands_duration_ms(svc_factory):
    svc, rec = svc_factory(default_hold_ms=400, max_hold_ms=800)

    res = await svc.apply(
        TractorCommand(left_lever=0.5, right_lever=0.5, throttle=0.5, duration_ms=40)
    )

    assert res["status"] == "applied"
    assert res["results"]["levers"]["hold_ms"] == 40
    assert res["results"]["throttle"]["hold_ms"] == 40
    await asyncio.sleep(0.2)
    assert svc.state.left_lever == 0.0 and svc.state.throttle == 0.0


async def test_expiry_is_reported_to_the_capture_hook_as_a_deadman_change(svc_factory):
    svc, rec = svc_factory(default_hold_ms=50, max_hold_ms=200)
    events: list[tuple[str, dict, str]] = []
    svc.on_change = lambda kind, values, source: events.append((kind, values, source))

    await svc.set_levers(0.5, 0.5, source="teleop")
    await asyncio.sleep(0.2)

    assert ("levers", {"left": 0.0, "right": 0.0}, "deadman") in events


# ------------------------- what the deadman must NOT do -------------------------


async def test_a_neutral_command_cancels_the_pending_expiry(svc_factory):
    svc, rec = svc_factory(default_hold_ms=80, max_hold_ms=200)
    await svc.set_levers(0.5, 0.5)
    await svc.set_levers(0.0, 0.0)
    writes_after_neutral = rec.count()

    await asyncio.sleep(0.25)

    assert rec.count() == writes_after_neutral, "nothing left to expire: no extra writes"


async def test_the_deadman_does_not_touch_a_missions_blade(svc_factory):
    """It follows the run that engaged it, also while a person's page says "still here"."""
    svc, rec = svc_factory(default_hold_ms=50, max_hold_ms=100)
    by_hand = await svc.engage_blade(True)
    assert (await svc.engage_blade(True, source="navigation"))["status"] == "ok"
    assert svc.hold_blade(by_hand["engagement"])["status"] == "rejected"
    await svc.set_levers(0.5, 0.5, source="navigation")

    await asyncio.sleep(0.3)

    assert svc.state.left_lever == 0.0
    assert svc.state.blade_engaged is True and svc.blade_pto.state is True


async def test_estop_disarms_the_deadman_and_commands_stay_refused(svc_factory):
    svc, rec = svc_factory(default_hold_ms=80, max_hold_ms=200)
    await svc.set_levers(0.5, 0.5)

    result = await svc.emergency_stop()
    assert result["status"] == "emergency_stop"
    assert svc.deadman_armed is False
    writes_after_estop = rec.count()

    await asyncio.sleep(0.25)
    assert rec.count() == writes_after_estop, "no deadman write after the E-stop owns the outputs"
    assert (await svc.set_levers(0.5, 0.5))["status"] == "rejected"
    assert rec.last_us(LEFT) == 1500


# ------------------------- the blade a person engaged -------------------------


async def test_a_lost_operator_drops_the_blade_together_with_levers_and_throttle(svc_factory):
    svc, rec = svc_factory(default_hold_ms=100, max_hold_ms=300)
    dropped: list[float] = []
    set_relay = svc.blade_pto.set
    svc.blade_pto.set = lambda on: (on or dropped.append(time.monotonic()), set_relay(on))
    assert (await svc.engage_blade(True))["status"] == "ok"
    for _ in range(5):  # driving: every command keeps the blade on past its own hold
        await svc.set_levers(0.5, 0.5, duration_ms=300)
        await svc.set_throttle(0.8, duration_ms=300)
        await asyncio.sleep(0.1)
    assert svc.blade_pto.state is True
    await svc.set_levers(0.5, 0.5, duration_ms=300)
    last = time.monotonic()  # the connection is gone from here on

    await asyncio.sleep(0.5)

    st = svc.state
    assert (st.left_lever, st.right_lever, st.throttle) == (0.0, 0.0, 0.0)
    assert svc.blade_pto.state is False and st.blade_engaged is False
    assert 0.25 <= dropped[0] - last <= 0.4
    assert st.blade_dropped_reason == "no command from the operator for 0.3 s"
    assert st.authorized is True, "a lapse is not a revoke"


async def test_a_blade_left_running_at_neutral_goes_off_too(svc_factory):
    """Levers released, page closed: no lever hold is left that could run out."""
    svc, _rec = svc_factory(default_hold_ms=50, max_hold_ms=150)
    await svc.engage_blade(True)
    await svc.set_levers(0.5, 0.5)
    await svc.set_levers(0.0, 0.0)
    assert svc.blade_pto.state is True
    await asyncio.sleep(0.3)
    assert svc.blade_pto.state is False


async def test_still_here_keeps_the_blade_on_and_never_brings_it_back(svc_factory):
    svc, _rec = svc_factory(default_hold_ms=50, max_hold_ms=150)
    engagement = (await svc.engage_blade(True))["engagement"]
    for _ in range(6):
        await asyncio.sleep(0.05)
        assert svc.hold_blade(engagement)["status"] == "ok"
    assert svc.blade_pto.state is True

    await asyncio.sleep(0.3)  # one hold missed
    assert svc.blade_pto.state is False
    assert svc.hold_blade(engagement)["status"] == "rejected"
    assert svc.blade_pto.state is False

    again = (await svc.engage_blade(True))["engagement"]  # by hand
    assert svc.state.blade_dropped_reason is None
    assert svc.hold_blade(engagement)["status"] == "rejected", "the old session is over"
    assert svc.hold_blade(again)["status"] == "ok"


@pytest.mark.parametrize("ending", ["blade_off", "stop", "revoke", "estop"])
async def test_still_here_does_not_survive_a_stop(svc_factory, ending):
    svc, _rec = svc_factory()
    engagement = (await svc.engage_blade(True))["engagement"]
    await {
        "blade_off": lambda: svc.engage_blade(False),
        "stop": svc.safe_stop,
        "revoke": svc.revoke_and_stop,
        "estop": svc.emergency_stop,
    }[ending]()
    assert svc.hold_blade(engagement)["status"] == "rejected"
    assert svc.blade_pto.state is False and svc.state.blade_engaged is False


async def test_still_here_does_not_survive_a_mode_change(svc_factory, monkeypatch):
    svc, _rec = svc_factory(default_hold_ms=50, max_hold_ms=150)
    mode = ["idle"]
    monkeypatch.setattr(tractor_service, "_navigation_mode", lambda: mode[0])
    engagement = (await svc.engage_blade(True))["engagement"]
    assert svc.hold_blade(engagement)["status"] == "ok"
    mode[0] = "auto"
    assert svc.hold_blade(engagement)["status"] == "rejected"
    await asyncio.sleep(0.3)
    assert svc.blade_pto.state is False


async def test_a_client_that_comes_back_repeating_its_command_does_not_engage_again(svc_factory):
    """``scripts/teleop.py`` sends its whole wish 20 times a second, the blade included."""
    svc, _rec = svc_factory(default_hold_ms=60, max_hold_ms=200)
    svc.arm_attestation(5.0)
    attest = lambda: svc.attest(attestation_sentence(5.0), 5.0, client="t", user=None)  # noqa: E731
    wish = TractorCommand(left_lever=0.5, right_lever=0.5, throttle=0.5, blade_engaged=True)
    attest()
    assert (await svc.apply(wish, source="teleop"))["results"]["blade"]["status"] == "ok"
    attest()  # given early for a next time: a lost operator vouches for nothing

    await asyncio.sleep(0.3)
    assert svc.blade_pto.state is False

    back = await svc.apply(wish, source="teleop")
    assert back["results"]["levers"]["status"] == "ok"
    assert "attestation" in back["results"]["blade"]["reason"]
    assert svc.blade_pto.state is False


async def test_a_blade_that_will_not_drop_when_the_operator_is_gone_latches_the_estop(svc_factory):
    svc, _rec = svc_factory(default_hold_ms=50, max_hold_ms=100)
    await svc.engage_blade(True)

    def dead(on):
        raise OSError("gpio dead")

    svc.blade_pto.set = dead
    await asyncio.sleep(0.3)
    assert estop_active() and "blade_pto" in svc._unconfirmed
    svc._retry_task.cancel()


# ------------------------------ fault injection ------------------------------


async def test_a_deadman_that_cannot_neutralise_escalates_to_a_latched_estop(svc_factory):
    svc, rec = svc_factory(default_hold_ms=60, max_hold_ms=200)
    assert (await svc.engage_blade(True))["status"] == "ok"
    await svc.set_levers(0.8, 0.8)
    events: list[tuple[str, dict, str]] = []
    svc.on_change = lambda kind, values, source: events.append((kind, values, source))

    rec.fail_channels = {LEFT}  # the bus dies while the machine is moving
    await asyncio.sleep(0.4)

    assert estop_active() is True, "could not neutralise -> latch the E-stop"
    assert svc.state.authorized is False
    assert svc.state.blade_engaged is False, "the E-stop still drops the blade"
    assert svc.state.left_lever == pytest.approx(0.8), "left never reached neutral; say so"
    assert svc.state.right_lever == 0.0, "the healthy channel did reach neutral"
    assert svc.stop_unconfirmed and "left_lever" in svc._unconfirmed
    assert any(src == "deadman" for kind, _, src in events)


async def test_a_failed_second_lever_write_still_brings_the_first_lever_back(svc_factory):
    """set_levers writes left then right with no rollback. If the right write fails the
    left lever has already moved: the deadman must already be armed so it does not stay
    pulled (an unintended pivot) for ever."""
    svc, rec = svc_factory(default_hold_ms=80, max_hold_ms=200)
    rec.fail_channels = {RIGHT}

    with pytest.raises(OSError):
        await svc.set_levers(0.9, 0.9)
    assert rec.last_us(LEFT) == 1950  # the left lever did move
    assert svc.state.left_lever == pytest.approx(0.9)

    rec.fail_channels = set()  # bus recovers
    await asyncio.sleep(0.3)

    assert rec.last_us(LEFT) == 1500
    assert svc.state.left_lever == 0.0


async def test_an_inflight_write_cannot_land_after_the_estop(svc_factory):
    """A slow servo write already in flight must not leave the lever pulled after 'stopped'."""
    svc, rec = svc_factory(default_hold_ms=500, max_hold_ms=1000)
    rec.delay_s = {LEFT: 0.12}  # the non-neutral left write takes 120 ms

    command = asyncio.create_task(svc.set_levers(0.9, 0.9))
    await asyncio.sleep(0.02)  # the command is now mid-write
    result = await svc.emergency_stop()
    await command  # rejected; either way the E-stop must win

    assert result["status"] == "emergency_stop"
    assert rec.last_us(LEFT) == 1500, "the E-stop's neutral must be the LAST write on the channel"
    assert rec.last_us(RIGHT) == 1500
    assert svc.state.left_lever == 0.0 and estop_active() is True


async def test_the_route_passes_duration_ms_through(monkeypatch, svc_factory):
    import httpx
    from fastapi import FastAPI

    from backend.src.api.routers import tractor as tractor_router
    from backend.src.services import tractor_service as tractor_module

    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    svc, _rec = svc_factory(default_hold_ms=500, max_hold_ms=2000)
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    app = FastAPI()
    app.include_router(tractor_router.router, prefix="/api/v2")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        lever = await c.post("/api/v2/tractor/left-lever", json={"value": 0.5, "duration_ms": 1500})
        throttle = await c.post("/api/v2/tractor/throttle", json={"value": 0.5})
        bad = await c.post("/api/v2/tractor/left-lever", json={"value": 0.5, "duration_ms": 0})
    assert lever.json()["hold_ms"] == 1500
    assert throttle.json()["hold_ms"] == 500
    assert bad.status_code == 422


async def test_the_blade_route_keeps_a_blade_on_but_never_switches_it_on(monkeypatch, svc_factory):
    import httpx
    from fastapi import FastAPI

    from backend.src.api.routers import tractor as tractor_router

    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    svc, _rec = svc_factory()
    monkeypatch.setattr(tractor_service, "_tractor_service", svc)
    app = FastAPI()
    app.include_router(tractor_router.router, prefix="/api/v2")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:

        async def blade(**body):
            return (await c.post("/api/v2/tractor/blade", json=body)).json()

        engagement = (await blade(engaged=True))["engagement"]
        assert (await blade(engaged=True, still_here=engagement))["status"] == "ok"
        assert (await blade(engaged=False, still_here=engagement))["blade_engaged"] is False
        assert (await blade(engaged=True, still_here=engagement))["status"] == "rejected"
    assert svc.blade_pto.state is False
