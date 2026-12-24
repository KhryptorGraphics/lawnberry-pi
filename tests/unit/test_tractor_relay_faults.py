"""A relay pin that cannot be opened, written or read back on the mower is a fault.

It used to turn into a simulated relay: blade-on answered ok, the pin gate read "met" and a stop
that wrote nothing counted as confirmed.
"""

from __future__ import annotations

import asyncio
import sys

import pytest
from _tractor_fakes import (
    LEFT,
    NEUTRAL,
    StallablePCA9685,
    alta_configured,
    alta_heard,
    wait_until,
)
from gpio_chip import GpioChip

from backend.src.drivers.actuators.tractor_actuators import RelayActuator, RelayError
from backend.src.models.tractor_control import EngineState
from backend.src.safety.estop_handler import EstopClearRefused, clear_emergency_stop, estop_active
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService

BLADE, KILL = 26, 20
MEASURED = {"measured_at": "2026-12-23", "measured_by": "test"}
CONFIG = {
    "enabled": True,
    "relays": {"blade_pto": {"gpio": BLADE}, "engine_kill": {"gpio": KILL}},
    "actuators": {n: MEASURED for n in ("left_lever", "right_lever", "throttle")},
    "stop_retry_interval_s": 0.05,
}


@pytest.fixture
def chip(monkeypatch) -> GpioChip:
    monkeypatch.setenv("SIM_MODE", "0")
    alta_configured(monkeypatch)
    return GpioChip().install(monkeypatch)


@pytest.fixture
async def mower(chip, monkeypatch):
    """``mower()``: the service as the lifespan leaves it, real relays on ``chip``, servos fake."""
    monkeypatch.setattr(tractor_module, "i2c_bus_fault", lambda bus: None)
    made: list[TractorControlService] = []

    async def make(config: dict = CONFIG) -> TractorControlService:
        svc = alta_heard(TractorControlService(config=config))
        svc._pca9685 = StallablePCA9685()
        monkeypatch.setattr(tractor_module, "_tractor_service", svc)
        made.append(svc)
        if svc.enabled:
            await svc.initialize()
        svc.state.engine = EngineState.RUNNING
        return svc

    yield make
    for svc in made:
        for task in (svc._retry_task, svc._deadman_task):
            if task is not None:
                task.cancel()


def _gate(svc: TractorControlService, gid: str = "relay_pins"):
    return {i.id: i for i in svc.get_state().interlocks}[gid]


# --------------------------------- the relay itself ---------------------------------


@pytest.mark.parametrize("active_high", [True, False])
def test_a_relay_writes_its_pin_and_reads_it_back(chip, active_high):
    relay = RelayActuator("blade_pto", BLADE, active_high)
    relay.set(True)
    assert chip.levels == {BLADE: int(active_high)} and relay.state is True
    relay.set(False)
    assert chip.levels == {BLADE: int(not active_high)} and relay.state is False


def test_a_relay_is_claimed_at_its_off_level(chip):
    chip.dead = {BLADE}
    relay = RelayActuator("blade_pto", BLADE, active_high=False)
    with pytest.raises(RelayError):
        relay.set(True)
    assert chip.levels == {BLADE: 1}, "active low: claimed high, so nothing engages"


@pytest.mark.parametrize("failure", ["no_library", "busy", "dead", "stuck", "wrong_chip"])
def test_a_failing_pin_raises_and_is_named_and_never_simulated(chip, monkeypatch, failure):
    relay = RelayActuator("blade_pto", BLADE)
    if failure == "no_library":
        monkeypatch.setitem(sys.modules, "lgpio", None)
    elif failure == "wrong_chip":
        chip.label = "tegra234-gpio"
    else:
        getattr(chip, failure).add(BLADE)
    with pytest.raises(RelayError, match="blade_pto relay on GPIO26 cannot be"):
        relay.set(True)
    assert "GPIO26" in relay.fault and relay.simulated is False


def test_a_blade_that_could_not_be_switched_off_still_counts_as_on(chip):
    relay = RelayActuator("blade_pto", BLADE)
    relay.set(True)
    chip.stuck = {BLADE}
    with pytest.raises(RelayError, match="reads 1 where 0 was written"):
        relay.set(False)
    assert relay.state is True
    assert "read back" in relay.verify(), "a later read of the same level does not clear it"
    chip.stuck = set()
    relay.set(False)
    assert relay.state is False and relay.fault is None


def test_simulation_opens_no_pin(chip, monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    chip.busy = {BLADE}
    relay = RelayActuator("blade_pto", BLADE)
    relay.set(True)
    assert relay.state is True and relay.verify() is None and chip.levels == {}


# --------------------------------- the service ---------------------------------


@pytest.mark.parametrize("failure", ["busy", "dead", "stuck"])
@pytest.mark.parametrize(("pin", "name"), [(BLADE, "blade_pto"), (KILL, "engine_kill")])
async def test_a_dead_pin_refuses_authorise_and_no_stop_is_confirmed(
    chip, mower, failure, pin, name
):
    if failure == "stuck":  # the pin sticks at the energised level
        svc = await mower()
        getattr(svc, name).set(True)
        chip.stuck = {pin}
    else:
        getattr(chip, failure).add(pin)
        svc = await mower()

    stopped = await svc.emergency_stop("test")
    assert stopped["status"] == "partial" and stopped["failed"] == [name]
    assert svc.stop_unconfirmed
    with pytest.raises(EstopClearRefused, match=name):
        await clear_emergency_stop()

    gate = _gate(svc)
    assert gate.state == "unmet" and f"GPIO{pin}" in gate.detail
    assert set(gate.blocks) == {"levers", "throttle", "blade_on", "authorize"}

    # The pin works again: the retry confirms the stop by itself, then a person may go on.
    chip.busy, chip.dead, chip.stuck = set(), set(), set()
    await wait_until(lambda: not svc.stop_unconfirmed)
    assert chip.levels[pin] == 0
    await clear_emergency_stop()
    assert svc.authorize()["status"] == "ok" and _gate(svc).state == "met"


@pytest.mark.parametrize("failure", ["busy", "dead"])
async def test_authorise_names_the_pin_that_fails(chip, mower, failure):
    getattr(chip, failure).add(BLADE)
    svc = await mower()
    refused = svc.authorize()
    assert refused["status"] == "rejected" and "blade_pto relay on GPIO26" in refused["reason"]
    assert svc.state.authorized is False
    assert (await svc.engage_blade(True))["status"] == "rejected"


async def test_a_blade_on_that_does_not_reach_the_pin_is_refused_and_taken_back(chip, mower):
    svc = await mower()
    svc.authorize()
    chip.stuck = {BLADE}  # stays low
    refused = await svc.engage_blade(True)
    assert refused["status"] == "rejected" and "GPIO26" in refused["reason"]
    assert svc.state.blade_engaged is False and svc.blade_pto.state is False
    assert chip.writes[-1] == (BLADE, 0)


async def test_a_blade_off_that_does_not_reach_the_pin_latches_the_estop(chip, mower):
    svc = await mower()
    svc.authorize()
    await svc.engage_blade(True)
    await svc.set_levers(0.5, 0.5)
    chip.stuck = {BLADE}
    reply = await svc.engage_blade(False)
    assert reply["status"] == "partial" and reply["failed"] == ["blade_pto"]
    assert estop_active() and svc.state.authorized is False
    assert svc._pca9685.regs == NEUTRAL
    assert svc.state.blade_engaged is True, "it still turns; say so"


async def test_reverse_is_refused_while_the_blade_does_not_go_off(chip, mower):
    svc = await mower()
    svc.authorize()
    await svc.engage_blade(True)
    chip.stuck = {BLADE}
    reply = await svc.set_levers(-0.5, -0.5)
    assert reply["status"] == "rejected"
    assert min(svc._pca9685.writes(LEFT)) == NEUTRAL[LEFT], "no reverse pulse was ever written"


async def test_the_self_check_reads_the_pins_back(chip, mower):
    svc = await mower()
    beats: list[int] = []
    svc._pca9685.write_faults = {}
    svc._pca9685.verify_outputs = lambda: asyncio.sleep(0)
    svc.attach_heartbeat(lambda: beats.append(1))
    assert await svc.supervise_once() is None and beats == [1]
    chip.levels[BLADE] = 1  # somebody else switched it on
    assert "GPIO26" in await svc.supervise_once() and beats == [1]


async def test_the_kill_relay_is_retried_and_confirms(chip, mower):
    """It was recorded as "engine kill" and looked for as "engine_kill": never retried, so the
    stop stayed unconfirmed for good."""
    svc = await mower()
    svc.engine_kill.set(True)
    chip.dead = {KILL}
    assert (await svc.emergency_stop("test"))["failed"] == ["engine_kill"]
    chip.dead = set()
    await wait_until(lambda: not svc.stop_unconfirmed)
    assert chip.levels[KILL] == 0


async def test_stop_engine_drops_the_kill_relay_it_says_it_dropped(chip, mower):
    svc = await mower()
    svc.engine_kill.set(True)
    reply = await svc.stop_engine()
    assert reply["status"] == "ok" and chip.levels[KILL] == 0
    svc.engine_kill.set(True)
    chip.dead = {KILL}
    reply = await svc.stop_engine()
    assert reply["status"] == "partial" and "NOT dropped" in reply["detail"]


async def test_a_platform_that_is_switched_off_still_answers_its_estop(chip, mower):
    """Nothing is driven there: a dead pin is shown, but the stop does not hang on it."""
    chip.busy = {BLADE, KILL}
    svc = await mower({**CONFIG, "enabled": False})
    assert (await svc.emergency_stop("test"))["status"] == "emergency_stop"
    assert _gate(svc).state == "unmet" and "GPIO26" in _gate(svc).detail
    await clear_emergency_stop()
    with pytest.raises(RelayError):
        svc.blade_pto.set(True)


# --------------------------------- the servo board ---------------------------------


async def test_a_missing_servo_board_is_not_a_confirmed_stop(chip, mower, monkeypatch):
    svc = await mower()
    svc.i2c_fault = "I2C bus 3 is not enabled on this computer"
    refused = svc.authorize()
    assert refused["status"] == "rejected" and "I2C bus 3" in refused["reason"]
    stopped = await svc.emergency_stop("test")
    assert stopped["failed"] == ["left_lever", "right_lever", "throttle"]


async def test_initialize_survives_missing_outputs_and_keeps_motion_refused(
    chip, mower, monkeypatch
):
    monkeypatch.setattr(tractor_module, "i2c_bus_fault", lambda bus: f"I2C bus {bus} is gone")
    chip.busy = {BLADE}
    svc = alta_heard(TractorControlService(config=CONFIG))
    svc._pca9685 = StallablePCA9685()
    await svc.initialize()
    assert svc._unconfirmed == {"blade_pto", "left_lever", "right_lever", "throttle"}
    assert svc.authorize()["status"] == "rejected"
    svc._retry_task.cancel()


async def test_unmeasured_pulses_keep_the_platform_off(chip, mower):
    """Enabling writes "neutral" to the levers; nobody has measured where that is."""
    svc = await mower({**CONFIG, "actuators": {"left_lever": MEASURED}})
    assert svc.enabled is False and svc.configured_enabled is True
    assert "not calibrated: right lever, throttle" in svc.platform_blocker()
    gate = _gate(svc, "calibrated")
    assert gate.state == "unmet" and "authorize" in gate.blocks
