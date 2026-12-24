"""Relay pins without an owner decision and a disabled I2C bus are refused and named."""

from __future__ import annotations

import pytest
from _tractor_fakes import alta_heard

from backend.src.services import tractor_wiring
from backend.src.services.tractor_config import load_tractor_config
from backend.src.services.tractor_service import TractorControlService

BLADE = "blade PTO relay pin not assigned — see docs/tractor-platform.md open decisions"
KILL = "engine kill relay pin not assigned — see docs/tractor-platform.md open decisions"
PINS = {"blade_pto": {"gpio": 27}, "engine_kill": {"gpio": 17}}


@pytest.fixture
def on_the_mower(monkeypatch):
    """Not simulation: the wiring checks are enforced. No GPIO is opened by these tests
    (a relay in simulation opens none; test_tractor_relay_faults has the real ones)."""
    monkeypatch.setattr(tractor_wiring, "is_simulation_mode", lambda: False)


def _gate(svc, gid):
    return {i.id: i for i in svc.get_state().interlocks}[gid]


@pytest.mark.parametrize(
    "relays",
    # A junk pin ("x") is no longer read as "unassigned": config/tractor.yaml refuses it
    # outright (test_tractor_config_validation).
    [{}, {"blade_pto": {"gpio": None}, "engine_kill": {"gpio": None}}],
)
def test_no_relay_pin_means_the_platform_does_not_enable(on_the_mower, relays):
    svc = TractorControlService(config={"enabled": True, "relays": relays})  # never raises
    assert svc.enabled is False and svc.configured_enabled is True
    assert svc.blade_pto.gpio is None and svc.engine_kill.gpio is None  # no GPIO object at all
    assert svc.platform_blocker() == f"Tractor platform is not enabled: {BLADE}; {KILL}"
    gate = _gate(svc, "relay_pins")
    assert gate.state == "unmet" and gate.detail == f"{BLADE}; {KILL}"
    assert gate.blocks == ["blade_on", "engine_kill"]
    assert svc.get_state().enabled is False


async def test_the_unassigned_relay_refuses_on_and_accepts_off(on_the_mower, monkeypatch):
    from backend.src.services import tractor_service

    monkeypatch.setattr(tractor_service, "i2c_bus_fault", lambda bus: None)  # wherever this runs
    svc = alta_heard(
        TractorControlService(config={"enabled": True, "relays": {"blade_pto": {"gpio": 27}}})
    )
    assert svc.not_wired == {"engine_kill": KILL}
    await svc.initialize()  # parks the outputs: off on an unassigned relay is a no-op
    svc.authorize()
    with pytest.raises(RuntimeError, match="engine kill relay pin not assigned"):
        svc.engine_kill.set(True)
    assert svc.engine_kill.state is False
    # Every stop still confirms: off on the unassigned relay succeeds.
    assert (await svc.emergency_stop("test"))["status"] == "emergency_stop"
    assert not svc.stop_unconfirmed
    assert await svc.safe_stop() == [] and await svc.park() == []


def test_assigned_pins_enable_the_platform(on_the_mower):
    svc = TractorControlService(config={"enabled": True, "relays": PINS})
    assert svc.enabled is True and svc.not_wired == {} and svc.platform_blocker() is None
    assert (svc.blade_pto.gpio, svc.engine_kill.gpio) == (27, 17)
    assert _gate(svc, "relay_pins").state == "met"


def test_disabled_and_unassigned_reports_the_ordinary_disabled_message(on_the_mower):
    svc = TractorControlService(config={"enabled": False})
    assert "enabled: false" in svc.platform_blocker()
    assert _gate(svc, "relay_pins").state == "unmet"


async def test_simulation_keeps_working_without_pins_and_says_so():
    svc = alta_heard(TractorControlService(config={"enabled": True}))
    assert svc.enabled is True and svc.not_wired == {}
    gate = _gate(svc, "relay_pins")
    assert gate.state == "inactive" and gate.blocks == []
    assert BLADE in gate.detail and "simulation" in gate.detail
    svc.authorize()
    svc._engine_running_voltage = 13.5
    assert (await svc.engage_blade(True))["status"] in {"ok", "rejected"}  # state only: no GPIO


def test_the_shipped_config_assigns_the_owners_pins_and_stays_disabled():
    """R23: PTO on GPIO 26, engine kill on GPIO 20; `enabled: false` keeps it inert."""
    cfg = load_tractor_config()
    relays = cfg["relays"]
    assert "starter" not in relays  # R4/R19: software cannot crank
    assert relays["blade_pto"]["gpio"] == 26
    assert relays["engine_kill"] == {"gpio": 20, "active_high": True}
    assert cfg["enabled"] is False


@pytest.mark.parametrize("raw", [None, "", "x", True, -1, 5.5 if False else "5.5"])
def test_relay_pin_rejects_junk(raw):
    assert tractor_wiring.relay_pin(raw) is None


def test_relay_pin_accepts_gpio_zero_and_strings():
    assert tractor_wiring.relay_pin(0) == 0 and tractor_wiring.relay_pin("26") == 26


# ------------------------------- I2C bus -------------------------------


def test_i2c_bus_fault_names_the_bus(on_the_mower):
    assert tractor_wiring.i2c_bus_fault(1, exists=lambda p: p != "/dev/i2c-1") == (
        "I2C bus 1 is not enabled on this computer"
    )
    assert tractor_wiring.i2c_bus_fault(7, exists=lambda p: True) is None


def test_simulation_reports_no_bus_fault():
    assert tractor_wiring.i2c_bus_fault(1, exists=lambda p: False) is None


async def test_a_missing_servo_bus_is_an_interlock_and_refuses_motion(on_the_mower, monkeypatch):
    from backend.src.services import tractor_service

    monkeypatch.setattr(tractor_service, "i2c_bus_fault", lambda bus: f"I2C bus {bus} is gone")
    cfg = {"enabled": True, "relays": PINS, "pca9685": {"bus": 4, "address": 0x41}}
    svc = alta_heard(TractorControlService(config=cfg))
    assert svc.servo_bus == 4 and _gate(svc, "servo_bus").state == "met"  # not checked yet
    await svc.initialize()
    gate = _gate(svc, "servo_bus")
    assert gate.state == "unmet" and gate.detail.startswith("I2C bus 4 is gone")
    assert gate.blocks == ["levers", "throttle", "authorize"]
    assert svc.authorize()["reason"].startswith("I2C bus 4 is gone")
    assert (await svc.set_levers(0.3, 0.3))["status"] == "rejected"
    assert (await svc.set_throttle(0.5))["status"] == "rejected"
    # Neutral is not refused, but nothing reached the servos: no stop is confirmed.
    stopped = await svc.emergency_stop("test")
    assert stopped["status"] == "partial"
    assert stopped["failed"] == ["left_lever", "right_lever", "throttle"]
    svc._retry_task.cancel()


async def test_a_present_bus_leaves_the_gate_met():
    svc = TractorControlService(config={"enabled": True, "pca9685": {"bus": 1}})
    await svc.initialize()
    gate = _gate(svc, "servo_bus")
    assert gate.state == "met" and "bus 1" in gate.detail and svc.i2c_fault is None


# ----------------------- the shipped software bus (R22, bus 3) -----------------------


async def test_the_shipped_config_names_bus_3_when_it_is_absent(on_the_mower, monkeypatch):
    """The gate's words follow the configured bus: the shipped config is bus 3."""
    from backend.src.services import tractor_service

    monkeypatch.setattr(
        tractor_service,
        "i2c_bus_fault",
        lambda bus: tractor_wiring.i2c_bus_fault(bus, exists=lambda p: False),
    )
    cfg = {**load_tractor_config(), "enabled": True}
    svc = TractorControlService(config=cfg)
    assert svc.servo_bus == 3
    await svc.initialize()
    gate = _gate(svc, "servo_bus")
    assert gate.state == "unmet" and "I2C bus 3 is not enabled on this computer" in gate.detail
    assert "bus 1" not in gate.detail and "I2C bus 3 (config/tractor.yaml" in gate.detail


async def test_a_board_that_does_not_answer_on_a_present_bus_is_named(on_the_mower, monkeypatch):
    """/dev/i2c-3 exists but nothing answers at 0x41: the gate names the board, not the bus."""
    import sys
    import types

    from backend.src.services import tractor_service

    class Bus:
        def __init__(self, bus):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_byte_data(self, *args):
            raise OSError(121, "Remote I/O error")

    module = types.ModuleType("smbus2")
    module.SMBus = Bus
    monkeypatch.setitem(sys.modules, "smbus2", module)
    monkeypatch.setattr(
        "backend.src.drivers.actuators.pca9685_driver.is_simulation_mode", lambda: False
    )
    monkeypatch.setattr(
        tractor_service,
        "i2c_bus_fault",
        lambda bus: tractor_wiring.i2c_bus_fault(bus, exists=lambda p: True),
    )
    svc = TractorControlService(config={"enabled": True, "relays": PINS, "pca9685": {"bus": 3}})
    await svc.initialize()
    gate = _gate(svc, "servo_bus")
    assert gate.state == "unmet" and gate.blocks == ["levers", "throttle", "authorize"]
    assert "PCA9685 at 0x40 on I2C bus 3 did not answer" in gate.detail
    assert "not enabled" not in gate.detail
