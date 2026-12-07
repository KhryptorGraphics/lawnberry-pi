"""``config/tractor.yaml`` is validated strictly; NaN/inf never become full scale (SF-11, SF-12).

SF-11: the service coerced the YAML (``int(None)`` raised ``TypeError`` from the constructor, so
``get_tractor_service()`` raised on every call; ``bool("false")`` is ``True``; a malformed file
fell back to the defaults with a WARNING; nothing bounded a hold or a crank). Now every problem
is reported at once, and the singleton becomes a disabled service that names them: the E-stop
route keeps answering, commands are refused, and no pin from the refused file is driven.
SF-12: NaN clamps to full scale in ``ServoActuator.microseconds``.

Not ported from the finish side: the fixed-pulse starter key (``pulse_ms``); there is no
starter at all now (R4/R19)
and the ``/control/drive`` cases (D4, the route is deleted).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import httpx
import pytest
import yaml
from _tractor_fakes import mowing_tractor
from fastapi import FastAPI

from backend.src.api.routers import tractor as tractor_router
from backend.src.drivers.actuators import ServoActuator, ServoCalibration
from backend.src.services import tractor_service
from backend.src.services.tractor_config import TractorConfigError
from backend.src.services.tractor_service import TractorControlService

SHIPPED = yaml.safe_load(Path("config/tractor.yaml").read_text())
NAN, INF = float("nan"), float("inf")


def test_the_shipped_config_reaches_the_service():
    svc = TractorControlService(config=SHIPPED)

    assert "starter" not in SHIPPED["relays"]  # R4/R19
    assert svc.engine_kill.gpio == SHIPPED["relays"]["engine_kill"]["gpio"]
    assert svc.blade_pto.gpio == SHIPPED["relays"]["blade_pto"]["gpio"]
    assert svc.safing_write_timeout_s == SHIPPED["safing_write_timeout_s"]
    for name in ("left_lever", "throttle", "right_lever"):
        cal = getattr(svc, name).cal
        want = SHIPPED["actuators"][name]
        assert (cal.channel, cal.us_min, cal.us_max) == (
            want["channel"],
            want["us_min"],
            want["us_max"],
        )
    assert svc.enabled is SHIPPED["enabled"]


async def test_the_pca9685_config_reaches_the_driver():
    """The shipped address/bus/frequency must be the driver's, not its defaults."""
    health = await TractorControlService()._pca9685.health_check()  # the real file
    pca = SHIPPED["pca9685"]
    assert health["address"] == hex(pca["address"]) == "0x41"
    assert health["bus"] == pca["bus"] and health["frequency_hz"] == float(pca["frequency_hz"])

    custom = TractorControlService(
        config={"pca9685": {"address": 0x42, "bus": 3, "frequency_hz": 60}}
    )
    health = await custom._pca9685.health_check()
    assert (health["address"], health["bus"], health["frequency_hz"]) == ("0x42", 3, 60.0)


BAD_CONFIGS = [
    ({"enabled": "false"}, "enabled"),
    ({"enabled": 1}, "enabled"),
    ({"enabeld": True}, "enabeld is not a known setting"),
    ({"command_deadman": {"default_hold_ms": None}}, "default_hold_ms"),
    ({"command_deadman": {"default_hold_ms": NAN}}, "default_hold_ms"),
    ({"command_deadman": {"default_hold_ms": "500"}}, "default_hold_ms"),
    ({"command_deadman": {"max_hold_ms": 1e9}}, "max_hold_ms"),
    ({"command_deadman": {"default_hold_ms": 900, "max_hold_ms": 100}}, "max_hold_ms"),
    ({"command_deadman": 500}, "command_deadman"),
    ({"pca9685": {"address": "0x41"}}, "address"),
    ({"pca9685": {"frequency_hz": INF}}, "frequency_hz"),
    ({"actuators": {"left_lever": {"channel": 16}}}, "channel"),
    ({"actuators": {"left_lever": {"channel": 1}}}, "different PCA9685 channels"),
    ({"actuators": {"left_lever": {"us_min": 2000, "us_max": 1000}}}, "us_min"),
    ({"actuators": {"left_lever": {"us_max": 9000}}}, "us_max"),
    ({"relays": {"blade_pto": {"gpio": 99}}}, "gpio"),
    ({"relays": {"blade_pto": {"gpio": "5"}}}, "gpio"),
    ({"relays": {"blade_pto": {"gpio": "x"}}}, "gpio"),
    ({"relays": {"engine_kill": {"gpio": 26}, "blade_pto": {"gpio": 26}}}, "different GPIO"),
    ({"relays": {"starter": {"gpio": 5}}}, "starter"),
    ({"relays": {"blade_pto": {"pulse_ms": 800}}}, "pulse_ms is not a known setting"),
    ({"relays": {"blade_pto": {"active_high": "yes"}}}, "active_high"),
    (
        {"interlocks": {"require_engine_running_for_blade": "false"}},
        "require_engine_running_for_blade",
    ),
    # The two "to start" flags went with the starter (R4): an old config that still sets them is
    # refused, so nobody believes they still do something.
    ({"interlocks": {"require_blade_off_to_start": True}}, "require_blade_off_to_start"),
    ({"interlocks": {"require_levers_neutral_to_start": True}}, "require_levers_neutral_to_start"),
    ({"safing_write_timeout_s": NAN}, "safing_write_timeout_s"),
    ({"stop_retry_max_s": -1}, "stop_retry_max_s"),
    ({"actuation_supervision": {"interval_ms": 0}}, "interval_ms"),
]


@pytest.mark.parametrize(("cfg", "needle"), BAD_CONFIGS)
def test_an_invalid_config_is_an_explicit_error_not_a_coercion(cfg, needle):
    with pytest.raises(TractorConfigError) as err:
        TractorControlService(config=cfg)
    assert needle in str(err.value)


def test_every_problem_is_reported_at_once():
    cfg = {
        "enabled": "no",
        "command_deadman": {"max_hold_ms": NAN},
        "relays": {"blade_pto": {"gpio": 99}},
    }
    with pytest.raises(TractorConfigError) as err:
        TractorControlService(config=cfg)
    assert len(err.value.problems) == 3, err.value.problems


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"enabled": True},
        {"command_deadman": {"default_hold_ms": 80, "max_hold_ms": 300}},
        {"command_deadman": None},
        {"pca9685": {"address": 0x41, "bus": 1, "frequency_hz": 50}},
        {"relays": {"blade_pto": {"gpio": None}, "engine_kill": {"gpio": None}}},
        {"relays": {"blade_pto": {"gpio": 27}, "engine_kill": {"gpio": 17, "active_high": True}}},
        {"actuators": {"throttle": {"channel": 1, "us_min": 1100, "us_max": 1900}}},
    ],
)
def test_valid_configs_still_load(cfg):
    assert isinstance(TractorControlService(config=cfg), TractorControlService)


@pytest.fixture
def gpio_claims(monkeypatch) -> list[int]:
    """A fake ``gpiozero`` that records every pin a relay claims."""
    claims: list[int] = []

    class OutputDevice:
        def __init__(self, pin, active_high=True, initial_value=False):
            claims.append(pin)

        def on(self):
            pass

        def off(self):
            pass

    module = types.ModuleType("gpiozero")
    module.OutputDevice = OutputDevice
    monkeypatch.setitem(sys.modules, "gpiozero", module)
    return claims


@pytest.mark.parametrize(
    "text",
    [
        "enabled: true\nrelays:\n  blade_pto: {gpio: 17}\ncommand_deadman:\n  default_hold_ms:\n",
        "enabled: true\nrelays:\n  blade_pto: {gpio: 17\n",  # not even YAML
    ],
    ids=["empty_value", "unparsable"],
)
async def test_a_broken_config_file_disables_the_platform_but_not_the_estop(
    monkeypatch, tmp_path, gpio_claims, text
):
    (tmp_path / "tractor.yaml").write_text(text)
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    monkeypatch.setattr(tractor_service, "_tractor_service", None)
    monkeypatch.setattr(tractor_router.persistence, "add_audit_log", lambda *a, **k: None)
    monkeypatch.setenv("SIM_MODE", "0")  # a real machine: relays would claim their pins

    app = FastAPI()
    app.include_router(tractor_router.router, prefix="/api/v2")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        stop = await c.post("/api/v2/tractor/emergency-stop")
        blade = await c.post("/api/v2/tractor/blade", json={"engaged": True})
        state = await c.get("/api/v2/tractor/state")

    assert stop.status_code == 200, "the E-stop route must never answer 500"
    assert blade.status_code == 503 and "config/tractor.yaml was refused" in blade.text
    gate = {i["id"]: i for i in state.json()["interlocks"]}["platform_enabled"]
    assert gate["state"] == "unmet" and "was refused" in gate["detail"]
    assert gpio_claims == [], "a pin from a file that cannot be trusted is not driven"
    svc = tractor_service.get_tractor_service()
    assert svc.enabled is False and svc.misconfigured


def test_a_config_file_that_is_not_a_mapping_is_an_explicit_error(monkeypatch, tmp_path):
    (tmp_path / "tractor.yaml").write_text("- not\n- a mapping\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    with pytest.raises(TractorConfigError, match="top level must be a mapping"):
        TractorControlService()


# --------------------------------- SF-12: NaN / inf ---------------------------------


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_a_servo_refuses_a_non_finite_command_instead_of_clamping_it_to_full_scale(bad):
    servo = ServoActuator("left_lever", ServoCalibration(channel=0))
    with pytest.raises(ValueError, match="non-finite"):
        servo.microseconds(bad)
    with pytest.raises(ValueError, match="non-finite"):
        servo.command(bad)
    assert servo.value == 0.0 and servo.us == 1500, "a refused command changes nothing"


async def test_non_finite_levers_and_throttle_are_rejected_before_the_chip():
    svc, pca = mowing_tractor()
    for refused in (
        await svc.set_levers(NAN, 0.5),
        await svc.set_levers(0.5, INF),
        await svc.set_left_lever(NAN),
        await svc.set_right_lever(-INF),
        await svc.set_throttle(NAN),
    ):
        assert refused["status"] == "rejected" and "finite" in refused["reason"], refused
    assert pca.log == [] and svc.state.left_lever == 0.0 and svc.state.throttle == 0.0
