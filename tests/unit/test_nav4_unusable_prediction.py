"""A NaN model output stands the platform down; it is not dropped as "low confidence" (NAV-07).

``ActionPrediction`` turns a non-finite control output or confidence into "neutral, zero confidence,
blade off, overridden, unusable". In ``apply_ai_prediction`` the confidence gate came first and
only neutralised the levers: the PTO a normal prediction had engaged stayed on for as long as the
model emitted NaN, and a model that never recovered was only ended by the no-prediction timer.
A safety override with a low confidence was dropped with the rest.

Ported from the finish branch onto the trunk's ``navigation_ai`` mixin; the differential-platform
case is gone with the RoboHAT (owner decision D4).
"""

from __future__ import annotations

import math

import pytest

from backend.src.models import NavigationMode, SensorData
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.services.navigation_ai import MAX_CONSECUTIVE_UNUSABLE_PREDICTIONS
from backend.src.services.navigation_service import NavigationService

NAN = float("nan")


class _State:
    def __init__(self) -> None:
        self.engine_running = True
        self.authorized = True
        self.moving = True
        self.blade_engaged = False
        self.left_lever = self.right_lever = 0.0
        self.emergency_stop_active = False


class _Tractor:
    """Records every call the AI path makes, in order."""

    enabled = True
    initialized = True

    def __init__(self) -> None:
        self.state = _State()
        self.calls: list[tuple] = []

    async def apply(self, cmd, source: str = "operator"):
        self.calls.append(("apply", cmd.left_lever, cmd.right_lever, cmd.blade_engaged))
        self.state.left_lever, self.state.right_lever = cmd.left_lever, cmd.right_lever
        self.state.blade_engaged = bool(cmd.blade_engaged)
        return {"status": "applied"}

    async def set_levers(self, left: float, right: float, source: str = "operator"):
        self.calls.append(("levers", left, right))
        self.state.left_lever, self.state.right_lever = left, right
        return {"status": "ok", "left_lever": left, "right_lever": right}

    async def engage_blade(self, on: bool, source: str = "operator"):
        self.calls.append(("blade", bool(on)))
        self.state.blade_engaged = bool(on)
        return {"status": "ok", "blade_engaged": bool(on)}

    async def emergency_stop(self):
        self.calls.append(("estop",))
        self.state.emergency_stop_active = True
        self.state.blade_engaged = False
        self.state.left_lever = self.state.right_lever = 0.0
        return {"status": "emergency_stop"}

    def engine_evidence_age_s(self):
        return None  # never judged: the real one is in test_mission_guards.py

    async def safe_stop(self, source: str = "navigation"):
        self.calls.append(("safe_stop", source))
        self.state.blade_engaged = False
        self.state.left_lever = self.state.right_lever = 0.0
        return []


def _good(blade: bool = True) -> ActionPrediction:
    return ActionPrediction(steering=0.0, throttle=0.8, blade=blade, confidence=0.9)


def _broken() -> ActionPrediction:
    return ActionPrediction(steering=NAN, throttle=NAN, blade=True, confidence=NAN)


async def _ai_run(monkeypatch) -> tuple[NavigationService, _Tractor]:
    tractor = _Tractor()
    monkeypatch.setattr("backend.src.services.tractor_service.get_tractor_service", lambda: tractor)
    nav = NavigationService()
    nav._clock = lambda: 100.0  # frozen: the fix below never goes stale
    nav.blade_reengage_delay_s = 0.0  # the blade's wait for motion is tested elsewhere
    await nav.update_navigation_state(
        SensorData(
            gps=GpsReading(
                latitude=40.0,
                longitude=-83.0,
                accuracy=0.02,
                rtk_status="RTK_FIXED",
                correction_age_s=1.0,
            ),
            imu=ImuReading(yaw=0.0),
        )
    )
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav.navigation_state.target_velocity = 0.6
    return nav, tractor


def test_the_prediction_says_it_is_unusable_and_a_finite_one_does_not():
    assert _broken().unusable is True
    assert ActionPrediction(steering=math.inf, throttle=0.5, blade=True, confidence=0.9).unusable
    assert _good().unusable is False
    low = ActionPrediction(steering=0.1, throttle=0.5, blade=True, confidence=0.1)
    assert low.unusable is False, "low confidence is a statement of the model, not a broken run"


async def test_a_nan_prediction_switches_the_blade_off_then_the_levers_neutral(monkeypatch):
    nav, tractor = await _ai_run(monkeypatch)
    assert await nav.apply_ai_prediction(_good()) is True
    assert tractor.state.blade_engaged is True
    tractor.calls.clear()

    applied = await nav.apply_ai_prediction(_broken())

    assert applied is False, "nothing was applied"
    assert tractor.state.blade_engaged is False, (
        "the PTO a normal prediction engaged stayed on under a NaN model"
    )
    assert tractor.state.left_lever == 0.0 and tractor.state.right_lever == 0.0
    assert tractor.calls.index(("blade", False)) < tractor.calls.index(("levers", 0.0, 0.0)), (
        "blade first, then neutral"
    )
    assert not any(c[0] == "apply" for c in tractor.calls), "nothing of the NaN was commanded"
    assert nav.navigation_state.navigation_mode == NavigationMode.AI, "one bad tick is a hold"


async def test_the_run_goes_on_after_a_hold_when_the_model_recovers(monkeypatch):
    nav, tractor = await _ai_run(monkeypatch)
    await nav.apply_ai_prediction(_good())

    for _ in range(MAX_CONSECUTIVE_UNUSABLE_PREDICTIONS - 1):
        assert await nav.apply_ai_prediction(_broken()) is False
    assert nav.navigation_state.navigation_mode == NavigationMode.AI
    assert tractor.state.blade_engaged is False

    assert await nav.apply_ai_prediction(_good()) is True  # the model is back

    # the run of bad ticks was broken by the good one: a fresh run of N-1 does not end the run
    for _ in range(MAX_CONSECUTIVE_UNUSABLE_PREDICTIONS - 1):
        await nav.apply_ai_prediction(_broken())
    assert nav.navigation_state.navigation_mode == NavigationMode.AI


async def test_a_model_that_keeps_emitting_nan_ends_the_run(monkeypatch):
    nav, tractor = await _ai_run(monkeypatch)
    await nav.apply_ai_prediction(_good())

    for _ in range(MAX_CONSECUTIVE_UNUSABLE_PREDICTIONS):
        await nav.apply_ai_prediction(_broken())

    assert nav.navigation_state.navigation_mode != NavigationMode.AI, "the run is over"
    assert nav.navigation_state.target_velocity == 0.0
    assert "not a finite number" in (nav.ai_stop_reason or "")
    assert tractor.state.blade_engaged is False
    assert tractor.state.left_lever == 0.0 and tractor.state.right_lever == 0.0
    assert tractor.state.emergency_stop_active is False, "a broken model is not an E-stop latch"
    # an ended run applies nothing more
    tractor.calls.clear()
    assert await nav.apply_ai_prediction(_good()) is False
    assert not any(c[0] == "apply" for c in tractor.calls)


@pytest.mark.parametrize("confidence", [0.0, 0.2, 0.49, 0.9])
async def test_a_safety_override_stops_the_machine_whatever_the_models_confidence(
    monkeypatch, confidence
):
    nav, tractor = await _ai_run(monkeypatch)
    await nav.apply_ai_prediction(_good())
    stop = ActionPrediction(
        steering=0.0, throttle=0.0, blade=False, confidence=confidence, safety_override=True
    )

    assert await nav.apply_ai_prediction(stop) is True  # a low-confidence tick used to drop it

    assert tractor.state.emergency_stop_active is True
    assert tractor.state.blade_engaged is False
