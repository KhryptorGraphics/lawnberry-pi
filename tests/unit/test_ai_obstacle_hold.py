"""An obstacle hold is a safety hold, not "the model went silent" (the AI drive loop).

A tick that applies no fresh prediction counts towards ``ai_no_prediction_stop_s``, after which AI
mode ends. An obstacle hold also applies nothing, so a hold longer than that limit ended the run
as if the camera or the model had failed. Like a fix-gate hold, it now resets the no-prediction
timer: the levers stay neutral and the blade off for as long as it lasts, the run goes on when it
is released, and a real missing prediction after the release still ends AI mode in time.

Real loop over fakes (inference, recorder, tractor); the sensor feed and the ToF readings are
kept fresh by background tasks, so only the obstacle decides.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from ai_frames import model_ready_frame

from backend.src.models import NavigationMode, SensorData
from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.mower_data_frame import GPSData, RTKFixType
from backend.src.models.safety_limits import ObstacleStopLimits
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.location_features import CoverageMap
from backend.src.safety.obstacle_stop import ObstacleGuard
from backend.src.services.navigation_service import NavigationService

STOP_S = 0.3  # ai_no_prediction_stop_s for the test
HOLD_S = 1.2  # an obstacle hold four times longer


class _Tractor:
    enabled = True
    initialized = True

    def __init__(self) -> None:
        self.state = SimpleNamespace(
            engine_running=True,
            authorized=True,
            moving=False,
            blade_engaged=False,
            left_lever=0.0,
            right_lever=0.0,
        )
        self.calls: list[tuple] = []

    async def apply(self, cmd, source: str = "operator"):
        self.calls.append(("apply", time.monotonic(), cmd.left_lever, cmd.blade_engaged))
        self.state.moving = bool(cmd.left_lever or cmd.right_lever)
        self.state.blade_engaged = bool(cmd.blade_engaged)
        return {"status": "applied"}

    async def set_levers(self, left, right, source: str = "operator"):
        self.calls.append(("levers", time.monotonic(), left, right))
        self.state.moving = bool(left or right)
        return {"status": "ok"}

    async def engage_blade(self, on, source: str = "operator"):
        self.calls.append(("blade", time.monotonic(), bool(on)))
        self.state.blade_engaged = bool(on)
        return {"status": "ok"}

    def engine_evidence_age_s(self):
        return None  # never judged: the real one is in test_mission_guards.py

    async def safe_stop(self, source: str = "navigation"):
        self.calls.append(("safe_stop", time.monotonic(), source))
        self.state.moving = self.state.blade_engaged = False
        return []


class _AI:
    async def infer(self, frame, coverage_grid=None, datum=None):
        return ActionPrediction(steering=0.0, throttle=0.6, blade=True, confidence=0.95)

    async def disable(self):
        pass


class _Recorder:
    def __init__(self) -> None:
        self.frames = True  # False: the camera stops delivering (a real missing prediction)

    async def capture_frame(self):
        if not self.frames:
            return None
        frame = model_ready_frame()
        frame.gps = GPSData(
            latitude=40.0, longitude=-83.0, rtk_fix_type=RTKFixType.FIXED, num_satellites=20
        )
        return frame


@pytest.fixture
async def rig(monkeypatch):
    tractor, recorder = _Tractor(), _Recorder()
    monkeypatch.setattr("backend.src.services.tractor_service.get_tractor_service", lambda: tractor)
    monkeypatch.setattr(
        "backend.src.services.ai_inference_service.get_ai_inference_service", lambda: _AI()
    )
    monkeypatch.setattr(
        "backend.src.services.perimeter_recorder.get_perimeter_recorder", lambda: recorder
    )
    nav = NavigationService()
    nav.ai_no_prediction_stop_s = STOP_S
    nav.blade_reengage_delay_s = 0.0
    nav._ai_loop_hz = 20.0
    guard = ObstacleGuard(ObstacleStopLimits(clear_dwell_s=0.0))
    guard.register_source("tof_left", "tof")
    guard.register_source("tof_right", "tof")
    scene = {"distance_m": 2.0}

    async def feed() -> None:  # the telemetry loop: fix, heading and ToF stay fresh
        while True:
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
            for source in ("tof_left", "tof_right"):
                guard.observe_range(source, scene["distance_m"], guard.now())
            await asyncio.sleep(0.02)

    feeder = asyncio.create_task(feed())
    await asyncio.sleep(0.05)
    nav.attach_obstacle_guard(guard)
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav.navigation_state.target_velocity = 0.6
    nav._ai_velocity = 0.6  # what start_ai_navigation sets (it needs a map; set by hand here)
    nav._ai_datum = (40.0, -83.0)
    nav._coverage = CoverageMap(nav._ai_datum)
    nav._ai_task = asyncio.create_task(nav._ai_inference_loop())
    yield SimpleNamespace(nav=nav, tractor=tractor, recorder=recorder, scene=scene)
    feeder.cancel()
    if not nav._ai_task.done():
        nav._ai_task.cancel()
    await asyncio.gather(feeder, nav._ai_task, return_exceptions=True)


async def _until(predicate, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


async def test_an_obstacle_hold_longer_than_the_silence_limit_does_not_end_the_run(rig):
    nav, tractor = rig.nav, rig.tractor
    assert await _until(lambda: tractor.state.moving and tractor.state.blade_engaged, 2.0)

    rig.scene["distance_m"] = 0.15  # something steps in front, and stays
    held_at = time.monotonic()
    await asyncio.sleep(HOLD_S)

    assert nav.navigation_state.navigation_mode == NavigationMode.AI, (
        f"a {HOLD_S} s obstacle hold ended AI mode: {nav.ai_stop_reason}"
    )
    assert nav.ai_stop_reason is None
    during = [c for c in tractor.calls if c[1] > held_at + 0.2]
    assert not any(c[0] == "apply" for c in during), "nothing commanded during the hold"
    assert any(c[0] == "levers" and c[2:] == (0.0, 0.0) for c in during), "neutral held"
    assert tractor.state.blade_engaged is False and not tractor.state.moving

    rig.scene["distance_m"] = 2.0  # it leaves: the run goes on by itself
    assert await _until(lambda: tractor.state.moving, 2.0)
    assert nav.navigation_state.navigation_mode == NavigationMode.AI


async def test_after_the_release_a_real_missing_prediction_still_ends_ai_in_time(rig):
    nav, tractor = rig.nav, rig.tractor
    assert await _until(lambda: tractor.state.moving, 2.0)
    rig.scene["distance_m"] = 0.15
    await asyncio.sleep(HOLD_S)
    rig.scene["distance_m"] = 2.0
    assert await _until(lambda: tractor.state.moving, 2.0)

    rig.recorder.frames = False  # the camera goes silent
    silent_at = time.monotonic()
    assert await _until(lambda: nav.navigation_state.navigation_mode != NavigationMode.AI, 2.0)
    assert time.monotonic() - silent_at < STOP_S + 0.5
    assert "no usable prediction" in (nav.ai_stop_reason or "")
