"""A frame missing one of the model's inputs is never inferred (WP9; the IMU-loss rule R29).

With the IMU not reading, the recorder writes no IMU values (None) and the AI loop must not run
the model on a made-up level, north-facing IMU: the tick applies nothing (levers neutral, as on
any tick without a prediction), the reason is reported and counted, and nothing raises.
"""

import asyncio

from ai_frames import model_ready_frame

from backend.src.models import NavigationMode, Position, SensorData
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.location_features import CoverageMap
from backend.src.services.navigation_service import NavigationService
from backend.src.services.perimeter_recorder import _imu_block


class _NoImuRecorder:
    async def capture_frame(self):
        frame = model_ready_frame()
        frame.imu = _imu_block(None)  # what the recorder writes when the IMU gives nothing
        return frame


class _Model:
    def __init__(self):
        self.calls = 0

    async def infer(self, frame, coverage_grid=None, datum=None):
        self.calls += 1
        raise AssertionError("a frame without IMU values must not reach the model")

    async def disable(self):
        pass


async def test_no_imu_reading_is_not_inferred_counted_and_commands_only_neutral(monkeypatch):
    nav = NavigationService()
    nav._clock = lambda: 100.0  # frozen: the fix stays fresh and AI mode does not time out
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
    nav.set_home_position(Position(latitude=40.0, longitude=-83.0))
    nav._ai_datum = nav._select_ai_datum()
    nav._coverage = CoverageMap(nav._ai_datum)
    nav._ai_loop_hz = 100.0

    model = _Model()
    monkeypatch.setattr(
        "backend.src.services.ai_inference_service.get_ai_inference_service", lambda: model
    )
    monkeypatch.setattr(
        "backend.src.services.perimeter_recorder.get_perimeter_recorder", lambda: _NoImuRecorder()
    )
    speeds: list[tuple[float, float]] = []

    async def _set_speed(left, right):
        speeds.append((left, right))

    monkeypatch.setattr(nav, "set_speed", _set_speed)

    task = asyncio.create_task(nav._ai_inference_loop())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while nav.ai_input_skips.get("IMU not reading", 0) < 3 and loop.time() < deadline:
        await asyncio.sleep(0.01)
    nav.navigation_state.navigation_mode = NavigationMode.MANUAL  # ends the loop
    await asyncio.wait_for(task, timeout=2.0)

    assert model.calls == 0
    assert nav.ai_input_missing == "IMU not reading"
    assert nav.ai_input_skips["IMU not reading"] >= 3
    assert all(s == (0.0, 0.0) for s in speeds)  # nothing but neutral was commanded
