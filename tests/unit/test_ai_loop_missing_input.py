"""A frame missing one of the model's inputs is never inferred (WP9; the IMU-loss rule R29).

Where the IMU gives no value, the recorder's frame has none, and the AI loop must not run the
model on a made-up level, north-facing IMU, nor on a picture through a covered lens: the tick
applies nothing (levers neutral, as on any tick without a prediction), the reason is reported and
counted, and nothing raises. The frames come from the real recorder, on sensors that answer as
the hardware does.
"""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from backend.src.models import NavigationMode, SensorData
from backend.src.models.sensor_data import GpsReading, ImuReading
from backend.src.nav.location_features import CoverageMap
from backend.src.services.ai_inference_service import missing_model_input
from backend.src.services.navigation_service import NavigationService
from backend.src.services.perimeter_recorder import PerimeterRecordingService, RecordingConfig
from yard_perception.blind import LEFT_LENS_BLIND

GPS = GpsReading(
    latitude=40.0,
    longitude=-83.0,
    accuracy=0.02,
    rtk_status="RTK_FIXED",
    correction_age_s=1.0,
)
FULL = ImuReading(
    roll=0.0, pitch=0.0, yaw=0.0, accel_x=0.0, accel_y=0.0, accel_z=9.8,
    gyro_x=0.0, gyro_y=0.0, gyro_z=0.0,
)  # fmt: skip
# What the BNO085 path hands out: no heading and no gyro.
PARTIAL = ImuReading(roll=1.5, pitch=-2.0, accel_x=0.1, accel_y=0.0, accel_z=9.8)

SEEN = np.tile(np.linspace(0, 255, 960, dtype=np.uint8)[:, None], (540, 1, 3))
COVERED = np.full((540, 960, 3), 3, dtype=np.uint8)


class _Sensors:
    """A GNSS fix, this IMU reading and a stereo pair, as the recorder asks for them."""

    def __init__(self, imu: ImuReading | None, eye: np.ndarray) -> None:
        self.imu, self.eye = imu, eye
        self.stereo_camera = SimpleNamespace(capture_frames=self._pair)

    async def read_all_sensors(self) -> SensorData:
        return SensorData(gps=GPS, imu=self.imu)

    async def _pair(self):
        return {"left": self.eye, "right": self.eye}


def _recorder(tmp_path, imu: ImuReading | None, eye=SEEN) -> PerimeterRecordingService:
    config = RecordingConfig(storage_dir=tmp_path)
    return PerimeterRecordingService(_Sensors(imu, eye), config=config)


class _Model:
    def __init__(self):
        self.calls = 0

    async def infer(self, frame, coverage_grid=None, datum=None):
        self.calls += 1
        raise AssertionError("a frame without one of the inputs must not reach the model")

    async def disable(self):
        pass


async def test_the_recorders_frame_with_a_complete_imu_is_a_full_model_input(tmp_path):
    pytest.importorskip("cv2")  # the recorder scales the picture with OpenCV
    assert missing_model_input(await _recorder(tmp_path, FULL).capture_frame()) is None


@pytest.mark.parametrize(
    ("imu", "eye", "reason"),
    [
        pytest.param(None, SEEN, "IMU not reading", id="no reading"),
        pytest.param(PARTIAL, SEEN, "IMU not reading", id="no heading, no gyro"),
        pytest.param(FULL, COVERED, LEFT_LENS_BLIND, id="the lens is covered"),
    ],
)
async def test_a_missing_input_is_not_inferred_counted_and_commands_only_neutral(
    monkeypatch, tmp_path, imu, eye, reason
):
    if eye is COVERED:
        pytest.importorskip("cv2")
    recorder = _recorder(tmp_path, imu, eye)
    nav = NavigationService()
    nav._clock = lambda: 100.0  # frozen: the fix stays fresh and AI mode does not time out
    await nav.update_navigation_state(SensorData(gps=GPS, imu=ImuReading(yaw=0.0)))
    nav.navigation_state.navigation_mode = NavigationMode.AI
    nav.navigation_state.target_velocity = 0.6
    nav._ai_datum = (40.0, -83.0)
    nav._coverage = CoverageMap(nav._ai_datum)
    nav._ai_loop_hz = 100.0

    model = _Model()
    monkeypatch.setattr(
        "backend.src.services.ai_inference_service.get_ai_inference_service", lambda: model
    )
    monkeypatch.setattr(
        "backend.src.services.perimeter_recorder.get_perimeter_recorder", lambda: recorder
    )
    speeds: list[tuple[float, float]] = []

    async def _set_speed(left, right):
        speeds.append((left, right))

    monkeypatch.setattr(nav, "set_speed", _set_speed)

    task = asyncio.create_task(nav._ai_inference_loop())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0
    while nav.ai_input_skips.get(reason, 0) < 3 and loop.time() < deadline:
        await asyncio.sleep(0.01)
    nav.navigation_state.navigation_mode = NavigationMode.MANUAL  # ends the loop
    await asyncio.wait_for(task, timeout=2.0)

    assert model.calls == 0
    assert nav.ai_input_missing == reason
    assert nav.ai_input_skips[reason] >= 3
    assert all(s == (0.0, 0.0) for s in speeds)  # nothing but neutral was commanded
