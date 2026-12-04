"""Perimeter recorder: a missing IMU value is recorded as None, never as 0.0."""

from __future__ import annotations

from backend.src.models.mower_data_frame import MowerDataFrame
from backend.src.models.sensor_data import GpsReading, ImuReading, SensorData
from backend.src.services.perimeter_recorder import PerimeterRecordingService, _imu_block

IMU_NUMBERS = (
    "roll",
    "pitch",
    "yaw",
    "linear_accel_x",
    "linear_accel_y",
    "linear_accel_z",
    "angular_vel_x",
    "angular_vel_y",
    "angular_vel_z",
)


class _Sensors:
    def __init__(self, data: SensorData | Exception) -> None:
        self.data = data

    async def read_all_sensors(self) -> SensorData:
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


def _recorder(data: SensorData | Exception) -> PerimeterRecordingService:
    recorder = PerimeterRecordingService()
    recorder._sensor_manager = _Sensors(data)
    recorder._camera_service = None
    recorder.config.capture_stereo = False
    recorder.config.capture_pi_camera = False
    return recorder


# What the real BNO085 path hands out: roll/pitch/accel, but no heading and no gyro.
PARTIAL = ImuReading(roll=1.5, pitch=-2.0, yaw=None, accel_x=0.1, accel_y=0.0, accel_z=9.8)


def test_imu_block_keeps_values_and_leaves_missing_ones_none():
    block = _imu_block(PARTIAL)
    assert (block.roll, block.pitch, block.linear_accel_x) == (1.5, -2.0, 0.1)
    assert block.linear_accel_y == 0.0, "a measured zero stays zero"
    assert block.yaw is None and block.angular_vel_x is None and block.angular_vel_z is None
    assert block.calibration_status == "unknown"
    empty = _imu_block(None)
    assert all(getattr(empty, name) is None for name in IMU_NUMBERS)


async def test_a_recorded_frame_has_none_for_missing_imu_values():
    frame = await _recorder(SensorData(imu=PARTIAL))._capture_frame()
    assert frame.imu.roll == 1.5 and frame.imu.yaw is None and frame.imu.angular_vel_y is None
    stored = frame.to_dict(include_images=False)["imu"]
    assert stored["yaw"] is None and stored["angular_vel_x"] is None and stored["roll"] == 1.5
    assert 0.0 not in [stored[name] for name in ("yaw", "angular_vel_x", "angular_vel_y")]
    # The frame model round-trips the Nones.
    assert MowerDataFrame.from_dict(frame.to_dict(include_images=False)).imu.yaw is None


async def test_no_imu_reading_at_all_is_all_none_not_a_level_mower():
    for data in (SensorData(gps=GpsReading(latitude=52.0, longitude=5.0)), RuntimeError("i2c")):
        frame = await _recorder(data)._capture_frame()
        assert all(getattr(frame.imu, name) is None for name in IMU_NUMBERS), data
    no_sensors = PerimeterRecordingService()
    no_sensors._sensor_manager = None
    no_sensors.config.capture_pi_camera = False
    frame = await no_sensors._capture_frame()
    assert all(getattr(frame.imu, name) is None for name in IMU_NUMBERS)


async def test_the_on_demand_frame_for_ai_inference_stays_numeric():
    """``capture_frame`` feeds a numeric input vector; only that path keeps the old 0.0."""
    frame = await _recorder(SensorData(imu=PARTIAL)).capture_frame()
    assert frame.imu.roll == 1.5 and frame.imu.yaw == 0.0 and frame.imu.angular_vel_x == 0.0
    assert all(isinstance(getattr(frame.imu, name), float) for name in IMU_NUMBERS)
