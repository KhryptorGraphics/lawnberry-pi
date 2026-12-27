"""Unit tests for AIInferenceService.

Tests the AI inference service for autonomous mowing control.
All tests run in simulation mode without requiring hardware.
"""

import os
from datetime import UTC, datetime

import numpy as np
import pytest

# Force simulation mode for all tests
os.environ["SIM_MODE"] = "1"

import json

from ai_frames import model_ready_frame

from backend.src.models.action_prediction import (
    ActionConfidence,
    ActionPrediction,
    AIControlStatus,
    ControlMode,
    InferenceMetrics,
)
from backend.src.models.mower_data_frame import (
    ControlAction,
    GPSData,
    IMUData,
    MotorState,
    MowerDataFrame,
    MowerState,
    PowerState,
    RTKFixType,
    ToFData,
    UltrasonicData,
)
from backend.src.nav.location_features import COVERAGE_GRID_SIZE
from backend.src.services.ai_inference_service import (
    VLA_SPEC_SCHEMA,
    AIInferenceService,
    MissingModelInput,
    VlaOutputError,
    get_ai_inference_service,
    load_vla_spec,
    missing_model_input,
)
from yard_perception.blind import LEFT_LENS_BLIND


@pytest.fixture
def service():
    """Create a fresh AIInferenceService instance for testing."""
    # Reset singleton
    import backend.src.services.ai_inference_service as module

    module._service_instance = None
    return AIInferenceService()


@pytest.fixture
def sample_frame():
    """Create a sample MowerDataFrame for testing."""
    return MowerDataFrame(
        timestamp=datetime.now(UTC),
        session_id="test-session-001",
        frame_id=42,
        stereo_left=np.random.randint(0, 255, (960, 1280, 3), dtype=np.uint8),
        stereo_right=np.random.randint(0, 255, (960, 1280, 3), dtype=np.uint8),
        pi_camera_rgb=np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8),
        gps=GPSData(
            latitude=37.7749,
            longitude=-122.4194,
            altitude=10.0,
            rtk_fix_type=RTKFixType.FIXED,
            hdop=0.8,
            num_satellites=14,
        ),
        imu=IMUData(
            roll=2.0,
            pitch=-1.5,
            yaw=45.0,
            linear_accel_x=0.1,
            linear_accel_y=0.0,
            linear_accel_z=9.8,
        ),
        ultrasonic=UltrasonicData(
            front_left_cm=150.0,
            front_center_cm=200.0,
            front_right_cm=175.0,
            min_distance_cm=150.0,
        ),
        tof=ToFData(left_mm=50.0, right_mm=52.0),
        motor=MotorState(
            wheel_speed_left=100.0,
            wheel_speed_right=100.0,
            blade_speed=3000.0,
            blade_enabled=True,
        ),
        action=ControlAction(steering=0.0, throttle=0.5, blade_command=True),
        power=PowerState(battery_voltage=25.2, battery_soc=85.0),
        mower_state=MowerState.MOWING,
    )


@pytest.fixture
def obstacle_frame():
    """Create a frame with a close obstacle."""
    frame = model_ready_frame()
    frame.tof = ToFData(left_mm=250.0, right_mm=1500.0)  # 25 cm on the left
    return frame


class TestAIInferenceServiceInitialization:
    """Tests for service initialization."""

    @pytest.mark.asyncio
    async def test_initialize_in_simulation_mode(self, service):
        """Test that service initializes in simulation mode."""
        await service.initialize()

        assert service.initialized is True
        # On hardware the model runs in the camera service; under SIM_MODE nowhere real.
        assert service.hardware_available is False
        assert (await service.health_check())["hailo"]["owner"] == "simulation"

    @pytest.mark.asyncio
    async def test_start_and_stop(self, service):
        """Test service start and stop lifecycle."""
        await service.initialize()
        await service.start()

        assert service.running is True

        await service.stop()

        assert service.running is False
        assert service._enabled is False

    @pytest.mark.asyncio
    async def test_enable_disable(self, service):
        """Test enabling and disabling AI control."""
        await service.initialize()
        await service.start()

        # Enable
        success = await service.enable()
        assert success is True
        assert service._enabled is True
        assert service._control_mode == ControlMode.AI_AUTONOMOUS

        # Disable
        await service.disable()
        assert service._enabled is False
        assert service._control_mode == ControlMode.MANUAL

    @pytest.mark.asyncio
    async def test_health_check(self, service):
        """Test health check returns expected structure."""
        await service.initialize()
        await service.start()

        health = await service.health_check()

        assert "service" in health
        assert health["service"] == "ai_inference"
        assert "initialized" in health
        assert health["initialized"] is True
        assert "running" in health
        assert health["running"] is True
        assert "hailo" in health
        assert "metrics" in health


class TestInference:
    """Tests for inference functionality."""

    @pytest.mark.asyncio
    async def test_inference_returns_valid_prediction(self, service, sample_frame):
        """Test that inference returns a valid ActionPrediction."""
        await service.initialize()
        await service.start()

        prediction = await service.infer(sample_frame)

        assert isinstance(prediction, ActionPrediction)
        assert -1.0 <= prediction.steering <= 1.0
        assert 0.0 <= prediction.throttle <= 1.0
        assert isinstance(prediction.blade, bool)
        assert 0.0 <= prediction.confidence <= 1.0
        assert prediction.inference_time_ms > 0
        # frame_id is an internal counter that increments with each inference
        assert prediction.frame_id >= 0

    @pytest.mark.asyncio
    async def test_inference_with_obstacle_triggers_safety(self, service, obstacle_frame):
        """Test that close obstacles affect predictions."""
        await service.initialize()
        await service.start()

        prediction = await service.infer(obstacle_frame)

        # The nearer front ToF range is 25 cm: an obstacle, and a stop (throttle 0)
        assert prediction.obstacle_detected is True
        assert prediction.safety_override is True
        assert prediction.throttle == 0.0

    @pytest.mark.asyncio
    async def test_multiple_inferences_update_metrics(self, service, sample_frame):
        """Test that multiple inferences update metrics correctly."""
        await service.initialize()
        await service.start()

        # Run several inferences
        for i in range(5):
            sample_frame.frame_id = i
            await service.infer(sample_frame)

        metrics = service.get_metrics()

        assert metrics.total_inferences == 5
        assert metrics.successful_inferences == 5
        assert metrics.avg_inference_time_ms > 0
        assert metrics.avg_confidence > 0

    @pytest.mark.asyncio
    async def test_inference_requires_running_service(self, service, sample_frame):
        """Test that inference fails if service not running."""
        await service.initialize()
        # Don't start the service

        with pytest.raises(RuntimeError, match="not initialized or not running"):
            await service.infer(sample_frame)


class TestActionPrediction:
    """Tests for ActionPrediction data class."""

    def test_action_prediction_bounds(self):
        """Test that prediction values are clamped to valid bounds."""
        prediction = ActionPrediction(
            steering=2.0,  # Should be clamped to 1.0
            throttle=-0.5,  # Should be clamped to 0.0
            blade=True,
            confidence=1.5,  # Should be clamped to 1.0
        )

        assert prediction.steering == 1.0
        assert prediction.throttle == 0.0
        assert prediction.confidence == 1.0

    def test_confidence_levels(self):
        """Test confidence level categorization."""
        high = ActionPrediction(steering=0, throttle=0.5, blade=True, confidence=0.95)
        assert high.confidence_level == ActionConfidence.HIGH

        medium = ActionPrediction(steering=0, throttle=0.5, blade=True, confidence=0.75)
        assert medium.confidence_level == ActionConfidence.MEDIUM

        low = ActionPrediction(steering=0, throttle=0.5, blade=True, confidence=0.55)
        assert low.confidence_level == ActionConfidence.LOW

        uncertain = ActionPrediction(steering=0, throttle=0.5, blade=True, confidence=0.3)
        assert uncertain.confidence_level == ActionConfidence.UNCERTAIN

    def test_to_motor_commands(self):
        """Test conversion to motor commands."""
        # Straight ahead
        prediction = ActionPrediction(steering=0.0, throttle=0.8, blade=True, confidence=0.9)
        commands = prediction.to_motor_commands()

        assert commands["left_speed"] == pytest.approx(0.8, rel=0.01)
        assert commands["right_speed"] == pytest.approx(0.8, rel=0.01)
        assert commands["blade_enabled"] is True

    def test_to_motor_commands_turn_right(self):
        """Test motor commands for right turn."""
        prediction = ActionPrediction(steering=0.5, throttle=0.6, blade=False, confidence=0.85)
        commands = prediction.to_motor_commands()

        # Right turn: left wheel faster than right
        assert commands["left_speed"] > commands["right_speed"]
        assert commands["blade_enabled"] is False

    def test_to_dict(self):
        """Test serialization to dictionary."""
        prediction = ActionPrediction(
            steering=0.25,
            throttle=0.6,
            blade=True,
            confidence=0.88,
            inference_time_ms=15.5,
        )
        d = prediction.to_dict()

        assert d["steering"] == 0.25
        assert d["throttle"] == 0.6
        assert d["blade"] is True
        assert d["confidence"] == 0.88
        assert d["inference_time_ms"] == 15.5
        assert "confidence_level" in d


class TestInferenceMetrics:
    """Tests for InferenceMetrics tracking."""

    def test_update_with_prediction(self):
        """Test metrics update with predictions."""
        metrics = InferenceMetrics(model_name="test", target_fps=10.0)

        prediction = ActionPrediction(
            steering=0.0,
            throttle=0.5,
            blade=True,
            confidence=0.9,
            inference_time_ms=12.0,
            preprocessing_time_ms=2.0,
            postprocessing_time_ms=1.0,
        )

        metrics.update_with_prediction(prediction)

        assert metrics.total_inferences == 1
        assert metrics.successful_inferences == 1
        assert metrics.avg_inference_time_ms == 12.0
        assert metrics.high_confidence_count == 1

    def test_success_rate_calculation(self):
        """Test success rate calculation."""
        metrics = InferenceMetrics()

        # No inferences
        assert metrics.success_rate == 0.0

        # Add successful predictions
        for _i in range(8):
            pred = ActionPrediction(steering=0, throttle=0.5, blade=True, confidence=0.8)
            pred.inference_time_ms = 10.0
            metrics.update_with_prediction(pred)

        # Add failed predictions
        for _i in range(2):
            metrics.update_with_prediction(
                ActionPrediction(steering=0, throttle=0, blade=False, confidence=0.8), success=False
            )

        assert metrics.success_rate == pytest.approx(0.8, rel=0.01)


class TestSingleton:
    """Tests for singleton pattern."""

    def test_get_ai_inference_service_returns_same_instance(self):
        """Test that get_ai_inference_service returns the same instance."""
        # Reset singleton
        import backend.src.services.ai_inference_service as module

        module._service_instance = None

        service1 = get_ai_inference_service()
        service2 = get_ai_inference_service()

        assert service1 is service2


class TestPreprocessing:
    """Tests for input preprocessing."""

    @pytest.mark.asyncio
    async def test_a_frame_missing_an_input_is_refused_never_padded(self, service):
        """Nothing is made up for a missing input: such a frame is not inferred."""
        await service.initialize()
        await service.start()
        no_imu = model_ready_frame()
        no_imu.imu = IMUData(roll=None)
        no_gnss = model_ready_frame()
        no_gnss.gps = GPSData()
        no_image = model_ready_frame()
        no_image.stereo_left = None

        assert missing_model_input(model_ready_frame()) is None
        assert missing_model_input(no_imu) == "IMU not reading"
        assert missing_model_input(no_gnss) == "no GNSS position"
        assert missing_model_input(no_image) == "no camera image"
        pi_only = model_ready_frame()
        pi_only.stereo_left = None
        pi_only.pi_camera_rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        assert missing_model_input(pi_only) == "no camera image"
        covered = model_ready_frame()
        covered.stereo_left = np.full((48, 64, 3), 3, dtype=np.uint8)
        assert missing_model_input(covered) == LEFT_LENS_BLIND

        for frame in (no_imu, no_gnss, no_image, pi_only, covered):
            with pytest.raises(MissingModelInput):
                await service.infer(frame)
        assert service.get_metrics().total_inferences == 0

    def test_preprocess_uses_usb_stereo_left_eye(self, service):
        service._model_config.rgb_input_size = (1, 1)
        service._model_config.normalize_images = False
        frame = model_ready_frame()
        frame.stereo_left = np.array([[[0, 0, 255]]], dtype=np.uint8)
        frame.pi_camera_rgb = np.array([[[255, 0, 0]]], dtype=np.uint8)

        image = service._preprocess(frame)["image"]

        assert np.array_equal(image[0, :, 0, 0], np.array([1.0, 0.0, 0.0], dtype=np.float32))

    @pytest.mark.asyncio
    async def test_preprocessing_normalizes_sensor_values(self, service, sample_frame):
        """Test that sensor values are properly normalized."""
        await service.initialize()

        inputs = service._preprocess(sample_frame)

        # 20 sensor features: local-ENU GPS (8) + IMU (9) + ultrasonic (3).
        sensors = inputs["sensors"]
        assert sensors.shape[-1] == 20
        # All values should be roughly in [-1, 1] range
        assert np.all(sensors >= -2.0)
        assert np.all(sensors <= 2.0)


class TestStatus:
    """Tests for status reporting."""

    @pytest.mark.asyncio
    async def test_get_status(self, service):
        """Test status reporting."""
        await service.initialize()
        await service.start()

        status = service.get_status()

        assert isinstance(status, AIControlStatus)
        assert status.enabled is False
        assert status.mode == ControlMode.MANUAL
        assert status.model_loaded is False  # No VLA model in tests

    @pytest.mark.asyncio
    async def test_status_after_inference(self, service, sample_frame):
        """Test status includes last prediction."""
        await service.initialize()
        await service.start()

        await service.infer(sample_frame)

        status = service.get_status()

        assert status.last_prediction is not None
        assert status.prediction_age_ms >= 0


def test_a_model_run_that_outputs_nan_probabilities_yields_a_neutral_prediction(
    service, sample_frame
):
    """The real decode path: NaN tensors give argmax index 0 and a NaN confidence (audit round 3).

    ``ActionPrediction`` used to clamp that confidence to 1.0, so the run steered and drove on a
    garbage model with full confidence.
    """
    outputs = {
        "steering": np.full(service._model_config.steering_bins, np.nan, dtype=np.float32),
        "throttle": np.full(service._model_config.throttle_bins, np.nan, dtype=np.float32),
        "blade": np.array([np.nan], dtype=np.float32),
    }

    prediction = service._postprocess(outputs, sample_frame)

    assert prediction.confidence == 0.0 and prediction.throttle == 0.0
    assert prediction.steering == 0.0 and prediction.blade is False
    assert prediction.safety_override is True and prediction.unusable is True


# ------------------------------------------------- tensor names and layout (WP9 item 2)

_HEF_INPUTS = {
    "image": "vla/input_layer1",
    "sensors": "vla/input_layer2",
    "coverage_map": "vla/input_layer3",
}
_HEF_OUTPUTS = {"steering": "vla/fc1", "throttle": "vla/fc2", "blade": "vla/fc3"}


def _hef_named(tof_fitted: bool = True) -> AIInferenceService:
    return AIInferenceService(
        {"input_names": _HEF_INPUTS, "output_names": _HEF_OUTPUTS, "tof_fitted": tof_fitted}
    )


def test_inputs_go_out_under_the_hef_names_in_nhwc():
    svc = _hef_named()
    inputs = svc._preprocess(model_ready_frame(), datum=(40.0, -83.0))
    hef = svc._hef_inputs(inputs)

    assert set(hef) == set(_HEF_INPUTS.values())
    assert hef["vla/input_layer1"].shape == (1, 224, 224, 3)  # NCHW (1, 3, 224, 224) -> NHWC
    np.testing.assert_array_equal(hef["vla/input_layer1"][0, 5, 7], inputs["image"][0, :, 5, 7])
    assert hef["vla/input_layer3"].shape == (1, COVERAGE_GRID_SIZE, COVERAGE_GRID_SIZE, 1)
    assert hef["vla/input_layer2"].shape == (1, 20)


def test_outputs_are_read_under_their_mapped_names():
    svc = _hef_named()
    steering = np.zeros((1, 21), np.float32)
    steering[0, 15] = 0.9
    throttle = np.zeros((1, 11), np.float32)
    throttle[0, 6] = 0.8
    raw = {"vla/fc1": steering, "vla/fc2": throttle, "vla/fc3": np.array([[0.9]], np.float32)}

    prediction = svc._postprocess(svc._model_outputs(raw), model_ready_frame())

    assert prediction.steering == pytest.approx(0.5)
    assert prediction.throttle == pytest.approx(0.6)
    assert prediction.blade is True


def test_an_output_no_name_maps_is_an_error_not_a_default():
    svc = _hef_named()
    raw = {
        "vla/fc1": np.zeros((1, 21), np.float32),
        "vla/fc2": np.zeros((1, 11), np.float32),
        "vla/fc3": np.zeros((1, 1), np.float32),
        "vla/extra": np.zeros((1, 4), np.float32),
    }
    with pytest.raises(VlaOutputError, match="vla/extra"):
        svc._model_outputs(raw)
    del raw["vla/extra"], raw["vla/fc3"]
    with pytest.raises(VlaOutputError, match="vla/fc3"):
        svc._model_outputs(raw)


def test_tensor_name_maps_name_exactly_the_students_tensors():
    with pytest.raises(ValueError, match="output_names"):
        AIInferenceService({"output_names": {"steering": "a/b", "throttle": "a/c"}})
    with pytest.raises(ValueError, match="different"):
        AIInferenceService({"input_names": {"image": "a/b", "sensors": "a/b", "coverage_map": "c"}})


def test_the_hef_sidecar_names_the_vstreams(tmp_path):
    hef = tmp_path / "vla.hef"
    hef.write_bytes(b"\0")
    sidecar = hef.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {"schema": VLA_SPEC_SCHEMA, "input_names": _HEF_INPUTS, "output_names": _HEF_OUTPUTS}
        )
    )
    assert load_vla_spec(hef) == (_HEF_INPUTS, _HEF_OUTPUTS)
    sidecar.write_text(json.dumps({"schema": "something-else/1"}))
    with pytest.raises(ValueError, match="sidecar"):
        load_vla_spec(hef)


# ----------------------------------------------------- the range slots (WP9 item 3)


def test_the_range_slots_carry_the_front_tof_in_cm_and_500_without_a_reading():
    svc = _hef_named()
    frame = model_ready_frame()
    frame.tof = ToFData(left_mm=1200.0, right_mm=800.0)
    sensors = svc._preprocess(frame, datum=(40.0, -83.0))["sensors"][0]
    np.testing.assert_allclose(sensors[-3:], [1.2, 0.8, 0.8])  # left, nearer, right (m)

    frame.tof = ToFData()  # no reading on either side
    sensors = svc._preprocess(frame, datum=(40.0, -83.0))["sensors"][0]
    np.testing.assert_allclose(sensors[-3:], [5.0, 5.0, 5.0])


async def test_the_models_obstacle_check_is_skipped_without_a_fitted_tof():
    near = model_ready_frame()
    near.tof = ToFData(left_mm=200.0, right_mm=200.0)
    fitted, unfitted = _hef_named(tof_fitted=True), _hef_named(tof_fitted=False)
    for svc in (fitted, unfitted):
        await svc.initialize()
        await svc.start()

    assert (await fitted.infer(near)).safety_override is True
    skipped = await unfitted.infer(near)
    assert skipped.obstacle_detected is False
    assert skipped.safety_override is False
