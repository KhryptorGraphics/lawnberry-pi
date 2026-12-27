"""AI Inference Service for autonomous mowing control.

Runs the VLA (Vision-Language-Action) model: multi-modal sensor data in, steering, throttle and
blade out. The model runs on the Hailo-8L, and the camera service is the accelerator's only owner
(it runs the object detector on the same device): this service preprocesses a frame, sends the
tensors over the camera service's socket (``infer_vla``) and decodes what comes back. It never
opens the Hailo itself. Under ``SIM_MODE`` there is neither a Hailo nor a camera service, and a
simulated, reactive model stands in; nowhere else.

Tensor names. The distilled student has three inputs (``image``, ``sensors``, ``coverage_map``)
and three outputs (``steering``, ``throttle``, ``blade``); the compiled HEF names its vstreams
``<network>/<layer>``. ``VLAModelConfig.input_names`` / ``output_names`` map one to the other,
and the HEF's sidecar ``<hef>.json`` (schema ``lawnberry-vla/1``) sets them when there is one.
A HEF output that no name maps to is an error, never a default prediction. Image-like inputs are
NCHW in the student and NHWC on the HEF: they are transposed on the way out.

The three range slots of the sensor vector (once the ultrasonic array) carry the front ToF pair:
left, the nearer of the two, right, in cm, 500 where there is no reading
(``docs/ai-training-pipeline.md``). The model's own obstacle check reads the same ranges and is
skipped when no ToF is fitted; the obstacle guard at the lever chokepoint is separate.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from yard_perception.blind import LEFT_LENS_BLIND, sees_nothing

from ..core.observability import observability
from ..core.off_loop import bulk
from ..core.simulation import is_simulation_mode
from ..drivers.base import HardwareDriver
from ..models.action_prediction import (
    ActionPrediction,
    AIControlStatus,
    ControlMode,
    InferenceMetrics,
)
from ..models.mower_data_frame import MowerDataFrame
from ..nav.location_features import (
    COVERAGE_GRID_SIZE,
    gps_feature_vector,
)
from . import camera_ipc_client

logger = observability.get_logger(__name__)

#: The distilled student's tensors, as ``_preprocess`` and ``_postprocess`` name them.
VLA_INPUTS = ("image", "sensors", "coverage_map")
VLA_OUTPUTS = ("steering", "throttle", "blade")
#: Schema of the sidecar next to a VLA HEF that names its vstreams.
VLA_SPEC_SCHEMA = "lawnberry-vla/1"
#: The model's own obstacle check on the nearer ToF range: an obstacle, and a stop (throttle 0).
OBSTACLE_WARN_CM = 50.0
OBSTACLE_STOP_CM = 30.0
#: The IMU values the model reads; a frame missing one of them is not inferred.
_IMU_INPUTS = (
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


class MissingModelInput(ValueError):
    """A frame lacks one of the model's inputs; nothing is made up for it."""


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and math.isfinite(value)


def missing_model_input(frame: MowerDataFrame) -> str | None:
    """Why ``frame`` cannot be given to the model, or None when every input is there.

    The model reads the IMU (all nine values), GNSS position and the USB stereo camera's
    left-eye image. A frame without one of them is not inferred, and nothing is filled in:
    a zero IMU reads as a level mower facing north, a zero position as the far side of earth.
    A picture through a covered lens, or of the night, is no image: it would read as a free row.
    """
    imu = frame.imu
    if imu is None or not all(_finite(getattr(imu, name, None)) for name in _IMU_INPUTS):
        return "IMU not reading"
    gps = frame.gps
    if (
        gps is None
        or not (_finite(gps.latitude) and _finite(gps.longitude))
        or (gps.latitude == 0.0 and gps.longitude == 0.0)
    ):
        return "no GNSS position"
    if frame.stereo_left is None:
        return "no camera image"
    if sees_nothing(frame.stereo_left):
        return LEFT_LENS_BLIND
    return None


class VlaOutputError(RuntimeError):
    """The model's outputs cannot be read as steering, throttle and blade."""


def check_tensor_names(input_names: Any, output_names: Any) -> None:
    """Raise ``ValueError`` unless both maps name exactly the student's tensors, each to its
    own non-empty HEF vstream name."""
    for kind, names, wanted in (
        ("input_names", input_names, VLA_INPUTS),
        ("output_names", output_names, VLA_OUTPUTS),
    ):
        if not isinstance(names, Mapping) or set(names) != set(wanted):
            raise ValueError(f"{kind} must map exactly {list(wanted)}")
        values = list(names.values())
        if not all(isinstance(v, str) and v for v in values) or len(set(values)) != len(values):
            raise ValueError(f"{kind} must give each tensor a different, non-empty vstream name")


def load_vla_spec(hef_path: Path) -> tuple[dict[str, str], dict[str, str]] | None:
    """The tensor names in the HEF's sidecar ``<hef>.json``; None when it has none.

    Raises ``ValueError`` for a sidecar that is not ``lawnberry-vla/1`` or does not name
    exactly the student's tensors, and ``OSError`` for one that cannot be read.
    """
    sidecar = hef_path.with_suffix(".json")
    if not sidecar.exists():
        return None
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != VLA_SPEC_SCHEMA:
        raise ValueError(f"{sidecar} is not a {VLA_SPEC_SCHEMA} sidecar")
    inputs, outputs = data.get("input_names"), data.get("output_names")
    check_tensor_names(inputs, outputs)
    return dict(inputs), dict(outputs)


@dataclass
class VLAModelConfig:
    """Configuration for VLA model inference."""

    # Input specifications: the model's image input is the USB stereo camera's left eye
    # (``stereo_left``).
    rgb_input_size: tuple = (224, 224)
    normalize_images: bool = True
    image_mean: tuple = (0.485, 0.456, 0.406)  # ImageNet normalization
    image_std: tuple = (0.229, 0.224, 0.225)

    # Output specifications
    steering_bins: int = 21  # -1.0 to 1.0 in 0.1 steps
    throttle_bins: int = 11  # 0.0 to 1.0 in 0.1 steps

    # The HEF's vstream name of each of the student's tensors (module docstring). The defaults
    # are the student's own names; a compiled HEF's sidecar replaces them.
    input_names: dict[str, str] = field(default_factory=lambda: {n: n for n in VLA_INPUTS})
    output_names: dict[str, str] = field(default_factory=lambda: {n: n for n in VLA_OUTPUTS})

    # Safety thresholds
    min_confidence_threshold: float = 0.5
    obstacle_confidence_threshold: float = 0.7

    # Performance
    target_fps: float = 10.0
    max_inference_time_ms: float = 100.0


# Singleton instance holder
_service_instance: AIInferenceService | None = None
_service_lock = threading.Lock()


def get_ai_inference_service() -> AIInferenceService:
    """Get or create the singleton AIInferenceService instance."""
    global _service_instance
    with _service_lock:  # the AI page asks from a thread, navigation from the event loop
        if _service_instance is None:
            _service_instance = AIInferenceService()
        return _service_instance


class AIInferenceService(HardwareDriver):
    """AI inference service for autonomous mowing control.

    Runs the VLA model on the camera service's Hailo (``infer_vla``) and turns its outputs into
    control actions; simulated under ``SIM_MODE`` only.

    Features:
    - Async lifecycle management (HardwareDriver pattern)
    - The model on the Hailo-8L, through the accelerator's one owner (the camera service)
    - Input preprocessing pipeline, mapped onto the HEF's vstreams
    - Output postprocessing with confidence scoring
    - Performance metrics tracking
    - Safety override integration

    Example usage:
        service = AIInferenceService()
        await service.initialize()
        await service.start()

        # Inference loop
        prediction = await service.infer(sensor_frame)
        if prediction.confidence > 0.7:
            motor_commands = prediction.to_motor_commands()

        await service.stop()
    """

    # Relative to LAWNBERRY_DATA_DIR. Resolved at call time, not import time, so
    # the env var can be set/monkeypatched after this module loads.
    DEFAULT_MODEL_RELPATH = "models/lawnmower_vla.hef"

    @staticmethod
    def default_model_path() -> Path:
        """Default VLA model location, under `LAWNBERRY_DATA_DIR`."""
        base = os.getenv("LAWNBERRY_DATA_DIR", "./data")
        return Path(base) / AIInferenceService.DEFAULT_MODEL_RELPATH

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config)

        # Model configuration
        self._model_config = VLAModelConfig()
        if config:
            for key, value in config.items():
                if hasattr(self._model_config, key):
                    setattr(self._model_config, key, value)
        check_tensor_names(self._model_config.input_names, self._model_config.output_names)

        # Whether a front ToF sensor is fitted (``sensors.tof`` in hardware.yaml): without one
        # the model's own obstacle check has nothing to read and is skipped.
        fitted = self.config.get("tof_fitted")
        if fitted is None:
            from ..core.config_loader import ConfigLoader

            fitted = ConfigLoader().get()[0].tof_sensors
        self._tof_fitted = bool(fitted)

        self._model_loaded = False
        self._model_path: Path | None = None
        self._model_name = "lawnmower_vla"
        self._model_version = "1.0.0"
        # The camera service's VLA slot as last read (``vla_status``), and why it could not be
        # read; never set under SIM_MODE.
        self._vla: dict[str, Any] | None = None
        self._vla_error: str | None = None
        #: Why the model is not ready to drive (``enable``/``load_model`` refused), else None.
        self.not_ready_reason: str | None = None

        # State
        self._enabled = False
        self._control_mode = ControlMode.MANUAL
        self._frame_id = 0
        self._last_prediction: ActionPrediction | None = None
        self._last_prediction_time: float = 0.0

        # Metrics
        self._metrics = InferenceMetrics(
            model_name=self._model_name,
            target_fps=self._model_config.target_fps,
        )

        # Simulation state
        self._sim_steering = 0.0
        self._sim_throttle = 0.5
        self._sim_obstacle_counter = 0

    @property
    def hardware_available(self) -> bool:
        """True while the camera service runs this model on the Hailo (never under SIM_MODE)."""
        vla = self._vla
        return bool(vla and vla.get("state") == "active" and vla.get("hardware_available"))

    async def initialize(self) -> None:
        """Find the deployed model and, on hardware, have the camera service run it."""
        model_path = Path(self.config.get("model_path") or self.default_model_path()).absolute()

        # .exists() raises (rather than returning False) when a path component is
        # an unreachable mount -- treat that as "no model", same as absent.
        try:
            model_present = model_path.exists()
        except OSError as exc:
            logger.warning(
                "ai.model_path_unreadable",
                extra={"path": str(model_path), "error": str(exc)},
            )
            model_present = False

        if model_present:
            await self._take_model(model_path, reload=False)
        else:
            # No model deployed yet -- inference stays disabled until one is
            # loaded. Logged so a misconfigured path is distinguishable from an
            # intentionally model-less install.
            logger.warning(
                "ai.no_model_at_path",
                extra={"path": str(model_path), "hint": "deploy a .hef via POST /api/v2/ai/model"},
            )
            self._model_path = None
            self._model_loaded = False

        self._metrics.hardware_accelerated = self.hardware_available
        self._metrics.model_name = self._model_name
        self._metrics.model_version = self._model_version

        self.initialized = True

    async def start(self) -> None:
        """Start the inference service (the model itself runs in the camera service)."""
        self.running = True

    async def stop(self) -> None:
        """Stop the inference service."""
        self.running = False
        self._enabled = False

    async def health_check(self) -> dict[str, Any]:
        """Return health status."""
        await self.refresh_model_state()
        return {
            "service": "ai_inference",
            "initialized": self.initialized,
            "running": self.running,
            "enabled": self._enabled,
            "control_mode": self._control_mode.value,
            "model_loaded": self._model_loaded,
            "model_name": self._model_name,
            "model_version": self._model_version,
            "model_path": str(self._model_path) if self._model_path else None,
            "hailo": self._hailo_view(),
            "metrics": {
                "total_inferences": self._metrics.total_inferences,
                "success_rate": round(self._metrics.success_rate, 3),
                "avg_inference_ms": round(self._metrics.avg_inference_time_ms, 2),
                "current_fps": round(self._metrics.inferences_per_second, 1),
            },
        }

    def _hailo_view(self) -> dict[str, Any]:
        """Where the model runs, as the health check reports it."""
        if is_simulation_mode():
            return {"owner": "simulation", "hardware_available": False, "state": None}
        vla = self._vla or {}
        return {
            "owner": "camera service",
            "hardware_available": self.hardware_available,
            "state": vla.get("state"),
            "hef_path": vla.get("hef_path"),
            "error": vla.get("error") or self._vla_error,
            "device": vla.get("device"),
        }

    async def refresh_model_state(self) -> None:
        """Read the camera service's VLA slot again (hardware only: SIM has none)."""
        if is_simulation_mode():
            return
        try:
            self._vla, self._vla_error = await camera_ipc_client.vla_status(), None
        except camera_ipc_client.CameraServiceError as exc:
            self._vla, self._vla_error = None, str(exc)
        self._model_loaded = self._runs(self._model_path)
        self._metrics.hardware_accelerated = self.hardware_available

    def _runs(self, path: Path | None) -> bool:
        """True when the camera service runs the HEF at ``path`` now."""
        vla = self._vla
        return bool(
            path is not None
            and vla
            and vla.get("state") == "active"
            and vla.get("hef_path") == str(path)
        )

    async def _take_model(self, path: Path, *, reload: bool) -> bool:
        """Make ``path`` the model: its sidecar names, and on hardware the camera service runs
        it (loaded unless it already runs it, or always with ``reload``). True when ready;
        ``not_ready_reason`` says why not."""
        self._model_path = path
        try:
            names = await bulk.run(load_vla_spec, path)
        except (OSError, ValueError) as exc:
            self._model_loaded = False
            self.not_ready_reason = f"the model's sidecar is unusable: {exc}"
            return False
        if names is not None:
            self._model_config.input_names, self._model_config.output_names = names
        if is_simulation_mode():
            self._model_loaded = True
            self.not_ready_reason = None
            return True
        try:
            status = await camera_ipc_client.vla_status()
            if reload or status.get("state") != "active" or status.get("hef_path") != str(path):
                status = await camera_ipc_client.load_vla(str(path))
            self._vla, self._vla_error = status, None
        except camera_ipc_client.CameraServiceError as exc:
            self._vla, self._vla_error = None, str(exc)
        self._model_loaded = self._runs(path)
        self._metrics.hardware_accelerated = self.hardware_available
        self.not_ready_reason = None if self._model_loaded else self._camera_problem()
        return self._model_loaded

    def _camera_problem(self) -> str:
        """Why the camera service does not run the model, in words."""
        if self._vla is None:
            return f"the camera service cannot be asked: {self._vla_error}"
        state = self._vla.get("state")
        error = self._vla.get("error")
        return f"the camera service's VLA is {state}" + (f": {error}" if error else "")

    async def load_model(self, model_path: Path | str) -> bool:
        """Load a new VLA model.

        Args:
            model_path: Path to the .hef model file.

        Returns:
            True if the model is loaded (on hardware: the camera service runs it). False
            otherwise, with the reason in ``not_ready_reason``.
        """
        path = Path(model_path).absolute()
        if not path.exists():
            self.not_ready_reason = f"no model file at {path}"
            return False

        if not await self._take_model(path, reload=True):
            return False

        # Extract model info from filename
        stem = path.stem
        if "_v" in stem:
            parts = stem.rsplit("_v", 1)
            self._model_name = parts[0]
            self._model_version = parts[1] if len(parts) > 1 else "1.0.0"
        else:
            self._model_name = stem
            self._model_version = "1.0.0"
        return True

    async def enable(self) -> bool:
        """Enable AI control mode.

        On hardware the camera service must run the model now: its VLA slot is read again,
        and the model loaded again if the service lost it (a restart). ``not_ready_reason``
        says why when it does not.
        """
        if not self.initialized or not self.running:
            self.not_ready_reason = "the inference service is not running"
            return False
        if not is_simulation_mode():
            if self._model_path is None:
                self.not_ready_reason = "no VLA model is deployed"
                return False
            if not await self._take_model(self._model_path, reload=False):
                return False
        self.not_ready_reason = None
        self._enabled = True
        self._control_mode = ControlMode.AI_AUTONOMOUS
        return True

    async def disable(self) -> None:
        """Disable AI control mode."""
        self._enabled = False
        self._control_mode = ControlMode.MANUAL

    async def infer(
        self,
        frame: MowerDataFrame,
        coverage_grid: np.ndarray | None = None,
        datum: tuple[float, float] | None = None,
    ) -> ActionPrediction:
        """Run inference on sensor data.

        Args:
            frame: MowerDataFrame with current sensor readings.
            coverage_grid: Optional (G, G) already-mowed occupancy grid from the
                autonomous loop; zeros are used when omitted.
            datum: Optional (lat, lon) local-frame origin (the yard datum). When
                omitted, the frame's own position is used (self-relative), which
                keeps heading/speed/fix meaningful but zeroes the position.

        Returns:
            ActionPrediction with recommended control actions.

        Raises:
            RuntimeError: the service is not running, the camera service could not run the
                model (``CameraServiceError``) or its outputs cannot be read (``VlaOutputError``).
                A failed inference is counted, never replaced by a made-up prediction.
        """
        if not self.initialized or not self.running:
            raise RuntimeError("Service not initialized or not running")
        missing = missing_model_input(frame)
        if missing is not None:
            raise MissingModelInput(missing)

        # Preprocess inputs
        preprocess_start = time.perf_counter()
        model_inputs = self._preprocess(frame, coverage_grid, datum)
        preprocess_time = (time.perf_counter() - preprocess_start) * 1000

        # Run inference: the round trip the drive loop waits for
        inference_start = time.perf_counter()
        try:
            if is_simulation_mode():
                decision = await self._simulate_vla_inference(frame)
                inference_time = (time.perf_counter() - inference_start) * 1000
                postprocess_start = time.perf_counter()
                prediction = self._simulated_prediction(decision, frame)
            else:
                raw, _ = await camera_ipc_client.infer_vla(self._hef_inputs(model_inputs))
                inference_time = (time.perf_counter() - inference_start) * 1000
                postprocess_start = time.perf_counter()
                prediction = self._postprocess(self._model_outputs(raw), frame)
        except Exception:
            self._metrics.total_inferences += 1
            self._metrics.failed_inferences += 1
            raise
        postprocess_time = (time.perf_counter() - postprocess_start) * 1000

        # Update timing
        prediction.preprocessing_time_ms = preprocess_time
        prediction.inference_time_ms = inference_time
        prediction.postprocessing_time_ms = postprocess_time
        prediction.frame_id = self._frame_id
        prediction.model_name = self._model_name
        prediction.model_version = self._model_version

        # Update state
        self._frame_id += 1
        self._last_prediction = prediction
        self._last_prediction_time = time.time()

        # Update metrics
        self._metrics.update_with_prediction(prediction)

        return prediction

    def _preprocess(
        self,
        frame: MowerDataFrame,
        coverage_grid: np.ndarray | None = None,
        datum: tuple[float, float] | None = None,
    ) -> dict[str, np.ndarray]:
        """Preprocess sensor data into the deployed (distilled) model's inputs.

        Emits the three inputs the edge student consumes, under its own names:
        ``image`` (1, 3, H, W), ``sensors`` (1, 20) and ``coverage_map``
        (1, 1, G, G). The 20-d sensor vector is local-ENU GPS features
        (see nav.location_features.gps_feature_vector) + IMU(9) + the three range slots
        (front ToF left, nearer, right in cm, 500 without a reading), normalised identically
        to the training dataset so the model sees the same distribution it learned on.
        """
        inputs: dict[str, np.ndarray] = {}

        # USB stereo left eye, CHW to match the student's ONNX inputs.
        img = self._preprocess_image(frame.stereo_left, self._model_config.rgb_input_size)
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        inputs["image"] = img[np.newaxis, ...].astype(np.float32)  # (1, 3, H, W)

        # Sensor vector: local-ENU GPS features (8) + IMU (9) + range slots (3).
        if datum is None:
            datum = (frame.gps.latitude, frame.gps.longitude)  # self-relative fallback
        gps_feat = gps_feature_vector(frame.gps, datum)
        imu = frame.imu
        imu_feat = np.array(
            [
                imu.roll / 180.0,
                imu.pitch / 180.0,
                imu.yaw / 180.0,
                imu.linear_accel_x / 10.0,
                imu.linear_accel_y / 10.0,
                imu.linear_accel_z / 10.0,
                imu.angular_vel_x / 5.0,
                imu.angular_vel_y / 5.0,
                imu.angular_vel_z / 5.0,
            ],
            dtype=np.float32,
        )
        range_feat = np.array(frame.tof.range_slots_cm(), dtype=np.float32) / 100.0
        sensors = np.concatenate([gps_feat, imu_feat, range_feat]).astype(np.float32)
        inputs["sensors"] = sensors[np.newaxis, ...]  # (1, 20)

        # Coverage map (already-mowed grid); zeros when the loop hasn't supplied one.
        if coverage_grid is None:
            coverage_grid = np.zeros((COVERAGE_GRID_SIZE, COVERAGE_GRID_SIZE), dtype=np.float32)
        inputs["coverage_map"] = coverage_grid[np.newaxis, np.newaxis, ...].astype(np.float32)

        return inputs

    def _hef_inputs(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The student's inputs as the HEF takes them: named as its input vstreams, and the
        image-like (4-D, NCHW) ones in the HEF's NHWC layout."""
        names = self._model_config.input_names
        return {
            names[name]: (
                np.ascontiguousarray(tensor.transpose(0, 2, 3, 1)) if tensor.ndim == 4 else tensor
            )
            for name, tensor in inputs.items()
        }

    def _model_outputs(self, raw: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The HEF's outputs under the student's names, each flattened.

        Raises ``VlaOutputError`` for an output that no name maps, a mapped output that is
        missing, or one of the wrong size: a model whose outputs cannot be read must not
        drive, and nothing is filled in for it.
        """
        by_vstream = {vstream: name for name, vstream in self._model_config.output_names.items()}
        unmapped = sorted(set(raw) - set(by_vstream))
        if unmapped:
            raise VlaOutputError(f"HEF output(s) {unmapped} are not mapped by output_names")
        missing = sorted(set(by_vstream) - set(raw))
        if missing:
            raise VlaOutputError(f"the HEF gave no {missing}")
        outputs = {
            by_vstream[vstream]: np.asarray(tensor, dtype=np.float32).reshape(-1)
            for vstream, tensor in raw.items()
        }
        sizes = {
            "steering": self._model_config.steering_bins,
            "throttle": self._model_config.throttle_bins,
            "blade": 1,
        }
        for name, size in sizes.items():
            if outputs[name].size != size:
                raise VlaOutputError(
                    f"output {name!r} has {outputs[name].size} values; the decoder needs {size}"
                )
        return outputs

    def _preprocess_image(self, image: np.ndarray, target_size: tuple) -> np.ndarray:
        """Resize and normalize a single image.

        Uses OpenCV when available; falls back to PIL for simulation environments.
        """
        h, w = target_size

        try:
            import cv2

            resized = cv2.resize(image, (w, h))
            # Convert BGR to RGB
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        except ImportError:
            from PIL import Image

            # PIL expects HWC uint8 — image is already in that format; BGR to RGB like cv2
            pil_img = Image.fromarray(np.ascontiguousarray(image[..., ::-1]))
            pil_img = pil_img.resize((w, h), Image.BILINEAR)
            rgb = np.array(pil_img)

        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0

        if self._model_config.normalize_images:
            # Apply ImageNet normalization
            mean = np.array(self._model_config.image_mean, dtype=np.float32)
            std = np.array(self._model_config.image_std, dtype=np.float32)
            normalized = (normalized - mean) / std

        return normalized

    def _postprocess(
        self, outputs: Mapping[str, np.ndarray], frame: MowerDataFrame
    ) -> ActionPrediction:
        """Convert the model's outputs (under the student's names) to an ActionPrediction.

        Interprets the output tensors as discretized action probabilities and converts them
        to continuous control values.
        """
        steering_probs = outputs["steering"]
        throttle_probs = outputs["throttle"]
        blade_prob = outputs["blade"]

        # Decode steering from probability distribution
        steering_bins = np.linspace(-1.0, 1.0, self._model_config.steering_bins)
        steering_idx = np.argmax(steering_probs)
        steering = float(steering_bins[steering_idx])
        steering_conf = float(steering_probs.max())

        # Decode throttle
        throttle_bins = np.linspace(0.0, 1.0, self._model_config.throttle_bins)
        throttle_idx = np.argmax(throttle_probs)
        throttle = float(throttle_bins[throttle_idx])
        throttle_conf = float(throttle_probs.max())

        # Decode blade
        blade = bool(blade_prob[0] > 0.5)
        blade_conf = float(abs(blade_prob[0] - 0.5) * 2)

        confidence = (steering_conf + throttle_conf + blade_conf) / 3.0
        return self._checked(
            frame, steering, throttle, blade, confidence, steering_conf, throttle_conf, blade_conf
        )

    def _obstacle_check(self, frame: MowerDataFrame) -> tuple[bool, bool]:
        """(an obstacle, a stop) from the nearer front ToF range; both False when no ToF is
        fitted, as there is nothing to read. No reading reads as 500 cm: no obstacle here; the
        obstacle guard at the lever chokepoint holds on it by itself (it fails closed)."""
        if not self._tof_fitted:
            return False, False
        _, nearer, _ = frame.tof.range_slots_cm()
        return nearer < OBSTACLE_WARN_CM, nearer < OBSTACLE_STOP_CM

    def _checked(
        self,
        frame: MowerDataFrame,
        steering: float,
        throttle: float,
        blade: bool,
        confidence: float,
        steering_conf: float,
        throttle_conf: float,
        blade_conf: float,
    ) -> ActionPrediction:
        """The prediction after the model's own obstacle check: a stop is throttle 0."""
        obstacle_detected, stop = self._obstacle_check(frame)
        safety_override = False
        if stop:
            throttle = 0.0  # Stop if very close obstacle
            safety_override = True

        return ActionPrediction(
            steering=steering,
            throttle=throttle,
            blade=blade,
            confidence=confidence,
            steering_confidence=steering_conf,
            throttle_confidence=throttle_conf,
            blade_confidence=blade_conf,
            safety_override=safety_override,
            obstacle_detected=obstacle_detected,
            boundary_warning=False,
        )

    def _simulated_prediction(
        self, decision: Mapping[str, Any], frame: MowerDataFrame
    ) -> ActionPrediction:
        """A SIM_MODE decision through the same obstacle check as the model's outputs."""
        confidence = decision["confidence"]
        return self._checked(
            frame,
            decision["steering"],
            decision["throttle"],
            decision["blade"],
            confidence,
            confidence,
            confidence,
            confidence,
        )

    async def _simulate_vla_inference(self, frame: MowerDataFrame) -> dict[str, Any]:
        """Simulate VLA model inference (SIM_MODE only).

        Generates realistic-looking control predictions from the front ToF ranges without a
        real model.
        """
        # Simulate latency
        await asyncio.sleep(0.015)  # 15ms simulated inference

        # Simple reactive behavior simulation
        left, nearer, right = frame.tof.range_slots_cm()

        # Obstacle avoidance behavior
        if nearer < OBSTACLE_WARN_CM:
            self._sim_obstacle_counter += 1
            # Turn away from nearest obstacle
            steering = 0.5 if left < right else -0.5  # right when the left is nearer
            throttle = max(0.2, 0.5 * (nearer / OBSTACLE_WARN_CM))
        else:
            self._sim_obstacle_counter = 0
            # Nominal mowing: slight random variation
            steering = self._sim_steering + np.random.uniform(-0.1, 0.1)
            steering = max(-1.0, min(1.0, steering))
            self._sim_steering = steering * 0.9  # Decay toward center

            throttle = 0.6 + np.random.uniform(-0.1, 0.1)

        # Blade control: on unless obstacle very close
        blade = nearer > 20

        # Confidence decreases with uncertainty
        confidence = 0.85
        if nearer < OBSTACLE_STOP_CM:
            confidence = 0.7
        if self._sim_obstacle_counter > 5:
            confidence = 0.6

        return {
            "steering": float(steering),
            "throttle": float(throttle),
            "blade": blade,
            "confidence": confidence,
        }

    def get_status(self) -> AIControlStatus:
        """Get current AI control status."""
        prediction_age_ms = 0.0
        if self._last_prediction_time > 0:
            prediction_age_ms = (time.time() - self._last_prediction_time) * 1000

        return AIControlStatus(
            enabled=self._enabled,
            mode=self._control_mode,
            model_loaded=self._model_loaded,
            last_prediction=self._last_prediction.to_dict() if self._last_prediction else None,
            prediction_age_ms=prediction_age_ms,
            hailo_available=self.hardware_available,
            hailo_temperature=None,
            using_hardware=self.hardware_available,
            safety_engaged=self._last_prediction.safety_override
            if self._last_prediction
            else False,
            safety_reason="obstacle_detected"
            if (self._last_prediction and self._last_prediction.obstacle_detected)
            else None,
            success_rate=self._metrics.success_rate,
            avg_latency_ms=self._metrics.avg_inference_time_ms,
            current_fps=self._metrics.inferences_per_second,
        )

    def get_metrics(self) -> InferenceMetrics:
        """Get inference performance metrics."""
        return self._metrics

    def reset_metrics(self) -> None:
        """Reset performance metrics."""
        self._metrics = InferenceMetrics(
            model_name=self._model_name,
            model_version=self._model_version,
            target_fps=self._model_config.target_fps,
            hardware_accelerated=self.hardware_available,
        )


__all__ = [
    "AIInferenceService",
    "OBSTACLE_STOP_CM",
    "OBSTACLE_WARN_CM",
    "VLAModelConfig",
    "VLA_INPUTS",
    "VLA_OUTPUTS",
    "VLA_SPEC_SCHEMA",
    "VlaOutputError",
    "check_tensor_names",
    "get_ai_inference_service",
    "load_vla_spec",
]
