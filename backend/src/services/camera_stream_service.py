"""
Camera Stream Service for LawnBerry Pi v2
Manages camera capture, streaming, and IPC communication
"""

import asyncio
import base64
import inspect
import io
import json
import logging
import os
import re
import signal
import socket
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from yard_perception.blind import LEFT_LENS_BLIND, sees_nothing

from ..core.observability import observability
from ..core.simulation import is_simulation_mode
from ..drivers.ai.hailo_driver import HailoDevice, HailoDriver
from ..drivers.ai.tensor_wire import TensorWireError, decode_tensors, encode_tensors
from ..drivers.ai.yolo26 import (
    DetectorSpec,
    Letterbox,
    decode_looks,
    letterbox_params,
    load_detector_spec,
    looks,
)
from ..models.camera_stream import (
    CameraFrame,
    CameraMode,
    CameraStream,
    FrameFormat,
    FrameMetadata,
    PictureControls,
    StreamQuality,
    StreamStatistics,
)
from .camera_ipc_client import capture_age_s
from .stereo_depth import DEFAULT_SETTINGS as DEPTH_SETTINGS
from .stereo_depth import DepthResult, DepthUnavailable, StereoDepth

# Try to import camera libraries with fallbacks for SIM_MODE

#: The picture controls the GUI exposes and the libcamera control each maps to on the CSI
#: camera. Their units are the settings' own: -1..1 for the tone controls, EV for exposure.
PICAMERA_CONTROL_NAMES = {
    "brightness": "Brightness",
    "contrast": "Contrast",
    "saturation": "Saturation",
    "sharpness": "Sharpness",
    "exposure_ev": "ExposureValue",
}

#: The same controls on the USB pair: the V4L2 control name and the OpenCV property that
#: writes it. V4L2 ranges are per-driver, so the value is normalized onto the range read from
#: the device (:func:`parse_v4l2_controls`).
#: Every picture control an operator can set. ``gain`` is USB-only: on the CSI camera
#: auto-exposure owns it (see ``_apply_picture_controls``).
PICTURE_CONTROLS = (*PICAMERA_CONTROL_NAMES, "gain", "gamma", "stereo_brightness")

#: The fields only the CSI camera takes. ``brightness`` is its tone offset and ``exposure_ev``
#: its exposure compensation; the USB pair is metered by its own driver.
CSI_PICTURE_FIELDS = frozenset({"brightness", "contrast", "saturation", "sharpness", "exposure_ev"})
#: The fields the USB pair takes. ``stereo_brightness`` is its brightness -- never the CSI
#: camera's ``brightness`` -- and ``gain``/``gamma`` are its own levers.
STEREO_PICTURE_FIELDS = frozenset(
    {"stereo_brightness", "contrast", "saturation", "sharpness", "gain", "gamma"}
)
#: The tone controls whose native range is not the settings' -1..1: normalized through the
#: camera's own (minimum, default, maximum), so 0 means the native default, never native zero.
PICAMERA_PIECEWISE = frozenset({"contrast", "saturation", "sharpness"})

USB_CONTROL_NAMES = {
    "brightness": ("brightness", "CAP_PROP_BRIGHTNESS"),
    "gain": ("gain", "CAP_PROP_GAIN"),
    "gamma": ("gamma", "CAP_PROP_GAMMA"),
    "contrast": ("contrast", "CAP_PROP_CONTRAST"),
    "saturation": ("saturation", "CAP_PROP_SATURATION"),
    "sharpness": ("sharpness", "CAP_PROP_SHARPNESS"),
}

#: The settings a change to which needs the camera reconfigured rather than adjusted in place.
GEOMETRY_SETTINGS = frozenset({"width", "height", "framerate", "format", "buffer_size"})

#: One ``v4l2-ctl --list-ctrls`` line: ``brightness 0x00980900 (int) : min=-64 max=64 ...``.
_V4L2_LINE = re.compile(r"^\s*([a-z0-9_]+)\s+0x[0-9a-fA-F]+\s+\(\w+\)\s*:\s*(.+)$")
_V4L2_RANGE = re.compile(r"\bmin=(-?\d+)\b.*?\bmax=(-?\d+)\b")
_V4L2_DEFAULT = re.compile(r"\bdefault=(-?\d+)\b")


def picamera_control_values(
    values: dict[str, float],
    controls: Any | None = None,
    ranges: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[dict[Any, float], dict[str, str]]:
    """``({ControlId: value}, {name: why it was not applied})`` for the controls this build has.

    The control ids are looked up on ``libcamera.controls`` rather than hard-coded: the
    Raspberry Pi tuning controls are not in every libcamera build, and a missing one must be
    reported to the operator, not raise on a build without it.

    ``ranges`` is picamera2's ``camera_controls`` (``{name: (min, max, default)}``). Contrast,
    saturation and sharpness are normalized settings mapped piecewise through the native
    default -- native zero is usually not neutral there -- while Brightness and ExposureValue
    are already in the units libcamera advertises and are passed through, checked against it.
    """
    if controls is None:
        try:
            from libcamera import controls as libcamera_controls  # noqa: PLC0415
        except ImportError:
            return {}, {name: "libcamera is not installed" for name in values}
        controls = libcamera_controls
    applied: dict[Any, float] = {}
    refused: dict[str, str] = {}
    for name, value in values.items():
        if name not in PICAMERA_CONTROL_NAMES:
            # A USB-only control: libcamera's AE owns the analogue gain, so setting it would be
            # undone on the next exposure adjustment. Exposure compensation is the lever here.
            refused[name] = (
                "auto-exposure owns the gain on the CSI camera; use exposure_ev"
                if name == "gain"
                else "this camera backend has no such control"
            )
            continue
        control = getattr(controls, PICAMERA_CONTROL_NAMES[name], None)
        if control is None:
            refused[name] = f"this libcamera build has no {PICAMERA_CONTROL_NAMES[name]} control"
            continue
        # picamera2's set_controls resolves *names*; a ControlId key raises
        # "'ControlId' object has no attribute 'startswith'" (seen on the Pi, 2026-12-10).
        key = getattr(control, "name", None) or PICAMERA_CONTROL_NAMES[name]
        native = float(value)
        span = (ranges or {}).get(key) or (ranges or {}).get(PICAMERA_CONTROL_NAMES[name])
        if span is not None:
            low, high, default = (float(part) for part in span)
            if name in PICAMERA_PIECEWISE:
                # 0 -> the camera's own default; -1/+1 -> its own minimum/maximum.
                native = default + value * (default - low if value < 0 else high - default)
            elif not low <= native <= high:
                refused[name] = f"{native:g} is outside this camera's {key} range {low:g}..{high:g}"
                continue
        applied[key] = native
    return applied, refused


def parse_v4l2_controls(text: str) -> dict[str, tuple[int, int | None, int]]:
    """``{control: (min, default, max)}`` from ``v4l2-ctl --list-ctrls`` output.

    ``default`` is None for a line that does not print one.
    """
    ranges: dict[str, tuple[int, int | None, int]] = {}
    for line in text.splitlines():
        match = _V4L2_LINE.match(line)
        if match is None:
            continue
        span = _V4L2_RANGE.search(match.group(2))
        if span is not None:
            default = _V4L2_DEFAULT.search(match.group(2))
            ranges[match.group(1)] = (
                int(span.group(1)),
                int(default.group(1)) if default else None,
                int(span.group(2)),
            )
    return ranges


#: UVC exposes the tone controls as 16-bit integers that drivers publish as 0..255. When
#: ``v4l2-ctl`` is not installed (it is not on the Pi today) this is the range assumed, and the
#: report says so: a driver that refuses the value answers False from ``set()``, so an assumed
#: range can be wrong but never silently accepted.
UVC_DEFAULT_RANGE = (0, 255)


def usb_control_values(
    values: dict[str, float],
    ranges: dict[str, tuple[int, int | None, int]],
    required: frozenset[str] = frozenset(),
    defaults: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, str]]:
    """``({CAP_PROP: int}, {name: why it was not applied})`` for the USB pair.

    A -1..1 setting is mapped piecewise through the camera's own ``(minimum, default,
    maximum)``, the rule the CSI side documents (``PICAMERA_PIECEWISE``): 0.0 is the camera's
    DEFAULT, -1.0 its minimum and +1.0 its maximum, each side interpolated on its own. A range
    whose default is not in the middle (sharpness 1..100, default 2) is therefore neutral at
    0.0. The default is the camera's (``ranges``); when it did not report one, ``defaults``
    (``camera.stereo.controls`` of config/hardware.yaml) names it; when neither does, the
    control is not written, because a guessed middle is the defect this replaced (0.0 used to
    write gain 4, gamma 200 and sharpness 50). Exposure is not mapped: the USB pair meters
    automatically and its V4L2 exposure is in line units, not EV.

    ``required`` names controls whose real range must be known before writing: brightness is
    one (the pair's own lever), and an assumed range could report a value the device clamped.
    A field absent from ``values`` is left alone.
    """
    applied: dict[str, int] = {}
    refused: dict[str, str] = {}
    assumed: list[str] = []
    fallback = defaults or {}
    for name, (control, prop) in USB_CONTROL_NAMES.items():
        if name not in values:
            continue
        span = ranges.get(control)
        if span is None and control in required:
            refused[control] = (
                f"the driver's {control} range could not be read (v4l2-ctl is absent or "
                "reported no such control), so no value was written"
            )
            continue
        known: int | None
        if span is None:
            # No driver answer and no v4l2-ctl: use the UVC default range and say so.
            (low, high), known = UVC_DEFAULT_RANGE, None
            assumed.append(control)
        else:
            low, known, high = span
        default = known if known is not None else fallback.get(control)
        if default is None:
            refused[control] = (
                f"the camera reported no default for {control} and camera.stereo.controls "
                "names none, so no value was written"
            )
            continue
        default = min(max(int(default), low), high)
        setting = max(-1.0, min(1.0, float(values[name])))
        reach = (default - low) if setting < 0 else (high - default)
        applied[prop] = int(round(default + setting * reach))
    if assumed:
        refused["range"] = (
            "v4l2-ctl reported no such control (or could not be run), so these were mapped "
            "onto the UVC default range 0..255: " + ", ".join(assumed)
        )
    if "exposure_ev" in values:
        refused["exposure_ev"] = (
            "the USB pair meters automatically and its V4L2 exposure is not in EV; "
            "use brightness on this camera"
        )
    return applied, refused


logger = observability.get_logger(__name__)

try:
    import cv2

    OPENCV_AVAILABLE = True
except Exception as exc:  # catch ABI mismatches as well
    OPENCV_AVAILABLE = False
    logger.warning(
        "OpenCV unavailable; camera service using simulation mode",
        extra={"library": "opencv", "error": str(exc)},
    )
    if "numpy" in str(exc).lower():
        logger.info(
            "OpenCV import failed due to numpy ABI mismatch",
            extra={"hint": "ensure numpy < 2.0 or rebuild OpenCV against installed version"},
        )

try:
    from picamera2 import Picamera2

    PICAMERA_AVAILABLE = True
except Exception as exc:
    PICAMERA_AVAILABLE = False
    logger.warning(
        "PiCamera2 unavailable; falling back to OpenCV or simulation",
        extra={"library": "picamera2", "error": str(exc)},
    )

# One IPC line, request or response: an ``infer_vla`` request carries a 224x224x3 float32 frame
# (0.8 MB in base64) and every frame broadcast is a base64 JPEG.
IPC_LINE_LIMIT = 8 * 1024 * 1024
# The two models on the process's one Hailo VDevice (``HailoDevice`` slots).
DETECTOR_SLOT = "detector"
VLA_SLOT = "vla"


class _NothingToSee(Exception):
    """The picture holds nothing to see (``yard_perception.blind``): it is not analysed."""


class CameraStreamService:
    """
    Camera stream service with IPC support for multi-process architecture.
    Handles camera capture, frame processing, and client management.
    """

    def __init__(self, sim_mode: bool = False):
        self.sim_mode = sim_mode or is_simulation_mode()
        self.stream = CameraStream()
        self.clients: set[asyncio.StreamWriter] = set()
        # Not /tmp: lawnberry-camera.service and lawnberry-backend.service
        # both run with PrivateTmp=true, so each gets its own isolated /tmp
        # -- a socket there would be invisible across units. This path is
        # under ReadWritePaths on both services' systemd units.
        # The same path the backend's client resolves, so LAWNBERRY_DATA_DIR moves both ends.
        from .camera_ipc_client import socket_path  # noqa: PLC0415 - avoids an import cycle

        self.socket_path = socket_path()
        self.frame_callbacks: list[Callable[[CameraFrame], None]] = []

        # Threading for camera capture
        self.capture_thread: threading.Thread | None = None
        self.capture_active = False
        self.frame_queue: asyncio.Queue[CameraFrame] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._last_queue_warning = 0.0

        # IPC server
        self.ipc_server: asyncio.Server | None = None
        self._socket_owned = False
        self.running = False

        # Camera backend
        self.camera = None
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.hardware_available = False

        # AI frame analysis: an optional decoupled consumer analyzer plus a lazily-created
        # on-board Hailo object detector (YOLO26 HEF + sidecar spec). Its input is the USB
        # stereo camera's left eye (``_stereo_feed_loop``); the Pi Camera v2 stream this
        # service also serves feeds the Libre Alta's NPU detector, not the Hailo.
        self._ai_analyzer: Callable[[CameraFrame], Any] | None = None
        # The process's one Hailo VDevice: the detector and the VLA both run on it, so this
        # service is the accelerator's only owner (the backend infers through ``infer_vla``).
        self._hailo = HailoDevice()
        self._ai_detector: Any = None
        self._ai_detector_lock = asyncio.Lock()
        self._ai_spec: DetectorSpec | None = None
        # unloaded | active | failed | released
        self._ai_detector_state: str = "unloaded"
        self._ai_detector_error: str | None = None
        # Single worker: the Hailo pipeline is not re-entrant.
        self._ai_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hailo")
        self._ai_infer_failures = 0
        self._ai_blind_at = float("-inf")  # when the last picture with nothing to see came
        # The newest frame whose AI analysis finished: what ``get_detections`` reports.
        self._last_ai_frame: CameraFrame | None = None
        # The backend's VLA model, loaded on request (``load_vla``): unloaded | active | failed
        self._vla: Any = None
        self._vla_lock = asyncio.Lock()
        self._vla_state: str = "unloaded"
        self._vla_hef: str | None = None
        self._vla_error: str | None = None
        # The USB stereo camera, opened by this service alone (its only owner): the detector's
        # eye. unconfigured | disabled | active | failed
        self._stereo_config: dict[str, Any] = {}
        self._stereo_driver: Any = None
        self._stereo_task: asyncio.Task | None = None
        self._stereo_state: str = "unconfigured"
        self._stereo_error: str | None = None
        self._stereo_frame: Any = None  # the newest StereoFrame
        self._stereo_captured_ms: int | None = None  # monotonic ms when it arrived
        self._stereo_sequence = 0
        # One worker: opening, reading and releasing the camera never overlap.
        self._stereo_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stereo")
        # The depth view (``get_stereo_depth``): computed only when a viewer asks, on a worker of
        # its own so a match never delays a camera read, and shared by every viewer.
        self._depth_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stereo-depth")
        self._depth_lock = asyncio.Lock()
        self._depth_engine: StereoDepth | None = None
        self._depth_cache: _DepthFrame | None = None
        self._depth_sequence = 0
        self._depth_error: str | None = None

        # Frame storage
        #: Per-device V4L2 ranges, read once: they do not change while the camera runs.
        self._v4l2_range_cache: dict[str, dict[str, tuple[int, int | None, int]]] = {}
        # Picture patches are serialized: two slider writes must not interleave, and a
        # rollback must not race the patch it is undoing.
        self._picture_lock = asyncio.Lock()
        # Each device's last accepted picture report, kept apart so applying one device never
        # drops the other's state from the operator-visible report.
        self._picture_halves: dict[str, dict[str, Any]] = {
            "csi": {"applied": {}, "refused": {}},
            "stereo": {"applied": {}, "refused": {}, "readback": {}, "effective": {}},
        }
        self.storage_dir = Path("data/camera")
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        try:
            timeout_raw = float(os.getenv("CAMERA_STREAM_CLIENT_TIMEOUT", "0.25"))
        except ValueError:
            timeout_raw = 0.25
        self._client_drain_timeout = max(0.05, min(timeout_raw, 5.0))
        self._enqueue_timeout = 1.0

    async def initialize(self) -> bool:
        """Initialize camera service and IPC."""
        try:
            logger.info(f"Initializing camera service (SIM_MODE={self.sim_mode})")
            self.loop = asyncio.get_running_loop()

            # An operator's saved picture settings outrank the factory defaults, so they are in
            # place before the camera opens.
            self._load_saved_picture()

            # Initialize camera backend
            if not self.sim_mode:
                self._apply_hardware_primary_config()
                success = await self._initialize_camera()
                if not success:
                    logger.warning("Camera initialization failed; enabling simulation fallback")
                    self.sim_mode = True
                    self.stream.capabilities.sensor_type = "Simulated Camera"

            # Set up IPC socket
            await self._setup_ipc_server()

            # Start with OFFLINE; start_streaming() will flip to STREAMING when appropriate
            self.stream.mode = CameraMode.OFFLINE
            self.running = True
            self._start_stereo_feed()

            logger.info("Camera service initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Camera service initialization failed: {e}")
            return False

    def _apply_hardware_primary_config(self) -> None:
        """Apply hardware.yaml primary capture settings before opening the camera."""
        try:
            from ..core.config_loader import ConfigLoader

            hardware, _ = ConfigLoader().load()
            primary = hardware.camera.primary
        except Exception as exc:
            logger.warning("Could not load primary camera hardware settings: %s", exc)
            return

        if primary is None:
            return

        for name in ("width", "height", "framerate"):
            value = getattr(primary, name, None)
            if value is not None:
                setattr(self.stream.configuration, name, value)

    def _picture_values(self) -> dict[str, float]:
        """The picture controls as the configuration currently holds them."""
        configuration = self.stream.configuration
        return {name: float(getattr(configuration, name, 0.0) or 0.0) for name in PICTURE_CONTROLS}

    #: The picture controls live beside the frames, so a slider survives a restart.
    PICTURE_STORE_NAME = "camera_picture.json"
    #: ``v4l2-ctl --list-ctrls`` opens the device; while it streams the answer can be slow.
    V4L2_PROBE_TIMEOUT_S = 10.0

    def _picture_store_path(self) -> Path:
        from .camera_ipc_client import DEFAULT_DATA_DIR  # noqa: PLC0415 - one default, one place

        base = os.getenv("LAWNBERRY_DATA_DIR") or DEFAULT_DATA_DIR
        return Path(base) / self.PICTURE_STORE_NAME

    def _load_saved_picture(self) -> None:
        """Restore the last picture controls an operator applied; a bad file is ignored."""
        path = self._picture_store_path()
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            logger.warning("Saved camera picture controls unreadable (%s): %s", path, exc)
            return
        if not isinstance(saved, dict):
            logger.warning("Saved camera picture controls are not an object: %s", path)
            return
        restored: dict[str, float] = {}
        for name in PICTURE_CONTROLS:
            value = saved.get(name)
            if value is None:
                # A store written before a control existed: that control keeps its neutral
                # default (stereo_brightness starts at 0, never the CSI brightness in the file).
                continue
            try:
                validated = PictureControls.model_validate({name: value})
            except ValueError:
                logger.warning(
                    "Ignoring saved camera control %s=%r: not a valid value", name, value
                )
                continue
            setattr(self.stream.configuration, name, getattr(validated, name))
            restored[name] = getattr(validated, name)
        if restored:
            logger.info("Camera picture controls restored from %s: %s", path, restored)

    def _save_picture(self) -> bool:
        """Write the current controls; False (logged) when the store cannot be written."""
        path = self._picture_store_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._picture_values(), indent=2), encoding="utf-8")
            tmp.replace(path)
            return True
        except OSError as exc:
            logger.error("Could not save the camera picture controls to %s: %s", path, exc)
            return False

    def _restore_picture_configuration(self, snapshot: dict[str, float]) -> None:
        for name, value in snapshot.items():
            setattr(self.stream.configuration, name, value)

    @staticmethod
    def _rejected_picture_fields(report: dict[str, Any]) -> dict[str, str]:
        refused = report.get("refused")
        if not isinstance(refused, dict):
            return {}
        # ``range`` is a caveat, not a refusal: it says the UVC default range was used for a
        # control whose driver could not be interrogated. The stereo entries are prefixed, so
        # the check is on the last segment. Only a named control that was not set is a refusal.
        return {name: why for name, why in refused.items() if name.rsplit(".", 1)[-1] != "range"}

    def _publish_picture_report(
        self,
        devices: frozenset[str],
        csi: dict[str, Any] | None = None,
        stereo: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge one application into the per-device halves and publish the flat report.

        A CSI-only patch leaves the stereo half exactly as the last stereo application left it
        (and vice versa), so one device's read-back and refusals are never blanked by the other
        device's slider.
        """
        halves = getattr(self, "_picture_halves", None)
        if not isinstance(halves, dict):
            halves = {
                "csi": {"applied": {}, "refused": {}},
                "stereo": {"applied": {}, "refused": {}, "readback": {}, "effective": {}},
            }
            self._picture_halves = halves
        if "csi" in devices and csi is not None:
            halves["csi"] = csi
        if "stereo" in devices and stereo is not None:
            halves["stereo"] = stereo
        applied = dict(halves["csi"].get("applied") or {})
        applied.update(
            {
                f"stereo.{name}": value
                for name, value in (halves["stereo"].get("applied") or {}).items()
            }
        )
        refused = dict(halves["csi"].get("refused") or {})
        refused.update(
            {f"stereo.{name}": why for name, why in (halves["stereo"].get("refused") or {}).items()}
        )
        report: dict[str, Any] = {
            "applied": applied,
            "refused": refused,
            "stereo_readback": halves["stereo"].get("readback") or {},
            "stereo_effective": halves["stereo"].get("effective") or {},
        }
        self.stream.picture_controls = report
        return report

    async def _apply_picture_devices(
        self,
        devices: frozenset[str],
        values: dict[str, float],
        fields: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """One picture application; the stereo writes run on their own worker.

        The stereo capture is read from that same worker, so a slider write must not interleave
        with a frame read on one device.
        """
        csi: dict[str, Any] | None = None
        stereo: dict[str, Any] | None = None
        if "csi" in devices:
            csi_applied, csi_refused = self._apply_csi_picture_controls(values, fields)
            csi = {"applied": csi_applied, "refused": csi_refused}
        if "stereo" in devices:
            loop = asyncio.get_running_loop()
            stereo = await loop.run_in_executor(
                self._stereo_executor,
                self._apply_stereo_picture_controls,
                values,
                None if fields is None else fields & STEREO_PICTURE_FIELDS,
            )
        return self._publish_picture_report(devices, csi, stereo)

    async def _configure_picture(self, values: dict[str, Any]) -> dict[str, Any]:
        """Validate, apply and persist one picture patch; return the IPC envelope.

        A success is only reported after every targeted device acknowledged its fields and the
        store was written. A refusal, an offline device or a failed write rolls the devices back
        to the values they had accepted before, so a failed patch leaves no half-applied picture.
        """
        try:
            patch = PictureControls.model_validate(values)
        except ValueError as exc:
            return {"status": "error", "error": f"invalid picture controls: {exc}"}
        supplied = {name: getattr(patch, name) for name in patch.model_fields_set}
        if not supplied:
            return {"status": "error", "error": "no picture control was named"}
        devices = frozenset(
            ({"csi"} if set(supplied) & CSI_PICTURE_FIELDS else set())
            | ({"stereo"} if set(supplied) & STEREO_PICTURE_FIELDS else set())
        )
        if "csi" in devices and (self.sim_mode or self.camera is None):
            return {
                "status": "error",
                "error": "the CSI camera is not open, so the picture change was not applied",
            }
        if "stereo" in devices and self._stereo_driver is None:
            return {
                "status": "error",
                "error": "the stereo camera is not open, so stereo_brightness was not applied",
            }
        async with self._picture_lock:
            snapshot = self._picture_values()
            merged = {**snapshot, **supplied}
            report = await self._apply_picture_devices(devices, merged, frozenset(supplied))
            rejected = self._rejected_picture_fields(report)
            if rejected:
                rollback = await self._rollback_picture(snapshot, devices, frozenset(supplied))
                detail = "; ".join(f"{name}: {why}" for name, why in sorted(rejected.items()))
                if rollback:
                    detail += "; restoring the previous values failed: " + "; ".join(rollback)
                return {
                    "status": "error",
                    "error": f"the camera refused the picture change ({detail})",
                    "data": {"picture_controls": report},
                }
            for name, value in supplied.items():
                setattr(self.stream.configuration, name, value)
            if not self._save_picture():
                self._restore_picture_configuration(snapshot)
                rollback = await self._rollback_picture(snapshot, devices, frozenset(supplied))
                detail = (
                    "the picture reached the camera but could not be saved to "
                    f"{self._picture_store_path()}"
                )
                if rollback:
                    detail += "; restoring the previous values failed: " + "; ".join(rollback)
                return {
                    "status": "error",
                    "error": detail,
                    "data": {"picture_controls": report},
                }
            controls = {
                name: getattr(self.stream.configuration, name)
                for name in PictureControls.model_fields
            }
            return {"status": "success", "data": {"controls": controls, "picture_controls": report}}

    async def _rollback_picture(
        self,
        snapshot: dict[str, float],
        devices: frozenset[str],
        fields: frozenset[str],
    ) -> list[str]:
        """Put the previously accepted values back; returns what still refused them."""
        try:
            report = await self._apply_picture_devices(devices, snapshot, fields)
        except Exception as exc:  # noqa: BLE001 - the rollback's own failure is the report
            return [str(exc)]
        return [
            f"{name}: {why}" for name, why in sorted(self._rejected_picture_fields(report).items())
        ]

    def _apply_csi_picture_controls(
        self,
        values: dict[str, float] | None = None,
        fields: frozenset[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Apply the named tone/exposure fields to the open CSI camera: (applied, refused)."""
        values = values if values is not None else self._picture_values()
        if self.sim_mode or self.camera is None:
            return {}, {"camera": "no camera is open (simulation, or it failed to start)"}
        wanted = set(PICAMERA_CONTROL_NAMES) if fields is None else fields
        if PICAMERA_AVAILABLE and isinstance(self.camera, Picamera2):
            selection = {
                name: value
                for name, value in values.items()
                if name in PICAMERA_CONTROL_NAMES and name in wanted
            }
            # picamera2 publishes each control's own (min, max, default) on the open camera;
            # its names are also what set_controls resolves, so they are the ids here. Only a
            # build without that map falls back to the libcamera controls namespace.
            advertised = getattr(self.camera, "camera_controls", None)
            if isinstance(advertised, dict) and advertised:
                source: Any = SimpleNamespace(**{name: name for name in advertised})
                ranges = advertised
            else:
                source = None
                ranges = None
            controls, refused = picamera_control_values(selection, source, ranges)
            if not controls:
                return {}, refused
            try:
                self.camera.set_controls(controls)
            except Exception as exc:  # noqa: BLE001 - the driver's refusal is data
                return {}, {name: f"the camera refused it: {exc}" for name in controls}
            return {
                name: value for name, value in selection.items() if name not in refused
            }, refused
        if OPENCV_AVAILABLE and isinstance(self.camera, cv2.VideoCapture):
            selected = {name: value for name, value in values.items() if name in wanted}
            props, refused = usb_control_values(selected, self._v4l2_ranges())
            applied: dict[str, Any] = {}
            for prop, number in props.items():
                if self.camera.set(getattr(cv2, prop), number):
                    applied[prop] = number
                else:
                    refused[prop] = "the driver refused the value"
            return applied, refused
        return {}, {"camera": "this camera backend has no picture controls"}

    def _apply_picture_controls(
        self,
        devices: frozenset[str] | None = None,
        values: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Apply the picture controls to the open cameras; report what each driver accepted.

        ``devices`` limits the work to the camera that just opened (``"csi"`` / ``"stereo"``),
        so a reopened device gets its saved values back without writing the other one. A slider
        that silently does nothing is worse than no slider, so every control that could not be
        set is named with its reason (``picture_controls.refused``).
        """
        targets = devices if devices is not None else frozenset({"csi", "stereo"})
        serialized = values if values is not None else self._picture_values()
        csi: dict[str, Any] | None = None
        stereo: dict[str, Any] | None = None
        if "csi" in targets:
            csi_applied, csi_refused = self._apply_csi_picture_controls(serialized)
            csi = {"applied": csi_applied, "refused": csi_refused}
        if "stereo" in targets and self._stereo_driver is not None:
            # The stereo feed is the picture the operator watches; it is a second device with
            # its own capture, so it takes its own controls separately.
            stereo = self._apply_stereo_picture_controls(serialized)
        report = self._publish_picture_report(targets, csi, stereo)
        if report["refused"]:
            logger.info("Camera picture controls not applied: %s", report["refused"])
        return report

    def _v4l2_ranges(self, device: str | None = None) -> dict[str, tuple[int, int | None, int]]:
        """A USB camera's control ``(minimum, default, maximum)``; empty when it cannot be read.

        The stereo driver is asked first: it queries the camera itself (VIDIOC_QUERYCTRL, no
        subprocess). ``v4l2-ctl`` is the fallback.

        ``--list-ctrls`` opens the device, and while the service is streaming it can take
        seconds to answer, so the timeout is generous and the answer is cached per device:
        the ranges do not change while the camera runs.
        """
        device = str(device or getattr(self.stream, "device_path", "") or "")
        if device in self._v4l2_range_cache:
            return self._v4l2_range_cache[device]
        driver = self._stereo_driver
        ask = getattr(driver, "control_ranges", None)
        if ask is not None and str(getattr(driver, "_device_path", "") or "") == device:
            found = ask(tuple(USB_CONTROL_NAMES))
            if found:
                self._v4l2_range_cache[device] = found
                return found
        try:
            result = subprocess.run(
                ["v4l2-ctl", "-d", device, "--list-ctrls"],
                capture_output=True,
                text=True,
                timeout=self.V4L2_PROBE_TIMEOUT_S,
                check=False,
            )
        except FileNotFoundError:
            # The one case where the tool really is absent: say so, once.
            logger.warning("v4l2-ctl is not installed; picture ranges fall back to UVC defaults")
            self._v4l2_range_cache[device] = {}
            return {}
        except subprocess.TimeoutExpired:
            logger.warning(
                "v4l2-ctl did not answer within %gs for %s (the device is streaming); "
                "using the UVC defaults this time",
                self.V4L2_PROBE_TIMEOUT_S,
                device,
            )
            return {}
        except OSError as exc:
            logger.warning("v4l2-ctl could not be run for %s: %s", device, exc)
            return {}
        ranges = parse_v4l2_controls(result.stdout)
        if ranges:
            self._v4l2_range_cache[device] = ranges
        return ranges

    def _apply_stereo_picture_controls(
        self,
        values: dict[str, float] | None = None,
        fields: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Apply the USB pair's controls, whose capture is a second device.

        ``stereo_brightness`` is that device's brightness, one value for both eyes, and it is
        the only source for V4L2 ``brightness``; the CSI camera's ``brightness`` never reaches
        this device. Its range must be read from the driver: an assumed range could "succeed"
        while the device clamped the write.

        Order: ``camera.stereo.controls`` (config/hardware.yaml) was written when the driver
        opened the device; this puts the operator's saved picture on top of it. 0.0 is the
        camera's own default, so a neutral picture is the baseline, never the middle of a range.
        """
        driver = self._stereo_driver
        capture = getattr(driver, "_cap", None) if driver is not None else None
        if capture is None or not OPENCV_AVAILABLE:
            return {
                "applied": {},
                "refused": {"camera": "the stereo camera is not open"},
                "readback": {},
                "effective": {},
            }
        values = values if values is not None else self._picture_values()
        fields = fields if fields is not None else STEREO_PICTURE_FIELDS
        usb_values: dict[str, float] = {}
        if "stereo_brightness" in fields:
            usb_values["brightness"] = values["stereo_brightness"]
        for name in ("gain", "gamma", "contrast", "saturation", "sharpness"):
            if name in fields:
                usb_values[name] = values[name]
        device = str(getattr(driver, "_device_path", "") or "")
        ranges = self._v4l2_ranges(device)
        props, refused = usb_control_values(
            usb_values,
            ranges,
            required=frozenset({"brightness"}),
            defaults=getattr(driver, "baseline_controls", None),
        )
        applied: dict[str, int] = {}
        for prop, number in props.items():
            if capture.set(getattr(cv2, prop), number):
                applied[prop] = number
            else:
                refused[prop] = "the stereo driver refused the value"
        # What the driver holds now: a value it "accepted" may still be clamped, and the
        # exposure properties are the ones a dim scene needs. Read-only, for the operator.
        readback: dict[str, float] = {}
        for name in (
            "CAP_PROP_BRIGHTNESS",
            "CAP_PROP_GAIN",
            "CAP_PROP_EXPOSURE",
            "CAP_PROP_AUTO_EXPOSURE",
        ):
            prop = getattr(cv2, name, None)
            if prop is None:
                continue
            try:
                readback[name] = float(capture.get(prop))
            except Exception:  # noqa: BLE001 - a driver without the property is data
                continue
        effective: dict[str, float] = {}
        span = ranges.get("brightness")
        if span is not None and "CAP_PROP_BRIGHTNESS" in readback:
            low, known, high = span
            default = min(max(int(known if known is not None else 0), low), high)
            held = readback["CAP_PROP_BRIGHTNESS"]
            reach = (high - default) if held >= default else (default - low)
            effective["brightness"] = (held - default) / reach if reach else 0.0
        return {
            "applied": applied,
            "refused": refused,
            "readback": readback,
            "effective": effective,
        }

    async def _initialize_camera(self) -> bool:
        """Initialize camera hardware."""
        try:
            if PICAMERA_AVAILABLE:
                try:
                    logger.info("Initializing Pi Camera...")
                    self.camera = Picamera2()

                    # Configure camera
                    config = self.camera.create_video_configuration(
                        main={
                            "format": "RGB888",
                            "size": (
                                self.stream.configuration.width,
                                self.stream.configuration.height,
                            ),
                        }
                    )
                    # Keep buffer small to minimise latency
                    try:
                        config["buffer_count"] = max(
                            3, min(6, self.stream.configuration.buffer_size)
                        )
                    except Exception:
                        pass
                    self.camera.configure(config)
                    self.camera.start()

                    # Apply desired frame rate constraints where supported
                    fps = self.stream.configuration.framerate
                    if fps > 0:
                        frame_duration_us = int(1_000_000 / fps)
                        try:
                            self.camera.set_controls(
                                {"FrameDurationLimits": (frame_duration_us, frame_duration_us)}
                            )
                        except Exception as exc:
                            logger.debug(
                                "Unable to enforce PiCamera2 frame duration limits: %s", exc
                            )

                    # The picture controls the GUI exposes, on the camera that is now running.
                    self._apply_picture_controls(devices=frozenset({"csi"}))

                    # Update capabilities from camera
                    camera_properties = getattr(self.camera, "camera_properties", {})
                    camera_model = (
                        camera_properties.get("Model")
                        if isinstance(camera_properties, dict)
                        else None
                    )
                    self.stream.capabilities.sensor_type = (
                        f"Picamera2 ({camera_model})"
                        if camera_model
                        else "Picamera2 camera (model unavailable)"
                    )
                    self.stream.device_path = "picamera2"
                    self.hardware_available = True
                    return True
                except Exception as exc:
                    logger.error(
                        "PiCamera2 initialization failed, falling back to OpenCV: %s",
                        exc,
                    )
                    try:
                        if self.camera:
                            self.camera.close()
                    except Exception:
                        pass
                    self.camera = None

            if OPENCV_AVAILABLE:
                logger.info("Initializing OpenCV camera...")

                device_info = self._discover_opencv_device()
                if not device_info:
                    logger.error("Unable to locate a usable /dev/video* node")
                    return False

                device_path, friendly_name = device_info
                logger.info("Attempting to open camera device %s", device_path)
                api_preference = getattr(cv2, "CAP_V4L2", getattr(cv2, "CAP_ANY", 0))
                self.camera = cv2.VideoCapture(device_path, api_preference)

                if not self.camera or not self.camera.isOpened():
                    logger.error("Failed to open camera device %s with OpenCV", device_path)
                    return False

                # Set camera properties; best-effort because some drivers reject the request.
                width = self.stream.configuration.width
                height = self.stream.configuration.height
                fps = self.stream.configuration.framerate
                for prop, value in (
                    (cv2.CAP_PROP_FRAME_WIDTH, width),
                    (cv2.CAP_PROP_FRAME_HEIGHT, height),
                    (cv2.CAP_PROP_FPS, fps),
                ):
                    if not self.camera.set(prop, value):
                        logger.debug(
                            "Camera device %s rejected property %s=%s",
                            device_path,
                            prop,
                            value,
                        )

                # Perform a lightweight probe to ensure frames are readable.
                ok, frame = self.camera.read()
                if not ok or frame is None or frame.size == 0:
                    logger.error(
                        "Camera device %s opened but failed to deliver a probe frame",
                        device_path,
                    )
                    self.camera.release()
                    self.camera = None
                    return False

                logger.info(
                    "OpenCV camera %s ready (%sx%s @ %.2ffps)%s",
                    device_path,
                    frame.shape[1],
                    frame.shape[0],
                    fps,
                    f" [{friendly_name}]" if friendly_name else "",
                )
                self.stream.device_path = device_path
                if friendly_name:
                    self.stream.capabilities.sensor_type = friendly_name
                else:
                    self.stream.capabilities.sensor_type = "V4L2 Camera"
                # The tone controls, normalized onto this driver's own ranges.
                self._apply_picture_controls(devices=frozenset({"csi"}))
                self.hardware_available = True
                return True

            logger.warning("No camera libraries available")
            self.hardware_available = False
            return False

        except Exception as e:
            logger.error(f"Camera initialization error: {e}")
            self.hardware_available = False
            return False

    async def _setup_ipc_server(self):
        """Set up Unix socket IPC server.

        A socket path that another live instance is already serving must not be
        unlinked: doing so leaves that instance unreachable while it keeps holding
        the old inode, which is exactly how a second CameraStreamService (a CLI or
        a test) silently broke the running service. Only a stale path is removed.
        """
        try:
            # A fresh install has no data directory yet: bind would fail with a bare ENOENT.
            Path(self.socket_path).parent.mkdir(parents=True, exist_ok=True)
            if os.path.exists(self.socket_path):
                if self._socket_is_live():
                    raise RuntimeError(
                        f"{self.socket_path} is served by another live camera service"
                    )
                os.unlink(self.socket_path)

            # Create IPC server. One JSON message per line; a line may be as long as an
            # ``infer_vla`` request (a whole input frame).
            self.ipc_server = await asyncio.start_unix_server(
                self._handle_client_connection, path=self.socket_path, limit=IPC_LINE_LIMIT
            )

            # Set socket permissions
            os.chmod(self.socket_path, 0o666)
            self._socket_owned = True

            logger.info(f"IPC server listening on {self.socket_path}")

        except Exception as e:
            logger.error(f"Failed to setup IPC server: {e}")
            raise

    def _socket_is_live(self, timeout: float = 0.5) -> bool:
        """True when something is accepting connections on ``self.socket_path``."""
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(timeout)
        try:
            probe.connect(self.socket_path)
            return True
        except OSError:
            return False
        finally:
            probe.close()

    async def _handle_client_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ):
        """Handle a client connection: one JSON request per line, one JSON response per line.

        A request line is read whole (up to ``IPC_LINE_LIMIT``), however the bytes arrived:
        a request bigger than one socket read, or two requests in one, are both read right.
        """
        client_addr = writer.get_extra_info("sockname")
        # The backend opens one connection per command, several times a second.
        logger.debug("Camera client connected: %s", client_addr)

        self.clients.add(writer)
        self.stream.client_count = len(self.clients)

        try:
            while True:
                try:
                    line = await reader.readline()
                except ValueError:  # one line over IPC_LINE_LIMIT: no request can be read
                    logger.warning(
                        "Camera client sent a line over %d bytes; closing it", IPC_LINE_LIMIT
                    )
                    break
                if not line:
                    break
                if not line.strip():
                    continue

                try:
                    message = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    message = None
                try:
                    if isinstance(message, dict):
                        response = await self._handle_client_message(message)
                    else:
                        logger.warning("Camera client sent a line that is not a JSON object")
                        response = {"status": "error", "error": "a request is one JSON object"}

                    # Send response
                    response_data = json.dumps(response).encode() + b"\n"
                    writer.write(response_data)
                    await writer.drain()

                except Exception as e:
                    logger.error(f"Error handling client message: {e}")

        except asyncio.CancelledError:
            pass
        except ConnectionError as e:
            logger.debug("Camera client hung up: %s", e)
        except Exception as e:
            logger.error(f"Client connection error: {e}")
        finally:
            self.clients.discard(writer)
            self.stream.client_count = len(self.clients)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass  # the client hung up first: nothing left to close
            logger.debug("Camera client disconnected: %s", client_addr)

    async def _handle_client_message(self, message: dict[str, Any]) -> dict[str, Any]:
        """Handle client message and return response."""
        command = message.get("command")

        if command == "get_status":
            return {"status": "success", "data": self.stream.model_dump(mode="json")}

        elif command == "get_frame":
            frame = await self.get_current_frame()
            if frame:
                data = frame.model_dump(mode="json")
                age = capture_age_s(frame.metadata.captured_mono_ms)
                data["age_s"] = None if age is None else round(age, 3)
                return {"status": "success", "data": data}
            else:
                return {"status": "error", "error": "No frame available"}

        elif command == "configure":
            config_data = message.get("configuration", {})
            if not isinstance(config_data, dict):
                return {"status": "error", "error": "configuration must be a JSON object"}
            if config_data and set(config_data) <= set(PictureControls.model_fields):
                # A picture-only patch is acknowledged only after the devices took it and the
                # store was written; the response carries the values to display and refusals.
                return await self._configure_picture(config_data)
            success = await self.update_configuration(config_data)
            return {
                "status": "success" if success else "error",
                "message": "Configuration updated" if success else "Configuration update failed",
            }

        elif command == "start_streaming":
            success = await self.start_streaming()
            return {
                "status": "success" if success else "error",
                "message": "Streaming started" if success else "Failed to start streaming",
            }

        elif command == "stop_streaming":
            await self.stop_streaming()
            return {"status": "success", "message": "Streaming stopped"}

        elif command == "detector_status":
            return {"status": "success", "data": await self._detector_status()}

        elif command == "release_detector":
            await self._stop_ai_detector("released")
            return {"status": "success", "data": await self._detector_status()}

        elif command == "reload_detector":
            await self._reload_detector()
            return {"status": "success", "data": await self._detector_status()}

        elif command == "get_detections":
            frame = self._last_ai_frame
            if frame is None:
                return {"status": "error", "error": "No analysed frame yet"}
            data = self._detections_data(frame)
            data["detector"] = self._detector_brief()
            return {"status": "success", "data": data}

        elif command == "stereo_status":
            return {"status": "success", "data": self._stereo_status()}

        elif command == "get_stereo_frame":
            return await self._get_stereo_frame(message.get("eyes"), message.get("quality"))

        elif command == "get_stereo_depth":
            return await self._get_stereo_depth(message.get("quality"))

        elif command == "vla_status":
            return {"status": "success", "data": self._vla_status()}

        elif command == "load_vla":
            await self._load_vla(message.get("hef_path"))
            return {"status": "success", "data": self._vla_status()}

        elif command == "infer_vla":
            return await self._infer_vla(message.get("inputs"))

        else:
            return {"status": "error", "error": f"Unknown command: {command}"}

    async def start_streaming(self) -> bool:
        """Start camera streaming."""
        try:
            if (not self.sim_mode) and (not self.hardware_available):
                logger.warning(
                    "Camera hardware unavailable and SIM disabled; not starting streaming"
                )
                self.stream.is_active = False
                self.stream.mode = CameraMode.OFFLINE
                return False
            if self.capture_active:
                logger.warning("Streaming already active")
                return True

            logger.info("Starting camera streaming...")

            if not self.loop or self.loop.is_closed():
                self.loop = asyncio.get_running_loop()

            # Refresh frame queue with current configuration buffer size
            buffer_size = max(1, int(self.stream.configuration.buffer_size))
            fps = self.stream.configuration.framerate or 1.0
            self._enqueue_timeout = max(1.0, min(3.0, buffer_size / max(0.5, fps)))
            self.frame_queue = asyncio.Queue(maxsize=buffer_size)

            # Start capture thread
            self.capture_active = True
            self.capture_thread = threading.Thread(target=self._capture_frames_thread, daemon=True)
            self.capture_thread.start()

            # Start frame processing task
            asyncio.create_task(self._process_frames())

            self.stream.is_active = True
            self.stream.mode = CameraMode.STREAMING

            logger.info("Camera streaming started successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to start streaming: {e}")
            self.stream.mode = CameraMode.ERROR
            self.stream.error_message = str(e)
            return False

    async def stop_streaming(self):
        """Stop camera streaming."""
        logger.info("Stopping camera streaming...")

        self.capture_active = False

        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=5.0)

        self.stream.is_active = False
        self.stream.mode = CameraMode.OFFLINE

        logger.info("Camera streaming stopped")

    def _capture_frames_thread(self):
        """Camera capture thread (runs in separate thread)."""
        logger.info("Camera capture thread started")
        next_frame_time: float | None = None

        while self.capture_active:
            try:
                loop_start = time.perf_counter()
                # Taken before the read, so a picture's age is never understated.
                captured_mono_ms = _monotonic_ms()

                if self.sim_mode:
                    # In simulation mode, generate frames; in real mode, never simulate
                    frame_payload = self._generate_simulated_frame()
                else:
                    frame_payload = self._capture_real_frame()

                if frame_payload:
                    frame_data, dimensions = frame_payload
                    frame = self._create_frame_object(frame_data, dimensions, captured_mono_ms)
                    self._schedule_frame_enqueue(frame)

                # Control frame rate
                processing_elapsed = time.perf_counter() - loop_start
                target_fps = self.stream.configuration.framerate or 1.0
                target_fps = max(target_fps, 0.1)
                target_interval = 1.0 / target_fps

                if next_frame_time is None:
                    next_frame_time = loop_start + target_interval
                else:
                    next_frame_time += target_interval

                now = time.perf_counter()
                if next_frame_time < now:
                    next_frame_time = now
                sleep_time = next_frame_time - now

                if sleep_time > 0:
                    time.sleep(sleep_time)

                total_duration = time.perf_counter() - loop_start
                self.stream.update_statistics(
                    frame_duration_ms=total_duration * 1000.0,
                    processing_time_ms=processing_elapsed * 1000.0,
                )

            except Exception as e:
                logger.error(f"Frame capture error: {e}")
                self.stream.statistics.encoding_errors += 1
                time.sleep(0.1)  # Brief pause on error

        logger.info("Camera capture thread stopped")

    def _schedule_frame_enqueue(self, frame: CameraFrame) -> None:
        """Schedule a frame enqueue on the main event loop."""
        if not self.loop or self.loop.is_closed():
            return

        async def _enqueue_async() -> None:
            if not self.frame_queue:
                return
            await self.frame_queue.put(frame)

        try:
            future = asyncio.run_coroutine_threadsafe(_enqueue_async(), self.loop)
            try:
                future.result(timeout=self._enqueue_timeout)
            except FuturesTimeoutError:
                self.stream.statistics.frames_dropped += 1
                self.stream.statistics.buffer_overruns += 1
                future.cancel()
                now = time.monotonic()
                if now - self._last_queue_warning > 5.0:
                    logger.warning(
                        "Frame enqueue stalled; dropping frame to keep stream responsive"
                    )
                    self._last_queue_warning = now
            except Exception as exc:
                self.stream.statistics.frames_dropped += 1
                future.cancel()
                now = time.monotonic()
                if now - self._last_queue_warning > 5.0:
                    logger.error("Frame enqueue failed: %s", exc)
                    self._last_queue_warning = now
        except RuntimeError:
            # Loop may be closing; drop frame silently
            pass

    def _resolve_jpeg_quality(self) -> int:
        """Determine JPEG quality based on configured stream quality."""
        quality_map = {
            StreamQuality.LOW: 60,
            StreamQuality.MEDIUM: 72,
            StreamQuality.HIGH: 85,
            StreamQuality.ULTRA: 92,
        }
        quality_key: Any = self.stream.configuration.quality
        if isinstance(quality_key, str):
            try:
                quality_key = StreamQuality(quality_key)
            except ValueError:
                quality_key = None
        return quality_map.get(quality_key, 80)

    def _encode_numpy_frame_to_jpeg(
        self, frame: Any, *, color_space: str | None = None
    ) -> bytes | None:
        """Encode a numpy frame to JPEG, respecting the declared colour space."""
        quality = self._resolve_jpeg_quality()

        space = (color_space or "").upper()
        if not space and hasattr(frame, "ndim"):
            try:
                if frame.ndim == 2:
                    space = "GRAY"
                elif frame.ndim >= 3 and frame.shape[2] == 4:
                    space = "RGBA"
                else:
                    space = "RGB"
            except Exception:
                space = "RGB"
        if not space:
            space = "RGB"

        if OPENCV_AVAILABLE:
            try:
                if space == "RGB":
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                elif space == "RGBA":
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
                elif space == "BGRA":
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                else:
                    frame_bgr = frame
                success, buffer = cv2.imencode(
                    ".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality]
                )
                if success:
                    return buffer.tobytes()
            except Exception as exc:
                logger.warning("OpenCV JPEG encode failed: %s", exc)

        try:
            from PIL import Image

            if space == "BGR":
                frame = frame[:, :, ::-1]
                mode = "RGB"
            elif space == "BGRA":
                frame = frame[:, :, [2, 1, 0, 3]]
                mode = "RGBA"
            elif space == "GRAY":
                mode = "L"
            elif space == "RGBA":
                mode = "RGBA"
            else:
                mode = "RGB"
            image = Image.fromarray(frame, mode=mode)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality)
            return buffer.getvalue()
        except Exception as exc:
            logger.error("Fallback JPEG encoding failed: %s", exc)
            return None

    def _capture_real_frame(self) -> tuple[bytes, tuple[int, int]] | None:
        """Capture frame from real camera."""
        try:
            if PICAMERA_AVAILABLE and isinstance(self.camera, Picamera2):
                frame = self.camera.capture_array("main")
                if frame is None:
                    return None

                height, width = frame.shape[:2]
                # Picamera2 "RGB888" arrays are ordered [B, G, R] (libcamera names
                # formats by little-endian word order), i.e. already OpenCV BGR.
                encoded = self._encode_numpy_frame_to_jpeg(frame, color_space="BGR")
                if encoded:
                    return encoded, (width, height)

                # Fallback to slower capture_file path if encoding failed
                buffer = io.BytesIO()
                self.camera.capture_file(buffer, format="jpeg")
                return buffer.getvalue(), (
                    self.stream.configuration.width,
                    self.stream.configuration.height,
                )

            elif OPENCV_AVAILABLE and isinstance(self.camera, cv2.VideoCapture):
                # Capture with OpenCV
                ret, frame = self.camera.read()

                if ret:
                    height, width = frame.shape[:2]
                    success, buffer = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._resolve_jpeg_quality()]
                    )

                    if success:
                        return buffer.tobytes(), (width, height)

            return None

        except Exception as e:
            logger.error(f"Real frame capture error: {e}")
            return None

    def _discover_opencv_device(self) -> tuple[str, str | None] | None:
        """Identify a usable V4L2 device for OpenCV capture."""
        # Honor explicit request first.
        explicit = os.getenv("CAMERA_DEVICE")
        if explicit:
            path = explicit if explicit.startswith("/dev/") else f"/dev/{explicit}"
            if Path(path).exists():
                friendly = None
                try:
                    friendly = (
                        (Path("/sys/class/video4linux") / Path(path).name / "name")
                        .read_text()
                        .strip()
                    )
                except Exception:
                    pass
                return path, friendly
            logger.warning("CAMERA_DEVICE %s was provided but does not exist", explicit)

        video_devices = []
        try:
            video_devices = sorted(Path("/dev").glob("video*"))
        except Exception as exc:  # pragma: no cover - filesystem failure
            logger.error("Failed to enumerate /dev/video* nodes: %s", exc)
            return None

        # Prefer lower indices but keep deterministic ordering.
        sys_class = Path("/sys/class/video4linux")

        for device in video_devices:
            try:
                info = device.stat()
                if not stat.S_ISCHR(info.st_mode):
                    continue
            except FileNotFoundError:
                continue

            friendly = None
            try:
                sys_entry = sys_class / device.name / "name"
                sys_text = sys_entry.read_text().strip()
                friendly = sys_text
                sys_name = sys_text.lower()
                if any(token in sys_name for token in ("decoder", "stat", "metadata", "output")):
                    logger.debug("Skipping %s (sysfs reports %s)", device, sys_text)
                    continue
            except FileNotFoundError:
                pass
            except Exception as exc:  # pragma: no cover - sysfs read failure
                logger.debug("Unable to inspect sysfs name for %s: %s", device, exc)
                friendly = None

            return device.as_posix(), friendly

        return None

    def _generate_simulated_frame(self) -> tuple[bytes, tuple[int, int]]:
        """Generate simulated camera frame for testing."""
        try:
            # Create a simple test pattern
            import io

            from PIL import Image, ImageDraw, ImageFont

            # Create image
            width = self.stream.configuration.width
            height = self.stream.configuration.height
            image = Image.new("RGB", (width, height), color="green")

            # Add some text and graphics
            draw = ImageDraw.Draw(image)

            # Draw test pattern
            draw.rectangle([10, 10, width - 10, height - 10], outline="white", width=2)
            draw.line([0, 0, width, height], fill="white", width=2)
            draw.line([width, 0, 0, height], fill="white", width=2)

            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                font = ImageFont.load_default()
                draw.text((20, 20), "LawnBerry Pi Camera", font=font, fill="white")
                draw.text((20, 40), f"SIM MODE: {timestamp}", font=font, fill="yellow")
                draw.text(
                    (20, height - 60),
                    f"Frame: {self.stream.statistics.frames_captured}",
                    font=font,
                    fill="white",
                )
            except Exception:
                # Fallback if font not available
                pass

            # Convert to JPEG bytes
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue(), (width, height)

        except Exception as e:
            logger.error(f"Simulated frame generation error: {e}")
            # Return minimal JPEG
            minimal = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x11\x08\x00\x01\x00\x01\x01\x01\x11\x00\x02\x11\x01\x03\x11\x01\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x08\xff\xc4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00\xaa\xff\xd9"  # noqa: E501
            return minimal, (1, 1)

    def _create_frame_object(
        self,
        frame_data: bytes,
        dimensions: tuple[int, int] | None = None,
        captured_mono_ms: int | None = None,
    ) -> CameraFrame:
        """Create CameraFrame object from raw frame data captured at ``captured_mono_ms``
        (this host's monotonic clock; None: just now)."""
        frame_id = f"frame_{self.stream.statistics.frames_captured:06d}"

        if dimensions:
            width, height = dimensions
        else:
            width = self.stream.configuration.width
            height = self.stream.configuration.height

        metadata = FrameMetadata(
            frame_id=frame_id,
            timestamp=datetime.now(UTC),
            sequence_number=self.stream.statistics.frames_captured,
            width=width,
            height=height,
            format=FrameFormat.JPEG,
            size_bytes=len(frame_data),
            captured_mono_ms=_monotonic_ms() if captured_mono_ms is None else captured_mono_ms,
        )

        frame = CameraFrame(metadata=metadata)
        frame.set_frame_data(frame_data)

        return frame

    async def _process_frames(self):
        """Process captured frames (runs in async context)."""
        logger.info("Frame processing task started")

        while self.running:
            try:
                if not self.frame_queue:
                    await asyncio.sleep(0.05)
                    continue
                # Get frame from queue with timeout
                frame = await asyncio.wait_for(self.frame_queue.get(), timeout=1.0)

                # Update current frame
                self.stream.current_frame = frame
                self.stream.last_frame_time = frame.metadata.timestamp

                # Process frame
                await self._process_single_frame(frame)

                # Notify callbacks
                for callback in self.frame_callbacks:
                    try:
                        callback(frame)
                    except Exception as e:
                        logger.warning(f"Frame callback error: {e}")

                # Auto-save if enabled
                if (
                    self.stream.auto_save_frames
                    and frame.metadata.sequence_number
                    % (self.stream.configuration.framerate * self.stream.save_interval_seconds)
                    == 0
                ):
                    await self._save_frame_to_disk(frame)

            except TimeoutError:
                # No frame received, continue
                continue
            except Exception as e:
                logger.error(f"Frame processing error: {e}")

        logger.info("Frame processing task stopped")

    async def _process_single_frame(self, frame: CameraFrame):
        """Process a single frame."""
        try:
            # Mark as processed
            self.stream.statistics.frames_processed += 1

            # The Hailo detector reads the stereo camera's left eye, not this stream
            # (``_stereo_feed_loop``).

            # Broadcast to connected clients
            await self._broadcast_frame_to_clients(frame)

        except Exception as e:
            logger.error(f"Single frame processing error: {e}")

    def register_ai_analyzer(self, analyzer: Callable[[CameraFrame], Any]) -> None:
        """Register a per-frame AI analyzer.

        The analyzer receives a :class:`CameraFrame` and returns (or awaits) a
        list of annotation dicts. This keeps the camera owner decoupled from AI
        consumers, per the constitution (camera-stream owns the camera; other
        services consume frames). When set, it takes precedence over the
        on-board detector.
        """
        self._ai_analyzer = analyzer

    def clear_ai_analyzer(self) -> None:
        self._ai_analyzer = None

    @staticmethod
    def detector_hef_path() -> str:
        """Active detector HEF (normally the ``detector.hef`` symlink)."""
        return os.environ.get("LAWNBERRY_DETECTOR_HEF") or str(
            HailoDriver.default_model_path("detector")
        )

    async def _ensure_ai_detector(self):
        """Lazily build and start the shared Hailo object-detection driver.

        A failed or released detector stays down until ``reload_detector``.
        """
        if self._ai_detector_state in ("failed", "released"):
            return None
        if self._ai_detector_state == "active":
            return self._ai_detector
        async with self._ai_detector_lock:
            if self._ai_detector_state != "unloaded":
                return self._ai_detector if self._ai_detector_state == "active" else None
            path = self.detector_hef_path()
            driver = None
            try:
                if self.sim_mode:
                    driver = HailoDriver({"hef_path": path}, device=self._hailo, slot=DETECTOR_SLOT)
                    await driver.initialize()
                    self._ai_spec = None
                else:
                    spec = load_detector_spec(path)
                    driver = HailoDriver(
                        {"hef_path": path, "input_format": "uint8"},
                        device=self._hailo,
                        slot=DETECTOR_SLOT,
                    )
                    await driver.initialize()
                    if not driver.hardware_available:
                        raise RuntimeError(driver.hardware_error or "Hailo unavailable")
                    info = driver.get_model_info()
                    in_shape = tuple(next(iter(info.input_shapes.values())))[-3:]
                    want = (spec.input_size, spec.input_size, 3)
                    if in_shape != want:
                        raise RuntimeError(f"HEF input {in_shape} != spec {want}")
                    self._ai_spec = spec
                await driver.start()
                self._ai_detector = driver
                self._ai_detector_state = "active"
                self._ai_detector_error = None
                logger.info(
                    "On-board AI detector active: %s (%s)",
                    path,
                    self._ai_spec.tag if self._ai_spec else "simulation",
                )
            except Exception as exc:
                logger.warning("On-board AI detector unavailable: %s", exc)
                if driver is not None:
                    try:
                        await driver.stop()
                    except Exception:
                        pass
                self._ai_detector = None
                self._ai_spec = None
                self._ai_detector_state = "failed"
                self._ai_detector_error = str(exc)
        return self._ai_detector if self._ai_detector_state == "active" else None

    async def _stop_ai_detector(self, next_state: str) -> None:
        """Stop the detector driver (letting go of the Hailo) and set ``next_state``.

        ``/dev/hailo0`` is free once no model holds the VDevice: a loaded VLA keeps it open.
        """
        async with self._ai_detector_lock:
            driver = self._ai_detector
            self._ai_detector = None
            self._ai_spec = None
            self._ai_detector_state = next_state
            self._ai_detector_error = None
            if driver is not None:
                try:
                    await driver.stop()
                except Exception as exc:
                    logger.warning("Error stopping AI detector: %s", exc)

    async def _reload_detector(self) -> None:
        """Stop the detector and load it again (``reload_detector``).

        A model is configured once per opened VDevice (``HailoDevice``). When a VLA keeps the
        VDevice that the detector was configured on open, the VLA lets go too, so the VDevice
        closes, the detector is configured on a fresh one and the VLA is loaded again after it.
        """
        await self._stop_ai_detector("unloaded")
        vla_hef = await self._stop_vla() if self._hailo.needs_fresh(DETECTOR_SLOT) else None
        await self._ensure_ai_detector()
        if vla_hef is not None:
            await self._load_vla(vla_hef)

    async def _drop_vla_locked(self) -> str | None:
        """Stop the VLA driver (``_vla_lock`` held); the HEF it ran, or None if none ran."""
        driver, hef = self._vla, (self._vla_hef if self._vla_state == "active" else None)
        self._vla = None
        self._vla_state = "unloaded"
        self._vla_error = None
        if driver is not None:
            try:
                await driver.stop()
            except Exception as exc:
                logger.warning("Error stopping the VLA model: %s", exc)
        return hef

    async def _stop_vla(self) -> str | None:
        """Unload the VLA (letting go of the Hailo); the HEF it ran, or None if none ran."""
        async with self._vla_lock:
            return await self._drop_vla_locked()

    async def _load_vla(self, hef_path: Any) -> None:
        """Load the VLA HEF at ``hef_path`` on the shared Hailo, replacing any VLA loaded before.

        Never raises: a missing file, a busy or absent Hailo leaves the slot ``failed`` with the
        reason in ``vla_status``. When the VLA was configured on the open VDevice before (the
        detector keeps it open), the detector lets go as well, so the VDevice closes and both
        are configured on a fresh one: the VLA now, the detector with the next frame.
        """
        async with self._vla_lock:
            await self._drop_vla_locked()
            if self._hailo.needs_fresh(VLA_SLOT):
                await self._stop_ai_detector("unloaded")
            path = Path(hef_path) if isinstance(hef_path, str) and hef_path else None
            self._vla_hef = str(path) if path is not None else None
            driver = None
            try:
                if path is None or path.suffix.lower() != ".hef" or not path.is_file():
                    raise FileNotFoundError(f"no .hef file at {hef_path!r}")
                driver = HailoDriver({"hef_path": str(path)}, device=self._hailo, slot=VLA_SLOT)
                await driver.initialize()
                if not self.sim_mode and not driver.hardware_available:
                    raise RuntimeError(driver.hardware_error or "Hailo unavailable")
                await driver.start()
                self._vla, self._vla_state, self._vla_error = driver, "active", None
                logger.info("VLA model active on the Hailo: %s", path)
            except Exception as exc:
                logger.warning("VLA model not loaded: %s", exc)
                if driver is not None:
                    try:
                        await driver.stop()
                    except Exception:
                        pass
                self._vla, self._vla_state, self._vla_error = None, "failed", str(exc)

    def _vla_status(self) -> dict[str, Any]:
        driver = self._vla
        info = driver.get_model_info() if driver is not None else None
        return {
            "state": self._vla_state,
            "hef_path": self._vla_hef,
            "error": self._vla_error,
            "hardware_available": bool(driver is not None and driver.hardware_available),
            "model": info.name if info else None,
            "inputs": {n: list(s) for n, s in info.input_shapes.items()} if info else None,
            "outputs": {n: list(s) for n, s in info.output_shapes.items()} if info else None,
            "device": self._hailo.status(),
        }

    async def _infer_vla(self, payload: Any) -> dict[str, Any]:
        """One VLA inference on the shared Hailo: tensors in, tensors out (``tensor_wire``).

        The inputs are named as the HEF's input vstreams, one frame each; the outputs come back
        named as its output vstreams, dequantized to float32. The Hailo work runs on the same
        single worker as the detector's.
        """
        try:
            inputs = decode_tensors(payload)
        except TensorWireError as exc:
            return {"status": "error", "error": f"bad inputs: {exc}"}
        async with self._vla_lock:
            driver = self._vla
            if driver is None:
                return {"status": "error", "error": f"no VLA model loaded ({self._vla_state})"}
            try:
                frame = driver.conform_inputs(inputs)
                if driver.hardware_available:
                    loop = asyncio.get_running_loop()
                    result = await loop.run_in_executor(
                        self._ai_executor, driver.infer_blocking, frame
                    )
                else:  # simulation: the simulated driver is cheap and async
                    result = await driver.infer(frame)
            except Exception as exc:
                return {"status": "error", "error": f"VLA inference failed: {exc}"}
        return {
            "status": "success",
            "data": {
                "outputs": encode_tensors(result.outputs),
                "inference_time_ms": round(result.inference_time_ms, 3),
                "model": result.model_name,
            },
        }

    @staticmethod
    def _detections_data(frame: CameraFrame) -> dict[str, Any]:
        """What ``get_detections`` reports of an analysed frame: its identity, size, capture
        time, age (s, from capture to this reply) and annotations, without the image."""
        meta = frame.metadata
        age = capture_age_s(meta.captured_mono_ms)
        return {
            "frame_id": meta.frame_id,
            "sequence": meta.sequence_number,
            "timestamp": meta.timestamp.isoformat(),
            "captured_mono_ms": meta.captured_mono_ms,
            "age_s": None if age is None else round(age, 3),
            "width": meta.width,
            "height": meta.height,
            "annotations": frame.ai_annotations,
        }

    # --- the stereo camera: the Hailo detector's eye ------------------------------------
    # A lens that sees nothing is logged again only after it has seen for this long.
    BLIND_LOG_AGAIN_S = 10.0
    # Reads in a row without a frame before the camera is released (half a second at 30 fps).
    STEREO_MAX_MISSES = 15
    # How long a released or unopenable stereo camera waits before the next attempt.
    STEREO_REOPEN_S = 5.0
    # A synthetic stereo pair costs ~50 ms of CPU and holds nothing to detect. This period keeps
    # the simulated pair as live as a real one (camera_ipc_client.LIVE_FRAME_MAX_AGE_S).
    STEREO_SIM_PERIOD_S = 0.25
    # A stereo frame older than this is not served by ``get_stereo_frame`` (30 fps hardware
    # delivers one every 33 ms). What feeds motion refuses a much younger one already.
    STEREO_MAX_FRAME_AGE_S = 2.0
    # The depth view is matched at most this often, however many viewers ask: a request inside
    # the period is answered with the frame already computed (the Pi's CPU budget; the router
    # clamps a depth stream to the same rate).
    STEREO_DEPTH_MAX_FPS = 5.0
    # ``stereo_status`` reports a depth frame's coverage only while it is this recent (s).
    STEREO_DEPTH_STATUS_S = 5.0

    @staticmethod
    def _stereo_hardware_config() -> dict[str, Any] | None:
        """``camera.stereo`` from config/hardware.yaml, unset values dropped; None if absent."""
        from ..core.config_loader import ConfigLoader

        hardware, _ = ConfigLoader().load()
        stereo = hardware.camera.stereo
        return None if stereo is None else stereo.model_dump(exclude_none=True)

    def _start_stereo_feed(self) -> None:
        """Start reading the stereo camera, unless hardware.yaml leaves it out."""
        if self._stereo_task is not None:
            return
        try:
            config = self._stereo_hardware_config()
        except Exception as exc:
            self._stereo_state = "failed"
            self._stereo_error = f"the stereo camera configuration cannot be read: {exc}"
            logger.warning("Stereo camera not started: %s", self._stereo_error)
            return
        if config is None or config.get("enabled") is False:
            self._stereo_state = "disabled"
            self._stereo_error = "the stereo camera is not enabled in config/hardware.yaml"
            return
        self._stereo_config = config
        self._stereo_task = asyncio.create_task(self._stereo_feed_loop())

    async def _stereo_feed_loop(self) -> None:
        """Read the stereo camera and run the detector on every left-eye image.

        A camera that cannot be opened, or stops delivering frames, is released and tried
        again every ``STEREO_REOPEN_S`` s; until then ``stereo_status`` and ``detector_status``
        say why no new detections arrive, and ``get_detections`` keeps reporting the last
        analysed frame with its age.
        """
        from ..drivers.sensors.stereo_camera_driver import StereoCameraDriver

        loop = asyncio.get_running_loop()
        simulated = is_simulation_mode()
        misses = 0
        # The read of the next frame runs while the current one is analysed, so the detector
        # keeps pace with the camera instead of alternating with it.
        pending: asyncio.Future | None = None
        try:
            while self.running:
                if self._stereo_driver is None:
                    driver = StereoCameraDriver(self._stereo_config)
                    try:
                        await loop.run_in_executor(self._stereo_executor, _open_stereo, driver)
                    except asyncio.CancelledError:
                        # Cancelled while opening: the open still finishes on its worker, and
                        # the release below runs after it.
                        self._stereo_driver = driver
                        raise
                    except Exception as exc:
                        error = f"the stereo camera cannot be opened: {exc}"
                        if error != self._stereo_error:
                            logger.warning("Stereo camera: %s", error)
                        self._stereo_state = "failed"
                        self._stereo_error = error
                        self._stereo_driver = driver  # released (a half-open device) below
                        await self._close_stereo()
                        await asyncio.sleep(self.STEREO_REOPEN_S)
                        continue
                    self._stereo_driver = driver
                    misses = 0
                    logger.info("Stereo camera open: %s", self._stereo_config.get("device_path"))
                    # The pair keeps its own capture, so its own values go on again here,
                    # without touching the CSI camera.
                    self._apply_picture_controls(devices=frozenset({"stereo"}))
                started = time.monotonic()
                if pending is None:
                    pending = loop.run_in_executor(
                        self._stereo_executor, _read_stereo, self._stereo_driver
                    )
                pair, captured_mono_ms = await pending
                pending = None
                if pair is None:
                    misses += 1
                    if misses >= self.STEREO_MAX_MISSES:
                        self._stereo_state = "failed"
                        self._stereo_error = f"no frame from the stereo camera in {misses} reads"
                        logger.warning("Stereo camera: %s; releasing it", self._stereo_error)
                        await self._close_stereo()
                        await asyncio.sleep(self.STEREO_REOPEN_S)
                    continue
                misses = 0
                self._stereo_state = "active"
                self._stereo_error = None
                self._stereo_frame, self._stereo_captured_ms = pair, captured_mono_ms
                if not simulated:  # a simulated read returns at once: it waits out the period
                    pending = loop.run_in_executor(
                        self._stereo_executor, _read_stereo, self._stereo_driver
                    )
                frame = self._stereo_left_frame(pair, captured_mono_ms)
                if self.stream.ai_processing_enabled and await self._process_frame_for_ai(
                    frame, pair.left
                ):
                    self._last_ai_frame = frame  # what get_detections reports
                if simulated:
                    elapsed = time.monotonic() - started
                    await asyncio.sleep(max(0.0, self.STEREO_SIM_PERIOD_S - elapsed))
        finally:
            if pending is not None:
                pending.cancel()  # its read still finishes before the release below
            await self._close_stereo()

    async def _close_stereo(self) -> None:
        """Release the stereo camera on its own worker, after any read in flight."""
        driver, self._stereo_driver = self._stereo_driver, None
        if driver is None:
            return
        try:
            await asyncio.get_running_loop().run_in_executor(
                self._stereo_executor, _close_stereo_driver, driver
            )
        except Exception as exc:
            logger.warning("Error releasing the stereo camera: %s", exc)

    def _stereo_left_frame(self, pair: Any, captured_mono_ms: int) -> CameraFrame:
        """The left eye of ``pair`` as an (image-less) frame for the detector's bookkeeping."""
        self._stereo_sequence += 1
        height, width = pair.left.shape[:2]
        metadata = FrameMetadata(
            frame_id=f"stereo_left_{self._stereo_sequence:06d}",
            timestamp=datetime.fromtimestamp(pair.timestamp, UTC),
            sequence_number=self._stereo_sequence,
            width=width,
            height=height,
            format=FrameFormat.JPEG,
            captured_mono_ms=captured_mono_ms,
        )
        return CameraFrame(metadata=metadata)

    def _stereo_status(self) -> dict[str, Any]:
        """The stereo camera as this service sees it; sizes are of the newest pair."""
        pair = self._stereo_frame
        age = capture_age_s(self._stereo_captured_ms)
        driver = self._stereo_driver
        return {
            "state": self._stereo_state,
            "error": self._stereo_error,
            "device_path": self._stereo_config.get("device_path"),
            "frame_count": self._stereo_sequence,
            "width": int(pair.combined.shape[1]) if pair is not None else None,
            "height": int(pair.combined.shape[0]) if pair is not None else None,
            "eye_width": int(pair.left.shape[1]) if pair is not None else None,
            "last_frame_age_s": None if age is None else round(age, 3),
            # What the picture controls were set to when the camera was opened: ``applied``
            # (value the camera holds) and ``failed`` (why not); None when none are configured.
            "controls": getattr(driver, "control_report", None),
            "depth": self._depth_status(pair),
        }

    def _depth_status(self, pair: Any) -> dict[str, Any]:
        """The depth view's state: whether it can be computed, its size, and how well the
        newest frame matched (``valid_fraction``; None while none is recent)."""
        error = (
            self._depth_error if OPENCV_AVAILABLE else "OpenCV is not available to compute depth"
        )
        work_w = DEPTH_SETTINGS.work_width
        width = height = None
        if pair is not None:
            eye_h, eye_w = pair.left.shape[:2]
            width = min(work_w, int(eye_w))
            height = max(1, round(eye_h * width / eye_w))
        cache = self._depth_cache
        recent = (
            cache is not None and time.time() - cache.computed_wall < self.STEREO_DEPTH_STATUS_S
        )
        return {
            # Whether depth can be asked for at all; ``error`` is the last failure to compute it.
            "available": OPENCV_AVAILABLE,
            "error": error,
            "max_fps": self.STEREO_DEPTH_MAX_FPS,
            "width": width,
            "height": height,
            "num_disparities": DEPTH_SETTINGS.num_disparities,
            # Unrectified, uncalibrated: a relative view, never metres (stereo_depth.py).
            "rectified": False,
            "valid_fraction": round(cache.result.valid_fraction, 4) if recent else None,
        }

    async def _get_stereo_depth(self, quality: Any) -> dict[str, Any]:
        """The newest stereo pair as a colourised disparity map: one base64 JPEG.

        Matched only on request, at most ``STEREO_DEPTH_MAX_FPS`` times a second whoever asks
        (a request inside the period, or for a pair already matched, gets the frame already
        made), on a worker of its own. It refuses what ``get_stereo_frame`` refuses: no pair
        yet, a camera that is not delivering, a pair older than ``STEREO_MAX_FRAME_AGE_S`` or of
        unknown age. The age is the source pair's, from its capture on the monotonic clock.
        """
        if quality is None:
            quality = 70
        if isinstance(quality, bool) or not isinstance(quality, int) or not 10 <= quality <= 95:
            return {"status": "error", "error": "quality must be an integer from 10 to 95"}
        pair, captured_mono_ms = self._stereo_frame, self._stereo_captured_ms
        if pair is None:
            reason = self._stereo_error or f"stereo camera {self._stereo_state}"
            return {"status": "error", "error": f"No stereo frame yet ({reason})"}
        age_s = capture_age_s(captured_mono_ms)
        if self._stereo_state != "active" or age_s is None or age_s > self.STEREO_MAX_FRAME_AGE_S:
            reason = self._stereo_error or f"stereo camera {self._stereo_state}"
            how_old = "of unknown age" if age_s is None else f"{age_s:.1f} s old"
            return {"status": "error", "error": f"The newest stereo frame is {how_old} ({reason})"}
        if not OPENCV_AVAILABLE:
            return {"status": "error", "error": "OpenCV is unavailable to compute depth"}
        loop = asyncio.get_running_loop()
        try:
            async with self._depth_lock:
                cache = self._depth_cache
                key = (pair.frame_id, pair.timestamp)
                reusable = cache is not None and (
                    cache.source_key == key
                    or time.monotonic() - cache.computed_at < 1.0 / self.STEREO_DEPTH_MAX_FPS
                )
                if not reusable:
                    if self._depth_engine is None:
                        self._depth_engine = StereoDepth(DEPTH_SETTINGS)
                    result = await loop.run_in_executor(
                        self._depth_executor, self._depth_engine.compute, pair.left, pair.right
                    )
                    self._depth_sequence += 1
                    cache = _DepthFrame(
                        sequence=self._depth_sequence,
                        source_key=key,
                        source_timestamp=pair.timestamp,
                        source_captured_mono_ms=captured_mono_ms,
                        source_frame_id=pair.frame_id,
                        computed_at=time.monotonic(),
                        computed_wall=time.time(),
                        result=result,
                    )
                    self._depth_cache = cache
                    self._depth_error = None
                if cache.jpeg is None or cache.jpeg_quality != quality:
                    cache.jpeg = await loop.run_in_executor(
                        self._depth_executor, _encode_depth, cache.result, quality
                    )
                    cache.jpeg_quality = quality
        except DepthUnavailable as exc:
            self._depth_error = str(exc)
            return {"status": "error", "error": str(exc)}
        except Exception as exc:
            self._depth_error = f"Stereo depth failed: {exc}"
            logger.warning("Stereo depth: %s", exc)
            return {"status": "error", "error": self._depth_error}
        result = cache.result
        return {
            "status": "success",
            "data": {
                "frame_id": f"depth_{cache.sequence:06d}",
                "source_frame_id": cache.source_frame_id,
                "timestamp": datetime.fromtimestamp(cache.source_timestamp, UTC).isoformat(),
                "captured_mono_ms": cache.source_captured_mono_ms,
                "age_s": round(capture_age_s(cache.source_captured_mono_ms), 3),
                "depth": base64.b64encode(cache.jpeg).decode("ascii"),
                "width": result.width,
                "height": result.height,
                "num_disparities": result.num_disparities,
                "valid_fraction": round(result.valid_fraction, 4),
                "compute_ms": round(result.compute_ms, 1),
                "rectified": False,
            },
        }

    async def _get_stereo_frame(self, eyes: Any, quality: Any) -> dict[str, Any]:
        """The newest stereo pair as base64 JPEGs, one per requested eye."""
        if eyes is None:
            eyes = ["left", "right"]
        if not isinstance(eyes, list) or not eyes or not set(eyes) <= {"left", "right"}:
            return {"status": "error", "error": "eyes must be a non-empty list of left/right"}
        if quality is None:
            quality = 85
        if isinstance(quality, bool) or not isinstance(quality, int) or not 10 <= quality <= 95:
            return {"status": "error", "error": "quality must be an integer from 10 to 95"}
        pair, captured_mono_ms = self._stereo_frame, self._stereo_captured_ms
        if pair is None:
            reason = self._stereo_error or f"stereo camera {self._stereo_state}"
            return {"status": "error", "error": f"No stereo frame yet ({reason})"}
        age_s = capture_age_s(captured_mono_ms)
        if self._stereo_state != "active" or age_s is None or age_s > self.STEREO_MAX_FRAME_AGE_S:
            # The detector keeps the last analysed frame (with its age); a frame consumer
            # must never take a frozen image for the live view.
            reason = self._stereo_error or f"stereo camera {self._stereo_state}"
            how_old = "of unknown age" if age_s is None else f"{age_s:.1f} s old"
            return {"status": "error", "error": f"The newest stereo frame is {how_old} ({reason})"}
        if not OPENCV_AVAILABLE:
            return {"status": "error", "error": "OpenCV is unavailable to encode the frame"}
        try:
            images = await asyncio.get_running_loop().run_in_executor(
                self.executor, _encode_eyes, pair, tuple(dict.fromkeys(eyes)), quality
            )
        except Exception as exc:
            return {"status": "error", "error": f"Stereo frame encoding failed: {exc}"}
        return {
            "status": "success",
            "data": {
                "frame_id": pair.frame_id,
                "timestamp": datetime.fromtimestamp(pair.timestamp, UTC).isoformat(),
                "captured_mono_ms": captured_mono_ms,
                "age_s": round(capture_age_s(captured_mono_ms), 3),
                **images,
            },
        }

    def _detector_brief(self) -> dict[str, Any]:
        """What says whether the detector is meant to be looking: part of ``detector_status`` and
        of every ``get_detections`` answer."""
        return {
            "state": self._ai_detector_state,
            "source_state": self._stereo_state,
            "enabled": self.stream.ai_processing_enabled,
        }

    async def _detector_status(self) -> dict[str, Any]:
        driver = self._ai_detector
        spec = self._ai_spec
        return {
            **self._detector_brief(),
            "hef_path": self.detector_hef_path(),
            "tag": spec.tag if spec else None,
            "classes": len(spec.class_names) if spec else None,
            "conf_threshold": spec.conf_threshold if spec else None,
            "class_conf_thresholds": dict(spec.class_conf_thresholds) if spec else None,
            "middle_look": spec.middle_look if spec else None,
            "hardware_available": bool(driver is not None and driver.hardware_available),
            "error": self._ai_detector_error,
            "health": await driver.health_check() if driver is not None else None,
            # What the detector looks through: no stereo frames, no new detections.
            "source": "stereo_left",
            "source_error": self._stereo_error,
        }

    def _frame_to_tensor(self, frame: CameraFrame, image_bgr: Any = None):
        """Turn a frame into ``(input tensor, [Letterbox])``, one for each look the model takes at
        it; None if undecodable. Raises ``_NothingToSee`` for a picture with nothing to see.

        ``image_bgr`` is the frame's pixels when the caller already has them (the stereo
        eye); otherwise the frame's JPEG is decoded.
        """
        import numpy as np

        if self._ai_spec is None:
            # Simulation: the simulated driver ignores its input.
            return np.zeros((1, 640, 640, 3), np.uint8), [letterbox_params(640, 640, 640)]
        if not OPENCV_AVAILABLE:
            return None
        bgr = image_bgr
        if bgr is None:
            raw = frame.get_frame_data()
            if not raw:
                return None
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
        if sees_nothing(bgr):
            raise _NothingToSee
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return looks(rgb, self._ai_spec)

    def _decode_detections(self, result, lbs: list[Letterbox]) -> list[dict[str, Any]]:
        """Turn a Hailo inference result into annotation dicts."""
        model = (getattr(result, "model_name", "") or "").lower()
        annotation: dict[str, Any] = {
            "type": "object_detection",
            "model": getattr(result, "model_name", "unknown"),
            "processing_time_ms": round(getattr(result, "inference_time_ms", 0.0), 2),
        }
        if "sim" in model:
            # Representative output for simulation/testing (the sim tensor is
            # random noise, so we don't decode it).
            annotation["source"] = "simulation"
            annotation["objects"] = [
                {"class": "grass", "confidence": 0.95, "bbox": [0, 0, 100, 100]},
            ]
        else:
            annotation["source"] = "hardware"
            spec = self._ai_spec
            if spec is None:
                raise RuntimeError("no detector spec loaded")
            annotation["model"] = spec.tag
            # Decode errors propagate to _note_inference_failure (rate-limited).
            annotation["objects"] = decode_looks(result.outputs, spec, lbs)
        return [annotation]

    def _note_blind_picture(self) -> None:
        """Say in detector_status why no picture is analysed; log it when it starts."""
        now = time.monotonic()
        # At dusk a picture can swing round the limit: one that saw again for a moment is no
        # new start.
        if now - self._ai_blind_at > self.BLIND_LOG_AGAIN_S:
            logger.warning("AI detector: %s", LEFT_LENS_BLIND)
        self._ai_blind_at = now
        self._ai_detector_error = LEFT_LENS_BLIND

    def _note_inference_failure(self, exc: Exception) -> None:
        """Expose a hardware inference failure in detector_status; log 1st and every 100th."""
        self._ai_infer_failures += 1
        self._ai_detector_error = f"inference failed ({self._ai_infer_failures}x): {exc}"
        if self._ai_infer_failures == 1 or self._ai_infer_failures % 100 == 0:
            logger.warning("AI inference failed (%dx): %s", self._ai_infer_failures, exc)

    def _detect_blocking(
        self, frame: CameraFrame, detector, image_bgr: Any = None
    ) -> list[dict[str, Any]]:
        """Preprocess, infer and decode one frame on the AI executor thread."""
        prepared = self._frame_to_tensor(frame, image_bgr)
        if prepared is None:
            # Not "nothing detected": the model never saw this frame.
            raise RuntimeError("the frame could not be turned into the model's input")
        tensor, lbs = prepared
        return self._decode_detections(detector.infer_blocking(tensor), lbs)

    async def _process_frame_for_ai(self, frame: CameraFrame, image_bgr: Any = None) -> bool:
        """Run AI analysis on a frame and attach annotations; True when it was analysed.
        Order of preference: a registered consumer analyzer, then the on-board
        Hailo object detector. If neither is available, the frame is marked
        processed with no (fabricated) annotations and False is returned: "nothing
        detected" only ever comes from an analysis that ran, on a picture that holds
        something to see.
        """
        try:
            frame.processed_for_ai = True

            if self._ai_analyzer is not None:
                result = self._ai_analyzer(frame)
                if inspect.isawaitable(result):
                    result = await result
                frame.ai_annotations = list(result or [])
                return True

            detector = await self._ensure_ai_detector()
            if detector is not None:
                try:
                    if self._ai_spec is None:
                        # Simulation: the simulated driver is cheap and async.
                        tensor, lbs = self._frame_to_tensor(frame)
                        inference = await detector.infer(tensor)
                        frame.ai_annotations = self._decode_detections(inference, lbs)
                        return True
                    # Hardware: JPEG decode + letterbox + inference + decode take
                    # ~35-50 ms (yolo26s, one look); keep them off the event loop. The lock keeps
                    # release/reload from stopping the driver mid-inference.
                    async with self._ai_detector_lock:
                        if self._ai_detector is detector:
                            loop = asyncio.get_running_loop()
                            frame.ai_annotations = await loop.run_in_executor(
                                self._ai_executor,
                                self._detect_blocking,
                                frame,
                                detector,
                                image_bgr,
                            )
                            self._ai_infer_failures = 0
                            self._ai_detector_error = None
                            return True
                except _NothingToSee:
                    self._note_blind_picture()
                except Exception as exc:
                    self._note_inference_failure(exc)

            frame.ai_annotations = []

        except Exception as e:
            logger.warning(f"AI processing error: {e}")
        return False

    async def _broadcast_frame_to_clients(self, frame: CameraFrame):
        """Broadcast frame to connected clients."""
        if not self.clients:
            return

        try:
            # Create frame message
            message = {"type": "frame", "data": frame.model_dump(mode="json")}
            message_data = json.dumps(message).encode() + b"\n"

            # Send to all clients
            disconnected_clients = set()

            for client in list(self.clients):
                try:
                    client.write(message_data)
                    await asyncio.wait_for(client.drain(), timeout=self._client_drain_timeout)
                    self.stream.statistics.bytes_transmitted += len(message_data)
                except TimeoutError:
                    logger.warning(
                        "Camera client drain exceeded %.2fs; disconnecting",
                        self._client_drain_timeout,
                    )
                    disconnected_clients.add(client)
                    self.stream.statistics.transmission_errors += 1
                except ConnectionError as e:  # the backend hangs up after each picture it takes
                    logger.debug("Camera client hung up: %s", e)
                    disconnected_clients.add(client)
                except Exception as e:
                    logger.warning(f"Failed to send frame to client: {e}")
                    disconnected_clients.add(client)

            # Clean up disconnected clients
            for client in disconnected_clients:
                self.clients.discard(client)
                self.stream.client_count = len(self.clients)

        except Exception as e:
            logger.error(f"Frame broadcast error: {e}")
            self.stream.statistics.transmission_errors += 1

    async def _save_frame_to_disk(self, frame: CameraFrame):
        """Save frame to disk storage."""
        try:
            timestamp = frame.metadata.timestamp.strftime("%Y%m%d_%H%M%S")
            filename = f"frame_{timestamp}_{frame.metadata.frame_id}.jpg"
            file_path = self.storage_dir / filename

            frame_data = frame.get_frame_data()
            if frame_data:
                await asyncio.get_event_loop().run_in_executor(
                    self.executor, file_path.write_bytes, frame_data
                )

                frame.stored_to_disk = True
                frame.file_path = str(file_path)

                logger.debug(f"Frame saved to {file_path}")

        except Exception as e:
            logger.error(f"Failed to save frame to disk: {e}")

    async def get_current_frame(self) -> CameraFrame | None:
        """Get the most recent frame."""
        return self.stream.current_frame

    async def update_configuration(self, config_data: dict[str, Any]) -> bool:
        """Update camera configuration.

        A picture-only change goes through :meth:`_configure_picture`, which acknowledges only
        what the devices took and persists it; the bool contract stays for existing callers.
        Anything naming a geometry setting keeps the older path, which reparses the stream.
        """
        try:
            changed: set[str] = {
                key for key in config_data if hasattr(self.stream.configuration, key)
            }
            if (
                changed
                and changed <= set(PictureControls.model_fields)
                and not changed & GEOMETRY_SETTINGS
            ):
                result = await self._configure_picture({key: config_data[key] for key in changed})
                return result.get("status") == "success"

            # Update configuration
            for key, value in config_data.items():
                if hasattr(self.stream.configuration, key):
                    setattr(self.stream.configuration, key, value)

            # Apply configuration camera if active. A picture-only change is applied in place:
            # restarting the camera for a brightness change would drop frames for seconds.
            if not self.sim_mode and self.camera:
                if changed & GEOMETRY_SETTINGS:
                    await self._apply_camera_configuration()
                else:
                    self._apply_picture_controls()
            # A picture change is an operator decision: keep it across a restart.
            if changed & set(PICTURE_CONTROLS):
                self._save_picture()

            logger.info(f"Camera configuration updated: {config_data}")
            return True

        except Exception as e:
            logger.error(f"Failed to update configuration: {e}")
            return False

    async def _apply_camera_configuration(self):
        """Apply configuration to camera hardware."""
        try:
            if PICAMERA_AVAILABLE and isinstance(self.camera, Picamera2):
                # Reconfigure Pi Camera with video-friendly settings
                config = self.camera.create_video_configuration(
                    main={
                        "format": "RGB888",
                        "size": (
                            self.stream.configuration.width,
                            self.stream.configuration.height,
                        ),
                    }
                )
                try:
                    config["buffer_count"] = max(3, min(6, self.stream.configuration.buffer_size))
                except Exception:
                    pass

                try:
                    self.camera.stop()
                except Exception:
                    pass
                self.camera.configure(config)
                self.camera.start()

                fps = self.stream.configuration.framerate
                if fps > 0:
                    frame_duration_us = int(1_000_000 / fps)
                    try:
                        self.camera.set_controls(
                            {"FrameDurationLimits": (frame_duration_us, frame_duration_us)}
                        )
                    except Exception as exc:
                        logger.debug("Unable to enforce PiCamera2 frame duration limits: %s", exc)

            elif OPENCV_AVAILABLE and isinstance(self.camera, cv2.VideoCapture):
                # Update OpenCV camera properties
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.stream.configuration.width)
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.stream.configuration.height)
                self.camera.set(cv2.CAP_PROP_FPS, self.stream.configuration.framerate)

            # A restart drops the picture controls with the stream, so they go back on here.
            if not self.sim_mode and self.camera is not None:
                self._apply_picture_controls(devices=frozenset({"csi"}))

        except Exception as e:
            logger.error(f"Failed to apply camera configuration: {e}")
            raise

    def add_frame_callback(self, callback: Callable[[CameraFrame], None]):
        """Add callback for frame processing."""
        self.frame_callbacks.append(callback)

    def remove_frame_callback(self, callback: Callable[[CameraFrame], None]):
        """Remove frame callback."""
        if callback in self.frame_callbacks:
            self.frame_callbacks.remove(callback)

    async def get_stream_statistics(self) -> StreamStatistics:
        """Get current streaming statistics."""
        return self.stream.statistics

    async def reset_statistics(self):
        """Reset streaming statistics."""
        self.stream.statistics = StreamStatistics()
        logger.info("Camera statistics reset")

    async def shutdown(self):
        """Shutdown camera service."""
        logger.info("Shutting down camera service...")

        self.running = False

        # Stop streaming
        await self.stop_streaming()

        # Close camera
        if not self.sim_mode and self.camera:
            try:
                if PICAMERA_AVAILABLE and isinstance(self.camera, Picamera2):
                    self.camera.stop()
                    self.camera.close()
                elif OPENCV_AVAILABLE and isinstance(self.camera, cv2.VideoCapture):
                    self.camera.release()
            except Exception as e:
                logger.error(f"Error closing camera: {e}")

        # Stop the stereo feed (it runs the detector) and release the stereo camera
        if self._stereo_task is not None:
            self._stereo_task.cancel()
            try:
                await self._stereo_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning("Stereo feed stopped with an error: %s", exc)
            self._stereo_task = None

        # Release the Hailo (both models, so the VDevice closes) before the IPC socket goes away
        if self._ai_detector is not None:
            await self._stop_ai_detector("released")
        if self._vla is not None:
            await self._stop_vla()

        # Close IPC server
        if self.ipc_server:
            self.ipc_server.close()
            await self.ipc_server.wait_closed()

        # Clean up only a socket this instance created
        if self._socket_owned and os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        self._socket_owned = False

        # Shutdown executor
        self.executor.shutdown(wait=True)
        self._ai_executor.shutdown(wait=True)
        self._stereo_executor.shutdown(wait=True)
        self._depth_executor.shutdown(wait=True)

        logger.info("Camera service shutdown complete")


def _monotonic_ms() -> int:
    """This host's monotonic clock in whole ms: the clock pictures are stamped with."""
    return time.monotonic_ns() // 1_000_000


def _read_stereo(driver: Any) -> tuple[Any, int]:
    """One pair (or None) and the time just before it was read, taken on the reading thread, so
    a picture's age is never understated."""
    captured_mono_ms = _monotonic_ms()
    return driver.read(), captured_mono_ms


def _open_stereo(driver: Any) -> None:
    """Open and start the stereo camera (on the stereo worker; the probe read blocks)."""
    asyncio.run(driver.initialize())
    asyncio.run(driver.start())


def _close_stereo_driver(driver: Any) -> None:
    asyncio.run(driver.stop())


@dataclass
class _DepthFrame:
    """The depth map made most recently, and the pair it was made from."""

    sequence: int
    source_key: tuple[Any, float]  # (frame_id, timestamp) of the pair: names it, even after a
    # camera reopen restarts the frame counter
    source_timestamp: float  # wall clock, when the pair was captured
    source_captured_mono_ms: int  # the same moment on the monotonic clock, for its age
    source_frame_id: Any
    computed_at: float  # monotonic, for the rate cap
    computed_wall: float  # wall clock, for the status
    result: DepthResult
    jpeg: bytes | None = None
    jpeg_quality: int | None = None


def _encode_depth(result: DepthResult, quality: int) -> bytes:
    """JPEG of a depth map (on the depth worker)."""
    ok, buffer = cv2.imencode(".jpg", result.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding of the depth map failed")
    return buffer.tobytes()


def _encode_eyes(pair: Any, eyes: tuple[str, ...], quality: int) -> dict[str, str]:
    """Base64 JPEG of each eye of a stereo pair."""
    out: dict[str, str] = {}
    for eye in eyes:
        ok, buffer = cv2.imencode(".jpg", getattr(pair, eye), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError(f"JPEG encoding of the {eye} eye failed")
        out[eye] = base64.b64encode(buffer.tobytes()).decode("ascii")
    return out


# Global camera service instance
camera_service = CameraStreamService()


async def main():
    """Main entry point for camera service."""
    # Set up logging
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Handle shutdown signals
    def signal_handler(sig, frame):
        logger.info(f"Received signal {sig}, shutting down...")
        asyncio.create_task(camera_service.shutdown())

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        # Initialize and start camera service
        if await camera_service.initialize():
            await camera_service.start_streaming()

            # Keep service running
            while camera_service.running:
                await asyncio.sleep(1)
        else:
            logger.error("Failed to initialize camera service")
            return 1

    except Exception as e:
        logger.error(f"Camera service error: {e}")
        return 1

    finally:
        await camera_service.shutdown()

    return 0


if __name__ == "__main__":
    import sys

    sys.exit(asyncio.run(main()))
