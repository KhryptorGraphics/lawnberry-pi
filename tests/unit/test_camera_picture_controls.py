"""Camera picture controls: the GUI's sliders have to reach the hardware, or be refused loudly.

Nothing applied these settings before: ``CameraConfiguration`` carried brightness/contrast/
saturation/sharpness and the camera service only ever set the frame duration. Two backends now
take them - libcamera on the CSI camera (whose units are the settings' own) and V4L2 on the USB
pair (whose ranges are per-driver) - and the mapping is what these tests pin, because the
hardware is not on this host.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.src.models.camera_stream import CameraConfiguration
from backend.src.services.camera_ipc_client import PICTURE_CONFIGURE_TIMEOUT
from backend.src.services.camera_stream_service import (
    GEOMETRY_SETTINGS,
    PICAMERA_CONTROL_NAMES,
    USB_CONTROL_NAMES,
    CameraStreamService,
    parse_v4l2_controls,
    picamera_control_values,
    usb_control_values,
)

cv2 = pytest.importorskip("cv2")

VALUES = {
    "brightness": 0.5,
    "gain": 0.25,
    "gamma": 0.5,
    "contrast": 0.0,
    "saturation": -0.25,
    "sharpness": 0.0,
    "exposure_ev": 1.5,
    "stereo_brightness": -0.5,
}


def test_the_exposure_setting_is_validated_and_defaults_to_neutral():
    assert CameraConfiguration().exposure_ev == 0.0
    assert CameraConfiguration(exposure_ev=-2.5).exposure_ev == -2.5
    with pytest.raises(ValueError, match="between -4 and 4"):
        CameraConfiguration(exposure_ev=9.0)


def test_every_control_has_a_libcamera_name():
    # VALUES is every control an operator can set: the CSI camera maps all but `gain`, and the
    # USB pair maps all of them.
    assert set(PICAMERA_CONTROL_NAMES) | {"gain", "gamma", "stereo_brightness"} == set(VALUES)
    assert set(USB_CONTROL_NAMES) | {"exposure_ev", "stereo_brightness"} == set(VALUES)


def test_libcamera_gets_the_values_in_its_own_units():
    controls = SimpleNamespace(
        Brightness="Brightness",
        Contrast="Contrast",
        Saturation="Saturation",
        Sharpness="Sharpness",
        ExposureValue="ExposureValue",
    )
    applied, refused = picamera_control_values(VALUES, controls)
    # Every libcamera control applies; gain is the one the CSI camera deliberately refuses
    # (auto-exposure owns it), and it says so rather than pretending.
    assert refused == {
        "gain": "auto-exposure owns the gain on the CSI camera; use exposure_ev",
        "gamma": "this camera backend has no such control",
        "stereo_brightness": "this camera backend has no such control",
    }
    assert applied["Brightness"] == pytest.approx(0.5)
    assert applied["Saturation"] == pytest.approx(-0.25)
    assert applied["ExposureValue"] == pytest.approx(1.5)


def test_a_control_the_build_lacks_is_named_not_raised():
    """Raspberry Pi tuning controls are not in every libcamera build."""
    controls = SimpleNamespace(ExposureValue="ExposureValue")
    applied, refused = picamera_control_values(VALUES, controls)
    assert applied == {"ExposureValue": pytest.approx(1.5)}
    # `gain` is USB-only, so the CSI camera refuses it by name too.
    assert set(refused) == {
        "brightness",
        "contrast",
        "saturation",
        "sharpness",
        "gain",
        "gamma",
        "stereo_brightness",
    }
    assert "no Brightness control" in refused["brightness"]


def test_v4l2_control_ranges_are_parsed_from_the_device_report():
    text = """User Controls

                     brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=0
                        contrast 0x00980901 (int)    : min=0 max=95 step=1 default=0 value=0
                      saturation 0x00980902 (int)    : min=0 max=100 step=1 default=64 value=64
                        exposure_auto 0x009a0901 (menu)   : min=0 max=3 default=3 value=3
"""
    ranges = parse_v4l2_controls(text)
    assert ranges["brightness"] == (-64, 0, 64)
    assert ranges["contrast"] == (0, 0, 95)
    assert ranges["saturation"] == (0, 64, 100)
    assert ranges["exposure_auto"] == (0, 3, 3)


def test_a_value_is_mapped_onto_the_drivers_own_range():
    """0 is the camera's default, -1 its minimum and +1 its maximum, whatever it reports."""
    ranges = {
        "brightness": (-64, 0, 64),
        "contrast": (0, 48, 95),
        "saturation": (0, 64, 100),
        "sharpness": (0, 2, 7),
    }
    applied, refused = usb_control_values(VALUES, ranges)
    assert applied["CAP_PROP_BRIGHTNESS"] == 32  # 0.5 of the way from 0 to 64
    assert applied["CAP_PROP_CONTRAST"] == 48  # neutral: the default
    assert applied["CAP_PROP_SATURATION"] == 48  # a quarter of the way from 64 down to 0
    assert applied["CAP_PROP_SHARPNESS"] == 2  # neutral: the default
    # Exposure is not a V4L2 EV control: it is refused with the reason, not faked.
    assert "exposure_ev" in refused
    assert "not in EV" in refused["exposure_ev"]


def test_a_control_with_no_known_range_is_mapped_onto_the_uvc_default_and_says_so():
    """No v4l2-ctl on the Pi today: map onto UVC's 0..255 and report the assumption.

    A driver that dislikes the number answers False from ``set()``, so an assumed range can be
    wrong but is never silently accepted; and the operator can see which controls were guessed.
    The default comes from camera.stereo.controls when the camera reports none.
    """
    applied, refused = usb_control_values(
        VALUES,
        {"brightness": (-64, 0, 64)},
        defaults={"contrast": 32, "saturation": 64, "sharpness": 2},
    )
    assert applied["CAP_PROP_BRIGHTNESS"] == 32  # the driver's own range, as before
    assert applied["CAP_PROP_CONTRAST"] == 32
    assert applied["CAP_PROP_SATURATION"] == 48
    assert applied["CAP_PROP_SHARPNESS"] == 2
    assert "range" in refused
    assert "UVC default range 0..255" in refused["range"]
    assert "contrast" in refused["range"] and "sharpness" in refused["range"]
    # The exposure refusal is separate and still there.
    assert "exposure_ev" in refused


def test_the_usb_controls_are_the_tone_controls_gain_and_gamma():
    assert set(USB_CONTROL_NAMES) == {
        "brightness",
        "contrast",
        "saturation",
        "sharpness",
        "gain",
        "gamma",
    }


def test_only_a_geometry_change_restarts_the_camera():
    """A brightness change must not restart the stream; a resolution change must."""
    assert GEOMETRY_SETTINGS == {"width", "height", "framerate", "format", "buffer_size"}
    assert not (set(VALUES) & GEOMETRY_SETTINGS)


# ---------------------------------------------------------------------- the routes

STATUS = {
    "status": "success",
    "data": {
        "configuration": {
            "brightness": 0.5,
            "contrast": 0.0,
            "saturation": -0.25,
            "sharpness": 0.0,
            "exposure_ev": 1.5,
            "gain": 0.25,
            "gamma": 0.5,
            "stereo_brightness": -0.5,
        },
        "picture_controls": {"applied": {"brightness": 0.5}, "refused": {"exposure_ev": "no"}},
    },
}


@pytest.fixture
def client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from backend.src.api.routers import camera as camera_router

    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    sent: list[tuple[str, dict]] = []

    async def send_command(command: str, **extra):
        sent.append((command, extra))
        return STATUS

    monkeypatch.setattr(camera_router.camera_ipc_client, "send_command", send_command)
    app = FastAPI()
    app.include_router(camera_router.router, prefix="/api/v2/camera")
    return TestClient(app), sent


def test_get_reports_the_controls_and_what_was_refused(client):
    http, sent = client
    body = http.get("/api/v2/camera/config").json()
    assert sent == [("get_status", {})]
    assert body["controls"] == VALUES
    assert body["picture_controls"]["refused"] == {"exposure_ev": "no"}


def test_post_sends_only_the_picture_controls(client):
    http, sent = client
    body = http.post(
        "/api/v2/camera/config",
        json=VALUES,
    ).json()
    assert sent[0] == (
        "configure",
        {"timeout": PICTURE_CONFIGURE_TIMEOUT, "configuration": VALUES},
    )
    assert body["controls"] == VALUES


def test_a_value_outside_the_range_is_refused_before_it_reaches_the_camera(client):
    http, sent = client
    response = http.post("/api/v2/camera/config", json={"exposure_ev": 9.0})
    assert response.status_code == 422
    assert sent == []


def test_a_patch_naming_only_the_changed_control_is_forwarded(client):
    """One slider must not rewrite the other controls: only the named field is sent."""
    http, sent = client
    http.post("/api/v2/camera/config", json={"stereo_brightness": -0.3})
    assert sent[0] == (
        "configure",
        {"timeout": PICTURE_CONFIGURE_TIMEOUT, "configuration": {"stereo_brightness": -0.3}},
    )


def test_an_empty_patch_is_refused_before_it_reaches_the_camera(client):
    http, sent = client
    response = http.post("/api/v2/camera/config", json={})
    assert response.status_code == 422
    assert sent == []


def test_an_unknown_field_is_refused_before_it_reaches_the_camera(client):
    http, sent = client
    response = http.post("/api/v2/camera/config", json={"brightnes": 0.1})
    assert response.status_code == 422
    assert sent == []


def test_a_camera_that_refuses_is_a_503_with_its_reason(client, monkeypatch):
    http, _ = client
    from backend.src.api.routers import camera as camera_router

    async def refuse(command: str, **extra):
        return {"status": "error", "message": "Configuration update failed"}

    monkeypatch.setattr(camera_router.camera_ipc_client, "send_command", refuse)
    response = http.post("/api/v2/camera/config", json={"brightness": 0.1})
    assert response.status_code == 503
    assert "Configuration update failed" in response.json()["detail"]


# --------------------------------------------------- the settings survive a restart


class _PictureHost:
    """Just enough of the service to exercise the store: the configuration and the methods."""

    PICTURE_STORE_NAME = CameraStreamService.PICTURE_STORE_NAME
    _picture_store_path = CameraStreamService._picture_store_path
    _apply_stereo_picture_controls = CameraStreamService._apply_stereo_picture_controls
    _publish_picture_report = CameraStreamService._publish_picture_report
    _v4l2_ranges = CameraStreamService._v4l2_ranges
    _apply_picture_controls = CameraStreamService._apply_picture_controls
    _publish_picture_report = CameraStreamService._publish_picture_report
    _picture_values = CameraStreamService._picture_values
    _load_saved_picture = CameraStreamService._load_saved_picture
    _apply_csi_picture_controls = CameraStreamService._apply_csi_picture_controls
    _save_picture = CameraStreamService._save_picture

    def __init__(self) -> None:
        self.stream = SimpleNamespace(configuration=CameraConfiguration())
        self._stereo_driver = None


def test_a_picture_change_is_restored_after_a_restart(tmp_path, monkeypatch):
    """A slider that silently resets on restart is a trap: the value is written and read back."""
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    first = _PictureHost()
    first.stream.configuration.brightness = 0.5
    first.stream.configuration.exposure_ev = 1.5
    first._save_picture()
    assert (tmp_path / "camera_picture.json").exists()

    restarted = _PictureHost()
    assert restarted.stream.configuration.brightness == 0.0
    restarted._load_saved_picture()
    assert restarted.stream.configuration.brightness == 0.5
    assert restarted.stream.configuration.exposure_ev == 1.5


def test_a_corrupt_or_wrong_typed_store_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    store = tmp_path / "camera_picture.json"
    host = _PictureHost()

    store.write_text("{not json", encoding="utf-8")
    host._load_saved_picture()  # no raise
    assert host.stream.configuration.brightness == 0.0

    store.write_text('{"brightness": "loud", "exposure_ev": true}', encoding="utf-8")
    host._load_saved_picture()
    assert host.stream.configuration.brightness == 0.0
    assert host.stream.configuration.exposure_ev == 0.0


class _FakeCapture:
    """A cv2.VideoCapture stand-in that records what the driver was asked for."""

    def __init__(self, accept: bool = True) -> None:
        self.calls: list[tuple[int, int]] = []
        self.accept = accept

    def set(self, prop: int, value: int) -> bool:
        self.calls.append((prop, value))
        return self.accept

    def get(self, prop: int) -> float:
        """The driver's read-back: the last accepted value for a property."""
        return float(dict(self.calls).get(prop, 0))


def test_the_stereo_pair_takes_its_own_brightness_on_the_drivers_range():
    """The pair is a second device: its brightness comes from ``stereo_brightness`` and is
    mapped onto the range the driver reports, never an assumed one."""
    host = _PictureHost()
    host.stream.configuration.brightness = 1.0  # the CSI value must not reach this device
    host.stream.configuration.stereo_brightness = -0.5
    capture = _FakeCapture()
    host._stereo_driver = SimpleNamespace(_cap=capture, _device_path="")
    host._v4l2_ranges = lambda device=None: {"brightness": (-64, 0, 64)}

    result = host._apply_stereo_picture_controls(fields=frozenset({"stereo_brightness"}))

    # -64 + (-0.5 + 1) / 2 * 128 = -32, and the readback reports the effective normalized value.
    assert dict(capture.calls)[cv2.CAP_PROP_BRIGHTNESS] == -32
    assert "CAP_PROP_BRIGHTNESS" in result["applied"]
    assert result["refused"] == {}
    assert result["effective"]["brightness"] == pytest.approx(-0.5, abs=0.02)


def test_stereo_brightness_is_not_written_on_an_assumed_range():
    """An assumed 0..255 range would report a value the device may have clamped."""
    host = _PictureHost()
    host._stereo_driver = SimpleNamespace(_cap=_FakeCapture(), _device_path="")
    host._v4l2_ranges = lambda device=None: {}

    result = host._apply_stereo_picture_controls(fields=frozenset({"stereo_brightness"}))

    assert result["applied"] == {}
    assert "brightness range could not be read" in result["refused"]["brightness"]


def test_a_stereo_driver_that_refuses_is_named(monkeypatch):
    host = _PictureHost()
    host._stereo_driver = SimpleNamespace(_cap=_FakeCapture(accept=False), _device_path="")
    host._v4l2_ranges = lambda device=None: {"brightness": (-64, 0, 64)}

    result = host._apply_stereo_picture_controls()

    assert result["applied"] == {}
    assert result["refused"]["CAP_PROP_BRIGHTNESS"] == "the stereo driver refused the value"


def test_the_report_merges_both_devices(monkeypatch):
    host = _PictureHost()
    host.sim_mode = True
    host.camera = None
    host.stream.picture_controls = {}
    host._stereo_driver = SimpleNamespace(_cap=_FakeCapture(), _device_path="")
    host._v4l2_ranges = lambda device=None: {"brightness": (-64, 0, 64)}

    report = host._apply_picture_controls()

    assert report["refused"]["camera"].startswith("no camera is open")
    assert "stereo.CAP_PROP_BRIGHTNESS" in report["applied"]


def test_a_control_id_is_keyed_by_its_name_not_the_object():
    """picamera2's set_controls resolves names; a ControlId key fails on the real library.

    The Pi proved this: the deployed service reported
    "'libcamera._libcamera.ControlId' object has no attribute 'startswith'".
    """

    class _ControlId:
        name = "Brightness"

    fake = SimpleNamespace(
        Brightness=_ControlId(),
        Contrast=None,
        Saturation=None,
        Sharpness=None,
        ExposureValue=None,
    )
    applied, refused = picamera_control_values(VALUES, fake)
    assert applied == {"Brightness": 0.5}
    assert all(isinstance(key, str) for key in applied)
    assert "contrast" in refused


def test_the_range_probe_distinguishes_absent_from_slow(monkeypatch):
    """A slow device is not a missing tool: one is retried, the other is cached as absent."""
    host = _PictureHost()
    host._v4l2_range_cache = {}
    host.V4L2_PROBE_TIMEOUT_S = 10.0
    host.stream.device_path = "/dev/video-test"
    calls = {"n": 0}

    def slow(*a, **k):
        calls["n"] += 1
        raise subprocess.TimeoutExpired(cmd="v4l2-ctl", timeout=10)

    monkeypatch.setattr(subprocess, "run", slow)
    assert host._v4l2_ranges() == {}
    assert host._v4l2_ranges() == {}  # not cached: the next application tries again
    assert calls["n"] == 2

    def present(*a, **k):
        calls["n"] += 1
        return SimpleNamespace(
            stdout="                     gamma 0x00980910 (int)    : min=100 max=300 step=1\n"
        )

    monkeypatch.setattr(subprocess, "run", present)
    assert host._v4l2_ranges() == {"gamma": (100, None, 300)}
    assert host._v4l2_ranges() == {"gamma": (100, None, 300)}  # cached
    assert calls["n"] == 3  # only one spawn for the cached pair


# ---------------------------------------------------- the service's picture patch path


def test_a_neutral_tone_control_maps_to_the_native_default_not_native_zero():
    """The CSI contrast/saturation/sharpness ranges are not -1..1: the camera's own default is
    neutral, and 0.0 must land there rather than at raw zero."""
    controls = SimpleNamespace(
        Brightness="Brightness",
        Contrast="Contrast",
        Saturation="Saturation",
        Sharpness="Sharpness",
        ExposureValue="ExposureValue",
    )
    ranges = {
        "Contrast": (0.0, 32.0, 16.0),
        "Saturation": (0.0, 32.0, 16.0),
        "Sharpness": (0.0, 16.0, 1.0),
        "Brightness": (-1.0, 1.0, 0.0),
        "ExposureValue": (-4.0, 4.0, 0.0),
    }
    applied, refused = picamera_control_values(
        {"contrast": 0.0, "saturation": 0.0, "sharpness": 0.0, "brightness": 0.5},
        controls,
        ranges,
    )
    assert refused == {}
    assert applied["Contrast"] == 16.0
    assert applied["Saturation"] == 16.0
    assert applied["Sharpness"] == 1.0
    assert applied["Brightness"] == 0.5

    applied, _ = picamera_control_values({"contrast": -1.0, "saturation": 1.0}, controls, ranges)
    assert applied["Contrast"] == 0.0
    assert applied["Saturation"] == 32.0


def test_a_value_outside_the_native_span_is_refused():
    applied, refused = picamera_control_values(
        {"brightness": 0.75},
        SimpleNamespace(Brightness="Brightness"),
        {"Brightness": (-0.5, 0.5, 0.0)},
    )
    assert applied == {}
    assert "outside this camera's Brightness range" in refused["brightness"]


class _FakePicamera:
    """A picamera2 stand-in: records set_controls and can refuse a named control."""

    def __init__(self, refuse: str | None = None) -> None:
        self.sets: list[dict[str, float]] = []
        self.refuse = refuse
        self.camera_controls = {
            "Brightness": (-1.0, 1.0, 0.0),
            "Contrast": (0.0, 32.0, 16.0),
            "Saturation": (0.0, 32.0, 16.0),
            "Sharpness": (0.0, 16.0, 1.0),
            "ExposureValue": (-4.0, 4.0, 0.0),
        }

    def set_controls(self, controls: dict[str, float]) -> None:
        if self.refuse is not None and self.refuse in controls:
            raise RuntimeError(f"driver rejected {self.refuse}")
        self.sets.append(dict(controls))


class _PatchHost:
    """The picture-patch machinery without a process-wide camera service."""

    PICTURE_STORE_NAME = CameraStreamService.PICTURE_STORE_NAME
    _picture_store_path = CameraStreamService._picture_store_path
    _picture_values = CameraStreamService._picture_values
    _save_picture = CameraStreamService._save_picture
    _load_saved_picture = CameraStreamService._load_saved_picture
    _configure_picture = CameraStreamService._configure_picture
    _apply_picture_devices = CameraStreamService._apply_picture_devices
    _rollback_picture = CameraStreamService._rollback_picture
    _apply_csi_picture_controls = CameraStreamService._apply_csi_picture_controls
    _apply_stereo_picture_controls = CameraStreamService._apply_stereo_picture_controls
    _publish_picture_report = CameraStreamService._publish_picture_report
    _v4l2_ranges = CameraStreamService._v4l2_ranges
    _restore_picture_configuration = CameraStreamService._restore_picture_configuration
    _rejected_picture_fields = staticmethod(CameraStreamService._rejected_picture_fields)

    def __init__(self) -> None:
        self.stream = SimpleNamespace(configuration=CameraConfiguration(), picture_controls={})
        self.sim_mode = False
        self.camera = None
        self._stereo_driver = None
        self._v4l2_range_cache = {}
        self._stereo_executor = ThreadPoolExecutor(max_workers=1)
        self._picture_lock = asyncio.Lock()
        self.V4L2_PROBE_TIMEOUT_S = 0.5

    def close(self) -> None:
        self._stereo_executor.shutdown(wait=False)


@pytest.fixture
def patch_host(monkeypatch, tmp_path):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    from backend.src.services import camera_stream_service as service_module

    monkeypatch.setattr(service_module, "PICAMERA_AVAILABLE", True)
    monkeypatch.setattr(service_module, "Picamera2", _FakePicamera, raising=False)
    host = _PatchHost()
    yield host
    host.close()


def test_the_csi_only_patch_leaves_the_stereo_pair_alone(patch_host):
    """Both devices are open, one slider moves: only that device is written."""
    host = patch_host
    camera = _FakePicamera()
    host.camera = camera
    stereo = _FakeCapture()
    host._stereo_driver = SimpleNamespace(_cap=stereo, _device_path="")
    host._v4l2_ranges = lambda device=None: {"brightness": (-64, 0, 64)}

    result = asyncio.run(host._configure_picture({"brightness": 0.25}))

    assert result["status"] == "success"
    assert camera.sets[-1]["Brightness"] == pytest.approx(0.25)
    assert stereo.calls == []  # the pair's capture was not touched


def test_the_stereo_only_patch_leaves_the_csi_camera_alone(patch_host):
    host = patch_host
    camera = _FakePicamera()
    host.camera = camera
    stereo = _FakeCapture()
    host._stereo_driver = SimpleNamespace(_cap=stereo, _device_path="")
    host._v4l2_ranges = lambda device=None: {"brightness": (-64, 0, 64)}

    result = asyncio.run(host._configure_picture({"stereo_brightness": -0.5}))

    assert result["status"] == "success"
    assert camera.sets == []
    assert dict(stereo.calls)[cv2.CAP_PROP_BRIGHTNESS] == -32
    assert "stereo.CAP_PROP_BRIGHTNESS" in result["data"]["picture_controls"]["applied"]


def test_a_refused_patch_returns_an_error_and_restores_the_previous_values(patch_host):
    host = patch_host
    host.stream.configuration.brightness = 0.5
    camera = _FakePicamera(refuse="Contrast")
    host.camera = camera
    host._stereo_driver = SimpleNamespace(_cap=_FakeCapture(), _device_path="")
    host._v4l2_ranges = lambda device=None: {
        "brightness": (-64, 0, 64),
        "contrast": (0, 0, 95),
        "saturation": (0, 64, 100),
        "sharpness": (0, 2, 7),
        "gain": (0, 0, 255),
        "gamma": (100, 100, 300),
    }

    result = asyncio.run(host._configure_picture({"contrast": 0.75}))

    assert result["status"] == "error"
    assert "Contrast" in result["error"] and "camera refused" in result["error"]
    # The refused value never becomes the configuration, and no batch containing it stuck.
    assert host.stream.configuration.contrast == 0.0
    assert not any("Contrast" in write for write in camera.sets)  # never applied
    assert not Path(host._picture_store_path()).exists()


def test_a_failed_store_write_rolls_the_devices_back(patch_host):
    host = patch_host
    host.stream.configuration.brightness = 0.5
    camera = _FakePicamera()
    host.camera = camera
    host._save_picture = lambda: False  # the disk is full / read-only

    result = asyncio.run(host._configure_picture({"brightness": -0.5}))

    assert result["status"] == "error"
    assert "could not be saved" in result["error"]
    assert host.stream.configuration.brightness == 0.5  # the accepted value is unchanged
    assert camera.sets[-1]["Brightness"] == pytest.approx(0.5)  # the driver was put back


def test_an_offline_device_is_an_error_not_a_silent_success(patch_host):
    host = patch_host
    result = asyncio.run(host._configure_picture({"brightness": 0.1}))
    assert result["status"] == "error"
    assert "CSI camera is not open" in result["error"]

    result = asyncio.run(host._configure_picture({"stereo_brightness": 0.1}))
    assert result["status"] == "error"
    assert "stereo camera is not open" in result["error"]


def test_the_saved_store_restores_old_files_one_field_at_a_time(patch_host):
    host = patch_host
    store = Path(host._picture_store_path())
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text('{"brightness": 0.5, "contrast": "loud"}', encoding="utf-8")

    host._load_saved_picture()

    assert host.stream.configuration.brightness == 0.5
    assert host.stream.configuration.contrast == 0.0  # refused, keeps the neutral default
    # A file written before the stereo control existed must not reuse the CSI brightness.
    assert host.stream.configuration.stereo_brightness == 0.0


def test_a_patch_with_no_named_field_is_refused(patch_host):
    result = asyncio.run(patch_host._configure_picture({}))
    assert result["status"] == "error"
    assert "no picture control was named" in result["error"]


def test_one_devices_report_is_not_dropped_by_the_others_slider(patch_host):
    """The stereo read-back must survive a later CSI-only patch (and vice versa)."""
    host = patch_host
    camera = _FakePicamera()
    host.camera = camera
    stereo = _FakeCapture()
    host._stereo_driver = SimpleNamespace(_cap=stereo, _device_path="")
    host._v4l2_ranges = lambda device=None: {"brightness": (-64, 0, 64)}

    asyncio.run(host._configure_picture({"stereo_brightness": -0.5}))
    readback = dict(host.stream.picture_controls["stereo_readback"])
    effective = dict(host.stream.picture_controls["stereo_effective"])
    assert readback["CAP_PROP_BRIGHTNESS"] == -32

    asyncio.run(host._configure_picture({"brightness": 0.25}))

    assert host.stream.picture_controls["stereo_readback"] == readback
    assert host.stream.picture_controls["stereo_effective"] == effective
    assert "stereo.CAP_PROP_BRIGHTNESS" in host.stream.picture_controls["applied"]


def test_a_shared_tone_patch_is_not_refused_by_a_uvc_range_caveat(patch_host):
    """A contrast patch reaches both devices; the USB one may only have an assumed range, which
    is a caveat, not a refusal (the plan's two-device intent)."""
    host = patch_host
    host.camera = _FakePicamera()
    host._stereo_driver = SimpleNamespace(
        _cap=_FakeCapture(), _device_path="", baseline_controls={"contrast": 32}
    )
    host._v4l2_ranges = lambda device=None: {}

    result = asyncio.run(host._configure_picture({"contrast": 0.5}))

    assert result["status"] == "success"
    assert "stereo.range" in result["data"]["picture_controls"]["refused"]


def test_a_slider_change_is_one_write_per_device_and_no_restart(patch_host):
    """Two patches are two writes, not a batch per slider, and the stream is never restarted."""
    host = patch_host
    camera = _FakePicamera()
    host.camera = camera
    stereo = _FakeCapture()
    host._stereo_driver = SimpleNamespace(_cap=stereo, _device_path="")
    host._v4l2_ranges = lambda device=None: {"brightness": (-64, 0, 64)}

    first = asyncio.run(host._configure_picture({"brightness": 0.1}))
    second = asyncio.run(host._configure_picture({"brightness": 0.2}))

    assert first["status"] == "success" and second["status"] == "success"
    assert camera.sets == [{"Brightness": 0.1}, {"Brightness": 0.2}]
    assert stereo.calls == []  # the pair is untouched by a CSI slider
    store = Path(host._picture_store_path())
    assert store.exists()
    assert not store.with_suffix(".tmp").exists()  # the atomic replace left no temp file
    assert json.loads(store.read_text(encoding="utf-8"))["brightness"] == 0.2


# --------------------------------------------------------------- the panel's CLI bridge


def _run_cli(payload: bytes) -> tuple[int, str]:
    from backend.src.cli import camera_picture

    stdin = SimpleNamespace(buffer=SimpleNamespace(read=lambda _n: payload))
    original = sys.stdin
    sys.stdin = stdin
    try:
        code = asyncio.run(camera_picture._run())
    finally:
        sys.stdin = original
    return code, ""


def test_the_cli_bridge_refuses_invalid_input_without_talking_to_the_camera(monkeypatch):
    from backend.src.cli import camera_picture

    calls: list[tuple] = []

    async def send(command, **extra):
        calls.append((command, extra))
        return {"status": "success", "data": {}}

    monkeypatch.setattr(camera_picture.camera_ipc_client, "send_command", send)
    for payload in (b"not json", b"[]", b"{}", b'{"stereo_brightness": 5}', b'{"mine": 1}'):
        code, _ = _run_cli(payload)
        assert code == 1, payload
    assert calls == []


def test_the_cli_bridge_sends_one_bounded_patch_and_its_ack(monkeypatch, capsys):
    from backend.src.cli import camera_picture

    calls: list[tuple] = []

    async def send(command, **extra):
        calls.append((command, extra))
        return {"status": "success", "data": {"controls": {"stereo_brightness": -0.3}}}

    monkeypatch.setattr(camera_picture.camera_ipc_client, "send_command", send)
    code, _ = _run_cli(b'{"stereo_brightness": -0.3}')
    out = capsys.readouterr().out.strip()
    assert code == 0
    assert json.loads(out)["status"] == "success"
    assert calls == [
        (
            "configure",
            {"configuration": {"stereo_brightness": -0.3}, "timeout": 15.0},
        )
    ]


def test_the_cli_bridge_exits_nonzero_when_the_camera_refuses(monkeypatch):
    from backend.src.cli import camera_picture

    async def send(command, **extra):
        return {"status": "error", "error": "the stereo camera is not open"}

    monkeypatch.setattr(camera_picture.camera_ipc_client, "send_command", send)
    code, _ = _run_cli(b'{"stereo_brightness": -0.3}')
    assert code == 1
