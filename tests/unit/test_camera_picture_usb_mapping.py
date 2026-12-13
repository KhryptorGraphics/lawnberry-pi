"""The USB stereo pair's picture controls: 0.0 is the camera's own default, never the middle of
a range.

The picture sliders are -1..1 and shared with the CSI camera, where 0.0 means the camera's default
(``PICAMERA_PIECEWISE``). The USB mapping used to be linear over (min, max), so a neutral picture
wrote gain 4, gamma 200, sharpness 50 and contrast 48 after every open, on top of the baseline in
config/hardware.yaml. The ranges below are what ``v4l2-ctl --list-ctrls`` printed on the Pi
(2026-12-13).
"""

from __future__ import annotations

import errno
import struct

import pytest

from backend.src.drivers.sensors import stereo_camera_driver as camera_module
from backend.src.services.camera_stream_service import (
    CameraStreamService,
    parse_v4l2_controls,
    usb_control_values,
)

V4L2_LIST_CTRLS = """
User Controls

                     brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=0
                       contrast 0x00980901 (int)    : min=0 max=95 step=1 default=0 value=48
                     saturation 0x00980902 (int)    : min=0 max=100 step=1 default=64 value=50
                            hue 0x00980903 (int)    : min=-2000 max=2000 step=1 default=0 value=0
        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
                          gamma 0x00980910 (int)    : min=100 max=300 step=1 default=100 value=300
                           gain 0x00980913 (int)    : min=1 max=8 step=1 default=1 value=8
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=1 value=1 (50 Hz)
      white_balance_temperature 0x0098091a (int)    : min=2800 max=6500 step=1 default=4600 value=4600 flags=inactive
                      sharpness 0x0098091b (int)    : min=1 max=100 step=1 default=2 value=50
         backlight_compensation 0x0098091c (int)    : min=0 max=1 step=1 default=1 value=1

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=1 (Manual Mode)
"""  # noqa: E501 - verbatim v4l2-ctl output

#: (minimum, default, maximum) of the six controls the picture sliders reach.
PI_RANGES = {
    "brightness": (-64, 0, 64),
    "contrast": (0, 0, 95),
    "saturation": (0, 64, 100),
    "gamma": (100, 100, 300),
    "gain": (1, 1, 8),
    "sharpness": (1, 2, 100),
}
PROPS = {
    "brightness": "CAP_PROP_BRIGHTNESS",
    "contrast": "CAP_PROP_CONTRAST",
    "saturation": "CAP_PROP_SATURATION",
    "gamma": "CAP_PROP_GAMMA",
    "gain": "CAP_PROP_GAIN",
    "sharpness": "CAP_PROP_SHARPNESS",
}


def _write(**settings: float) -> dict[str, int]:
    """What the mapping writes for these settings, by control name, on the Pi's ranges."""
    applied, refused = usb_control_values(settings, PI_RANGES, required=frozenset({"brightness"}))
    assert refused == {}
    return {name: applied[prop] for name, prop in PROPS.items() if prop in applied}


def test_parse_reads_the_cameras_default_as_well_as_its_range():
    ranges = parse_v4l2_controls(V4L2_LIST_CTRLS)
    assert ranges["sharpness"] == (1, 2, 100)
    assert ranges["saturation"] == (0, 64, 100)
    assert ranges["gamma"] == (100, 100, 300)
    assert ranges["brightness"] == (-64, 0, 64)
    assert ranges["white_balance_temperature"] == (2800, 4600, 6500)  # an inactive control
    assert "white_balance_automatic" not in ranges  # a bool has no range


def test_zero_is_the_cameras_default_for_every_control():
    """The regression: a linear map wrote gain 4, gamma 200, sharpness 50, contrast 48, saturation
    50 for a neutral picture."""
    neutral = {name: 0.0 for name in PI_RANGES}
    written = _write(**neutral)
    assert written == {name: default for name, (_, default, _) in PI_RANGES.items()}
    assert written["sharpness"] == 2 and written["gamma"] == 100 and written["gain"] == 1


def test_the_extremes_are_the_cameras_minimum_and_maximum():
    low = _write(**{name: -1.0 for name in PI_RANGES})
    high = _write(**{name: 1.0 for name in PI_RANGES})
    assert low == {name: lo for name, (lo, _, _) in PI_RANGES.items()}
    assert high == {name: hi for name, (_, _, hi) in PI_RANGES.items()}


def test_each_side_of_an_off_centre_default_is_scaled_on_its_own():
    # saturation 0..100, default 64: 36 steps up, 64 steps down
    assert _write(saturation=0.5)["saturation"] == 82
    assert _write(saturation=-0.5)["saturation"] == 32
    # sharpness 1..100, default 2: 98 steps up, one step down
    assert _write(sharpness=0.5)["sharpness"] == 51
    assert _write(sharpness=-1.0)["sharpness"] == 1
    # contrast 0..95, default 0 (the minimum): nothing below, 95 above
    assert _write(contrast=-1.0)["contrast"] == 0
    assert _write(contrast=0.5)["contrast"] == 48  # 47.5, rounded to even


def test_a_setting_outside_minus_one_to_one_is_clamped_to_the_range():
    assert _write(gain=7.0)["gain"] == 8
    assert _write(gain=-7.0)["gain"] == 1


def test_without_a_reported_default_the_hardware_yaml_baseline_is_the_default():
    ranges = {"sharpness": (1, None, 100)}
    applied, refused = usb_control_values({"sharpness": 0.0}, ranges, defaults={"sharpness": 2})
    assert applied == {"CAP_PROP_SHARPNESS": 2} and refused == {}


def test_without_any_default_the_control_is_left_alone_and_says_why():
    applied, refused = usb_control_values({"sharpness": 0.0}, {"sharpness": (1, None, 100)})
    assert applied == {}
    assert "no default for sharpness" in refused["sharpness"]


def test_an_unreadable_range_still_maps_through_the_baseline_and_says_so():
    applied, refused = usb_control_values(
        {"gamma": 0.0, "brightness": 0.0},
        {},
        required=frozenset({"brightness"}),
        defaults={"gamma": 100, "brightness": 0},
    )
    assert applied == {"CAP_PROP_GAMMA": 100}  # brightness needs its real range: not written
    assert "brightness range could not be read" in refused["brightness"]
    assert "gamma" in refused["range"]


# --- the driver asks the camera itself (VIDIOC_QUERYCTRL) -----------------------------------


class _Ioctl:
    """fcntl.ioctl stand-in that answers VIDIOC_QUERYCTRL from a table."""

    def __init__(self, table: dict[int, tuple[int, int, int, int, int]]):
        self.table = table
        self.requests: list[int] = []

    def __call__(self, fd, request, buffer):
        self.requests.append(request)
        control_id = struct.unpack_from("=I", buffer, 0)[0]
        if control_id not in self.table:
            raise OSError(errno.EINVAL, "no such control")
        low, high, step, default, flags = self.table[control_id]
        struct.pack_into(
            "=II32siiiiI8x", buffer, 0, control_id, 1, b"x", low, high, step, default, flags
        )


def test_query_control_reads_the_minimum_maximum_step_and_default(monkeypatch):
    import fcntl

    ioctl = _Ioctl({0x0098091B: (1, 100, 1, 2, 0)})
    monkeypatch.setattr(fcntl, "ioctl", ioctl)
    assert camera_module._query_control(3, 0x0098091B) == (1, 100, 1, 2)
    assert ioctl.requests == [0xC0445624]
    assert camera_module._QUERYCTRL.size == 68  # sizeof(struct v4l2_queryctrl)


def test_a_disabled_or_missing_control_is_an_error_not_a_range(monkeypatch):
    import fcntl

    monkeypatch.setattr(fcntl, "ioctl", _Ioctl({0x00980913: (1, 8, 1, 1, 1)}))  # flags: disabled
    with pytest.raises(OSError):
        camera_module._query_control(3, 0x00980913)
    with pytest.raises(OSError):
        camera_module._query_control(3, 0x00980910)


def test_control_ranges_are_min_default_max_and_skip_what_the_camera_lacks(monkeypatch):
    monkeypatch.setattr(camera_module, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(camera_module, "_open_for_controls", lambda path: 7)
    monkeypatch.setattr(camera_module, "_close_for_controls", lambda fd: None)

    def query(fd, control_id):
        if control_id == camera_module.V4L2_CONTROLS["gamma"]:
            return 100, 300, 1, 100
        if control_id == camera_module.V4L2_CONTROLS["sharpness"]:
            return 1, 100, 1, 2
        raise OSError(errno.EINVAL, "no such control")

    monkeypatch.setattr(camera_module, "_query_control", query)
    driver = camera_module.StereoCameraDriver({"device_path": "/dev/null", "controls": {"gain": 1}})
    assert driver.control_ranges(["gamma", "sharpness", "gain", "not_a_control"]) == {
        "gamma": (100, 100, 300),
        "sharpness": (1, 2, 100),
    }
    assert driver.baseline_controls == {"gain": 1}


def test_control_ranges_are_empty_in_simulation(monkeypatch):
    monkeypatch.setattr(camera_module, "is_simulation_mode", lambda: True)
    assert camera_module.StereoCameraDriver({"device_path": "/dev/null"}).control_ranges() == {}


# --- what the service writes to the open camera ---------------------------------------------


class _Capture:
    def __init__(self):
        self.calls: list[tuple[int, float]] = []
        self.held: dict[int, float] = {}

    def set(self, prop, value):
        self.calls.append((prop, value))
        self.held[prop] = float(value)
        return True

    def get(self, prop):
        return self.held.get(prop, 0.0)


class _Driver:
    _device_path = "/dev/video-test"
    baseline_controls = {"gain": 1, "gamma": 100, "sharpness": 2, "contrast": 0, "saturation": 64}

    def __init__(self):
        self._cap = _Capture()

    def control_ranges(self, names=None):
        return dict(PI_RANGES)


def _picture(**over: float) -> dict[str, float]:
    base = dict.fromkeys(
        ("brightness", "contrast", "saturation", "sharpness", "exposure_ev", "gain", "gamma"), 0.0
    )
    base["stereo_brightness"] = 0.0
    base.update(over)
    return base


def test_a_neutral_saved_picture_leaves_the_camera_at_its_defaults():
    """The file the Pi had (gain/gamma at +1.0 by hand, the rest 0.0) is the extreme case; the
    neutral file must write the same numbers as the hardware.yaml baseline."""
    cv2 = pytest.importorskip("cv2")
    service = CameraStreamService(sim_mode=True)
    service._stereo_driver = _Driver()
    report = service._apply_stereo_picture_controls(_picture())
    written = {prop: value for prop, value in service._stereo_driver._cap.calls}
    by_name = {name: written[getattr(cv2, prop)] for name, prop in PROPS.items()}
    assert by_name == {
        "brightness": 0,
        "contrast": 0,
        "saturation": 64,
        "gamma": 100,
        "gain": 1,
        "sharpness": 2,
    }
    assert report["refused"] == {}
    assert report["effective"]["brightness"] == pytest.approx(0.0)


def test_the_operators_picture_goes_on_top_of_the_baseline():
    cv2 = pytest.importorskip("cv2")
    service = CameraStreamService(sim_mode=True)
    service._stereo_driver = _Driver()
    report = service._apply_stereo_picture_controls(
        _picture(gain=1.0, saturation=0.5, stereo_brightness=0.5)
    )
    held = service._stereo_driver._cap.held
    assert held[cv2.CAP_PROP_GAIN] == 8
    assert held[cv2.CAP_PROP_SATURATION] == 82
    assert held[cv2.CAP_PROP_BRIGHTNESS] == 32
    assert report["effective"]["brightness"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_the_baseline_is_written_on_open_and_the_saved_picture_after_it(monkeypatch):
    """Order on every (re)open: ``camera.stereo.controls`` first, the operator's picture on top."""
    import numpy as np

    events: list[str] = []

    class Fake:
        def __init__(self, config=None):
            self.initialized = False

        async def initialize(self):
            events.append("baseline")
            self.initialized = True

        async def start(self):
            events.append("start")

        def read(self):
            return camera_module.StereoFrame(
                left=np.zeros((8, 8, 3), np.uint8),
                right=np.zeros((8, 8, 3), np.uint8),
                combined=np.zeros((8, 16, 3), np.uint8),
                timestamp=__import__("time").time(),
                frame_id=1,
            )

        async def stop(self):
            return None

    monkeypatch.setattr(camera_module, "StereoCameraDriver", Fake)
    service = CameraStreamService(sim_mode=True)
    monkeypatch.setattr(service, "_stereo_hardware_config", lambda: {"enabled": True})
    monkeypatch.setattr(
        service,
        "_apply_picture_controls",
        lambda devices=None, values=None: events.append("picture"),
    )
    service.running = True
    service._start_stereo_feed()
    try:
        import asyncio

        deadline = asyncio.get_running_loop().time() + 5
        while "picture" not in events and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.02)
        assert events[:3] == ["baseline", "start", "picture"]
    finally:
        await service.shutdown()
