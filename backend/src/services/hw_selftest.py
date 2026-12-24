"""Hardware self-test utilities for on-device validation.

Designed to be safe on a running mower, on CI and on devices without hardware:
- Never opens a serial port: the receiver's port has an owner
- Imports optional deps (smbus2, cv2) lazily inside functions
- Catches permission and missing-device errors
- Returns a structured report instead of raising
"""

from __future__ import annotations

import grp
import json
import os
import socket
from typing import Any


def _group_names() -> list[str]:
    try:
        gids = os.getgroups()
        names = []
        for g in gids:
            try:
                names.append(grp.getgrgid(g).gr_name)
            except KeyError:
                continue
        return names
    except Exception:
        return []


def _configured_i2c() -> dict[str, tuple[int, list[int]]]:
    """Where ``config/hardware.yaml`` puts each I2C device: name -> (bus, addresses)."""
    from ..core.config_loader import ConfigLoader

    hardware, _ = ConfigLoader().load()
    devices: dict[str, tuple[int, list[int]]] = {}
    if (tof := hardware.tof_config) is not None:
        pair = [a for a in (tof.left_address, tof.right_address) if a is not None]
        devices["vl53l0x"] = (1 if tof.bus is None else tof.bus, pair)
    for name, block, address in (  # the drivers' own defaults, for a key left out
        ("ina3221", hardware.ina3221_config, 0x40),
        ("bme280", hardware.bme280_config, 0x76),
    ):
        if block is not None:
            bus = 1 if block.bus is None else block.bus
            devices[name] = (bus, [address if block.address is None else block.address])
    return devices


def i2c_probe() -> dict[str, Any]:
    """Which of the configured I2C devices answer: one byte is read from each, none written."""
    report: dict[str, Any] = {"available": False, "buses": [], "error": None, "present": {}}
    try:
        devices = _configured_i2c()
        from smbus2 import SMBus  # type: ignore
    except Exception as e:
        report["error"] = f"{type(e).__name__}: {e}"
        return report

    for bus_num in sorted({bus for bus, _ in devices.values()}):
        dev_path = f"/dev/i2c-{bus_num}"
        report["buses"].append(dev_path)
        if not os.path.exists(dev_path):
            report["error"] = f"missing {dev_path}"
            continue
        try:
            with SMBus(bus_num) as bus:
                report["available"] = True
                for name, (on_bus, addresses) in devices.items():
                    if on_bus != bus_num:
                        continue
                    for address in addresses:
                        try:
                            bus.read_byte(address)
                        except Exception:  # not there, or no permission
                            continue
                        report["present"].setdefault(name, []).append(hex(address))
        except Exception as e:
            report["error"] = str(e)
    return report


def gps_probe() -> dict[str, Any]:
    """What the backend's own GPS reader has.

    No port is opened: the receiver's port belongs to that reader, or on the Pi 5 to the RTK
    bridge, and a second one would take bytes from it.
    """
    from .websocket_hub import websocket_hub

    report: dict[str, Any] = {"available": False, "fix": None, "rtk_status": None}
    gps = getattr(getattr(websocket_hub, "_sensor_manager", None), "gps", None)
    if gps is None:
        return report
    report["fix"] = gps.fix_status()
    report["available"] = report["fix"]["state"] in ("fresh", "simulated")
    if report["available"] and gps.last_reading is not None:
        report["rtk_status"] = gps.last_reading.rtk_status
    return report


def _camera_service_stereo(timeout_s: float = 2.0) -> dict[str, Any] | None:
    """The camera service's ``stereo_status``; None when the service cannot be reached."""
    from .camera_ipc_client import SOCKET_PATH

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_s)
            sock.connect(SOCKET_PATH)
            sock.sendall(json.dumps({"command": "stereo_status"}).encode() + b"\n")
            with sock.makefile("rb") as stream:
                # Frame broadcasts can arrive ahead of the answer on this connection.
                for line in stream:
                    message = json.loads(line)
                    if message.get("type") == "frame":
                        continue
                    data = message.get("data")
                    if message.get("status") != "success" or not isinstance(data, dict):
                        return None
                    return data
    except (OSError, ValueError):
        return None
    return None


def stereo_camera_probe() -> dict[str, Any]:
    """Probe the configured USB stereo camera.

    The camera service owns the camera while it runs, so its account is asked first; the
    device is opened here only when no camera service answers.
    """
    report: dict[str, Any] = {
        "available": False,
        "device": None,
        "resolution": None,
        "error": None,
    }

    try:
        from ..core.config_loader import ConfigLoader

        hardware, _ = ConfigLoader().load()
        stereo = hardware.camera.stereo
    except Exception as e:
        report["error"] = f"Stereo camera configuration unavailable: {e}"
        return report

    if stereo is None or stereo.enabled is False:
        report["error"] = "Stereo camera is disabled or not configured"
        return report
    device_path = stereo.device_path
    if not device_path:
        report["error"] = "Stereo camera device_path is not configured"
        return report
    if not os.path.exists(device_path):
        report["error"] = f"Stereo camera not found at {device_path}"
        return report

    service = _camera_service_stereo()
    if service is not None:
        report["source"] = "camera_service"
        report["device"] = device_path
        if service.get("state") == "active" and service.get("width"):
            report["available"] = True
            report["resolution"] = f"{service['width']}x{service['height']}"
        else:
            report["error"] = service.get("error") or (
                f"stereo camera {service.get('state')} in the camera service"
            )
        return report

    try:
        import cv2  # type: ignore
    except Exception as e:
        report["error"] = f"OpenCV unavailable: {e}"
        return report

    cap = None
    try:
        api_preference = getattr(cv2, "CAP_V4L2", getattr(cv2, "CAP_ANY", 0))
        cap = cv2.VideoCapture(device_path, api_preference)
        if not cap.isOpened():
            report["error"] = f"Cannot open stereo camera at {device_path}"
            return report

        width = stereo.width or 2560
        height = stereo.height or 960
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = cap.read()
        if ok and frame is not None:
            frame_height, frame_width = frame.shape[:2]
            if frame_width >= width and frame_height >= height:
                report["available"] = True
                report["device"] = device_path
                report["resolution"] = f"{frame_width}x{frame_height}"
            else:
                report["error"] = (
                    f"Stereo frame is {frame_width}x{frame_height}; "
                    f"expected at least {width}x{height}"
                )
        else:
            report["error"] = "Stereo camera failed its capture probe"
    except Exception as e:
        report["error"] = str(e)
    finally:
        if cap is not None:
            cap.release()

    return report


def picamera_probe() -> dict[str, Any]:
    """Probe for Raspberry Pi Camera 2 via libcamera."""
    report: dict[str, Any] = {
        "available": False,
        "model": None,
        "resolution": None,
        "error": None,
    }

    # Check via rpicam-hello output
    import subprocess

    try:
        result = subprocess.run(
            ["rpicam-hello", "--list-cameras"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        output = result.stdout + result.stderr
        if "imx219" in output.lower() or "imx477" in output.lower() or "ov5647" in output.lower():
            report["available"] = True
            # Extract model
            for model in ["imx219", "imx477", "ov5647"]:
                if model in output.lower():
                    report["model"] = model
                    break
            # Try to extract resolution
            if "3280x2464" in output:
                report["resolution"] = "3280x2464"
            elif "1920x1080" in output:
                report["resolution"] = "1920x1080"
    except FileNotFoundError:
        report["error"] = "rpicam-hello not found"
    except subprocess.TimeoutExpired:
        report["error"] = "rpicam-hello timeout"
    except Exception as e:
        report["error"] = str(e)

    return report


def run_selftest() -> dict[str, Any]:
    """Run comprehensive hardware self-test for all LawnBerry Pi components."""
    groups = _group_names()
    i2c = i2c_probe()
    gps = gps_probe()
    stereo = stereo_camera_probe()
    picamera = picamera_probe()

    summary = {
        # I2C sensors
        "i2c_bus_present": i2c.get("available", False),
        "bme280_present": bool(i2c.get("present", {}).get("bme280")),
        "ina3221_present": bool(i2c.get("present", {}).get("ina3221")),
        "vl53l0x_present": bool(i2c.get("present", {}).get("vl53l0x")),
        # The receiver, as the backend's own reader sees it
        "gps_present": gps["available"],
        "gps_rtk_status": gps["rtk_status"],
        # Cameras
        "stereo_camera_present": stereo.get("available", False),
        "stereo_camera_device": stereo.get("device"),
        "picamera_present": picamera.get("available", False),
        "picamera_model": picamera.get("model"),
        # Permissions
        "groups": groups,
        "needs_i2c_group": ("i2c" not in groups),
        "needs_dialout_group": ("dialout" not in groups),
        "needs_video_group": ("video" not in groups),
    }

    # Overall health: at minimum need either GPS or I2C sensors working
    overall_ok = (
        summary["i2c_bus_present"]
        and (summary["bme280_present"] or summary["ina3221_present"] or summary["vl53l0x_present"])
    ) or summary["gps_present"]

    return {
        "i2c": i2c,
        "gps": gps,
        "stereo_camera": stereo,
        "picamera": picamera,
        "summary": {
            **summary,
            "overall_ok": overall_ok,
        },
    }
