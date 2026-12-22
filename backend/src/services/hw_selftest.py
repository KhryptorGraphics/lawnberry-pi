"""Hardware self-test utilities for on-device validation.

Designed to be safe on CI and devices without hardware enabled:
- Imports optional deps (smbus2, pyserial) lazily inside functions
- Catches permission and missing-device errors
- Returns a structured report instead of raising
"""

from __future__ import annotations

import grp
import json
import os
import socket
from typing import Any

EXPECTED_I2C = {
    "bme280": [0x76, 0x77],
    "ina3221": [0x40, 0x41],
    "vl53l0x": [0x29, 0x30],
    "bno085": [0x4A, 0x4B],  # BNO085 IMU
}

SERIAL_CANDIDATES = [
    "/dev/ttyUSB0",
    "/dev/ttyAMA0",  # Pi 5 primary UART for GPS
    "/dev/ttyS0",
    "/dev/serial0",
]

# GPS module candidates (LC29H typically on ttyAMA0 at 115200)
GPS_SERIAL_CONFIGS = [
    {"device": "/dev/ttyAMA0", "baudrate": 115200},  # LC29H default
    {"device": "/dev/ttyUSB0", "baudrate": 115200},  # USB GPS fallback
    {"device": "/dev/ttyACM0", "baudrate": 115200},  # ZED-F9P USB
]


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


def i2c_probe(bus_num: int = 1) -> dict[str, Any]:
    report: dict[str, Any] = {
        "available": False,
        "bus": f"/dev/i2c-{bus_num}",
        "error": None,
        "present": {},
    }
    dev_path = f"/dev/i2c-{bus_num}"
    if not os.path.exists(dev_path):
        report["error"] = f"missing {dev_path}"
        return report

    try:
        from smbus2 import SMBus  # type: ignore
    except Exception as e:  # ImportError or others
        report["error"] = f"smbus2 unavailable: {e}"
        return report

    try:
        with SMBus(bus_num) as bus:
            report["available"] = True
            # Probe only expected addresses to keep it fast/safe
            present: dict[str, list[str]] = {}
            for name, addrs in EXPECTED_I2C.items():
                found: list[str] = []
                for addr in addrs:
                    try:
                        # Use read_byte to probe; many devices NACK -> catch
                        bus.read_byte(addr)
                        found.append(hex(addr))
                    except Exception:
                        # Not present or no permission
                        continue
                if found:
                    present[name] = found
            report["present"] = present
    except Exception as e:
        report["error"] = str(e)

    return report


def serial_probe(paths: list[str] | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "available": False,
        "candidates": [],
        "opened": None,
        "error": None,
    }
    paths = paths or SERIAL_CANDIDATES
    existing = [p for p in paths if os.path.exists(p)]
    report["candidates"] = existing
    if not existing:
        return report

    try:
        import serial  # type: ignore
    except Exception as e:
        report["error"] = f"pyserial unavailable: {e}"
        return report

    for dev in existing:
        try:
            with serial.Serial(dev, baudrate=9600, timeout=0.2) as ser:  # type: ignore
                # Non-blocking peek
                try:
                    ser.reset_input_buffer()
                except Exception:
                    pass
                _ = ser.read(16)
                report["available"] = True
                report["opened"] = dev
                break
        except Exception:
            continue
    return report


def gps_probe() -> dict[str, Any]:
    """Probe for LC29H or other GPS module via serial, checking for NMEA output."""
    report: dict[str, Any] = {
        "available": False,
        "device": None,
        "baudrate": None,
        "nmea_received": False,
        "fix_quality": None,
        "error": None,
    }

    try:
        import serial  # type: ignore
    except Exception as e:
        report["error"] = f"pyserial unavailable: {e}"
        return report

    for cfg in GPS_SERIAL_CONFIGS:
        device = cfg["device"]
        baud = cfg["baudrate"]
        if not os.path.exists(device):
            continue

        try:
            with serial.Serial(device, baudrate=baud, timeout=1.5) as ser:
                ser.reset_input_buffer()
                # Read multiple lines to find NMEA sentence
                data = ser.read(1024).decode("ascii", errors="ignore")
                if "$G" in data:  # NMEA sentences start with $G (GNGGA, GNRMC, etc.)
                    report["available"] = True
                    report["device"] = device
                    report["baudrate"] = baud
                    report["nmea_received"] = True
                    # Try to extract fix quality from GGA sentence
                    for line in data.split("\n"):
                        if "GGA" in line:
                            parts = line.split(",")
                            if len(parts) > 6:
                                try:
                                    report["fix_quality"] = int(parts[6])
                                except ValueError:
                                    pass
                            break
                    break
        except Exception:
            continue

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
    i2c = i2c_probe(bus_num=1)
    serial = serial_probe()
    gps = gps_probe()
    stereo = stereo_camera_probe()
    picamera = picamera_probe()

    summary = {
        # I2C sensors
        "i2c_bus_present": i2c.get("available", False),
        "bme280_present": bool(i2c.get("present", {}).get("bme280")),
        "ina3221_present": bool(i2c.get("present", {}).get("ina3221")),
        "vl53l0x_present": bool(i2c.get("present", {}).get("vl53l0x")),
        "bno085_present": bool(i2c.get("present", {}).get("bno085")),
        # Serial/UART
        "serial_port_present": bool(serial.get("candidates")),
        "serial_open_ok": bool(serial.get("opened")),
        # GPS (LC29H)
        "gps_present": gps.get("available", False),
        "gps_device": gps.get("device"),
        "gps_nmea_received": gps.get("nmea_received", False),
        "gps_fix_quality": gps.get("fix_quality"),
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
        (
            summary["i2c_bus_present"]
            and (
                summary["bme280_present"]
                or summary["ina3221_present"]
                or summary["vl53l0x_present"]
                or summary["bno085_present"]
            )
        )
        or summary["gps_present"]
        or summary["serial_open_ok"]
    )

    return {
        "i2c": i2c,
        "serial": serial,
        "gps": gps,
        "stereo_camera": stereo,
        "picamera": picamera,
        "summary": {
            **summary,
            "overall_ok": overall_ok,
        },
    }
