#!/usr/bin/env python3
"""Test ELP-USB960P2CAM-V90 stereo camera capture.

This script verifies the configured stereo image node by:
1. Opening its stable by-id path without scanning other video devices
2. Capturing a frame at the configured combined resolution
3. Splitting the synchronized left/right views
4. Saving test images
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.src.core.config_loader import ConfigLoader  # noqa: E402


def test_stereo_camera() -> bool:
    """Test stereo camera capture.

    Returns:
        True if test passed, False otherwise
    """
    try:
        hardware, _ = ConfigLoader(config_dir=str(ROOT / "config")).load()
        stereo = hardware.camera.stereo
    except Exception as exc:
        print(f"ERROR: Cannot load stereo camera configuration: {exc}")
        return False

    if stereo is None or stereo.enabled is False:
        print("ERROR: Stereo camera is disabled or not configured")
        return False
    device_path = stereo.device_path
    if not device_path or not Path(device_path).exists():
        print(f"ERROR: Stereo camera path is missing or unavailable: {device_path}")
        return False

    width = stereo.width or 2560
    height = stereo.height or 960
    fps = stereo.framerate or 30
    print(f"Opening configured stereo camera: {device_path}")
    api_preference = getattr(cv2, "CAP_V4L2", getattr(cv2, "CAP_ANY", 0))
    cap = cv2.VideoCapture(device_path, api_preference)
    if not cap.isOpened():
        print(f"ERROR: Cannot open stereo camera at {device_path}")
        return False

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Capture frame
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Failed to capture frame")
        cap.release()
        return False

    print(f"Frame shape: {frame.shape}")

    # Verify resolution
    if frame.shape[1] != width or frame.shape[0] != height:
        print(f"WARNING: Expected {width}x{height}, got {frame.shape[1]}x{frame.shape[0]}")

    # Split into left/right
    mid = frame.shape[1] // 2
    left = frame[:, :mid]
    right = frame[:, mid:]

    print(f"Left eye: {left.shape[1]}x{left.shape[0]}")
    print(f"Right eye: {right.shape[1]}x{right.shape[0]}")

    # Save test images
    output_dir = Path("/tmp")
    cv2.imwrite(str(output_dir / "stereo_left.jpg"), left)
    cv2.imwrite(str(output_dir / "stereo_right.jpg"), right)
    cv2.imwrite(str(output_dir / "stereo_combined.jpg"), frame)

    print(f"\nSaved test images to {output_dir}/")
    print("  - stereo_left.jpg")
    print("  - stereo_right.jpg")
    print("  - stereo_combined.jpg")

    # Test frame rate
    print("\nTesting frame rate (5 seconds)...")
    start_time = time.time()
    frame_count = 0

    while time.time() - start_time < 5.0:
        ret, _ = cap.read()
        if ret:
            frame_count += 1

    elapsed = time.time() - start_time
    fps = frame_count / elapsed
    print(f"Captured {frame_count} frames in {elapsed:.1f}s = {fps:.1f} FPS")

    cap.release()

    # Summary
    print("\n=== TEST SUMMARY ===")
    print(f"Device: {device_path}")
    print(f"Resolution: {frame.shape[1]}x{frame.shape[0]}")
    print(f"Left/Right: {left.shape[1]}x{left.shape[0]} each")
    print(f"Frame rate: {fps:.1f} FPS")
    print("Status: PASS")

    return True


if __name__ == "__main__":
    success = test_stereo_camera()
    sys.exit(0 if success else 1)
