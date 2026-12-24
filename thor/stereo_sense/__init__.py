"""The Thor's third perception layer: stereo depth and obstacles from the Pi's camera pair.

The Pi 5's Hailo and the Alta's NPU each run a detector on one camera; neither produces metric
depth. This service pulls the Pi's synchronized stereo pair through the Alta's relay, rectifies
it with the calibration, computes disparity and depth, reduces that to a 32x24 grid of
millimetre depths plus the obstacles in the corridor ahead, adds its own semantic detections
ranged from the same grid, and posts one compact JSON result per frame back over the relay.

Advisory by design: the Pi's navigation-level guard may slow or hold an autonomous run on it,
and the ToF obstacle guard and the E-stop remain independent and authoritative.

Modules: ``config`` (settings), ``depth`` (rectify/SGBM/grid/obstacles), ``detector`` (TFLite),
``relay`` (the MJPEG client) and ``service`` (the loop and the result schema).
"""

from __future__ import annotations

__all__ = ["config", "depth", "detector", "relay", "service"]
