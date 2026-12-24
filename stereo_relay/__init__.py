"""The Alta's stereo relay: the Pi 5's stereo MJPEG to the Thor, and signed results back.

The Alta already holds the controller link key and the direct cable to the Pi, so it is the one
host that can do both halves without the Thor ever holding a key: the Thor pulls video from the
Alta's Wi-Fi address and posts plain JSON results to it, and the relay signs those bytes with
HMAC-SHA256 and sends them on over the cable from the Alta's end of it. The Pi accepts a result
only from that address and only with a matching tag (``services/thor_stereo_service.py``).

Standard library only: the Alta's Python is 3.10 and the package must run without a venv.
"""

from __future__ import annotations

__all__ = ["config", "forward", "proxy"]
