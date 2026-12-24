"""The Thor's receiver for the Pi's recorded sessions (``backend/src/services/thor_uploader.py``).

Run it as ``python -m dataset_receiver --config <file>``; the transfer protocol is the Pi's
uploader's, documented in :mod:`dataset_receiver.receiver`.
"""

from __future__ import annotations

from .config import ConfigError, ReceiverConfig
from .receiver import ChunkHeaders, Receiver, RequestError

__all__ = ["ChunkHeaders", "ConfigError", "Receiver", "ReceiverConfig", "RequestError"]
