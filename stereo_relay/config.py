"""The relay's settings, read from ``/etc/lawnberry/stereo-relay.json``.

One JSON file, validated strictly: a wrong port or a negative bitrate budget is refused at
startup rather than discovered as a silent stall in the field. Every value has a default, so a
partial file is still a complete configuration.
"""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = "/etc/lawnberry/stereo-relay.json"
#: The Pi's end of the direct cable (owner ruling R20), a fixed address: the stream and the
#: results cross that cable, never the Pi's radio lease.
DEFAULT_UPSTREAM = (
    "http://10.73.56.1:8081/api/v2/camera/stereo/stream.mjpeg?eye=both&fps=5&quality=45"
)
#: The Pi Camera's stream over the same cable.
DEFAULT_CAMERA = "http://10.73.56.1:8081/api/v2/camera/stream.mjpeg"
DEFAULT_PI_RESULT = "http://10.73.56.1:8081/api/v2/ai/thor/stereo"
#: The Alta's end of the cable: what it speaks from, and the only address the Pi takes a result
#: from (``config/stereo.yaml`` ``result.peer``).
DEFAULT_SOURCE_ADDRESS = "10.73.56.2"


class ConfigError(ValueError):
    """The configuration file is missing, unreadable or says something unusable."""


def _number(data: dict[str, Any], key: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key} must be a number, not {value!r}")
    if value <= 0:
        raise ConfigError(f"{key} must be positive, not {value!r}")
    return float(value)


def _text(data: dict[str, Any], key: str, default: str) -> str:
    value = data.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{key} must be a non-empty string, not {value!r}")
    return value.strip()


@dataclass(frozen=True, slots=True)
class RelayConfig:
    """Where the stream comes from, where results go, and the budget between."""

    upstream_url: str = DEFAULT_UPSTREAM
    camera_url: str = DEFAULT_CAMERA
    fallback_quality: int = 35
    listen_host: str = "0.0.0.0"
    listen_port: int = 8090
    pi_result_url: str = DEFAULT_PI_RESULT
    source_address: str = DEFAULT_SOURCE_ADDRESS
    thor_address: str = "192.168.1.64"
    key_file: str = "/etc/lawnberry/link.env"
    max_bitrate_mbps: float = 1.5
    upstream_timeout_s: float = 10.0
    result_timeout_s: float = 3.0

    def __post_init__(self) -> None:
        if not 1 <= self.listen_port <= 65535:
            raise ConfigError(f"listen_port {self.listen_port} is not a port")
        if not 10 <= self.fallback_quality <= 95:
            raise ConfigError(f"fallback_quality {self.fallback_quality} is outside 10..95")
        for name in ("upstream_url", "camera_url", "pi_result_url"):
            parts = urllib.parse.urlsplit(getattr(self, name))
            if parts.scheme != "http" or not parts.hostname:
                raise ConfigError(
                    f"{name} must be an http:// URL with a host, not {getattr(self, name)!r}"
                )

    def url_at_quality(self, quality: int) -> str:
        """The upstream URL with its ``quality=`` query value replaced."""
        parts = urllib.parse.urlsplit(self.upstream_url)
        pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        replaced = [(name, str(quality) if name == "quality" else value) for name, value in pairs]
        if not any(name == "quality" for name, _ in pairs):
            replaced.append(("quality", str(quality)))
        return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(replaced)))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> RelayConfig:
        """Read and validate the JSON file; every absent key keeps its default."""
        file = Path(path)
        try:
            raw = file.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"{file} cannot be read: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{file} is not JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{file} must hold a JSON object")
        port = data.get("listen_port", 8090)
        if isinstance(port, bool) or not isinstance(port, int):
            raise ConfigError(f"listen_port must be an integer, not {port!r}")
        quality = data.get("fallback_quality", 35)
        if isinstance(quality, bool) or not isinstance(quality, int):
            raise ConfigError(f"fallback_quality must be an integer, not {quality!r}")
        return cls(
            upstream_url=_text(data, "upstream_url", DEFAULT_UPSTREAM),
            camera_url=_text(data, "camera_url", DEFAULT_CAMERA),
            fallback_quality=quality,
            listen_host=_text(data, "listen_host", "0.0.0.0"),
            listen_port=port,
            pi_result_url=_text(data, "pi_result_url", DEFAULT_PI_RESULT),
            source_address=_text(data, "source_address", DEFAULT_SOURCE_ADDRESS),
            thor_address=_text(data, "thor_address", "192.168.1.64"),
            key_file=_text(data, "key_file", "/etc/lawnberry/link.env"),
            max_bitrate_mbps=_number(data, "max_bitrate_mbps", 1.5),
            upstream_timeout_s=_number(data, "upstream_timeout_s", 10.0),
            result_timeout_s=_number(data, "result_timeout_s", 3.0),
        )


__all__ = ["ConfigError", "DEFAULT_CONFIG_PATH", "RelayConfig"]
