"""The receiver's settings, read from a small YAML file.

Every value has a default, so a missing or partial file still runs; a value that is present
but unusable (a port outside 1-65535, an empty destination, a negative size limit) is refused
at startup rather than discovered when the first session arrives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = "/home/kp/mower/dataset_receiver/config.yaml"
#: The Thor's existing staging directory (alongside `validated/` and `rejected/`).
DEFAULT_DEST = "/home/kp/mower/incoming"
DEFAULT_PORT = 15454
#: Four GiB: a recorded session is a few hundred MB, so this is a runaway guard, not a quota.
DEFAULT_MAX_BYTES = 4 * 1024**3


class ConfigError(ValueError):
    """The configuration file is unreadable or says something unusable."""


@dataclass(frozen=True, slots=True)
class ReceiverConfig:
    listen_host: str = "0.0.0.0"
    listen_port: int = DEFAULT_PORT
    dest_dir: str = DEFAULT_DEST
    max_bytes: int = DEFAULT_MAX_BYTES
    #: When set, every request must carry it (``X-Api-Key: <key>`` or ``Authorization: Bearer
    #: <key>`` - the Pi's uploader sends the latter). Unset, the receiver trusts its network.
    api_key: str | None = None

    def __post_init__(self) -> None:
        # 0 is the stdlib's "pick a free port" and is used by tests; a deployed file names
        # the port the Pi is configured to reach (15454).
        if not 0 <= self.listen_port <= 65535:
            raise ConfigError(f"listen_port {self.listen_port} is not a port")
        if not self.listen_host.strip():
            raise ConfigError("listen_host must not be empty")
        if not self.dest_dir.strip():
            raise ConfigError("dest_dir must not be empty")
        if self.max_bytes <= 0:
            raise ConfigError(f"max_bytes must be positive, not {self.max_bytes}")

    @property
    def destination(self) -> Path:
        return Path(self.dest_dir)

    @classmethod
    def load(cls, path: str | Path | None = None) -> ReceiverConfig:
        """Read the file; an absent file is the defaults, an unusable one raises."""
        if path is None:
            return cls()
        file = Path(path)
        if not file.exists():
            return cls()
        try:
            data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"{file} cannot be read: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{file} must hold a mapping")
        return cls(**_checked(data))


def _checked(data: dict[str, Any]) -> dict[str, Any]:
    """The keys this receiver understands, with their types enforced."""
    values: dict[str, Any] = {}
    host = data.get("listen_host")
    if host is not None:
        if not isinstance(host, str):
            raise ConfigError(f"listen_host must be a string, not {host!r}")
        values["listen_host"] = host
    port = data.get("listen_port")
    if port is not None:
        if isinstance(port, bool) or not isinstance(port, int):
            raise ConfigError(f"listen_port must be an integer, not {port!r}")
        values["listen_port"] = port
    dest = data.get("dest_dir")
    if dest is not None:
        if not isinstance(dest, str):
            raise ConfigError(f"dest_dir must be a string, not {dest!r}")
        values["dest_dir"] = dest
    size = data.get("max_bytes")
    if size is not None:
        if isinstance(size, bool) or not isinstance(size, int):
            raise ConfigError(f"max_bytes must be an integer, not {size!r}")
        values["max_bytes"] = size
    key = data.get("api_key")
    if key is not None:
        if not isinstance(key, str) or not key:
            raise ConfigError(f"api_key must be a non-empty string, not {key!r}")
        values["api_key"] = key
    return values


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_DEST",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_PORT",
    "ConfigError",
    "ReceiverConfig",
]
