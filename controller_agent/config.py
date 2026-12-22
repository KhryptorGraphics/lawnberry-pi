"""Configuration of the backup-controller agent: one JSON file plus one environment variable.

JSON, not YAML, so the agent needs nothing outside the standard library. The
keys mirror ``config/controllers.yaml`` on the Pi. The shared key is read only
from the environment (``LAWNBERRY_CONTROLLER_LINK_KEY``); a key in the file is
an error, as is any unknown name.

Two directories, because systemd keeps them differently: ``status_dir`` (the
unit's ``RuntimeDirectory``, emptied on every stop) holds the status file and the
re-arm request and answer; ``state_dir`` (its ``StateDirectory``, kept across a
restart and a reboot) holds the fault latch, which only a deliberate re-arm clears.
"""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass
from typing import Any

from .protocol import HEARTBEAT_PERIOD_MS, LATE_AFTER_MISSED, LOST_AFTER_MISSED

KEY_ENV = "LAWNBERRY_CONTROLLER_LINK_KEY"
DEFAULT_CONFIG = "/etc/lawnberry/controller-agent.json"
DEFAULT_STATUS_DIR = "/run/lawnberry-controller-agent"
DEFAULT_STATE_DIR = "/var/lib/lawnberry-controller-agent"
# "wifi-bench" is not a designed transport (design section 3: HaLow or Ethernet).
# It exists so a bench run over the WiFi stick is labelled as what it is.
TRANSPORTS = ("ethernet", "halow", "wifi-bench")

_ALLOWED = {
    "local": {"role", "name", "address"},
    "peer": {"name", "address"},
    "heartbeat": {"transport", "port", "period_ms", "lost_after_missed", "late_after_missed"},
}
# Top-level keys besides the sections: where the agent keeps its files.
_DIRECTORY_KEYS = ("status_dir", "state_dir")


class ConfigError(Exception):
    """The configuration cannot be used. The message is plain text for the operator."""


@dataclass(frozen=True)
class AgentConfig:
    local_name: str | None
    local_address: str
    peer_name: str | None
    peer_address: str
    transport: str
    port: int
    period_ms: int
    lost_after_missed: int
    late_after_missed: int
    status_dir: str
    state_dir: str


def _int(value: Any, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def _ipv4(value: Any) -> bool:
    try:
        return isinstance(value, str) and ipaddress.ip_address(value).version == 4
    except ValueError:
        return False


def parse_config(raw: Any) -> AgentConfig:
    """Validate a decoded config document. Raises ConfigError listing every problem."""
    if not isinstance(raw, dict):
        raise ConfigError("the config file must contain one JSON object")
    problems = [f"unknown key '{k}'" for k in raw if k not in (*_ALLOWED, *_DIRECTORY_KEYS)]
    sections: dict[str, dict[str, Any]] = {}
    for name, allowed in _ALLOWED.items():
        section = raw.get(name, {})
        if not isinstance(section, dict):
            problems.append(f"'{name}' must be an object")
            section = {}
        problems += [f"unknown key '{name}.{k}'" for k in section if k not in allowed]
        sections[name] = section
    local, peer, hb = sections["local"], sections["peer"], sections["heartbeat"]

    if local.get("role") != "backup":
        problems.append('local.role must be "backup" (this program is the backup controller)')
    for label, value in (
        ("local.address", local.get("address")),
        ("peer.address", peer.get("address")),
    ):
        if not _ipv4(value):
            problems.append(f"{label} must be an IPv4 address")
    if _ipv4(local.get("address")) and local.get("address") == peer.get("address"):
        problems.append("local.address and peer.address must differ")
    for label, value in (("local.name", local.get("name")), ("peer.name", peer.get("name"))):
        if value is not None and not isinstance(value, str):
            problems.append(f"{label} must be text")
    if hb.get("transport") not in TRANSPORTS:
        problems.append("heartbeat.transport must be one of: " + ", ".join(TRANSPORTS))
    if not _int(hb.get("port"), 1024, 65535):
        problems.append("heartbeat.port must be a whole number from 1024 to 65535")
    timing = {}
    for name, default, high in (
        ("period_ms", HEARTBEAT_PERIOD_MS, 60_000),
        ("lost_after_missed", LOST_AFTER_MISSED, 1000),
        ("late_after_missed", LATE_AFTER_MISSED, 1000),
    ):
        timing[name] = hb.get(name, default)
        if not _int(timing[name], 1, high):
            problems.append(f"heartbeat.{name} must be a whole number from 1 to {high}")
    status_dir = raw.get("status_dir", DEFAULT_STATUS_DIR)
    state_dir = raw.get("state_dir", DEFAULT_STATE_DIR)
    for name, value in (("status_dir", status_dir), ("state_dir", state_dir)):
        if not isinstance(value, str) or not os.path.isabs(value):
            problems.append(f"{name} must be an absolute path")
    if problems:
        raise ConfigError("; ".join(problems))
    return AgentConfig(
        local_name=local.get("name"),
        local_address=local["address"],
        peer_name=peer.get("name"),
        peer_address=peer["address"],
        transport=hb["transport"],
        port=hb["port"],
        status_dir=status_dir,
        state_dir=state_dir,
        **timing,
    )


def load_config(path: str) -> AgentConfig:
    """Read and validate the JSON config file."""
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return parse_config(raw)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_key(environ: Any = None) -> bytes:
    """The shared key, exactly the bytes of the environment string (as the Pi reads it)."""
    value = (os.environ if environ is None else environ).get(KEY_ENV, "")
    if not value:
        raise ConfigError(
            f"the shared key is missing: set {KEY_ENV} in the environment "
            "(systemd EnvironmentFile), never in the config file"
        )
    return value.encode()
