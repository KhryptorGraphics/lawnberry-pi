"""Loading and validation of ``config/controllers.yaml`` for the controller link.

``link_settings`` is the one reading of it: the heartbeat runs on it, and the mower platform does
not enable while it says a lost peer could not be noticed (``LinkSettings.fault``, ruling R36).

The deployed checkout must stay clean, so every value of the file can be set by an
environment variable instead (``ENV_OVERRIDES``; on the Pi they go in the git-ignored
``/apps/lawnberry-pi/.env`` beside the shared key). A set variable wins over the file.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from typing import Any

import yaml

from .controller_peer import HEARTBEAT_PERIOD_MS, LATE_AFTER_MISSED, LOST_AFTER_MISSED

logger = logging.getLogger(__name__)

KEY_ENV = "LAWNBERRY_CONTROLLER_LINK_KEY"
#: Owner ruling R25: a lost peer is detected within this time.
DETECTION_LIMIT_MS = 700
# The same values as controller_agent/config.py TRANSPORTS (a test holds them equal).
# "wifi-bench" is not a designed transport (failover design section 3: HaLow or
# Ethernet); it exists so a bench run over WiFi is labelled as what it is.
TRANSPORTS = ("ethernet", "halow", "wifi-bench")
DESIGNED_TRANSPORTS = ("ethernet", "halow")


# Environment variable -> (section, key, is a whole number). docs/controller-link-setup.md.
ENV_OVERRIDES: dict[str, tuple[str, str, bool]] = {
    "LAWNBERRY_CONTROLLER_ROLE": ("local", "role", False),
    "LAWNBERRY_CONTROLLER_NAME": ("local", "name", False),
    "LAWNBERRY_CONTROLLER_ADDRESS": ("local", "address", False),
    "LAWNBERRY_CONTROLLER_PEER_NAME": ("peer", "name", False),
    "LAWNBERRY_CONTROLLER_PEER_ADDRESS": ("peer", "address", False),
    "LAWNBERRY_CONTROLLER_LINK_TRANSPORT": ("heartbeat", "transport", False),
    "LAWNBERRY_CONTROLLER_LINK_PORT": ("heartbeat", "port", True),
    "LAWNBERRY_CONTROLLER_LINK_PERIOD_MS": ("heartbeat", "period_ms", True),
    "LAWNBERRY_CONTROLLER_LINK_LOST_AFTER_MISSED": ("heartbeat", "lost_after_missed", True),
    "LAWNBERRY_CONTROLLER_LINK_LATE_AFTER_MISSED": ("heartbeat", "late_after_missed", True),
}


def _load_file() -> dict[str, Any]:
    path = os.path.join(os.getenv("LAWNBERRY_CONFIG_DIR", "config"), "controllers.yaml")
    try:
        with open(path) as fh:
            section = (yaml.safe_load(fh) or {}).get("controllers")
            return section if isinstance(section, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, yaml.YAMLError, AttributeError) as exc:
        logger.warning("Failed to load %s: %s; controller link stays not_configured", path, exc)
        return {}


def apply_env_overrides(section: dict[str, Any], environ: Any = None) -> dict[str, Any]:
    """A copy of ``section`` with every set, non-empty ``ENV_OVERRIDES`` variable applied.

    A number that does not parse is kept as text, so the service's own validation names
    the field and the link stays not_configured (it never falls back to the file's value).
    """
    env = os.environ if environ is None else environ
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in section.items()}
    for name, (group, key, is_int) in ENV_OVERRIDES.items():
        raw = str(env.get(name, "")).strip()
        if not raw:
            continue
        value: Any = raw
        if is_int:
            try:
                value = int(raw)
            except ValueError:
                pass
        if not isinstance(out.get(group), dict):
            out[group] = {}
        out[group][key] = value
    return out


def load_controllers_config() -> dict[str, Any]:
    """The ``controllers`` section of ``config/controllers.yaml`` ({} if absent), with the
    ``ENV_OVERRIDES`` environment variables applied on top."""
    return apply_env_overrides(_load_file())


def valid_int(value: Any, low: int, high: int) -> int | None:
    """``value`` if it is an integer in [low, high], else None (bools are not integers here)."""
    ok = isinstance(value, int) and not isinstance(value, bool) and low <= value <= high
    return value if ok else None


def text(value: Any) -> str | None:
    """``value`` if it is a non-empty string, else None."""
    return value if isinstance(value, str) and value else None


@dataclass(frozen=True, slots=True)
class LinkSettings:
    """The ``controllers`` section, checked. A value that is absent or wrong is None (a timing: the
    documented one) and is named in ``missing``."""

    role: str | None
    local_name: str | None
    local_address: str | None
    peer_name: str | None
    peer_address: str | None
    transport: str | None
    port: int | None
    key: bytes = field(repr=False)
    period_ms: int
    lost_after_missed: int
    late_after_missed: int
    missing: tuple[str, ...]

    @property
    def lost_after_ms(self) -> int:
        return self.period_ms * self.lost_after_missed

    @property
    def fault(self) -> str | None:
        """Why a lost peer could not be noticed in time on these settings; None when it can."""
        if self.missing:
            return "the heartbeat is not configured (missing: " + "; ".join(self.missing) + ")"
        if self.lost_after_ms >= DETECTION_LIMIT_MS:
            return (
                f"a lost peer is noticed only after {self.lost_after_ms} ms, ruling R25 allows "
                f"{DETECTION_LIMIT_MS} ms (config/controllers.yaml heartbeat)"
            )
        return None


def link_settings(cfg: dict[str, Any], key: bytes | None = None) -> LinkSettings:
    """Check the ``controllers`` section ``cfg``. ``key`` None: from the environment."""
    local, peer, hb = (
        cfg[k] if isinstance(cfg.get(k), dict) else {} for k in ("local", "peer", "heartbeat")
    )
    missing: list[str] = []
    # A bad timing value never reaches the heartbeat: the documented value is
    # shown and the link stays not_configured until the config is corrected.
    timing: dict[str, int] = {}
    for name, default, high in (
        ("period_ms", HEARTBEAT_PERIOD_MS, 60_000),
        ("lost_after_missed", LOST_AFTER_MISSED, 1000),
        ("late_after_missed", LATE_AFTER_MISSED, 1000),
    ):
        value = valid_int(hb.get(name, default), 1, high)
        if value is None:
            missing.append(f"controllers.heartbeat.{name} (a whole number from 1)")
        timing[name] = value or default
    role = local.get("role")
    if role not in ("primary", "backup"):
        role = None
        missing.append("controllers.local.role (primary | backup)")
    transport = hb.get("transport")
    if transport not in TRANSPORTS:
        transport = None
        missing.append("controllers.heartbeat.transport (halow | ethernet | wifi-bench)")
    settings = LinkSettings(
        role=role,
        local_name=text(local.get("name")),
        local_address=text(local.get("address")),
        peer_name=text(peer.get("name")),
        peer_address=text(peer.get("address")),
        transport=transport,
        port=valid_int(hb.get("port"), 1, 65535),
        key=key if key is not None else os.environ.get(KEY_ENV, "").encode(),
        missing=(),
        **timing,
    )
    for value, name in (
        (settings.local_address, "controllers.local.address"),
        (settings.peer_address, "controllers.peer.address"),
        (settings.port, "controllers.heartbeat.port"),
        (settings.key, f"environment variable {KEY_ENV}"),
    ):
        if not value:
            missing.append(name)
    return replace(settings, missing=tuple(missing))


__all__ = [
    "DESIGNED_TRANSPORTS",
    "DETECTION_LIMIT_MS",
    "ENV_OVERRIDES",
    "KEY_ENV",
    "TRANSPORTS",
    "LinkSettings",
    "apply_env_overrides",
    "link_settings",
    "load_controllers_config",
    "text",
    "valid_int",
]
