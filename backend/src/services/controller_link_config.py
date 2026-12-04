"""Loading and validation of ``config/controllers.yaml`` for the controller link.

The deployed checkout must stay clean, so every value of the file can be set by an
environment variable instead (``ENV_OVERRIDES``; on the Pi they go in the git-ignored
``/apps/lawnberry-pi/.env`` beside the shared key). A set variable wins over the file.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import yaml

logger = logging.getLogger(__name__)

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


__all__ = [
    "DESIGNED_TRANSPORTS",
    "ENV_OVERRIDES",
    "TRANSPORTS",
    "apply_env_overrides",
    "load_controllers_config",
    "text",
    "valid_int",
]
