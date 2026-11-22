"""Loading and validation of ``config/controllers.yaml`` for the controller link."""

from __future__ import annotations

import logging
import os
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_controllers_config() -> dict[str, Any]:
    """Load the ``controllers`` section of ``config/controllers.yaml`` ({} if absent)."""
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


def valid_int(value: Any, low: int, high: int) -> int | None:
    """``value`` if it is an integer in [low, high], else None (bools are not integers here)."""
    ok = isinstance(value, int) and not isinstance(value, bool) and low <= value <= high
    return value if ok else None


def text(value: Any) -> str | None:
    """``value`` if it is a non-empty string, else None."""
    return value if isinstance(value, str) and value else None


__all__ = ["load_controllers_config", "text", "valid_int"]
