"""Configuration loader for hardware and safety limits (T003).

Loads YAML from config/hardware.yaml and config/limits.yaml, validates via
Pydantic models, and provides cached access with optional reload.

Acceptance (FR-003, FR-004):
- Loads at startup
- Validates against HardwareConfig and SafetyLimits schemas

``limits.yaml`` must exist and say something outside ``SIM_MODE`` (audit SAF-09): a missing,
unreadable or empty file raises :class:`ConfigFileError` instead of silently becoming the
built-in defaults, which are not the shipped limits. In ``SIM_MODE`` the defaults are used,
with a WARNING. A file that exists but cannot be read or parsed is an error in every mode.

``limits.local.yaml`` beside it holds what is measured on this mower (``MEASURED_LIMITS``: its
size and where its antenna sits), laid over the tracked file. It is not in git, so a deploy keeps
it. A local file that cannot be used has no say: the tracked limits apply alone, and
``get_tractor_service`` holds the tractor platform off, naming the file and why.
"""

from __future__ import annotations

import logging  # noqa: E402
import os  # noqa: E402
from copy import deepcopy  # noqa: E402
from typing import Any  # noqa: E402

import yaml  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from backend.src.models.hardware_config import HardwareConfig  # noqa: E402
from backend.src.models.safety_limits import SafetyLimits  # noqa: E402

from .simulation import is_simulation_mode  # noqa: E402

logger = logging.getLogger(__name__)

CONFIG_DIR_ENV = "LAWNBERRY_CONFIG_DIR"
LOCAL_LIMITS_FILE = "limits.local.yaml"
#: The only keys ``limits.local.yaml`` may hold: the machine's own measurements.
MEASURED_LIMITS = (
    "mower_cutting_width_m",
    "mower_width_m",
    "mower_length_m",
    "mower_front_m",
    "mower_track_m",
    "antenna_ahead_m",
    "antenna_right_m",
)


class ConfigFileError(ValueError):
    """A configuration file that has to be there is missing, unreadable or empty."""


def _default_config_dir() -> str:
    """LAWNBERRY_CONFIG_DIR, else ./config as before."""
    return os.getenv("LAWNBERRY_CONFIG_DIR") or os.path.join(os.getcwd(), "config")


def _read_mapping(path: str) -> dict[str, Any] | None:
    """The mapping in ``path``; None when there is no such file. A file that exists but cannot be
    read or parsed is an error naming the path."""
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigFileError(f"cannot read {path}: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigFileError(f"YAML at {path} must be a mapping/object")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """``override`` over ``base``, mapping by mapping, without changing either."""

    if not base and not override:
        return {}

    merged: dict[str, Any] = deepcopy(base) if base else {}
    for key, value in (override or {}).items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


def read_local_limits(limits_path: str | None = None) -> dict[str, Any]:
    """The measurements in ``limits.local.yaml`` beside ``limits_path`` (default: the configured
    ``limits.yaml``); {} when there is no such file. A line left null measures nothing, so the
    tracked value stays. Raises ``ConfigFileError``, naming the file and why, for any other key
    and for a value that is no usable measurement."""
    limits_path = limits_path or os.path.join(_default_config_dir(), "limits.yaml")
    path = os.path.join(os.path.dirname(limits_path), LOCAL_LIMITS_FILE)
    data = _read_mapping(path) or {}
    other = sorted(str(key) for key in data if key not in MEASURED_LIMITS)
    if other:
        raise ConfigFileError(
            f"{path}: {', '.join(other)} cannot be set there; it holds only this mower's "
            f"measurements ({', '.join(MEASURED_LIMITS)})"
        )
    measured = {key: value for key, value in data.items() if value is not None}
    for key, value in measured.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigFileError(f"{path}: {key} must be a number, not {value!r}")
    try:
        SafetyLimits(**measured)  # every other key has a default: this checks the ranges
    except ValidationError as exc:
        problems = "; ".join(f"{error['loc'][0]}: {error['msg']}" for error in exc.errors())
        raise ConfigFileError(f"{path}: {problems}") from exc
    return measured


_reported: set[str] = set()


def local_limits(limits_path: str) -> dict[str, Any]:
    """``read_local_limits``, or nothing when the file cannot be used: the tracked file then
    applies alone. Logged once per problem (the GPS driver reads the limits every second)."""
    try:
        return read_local_limits(limits_path)
    except ConfigFileError as exc:
        if str(exc) not in _reported:
            _reported.add(str(exc))
            logger.critical("%s; the tracked limits apply without it", exc)
        return {}


class ConfigLoader:
    """Load and validate LawnBerry configuration files.

    Files:
      - hardware.yaml
      - limits.yaml

    Usage:
      loader = ConfigLoader()
      hw, limits = loader.load()
    """

    def __init__(
        self,
        config_dir: str | None = None,
        hardware_path: str | None = None,
        limits_path: str | None = None,
        hardware_local_path: str | None = None,
    ) -> None:
        self.config_dir = config_dir or _default_config_dir()
        self.hardware_path = hardware_path or os.path.join(self.config_dir, "hardware.yaml")
        self.limits_path = limits_path or os.path.join(self.config_dir, "limits.yaml")
        env_local_path = os.environ.get("LAWN_HARDWARE_LOCAL_PATH")
        self.hardware_local_path = (
            hardware_local_path
            or env_local_path
            or os.path.join(self.config_dir, "hardware.local.yaml")
        )
        self._cache: tuple[HardwareConfig, SafetyLimits] | None = None

    def _read_yaml(self, path: str, *, required: bool = False) -> dict[str, Any]:
        """The mapping in ``path``. A missing file is ``{}`` unless ``required``; a file that
        exists but cannot be read or parsed is always an error naming the path."""
        data = _read_mapping(path)
        if data is not None:
            return data
        if required:
            raise ConfigFileError(
                f"{path} does not exist ({CONFIG_DIR_ENV}={os.environ.get(CONFIG_DIR_ENV)!r}, "
                f"cwd {os.getcwd()})"
            )
        return {}

    def _read_limits(self) -> dict[str, Any]:
        """``limits.yaml``: outside ``SIM_MODE`` it must exist and say something, because the
        built-in defaults are not the shipped limits (audit SAF-09)."""
        strict = not is_simulation_mode()
        raw = self._read_yaml(self.limits_path, required=strict)
        if raw:
            return raw
        if strict:
            raise ConfigFileError(
                f"{self.limits_path} is empty: refusing to run on the built-in default limits"
            )
        logger.warning(
            "%s is missing or empty: using the built-in default limits (SIM_MODE only)",
            self.limits_path,
        )
        return raw

    def load(self) -> tuple[HardwareConfig, SafetyLimits]:
        """Load and validate configuration; caches the result.

        Raises:
            ValidationError/ValueError on invalid configuration.
        """
        hw_raw = self._read_yaml(self.hardware_path)
        local_raw = self._read_yaml(self.hardware_local_path) if self.hardware_local_path else {}
        if local_raw:
            hw_raw = self._deep_merge(hw_raw, local_raw)
        limits_raw = self._read_limits()
        limits_raw = {**limits_raw, **local_limits(self.limits_path)}

        try:
            hardware = HardwareConfig(**self._normalize_hardware_yaml(hw_raw))
        except ValidationError as e:
            # Re-raise with file context
            raise ValidationError.from_exception_data(
                title=f"Invalid hardware.yaml at {self.hardware_path}",
                line_errors=e.errors(),
            ) from e
        except ValueError as e:
            raise ValueError(f"Invalid hardware.yaml at {self.hardware_path}: {e}") from e

        try:
            limits = SafetyLimits(**self._normalize_limits_yaml(limits_raw))
        except ValidationError as e:
            raise ValidationError.from_exception_data(
                title=f"Invalid limits.yaml at {self.limits_path}",
                line_errors=e.errors(),
            ) from e
        except ValueError as e:
            raise ValueError(f"Invalid limits.yaml at {self.limits_path}: {e}") from e

        self._cache = (hardware, limits)
        return self._cache

    def get(self) -> tuple[HardwareConfig, SafetyLimits]:
        """Return cached configs, loading if necessary."""
        if self._cache is None:
            return self.load()
        return self._cache

    def reload(self) -> tuple[HardwareConfig, SafetyLimits]:
        """Force reloading configs from disk."""
        self._cache = None
        return self.load()

    @staticmethod
    def _normalize_hardware_yaml(cfg: dict[str, Any]) -> dict[str, Any]:
        """Map YAML structure to HardwareConfig fields.

        Supports both flat and nested forms used by tests and docs.
        """
        # Accept two shapes:
        # 1) Flat keys matching HardwareConfig fields
        # 2) Nested keys similar to driver_registry expectations
        if not cfg:
            return {}

        mapped: dict[str, Any] = {}

        # Flat mapping passthrough
        for key in (
            "gps_type",
            "gps_ntrip_enabled",
            "imu_type",
            "tof_sensors",
            "env_sensor",
            "power_monitor",
            "camera_enabled",
        ):
            if key in cfg:
                if key == "power_monitor" and isinstance(cfg[key], dict):
                    # Defer dict handling so we can extract INA3221 config separately
                    continue
                mapped[key] = cfg[key]

        camera = cfg.get("camera")
        if isinstance(camera, dict):
            mapped["camera"] = camera

        # Nested mapping compatibility (from tests/driver_registry style)
        gps = cfg.get("gps") or {}
        if isinstance(gps, dict) and "type" in gps and "gps_type" not in mapped:
            # Normalize common string values to enum values
            t = str(gps.get("type")).strip().lower()
            connection = str(gps.get("connection", "")).strip().lower()
            if t in {"zed-f9p", "zed_f9p", "zed-f9p-usb", "zed f9p usb", "zed-f9p-uart", "zed f9p"}:
                if connection == "uart" or t in {"zed-f9p-uart", "zed f9p uart"}:
                    mapped["gps_type"] = "zed-f9p-uart"
                else:
                    mapped["gps_type"] = "zed-f9p-usb"
            elif t in {"neo-8m", "neo8m", "neo-8m-uart", "neo 8m uart"}:
                mapped["gps_type"] = "neo-8m-uart"
            elif t in {
                "lc29h-da",
                "lc29h_da",
                "lc29h",
                "lc29h da",
                "lc29h-da-uart",
                "lc29h da uart",
            }:
                mapped["gps_type"] = "lc29h-da"
            else:
                mapped["gps_type"] = gps.get("type")

        if isinstance(gps, dict) and "ntrip_enabled" in gps and "gps_ntrip_enabled" not in mapped:
            mapped["gps_ntrip_enabled"] = bool(gps.get("ntrip_enabled"))

        imu = cfg.get("imu") or {}
        if isinstance(imu, dict) and "type" in imu and "imu_type" not in mapped:
            t = str(imu.get("type")).strip().lower()
            if t in {"bno085", "bno080", "bno085-uart", "bno 085 uart"}:
                mapped["imu_type"] = "bno085-uart"
            elif t in {"lsm9ds1", "lsm9ds1-i2c", "sense-hat", "sense hat"}:
                mapped["imu_type"] = "lsm9ds1-i2c"
            else:
                mapped["imu_type"] = imu.get("type")

        sensors = cfg.get("sensors") or {}
        tof = sensors.get("tof") if isinstance(sensors, dict) else None
        if isinstance(tof, list) and "tof_sensors" not in mapped:
            mapped["tof_sensors"] = tof
        # Optional typed ToF config block
        tof_cfg = sensors.get("tof_config") if isinstance(sensors, dict) else None
        if isinstance(tof_cfg, dict):
            # Preserve as-is; Pydantic model on HardwareConfig will validate
            mapped["tof_config"] = tof_cfg

        power_entry = cfg.get("power_monitor")
        if isinstance(power_entry, dict):
            if "power_monitor" not in mapped:
                if "enabled" in power_entry:
                    mapped["power_monitor"] = bool(power_entry.get("enabled"))
                elif "type" in power_entry:
                    mapped["power_monitor"] = True
            ina_cfg = power_entry.get("ina3221")
            if isinstance(ina_cfg, dict):
                mapped["ina3221_config"] = ina_cfg
        elif isinstance(power_entry, bool) and "power_monitor" not in mapped:
            mapped["power_monitor"] = power_entry

        if "ina3221" in cfg and isinstance(cfg["ina3221"], dict):
            mapped["ina3221_config"] = cfg["ina3221"]
        if isinstance(cfg.get("bme280"), dict):
            mapped["bme280_config"] = cfg["bme280"]

        return mapped

    @staticmethod
    def _normalize_limits_yaml(cfg: dict[str, Any]) -> dict[str, Any]:
        return cfg or {}

    _deep_merge = staticmethod(deep_merge)


__all__ = [
    "LOCAL_LIMITS_FILE",
    "MEASURED_LIMITS",
    "ConfigFileError",
    "ConfigLoader",
    "deep_merge",
    "local_limits",
    "read_local_limits",
]
