"""Strict validation of ``config/tractor.yaml`` (audit SF-11).

The tractor service coerced whatever the YAML held: ``int(None)`` raised ``TypeError`` from the
constructor (so ``get_tractor_service()`` raised on every call and the open E-stop route answered
500), ``bool("false")`` turned ``enabled: "false"`` into ``True``, a malformed file fell back to
defaults with a WARNING, and nothing bounded a hold, a crank or a calibration.
:func:`validate_tractor_config` accepts only the types the file is documented to hold (a YAML
``true``/``false`` is a bool, a string is not), rejects NaN/inf, out-of-range values and unknown
keys (a typo must not silently fall back to a default), and reports **every** problem in one
:class:`TractorConfigError`.

The caller decides what an invalid file means. ``TractorControlService`` raises it from its
constructor so a programmer sees it, and ``get_tractor_service()`` turns it into a service that
is held *disabled* (``TractorControlService.misconfigured`` names every problem): the E-stop
route keeps answering, every command is refused with the reason, and no GPIO or PWM output is
touched, because a pin from a file that cannot be trusted must not be driven.

The numeric bounds below are **software sanity limits** that catch typos (``max_hold_ms: 1e9``,
``gpio: 99``); they are not validated hardware limits and they never replace the bench
calibration (``us_min``/``us_center``/``us_max`` are checked only for being plausible servo
pulses in a sensible order, never changed).

:func:`load_tractor_config` reads the file and lays the bench calibration over it:
``config/tractor.local.yaml``, written at the mower by ``cli/lever_calibration.py``. Every stop
commands "neutral", so a calibration that exists but is broken, incomplete or names anything but
calibration keys is an error like an invalid ``tractor.yaml``: the platform is off, and the
example pulses of ``tractor.yaml`` never take its place.

This module imports the standard library only (``yaml`` inside :func:`load_tractor_config`): the
helper that makes the outputs safe after a crash loads this one file by its path.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Command-deadman defaults; ``command_deadman`` overrides. The tractor page re-sends a held
# lever/throttle every ``HOLD_RESEND_MS`` (frontend ``useCommandSender``), the navigation loop
# at 5 Hz. Field values are a bench decision.
DEFAULT_COMMAND_HOLD_MS = 500
DEFAULT_MAX_COMMAND_HOLD_MS = 2000
#: No configured hold may exceed this: a hold is how long a command stays in force with
#: nobody refreshing it.
MAX_CONFIGURABLE_HOLD_MS = 10_000
MIN_HOLD_MS = 10

#: BCM numbers on the 40-pin header.
GPIO_RANGE = (0, 27)
#: Plausible RC servo pulse widths (the PCA9685 at 50 Hz has a 20 ms period).
SERVO_US_RANGE = (500, 2500)
PCA9685_CHANNELS = 16
I2C_ADDRESS_RANGE = (0x08, 0x77)
I2C_BUS_RANGE = (0, 31)
#: PCA9685 datasheet PWM frequency range.
PWM_FREQUENCY_RANGE = (24.0, 1526.0)

CONFIG_FILE = "tractor.yaml"
#: The pulses measured at the mower. Not in git, so a deploy leaves it alone.
CALIBRATION_FILE = "tractor.local.yaml"
#: What to run when an actuator has no calibration.
CALIBRATE_COMMAND = ".venv/bin/python -m backend.src.cli.lever_calibration"

SERVO_NAMES = ("left_lever", "right_lever", "throttle")
_MEASURED_KEYS = frozenset({"measured_at", "measured_by"})
#: An actuator in ``CALIBRATION_FILE`` holds exactly these keys, all of them.
LEVER_CALIBRATION_KEYS = (
    frozenset({"us_min", "us_center", "us_max", "reversed", "dead_band_us"}) | _MEASURED_KEYS
)
THROTTLE_CALIBRATION_KEYS = frozenset({"us_min", "us_max", "reversed"}) | _MEASURED_KEYS

TOP_KEYS = frozenset(
    {
        "enabled",
        "pca9685",
        "actuators",
        "relays",
        "interlocks",
        "command_deadman",
        "actuation_supervision",
        "safing_write_timeout_s",
        "stop_retry_interval_s",
        "stop_retry_max_s",
        "park_drain_s",
    }
)


class TractorConfigError(ValueError):
    """``config/tractor.yaml`` holds invalid values; ``problems`` lists every one."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("invalid config/tractor.yaml: " + "; ".join(self.problems))


@dataclass(frozen=True)
class ServoSettings:
    channel: int
    #: Pulse at full reverse (throttle: at idle). Above ``us_max`` on a ``reversed`` actuator.
    us_min: int
    us_center: int
    #: Pulse at full forward (throttle: at full).
    us_max: int
    bidirectional: bool
    #: The pulses around neutral within which the lever does not move; None when not measured.
    #: Recorded for the bench; no command is corrected for it.
    dead_band_us: tuple[int, int] | None = None
    #: The pulses were measured at the mower. False: they are the examples of ``tractor.yaml``,
    #: and "neutral" may be a command to drive.
    calibrated: bool = False


@dataclass(frozen=True)
class RelaySettings:
    #: ``None`` = not assigned (the platform does not enable on a real machine).
    gpio: int | None
    active_high: bool


@dataclass(frozen=True)
class TractorSettings:
    """Validated, typed ``config/tractor.yaml`` (defaults filled in)."""

    enabled: bool
    #: Only the keys present in the file; the driver supplies its own default for the rest.
    pca9685: dict[str, Any]
    left_lever: ServoSettings
    throttle: ServoSettings
    right_lever: ServoSettings
    blade_pto: RelaySettings
    engine_kill: RelaySettings
    require_engine_running_for_blade: bool
    disengage_blade_in_reverse: bool
    #: Losing the other controller's heartbeat stops the mower (owner ruling R36).
    stop_on_peer_loss: bool
    safing_write_timeout_s: float
    stop_retry_interval_s: float
    stop_retry_max_s: float
    park_drain_s: float
    default_hold_s: float
    max_hold_s: float
    #: Actuation self-check period (``actuation_supervision.interval_ms``).
    supervise_interval_s: float

    @property
    def uncalibrated(self) -> tuple[str, ...]:
        """The actuators whose pulses nobody has measured."""
        return tuple(name for name in SERVO_NAMES if not getattr(self, name).calibrated)


def uncalibrated_message(settings: TractorSettings) -> str | None:
    """The one sentence shown wherever a missing calibration matters; None when there is none."""
    if not settings.uncalibrated:
        return None
    names = ", ".join(name.replace("_", " ") for name in settings.uncalibrated)
    return f"not calibrated: {names}. Run {CALIBRATE_COMMAND} at the mower"


def _describe(value: Any) -> str:
    if value is None:
        return "None (an empty value?)"
    return f"{value!r} ({type(value).__name__})"


def _unknown(sec: Mapping[str, Any], path: str, allowed: set[str], problems: list[str]) -> None:
    for key in sorted(set(sec) - allowed, key=str):
        problems.append(f"{path}.{key} is not a known setting")


def _section(cfg: Mapping[str, Any], key: str, path: str, problems: list[str]) -> Mapping:
    value = cfg.get(key)
    if value is None:  # absent or an empty section: all defaults
        return {}
    if not isinstance(value, Mapping):
        problems.append(f"{path} must be a mapping, got {_describe(value)}")
        return {}
    return value


def _bool(sec: Mapping[str, Any], path: str, key: str, default: bool, problems: list[str]) -> bool:
    if key not in sec:
        return default
    value = sec[key]
    if isinstance(value, bool):
        return value
    problems.append(f"{path}.{key} must be true or false (a YAML boolean), got {_describe(value)}")
    return default


def _int(
    sec: Mapping[str, Any], path: str, key: str, default: int, lo: int, hi: int, problems: list
) -> int:
    if key not in sec:
        return default
    value = sec[key]
    if isinstance(value, bool) or not isinstance(value, int):
        problems.append(f"{path}.{key} must be an integer in {lo}..{hi}, got {_describe(value)}")
        return default
    if not lo <= value <= hi:
        problems.append(f"{path}.{key} must be in {lo}..{hi}, got {value}")
        return default
    return value


def _number(
    sec: Mapping[str, Any],
    path: str,
    key: str,
    default: float,
    lo: float,
    hi: float,
    problems: list[str],
) -> float:
    if key not in sec:
        return default
    value = sec[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append(f"{path}.{key} must be a number in {lo:g}..{hi:g}, got {_describe(value)}")
        return default
    if not math.isfinite(value):
        problems.append(f"{path}.{key} must be finite, got {value!r}")
        return default
    if not lo <= value <= hi:
        problems.append(f"{path}.{key} must be in {lo:g}..{hi:g}, got {value:g}")
        return default
    return float(value)


def _dead_band(
    sec: Mapping[str, Any], path: str, lo: int, center: int, hi: int, problems: list[str]
) -> tuple[int, int] | None:
    value = sec.get("dead_band_us")
    if value is None:
        return None
    ints = isinstance(value, list) and all(type(v) is int for v in value)
    if ints and len(value) == 2 and lo <= value[0] <= center <= value[1] <= hi:
        return value[0], value[1]
    problems.append(
        f"{path}.dead_band_us must be two pulses around us_center ({center}) within {lo}..{hi}, "
        f"got {_describe(value)}"
    )
    return None


def _servo(
    actuators: Mapping[str, Any],
    name: str,
    channel: int,
    bidirectional: bool,
    problems: list,
    where: str = "",
) -> ServoSettings:
    path = f"{where}actuators.{name}"
    sec = _section(actuators, name, path, problems)
    _unknown(
        sec, path, {"channel", "bidirectional", "us_center"} | LEVER_CALIBRATION_KEYS, problems
    )
    lo, hi = SERVO_US_RANGE
    ch = _int(sec, path, "channel", channel, 0, PCA9685_CHANNELS - 1, problems)
    us_min = _int(sec, path, "us_min", 1000, lo, hi, problems)
    us_center = _int(sec, path, "us_center", 1500, lo, hi, problems)
    us_max = _int(sec, path, "us_max", 2000, lo, hi, problems)
    bidir = _bool(sec, path, "bidirectional", bidirectional, problems)
    if us_min >= us_max:
        problems.append(f"{path}: us_min ({us_min}) must be below us_max ({us_max})")
    elif bidir and not us_min <= us_center <= us_max:
        problems.append(
            f"{path}: us_center ({us_center}) must lie between us_min ({us_min}) "
            f"and us_max ({us_max})"
        )
    dead_band = _dead_band(sec, path, us_min, us_center, us_max, problems)
    if dead_band is not None and not bidir:
        problems.append(f"{path}.dead_band_us is for a lever, not for a throttle")
    for key in sorted(_MEASURED_KEYS & set(sec)):
        if not (isinstance(sec[key], str) and sec[key].strip()):
            problems.append(f"{path}.{key} must be text, got {_describe(sec[key])}")
    if _bool(sec, path, "reversed", False, problems):
        # The mounts of the two lever servos are mirror images, so on one of them forward is
        # the shorter pulse. From here on us_min is full reverse and us_max full forward.
        us_min, us_max = us_max, us_min
    calibrated = set(sec) >= _MEASURED_KEYS
    return ServoSettings(ch, us_min, us_center, us_max, bidir, dead_band, calibrated)


def _relay(relays: Mapping[str, Any], name: str, extra: set[str], problems: list) -> RelaySettings:
    path = f"relays.{name}"
    sec = _section(relays, name, path, problems)
    _unknown(sec, path, {"gpio", "active_high"} | extra, problems)
    gpio: int | None = None
    if sec.get("gpio") is not None:  # null = not assigned yet (the shipped state)
        gpio = _int(sec, path, "gpio", -1, *GPIO_RANGE, problems)
        gpio = None if gpio < 0 else gpio
    return RelaySettings(gpio, _bool(sec, path, "active_high", True, problems))


def validate_tractor_config(cfg: Mapping[str, Any] | None) -> TractorSettings:
    """Validate a parsed ``config/tractor.yaml``; raise :class:`TractorConfigError` listing
    every problem, else return the typed settings (defaults filled in)."""
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, Mapping):
        raise TractorConfigError([f"the top level must be a mapping, got {_describe(cfg)}"])
    problems: list[str] = []
    _unknown(cfg, "tractor", set(TOP_KEYS), problems)

    enabled = _bool(cfg, "tractor", "enabled", False, problems)

    # --- PCA9685 ----------------------------------------------------------------------------
    pca = _section(cfg, "pca9685", "pca9685", problems)
    _unknown(pca, "pca9685", {"address", "bus", "frequency_hz"}, problems)
    pca_out: dict[str, Any] = {}
    if "address" in pca:
        pca_out["address"] = _int(pca, "pca9685", "address", 0x40, *I2C_ADDRESS_RANGE, problems)
    if "bus" in pca:
        pca_out["bus"] = _int(pca, "pca9685", "bus", 1, *I2C_BUS_RANGE, problems)
    if "frequency_hz" in pca:
        pca_out["frequency_hz"] = _number(
            pca, "pca9685", "frequency_hz", 50.0, *PWM_FREQUENCY_RANGE, problems
        )

    # --- servos -----------------------------------------------------------------------------
    actuators = _section(cfg, "actuators", "actuators", problems)
    _unknown(actuators, "actuators", {"left_lever", "throttle", "right_lever"}, problems)
    left = _servo(actuators, "left_lever", 0, True, problems)
    throttle = _servo(actuators, "throttle", 1, False, problems)
    right = _servo(actuators, "right_lever", 2, True, problems)
    channels = [left.channel, throttle.channel, right.channel]
    if len(set(channels)) != len(channels):
        problems.append(
            "actuators: left_lever, throttle and right_lever must use different PCA9685 "
            f"channels, got {channels}"
        )

    # --- relays (R4/R19: no starter; R23/R14: engine kill) --------------------------------------
    relays = _section(cfg, "relays", "relays", problems)
    _unknown(relays, "relays", {"blade_pto", "engine_kill"}, problems)
    blade = _relay(relays, "blade_pto", set(), problems)
    # engine_kill (R23/R14): energise to run, so a dropped pin stops the engine. Optional
    # until the owner confirms the harness; a null pin never opens a GPIO.
    kill = _relay(relays, "engine_kill", set(), problems)
    if kill.gpio is not None and kill.gpio == blade.gpio:
        problems.append(
            f"relays: engine_kill and blade_pto must use different GPIO pins, both are {kill.gpio}"
        )

    # --- interlocks -------------------------------------------------------------------------
    il = _section(cfg, "interlocks", "interlocks", problems)
    il_keys = {
        "require_engine_running_for_blade",
        "disengage_blade_in_reverse",
        "stop_on_peer_loss",
    }
    _unknown(il, "interlocks", il_keys, problems)
    engine_for_blade = _bool(il, "interlocks", "require_engine_running_for_blade", True, problems)
    reverse_drop = _bool(il, "interlocks", "disengage_blade_in_reverse", True, problems)
    peer_loss = _bool(il, "interlocks", "stop_on_peer_loss", True, problems)

    # --- stop writes ------------------------------------------------------------------------
    safing_s = _number(cfg, "tractor", "safing_write_timeout_s", 0.5, 0.01, 10.0, problems)
    retry_every_s = _number(cfg, "tractor", "stop_retry_interval_s", 1.0, 0.05, 60.0, problems)
    retry_max_s = _number(cfg, "tractor", "stop_retry_max_s", 120.0, 0.0, 3600.0, problems)
    park_drain_s = _number(cfg, "tractor", "park_drain_s", 2.0, 0.0, 30.0, problems)

    # --- command deadman --------------------------------------------------------------------
    dm = _section(cfg, "command_deadman", "command_deadman", problems)
    _unknown(dm, "command_deadman", {"default_hold_ms", "max_hold_ms"}, problems)
    bounds = (MIN_HOLD_MS, MAX_CONFIGURABLE_HOLD_MS)
    default_ms = _number(
        dm, "command_deadman", "default_hold_ms", DEFAULT_COMMAND_HOLD_MS, *bounds, problems
    )
    max_ms = _number(
        dm, "command_deadman", "max_hold_ms", DEFAULT_MAX_COMMAND_HOLD_MS, *bounds, problems
    )
    if max_ms < default_ms:
        problems.append(
            f"command_deadman: max_hold_ms ({max_ms:g}) must not be below "
            f"default_hold_ms ({default_ms:g})"
        )

    # --- actuation self-check ---------------------------------------------------------------
    sup = _section(cfg, "actuation_supervision", "actuation_supervision", problems)
    _unknown(sup, "actuation_supervision", {"interval_ms"}, problems)
    interval_ms = _number(
        sup, "actuation_supervision", "interval_ms", 200.0, 20.0, 5000.0, problems
    )

    if problems:
        raise TractorConfigError(problems)
    return TractorSettings(
        enabled=enabled,
        pca9685=pca_out,
        left_lever=left,
        throttle=throttle,
        right_lever=right,
        blade_pto=blade,
        engine_kill=kill,
        require_engine_running_for_blade=engine_for_blade,
        disengage_blade_in_reverse=reverse_drop,
        stop_on_peer_loss=peer_loss,
        safing_write_timeout_s=safing_s,
        stop_retry_interval_s=retry_every_s,
        stop_retry_max_s=retry_max_s,
        park_drain_s=park_drain_s,
        default_hold_s=default_ms / 1000.0,
        max_hold_s=max_ms / 1000.0,
        supervise_interval_s=interval_ms / 1000.0,
    )


def _read_yaml(path: str) -> Any:
    """The parsed file, or None when there is no such file."""
    import yaml

    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return None
    except Exception as exc:
        raise TractorConfigError([f"{path} cannot be read: {exc}"]) from exc


def apply_calibration(cfg: Any, calibration: Any) -> dict[str, Any]:
    """``cfg`` (a parsed ``tractor.yaml``) with the measured pulses laid over its actuators.

    A calibration can only narrow the travel ``tractor.yaml`` allows. It is refused, with every
    problem listed, when it names anything else (``enabled``, a pin, a channel), lacks a key of
    an actuator it holds, or leaves ``us_min``..``us_max`` of ``tractor.yaml``.
    """
    base = validate_tractor_config(cfg)
    where = f"{CALIBRATION_FILE}: "
    if not isinstance(calibration, Mapping):
        raise TractorConfigError([f"{where}must be a mapping, got {_describe(calibration)}"])
    problems: list[str] = []
    _unknown(calibration, f"{where}(top level)", {"actuators"}, problems)
    entries = calibration.get("actuators")
    if not isinstance(entries, Mapping):
        raise TractorConfigError(
            [*problems, f"{where}actuators must be a mapping, got {_describe(entries)}"]
        )
    _unknown(entries, f"{where}actuators", set(SERVO_NAMES), problems)
    actuators = dict(cfg.get("actuators") or {}) if cfg else {}
    for name in SERVO_NAMES:
        if name not in entries:
            continue
        entry, path = entries[name], f"{where}actuators.{name}"
        if not isinstance(entry, Mapping):
            problems.append(f"{path} must be a mapping, got {_describe(entry)}")
            continue
        limits: ServoSettings = getattr(base, name)
        keys = LEVER_CALIBRATION_KEYS if limits.bidirectional else THROTTLE_CALIBRATION_KEYS
        _unknown(entry, path, set(keys), problems)
        problems += [f"{path}.{key} is missing" for key in sorted(keys) if entry.get(key) is None]
        lo, hi = sorted((limits.us_min, limits.us_max))
        for key in ("us_min", "us_max"):
            us = entry.get(key)
            if type(us) is int and not lo <= us <= hi:
                problems.append(f"{path}.{key} is {us}: {CONFIG_FILE} allows {lo}..{hi}")
        actuators[name] = {**(actuators.get(name) or {}), **entry}
        _servo(actuators, name, limits.channel, limits.bidirectional, problems, where)
    if problems:
        raise TractorConfigError(problems)
    return {**(cfg or {}), "actuators": actuators}


def load_tractor_config(config_dir: str | None = None, *, calibrated: bool = True) -> Any:
    """``tractor.yaml`` with the calibration over it, parsed; {} when there is no ``tractor.yaml``
    (the defaults: disabled).

    ``config_dir`` defaults to ``LAWNBERRY_CONFIG_DIR``, then ``config``. ``calibrated=False``
    leaves the calibration out: the travel ``tractor.yaml`` allows. A file that is there but
    cannot be used raises :class:`TractorConfigError`; it is never skipped.
    """
    config_dir = config_dir or os.getenv("LAWNBERRY_CONFIG_DIR") or "config"
    cfg = _read_yaml(os.path.join(config_dir, CONFIG_FILE))
    calibration = _read_yaml(os.path.join(config_dir, CALIBRATION_FILE)) if calibrated else None
    if calibration is None:
        return {} if cfg is None else cfg
    return apply_calibration(cfg, calibration)


__all__ = [
    "CALIBRATE_COMMAND",
    "CALIBRATION_FILE",
    "CONFIG_FILE",
    "DEFAULT_COMMAND_HOLD_MS",
    "DEFAULT_MAX_COMMAND_HOLD_MS",
    "MAX_CONFIGURABLE_HOLD_MS",
    "RelaySettings",
    "SERVO_NAMES",
    "ServoSettings",
    "TractorConfigError",
    "TractorSettings",
    "apply_calibration",
    "load_tractor_config",
    "uncalibrated_message",
    "validate_tractor_config",
]
