"""Start and stop the Thor link inside the backend (W7). Default OFF; fails closed.

``config/thor_link.yaml`` (``LAWNBERRY_CONFIG_DIR`` overrides the directory) holds the flag
and every setting; a missing file means *disabled*. ``thor_link.local.yaml`` beside it (not in
git, a deploy keeps it) is laid over it, key by key: the addresses, the fence and the camera
geometry of this property and this mower. A file of the two that cannot be read or does not
validate keeps the link off. ``start_thor_link`` builds, in order:

1. the settings (unknown keys are errors: a typo in a safety setting must not be ignored);
2. the preconditions: ``tractor.enabled``, the tractor safety monitor running (tilt cutoff
   and watchdog heartbeat), a usable ``THOR_LINK_KEY`` (outside ``SIM_MODE`` there is no
   fallback to the public sim key), and, outside ``SIM_MODE``, a geofence;
3. ``ThorPlanFollower`` (the only consumer of the plan, driving each leg through
   ``NavigationService.drive_caller_leg``: the mission leg loop with every gate on) and
   ``ThorLinkService`` (authenticated UDP link, safe hold), cross-wired: the follower builds
   the uplink, the link supplies ``current_plan()``.

Anything missing raises ``ThorLinkStartError`` and the caller keeps the mower on local
control only. The link never starts half-configured and never runs unauthenticated.
``start_thor_link_for_app`` / ``stop_thor_link_for_app`` are the two lifespan hooks
``main.py`` calls (after the tractor safety and the obstacle monitor; before the park); with
the flag off the first reads the file, logs one line and does nothing else.

The link key never goes in the file, and nothing the file holds goes into an error. A setting
whose name looks like secret material (``key``, ``psk``, ``password``, ``token``...) is refused
by name, and every error is built from where a value was rejected and why, never from the value:
pydantic prints rejected inputs (and, for unknown keys, a prefix and suffix of them) and
PyYAML prints the offending source lines, both of which would put a pasted key into the journal
at CRITICAL (``start_thor_link_for_app`` logs the exception, ``app.state.thor_link_error``
keeps it).
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ..core.config_loader import deep_merge
from ..core.simulation import is_simulation_mode
from ..core.site import site
from ..models.geofence import Geofence, LatLng
from ..models.thor_link import MAX_UPLINK_HZ, UPLINK_HZ, DetectorStatus, LinkKeyError, Uplink
from ..nav.fence_limits import FenceLimits
from ..nav.geofence_validator import GeofenceShape, build_shape
from ..nav.zone_coverage import load_zone_rings
from .hailo_detections import DETECTOR_MAX_AGE_S, CameraGeometry, DetectionFeed
from .thor_link_service import (
    KEY_SECRET_NAME,
    ThorLinkService,
    parse_allowed_sources,
    resolve_link_key,
)
from .thor_plan_follower import (
    FollowerConfig,
    GnssProvider,
    ThorPlanFollower,
    gnss_from_sensor_manager,
)
from .thor_stereo_service import get_thor_stereo_service

if TYPE_CHECKING:
    from .navigation_service import NavigationService
    from .tractor_service import TractorControlService

logger = logging.getLogger(__name__)

CONFIG_FILE = "thor_link.yaml"
#: This property's and this mower's settings, over the tracked file.
LOCAL_FILE = "thor_link.local.yaml"


class ThorLinkStartError(RuntimeError):
    """The Thor link was asked for but cannot be started safely: it stays OFF."""


class ThorLinkConfigError(ThorLinkStartError):
    """``thor_link.yaml`` exists but cannot be read or does not validate."""


# Words that make a setting name read as secret material, matched in the lowercased name with
# everything but letters and digits removed (``THOR-link-Key`` -> ``thorlinkkey``). No real setting
# contains one (a test holds that), so this can only refuse a name the file has no use for.
_SECRET_NAME_WORDS = ("key", "secret", "psk", "password", "passwd", "passphrase", "token", "hmac")
# A setting name worth echoing back: at most 24 characters (the longest real one has 18), made of
# what names are made of. Anything else in the name position (a pasted key, a passphrase) is text
# the file should not have had there, and is not repeated.
_SHOWN_NAME = re.compile(r"[A-Za-z0-9_.\-\[\]']{1,24}")
_NAME_HIDDEN = "<name not shown>"


def _looks_like_secret_name(name: object) -> bool:
    if not isinstance(name, str):
        return False
    squashed = re.sub(r"[^a-z0-9]", "", name.lower())
    return squashed == "pass" or any(word in squashed for word in _SECRET_NAME_WORDS)


def _shown(name: object) -> str:
    """``name`` as it may appear in a message: a short setting-like name, else a placeholder."""
    if isinstance(name, str) and _SHOWN_NAME.fullmatch(name):
        return name
    return _NAME_HIDDEN


def _refuse_secret_names(data: Any) -> Any:
    """Raise ``ValueError`` naming (only) the settings in ``data`` that look like secret material.

    Whatever the setting holds is not looked at, let alone repeated: the name is the mistake.
    """
    if isinstance(data, dict):
        flagged = sorted({_shown(name) for name in data if _looks_like_secret_name(name)})
        if flagged:
            many = len(flagged) > 1
            raise ValueError(
                f"{'settings' if many else 'setting'} {', '.join(repr(n) for n in flagged)} "
                f"{'look' if many else 'looks'} like secret material: the link key belongs in "
                f"{KEY_SECRET_NAME} (environment) or config/secrets.json, never in this file"
            )
    return data


def _where(loc: tuple[Any, ...]) -> str:
    """A pydantic error location (``geofence.boundary[0]``) with every name vetted by ``_shown``."""
    out = ""
    for item in loc:
        if isinstance(item, int) and not isinstance(item, bool):
            out += f"[{item}]" if 0 <= item < 1000 else "[?]"
        else:
            out += f"{'.' if out else ''}{_shown(item)}"
    return out


def describe_validation_error(exc: ValidationError) -> str:
    """What a ``ValidationError`` says, as ``where: why`` pairs and with no input in it.

    Only the location and pydantic's own message are used: not ``input``, not ``url`` and not
    ``ctx`` (which can carry the exception a validator raised, and so a value it formatted).
    """
    problems = []
    for error in exc.errors(include_input=False, include_url=False, include_context=False):
        where = _where(error["loc"])
        why = error["msg"].removeprefix("Value error, ")
        problems.append(f"{where}: {why}" if where else why)
    return "; ".join(problems)


def _yaml_problem(exc: yaml.YAMLError) -> str:
    """Where PyYAML gave up, and nothing it quotes: its message holds the offending source line."""
    mark = getattr(exc, "problem_mark", None)
    where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark is not None else ""
    return f"not valid YAML{where}"


def _ipv4(value: str, what: str) -> str:
    try:
        ipaddress.IPv4Address(value)
        valid = True
    except ValueError:
        valid = False
    if not valid:  # raised outside the ``except``, without the value: nothing chains to it
        raise ValueError(f"{what} is not an IPv4 address literal")
    return value


class FenceSettings(BaseModel):
    """The mowing boundary the Pi enforces on every plan, in ``[lat, lon]`` vertex lists."""

    # ``hide_input_in_errors``: even a bare ``FenceSettings(...)`` must not print what it rejected.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    boundary: list[tuple[float, float]] = Field(min_length=3)
    no_go: list[list[tuple[float, float]]] = Field(default_factory=list)
    # Pulled in from the boundary for every check. None: what the navigation itself keeps
    # standing still, the machine's reach from its antenna plus the clearance
    # (``nav/fence_limits.py``). A number only widens that: a smaller one is raised to it.
    margin_m: float | None = Field(None, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _no_secret_material(cls, data: Any) -> Any:
        return _refuse_secret_names(data)

    @field_validator("no_go")
    @classmethod
    def _zones_are_polygons(cls, zones: list[list[tuple[float, float]]]):
        if any(len(zone) < 3 for zone in zones):
            raise ValueError("every no_go zone needs at least 3 vertices")
        return zones


class DetectionSettings(BaseModel):
    """Obstacle detections on the uplink: the camera service's Hailo detector, on the ground.

    A box becomes a bearing and a range only through the camera's geometry, measured on the
    mower (``hailo_detections.CameraGeometry``): the fields of view of the frames the detector
    sees, the lens height, the tilt below the horizontal, the direction it looks and where it
    sits relative to the GNSS antenna. Every value without a default is null until measured,
    and while one is null no detection goes up (the link status says so, and the uplink says
    the detector is ``off``). ``min_conf`` is the confidence limit of a class the detector's
    sidecar gives no limit of its own; ``max_age_s`` is how old a processed frame may be while
    the detector still counts as ``live``. Advisory: the Thor plans around detections; nothing
    local stops on them.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    hfov_deg: float | None = Field(None, gt=0, lt=180, allow_inf_nan=False)
    vfov_deg: float | None = Field(None, gt=0, lt=180, allow_inf_nan=False)
    height_m: float | None = Field(None, gt=0, le=5, allow_inf_nan=False)
    pitch_down_deg: float | None = Field(None, ge=0, lt=90, allow_inf_nan=False)
    yaw_deg: float = Field(0.0, ge=-180, le=180, allow_inf_nan=False)
    forward_offset_m: float = Field(0.0, ge=-5, le=5, allow_inf_nan=False)
    right_offset_m: float = Field(0.0, ge=-5, le=5, allow_inf_nan=False)
    max_range_m: float = Field(20.0, gt=0, le=200, allow_inf_nan=False)
    min_conf: float = Field(0.4, ge=0, le=1, allow_inf_nan=False)
    max_age_s: float = Field(DETECTOR_MAX_AGE_S, gt=0, le=5, allow_inf_nan=False)
    poll_hz: float = Field(5.0, gt=0, le=20, allow_inf_nan=False)

    def unmeasured(self) -> list[str]:
        """The camera geometry values still null."""
        names = ("hfov_deg", "vfov_deg", "height_m", "pitch_down_deg")
        return [name for name in names if getattr(self, name) is None]

    def geometry(self) -> CameraGeometry | None:
        """The measured geometry; None while a value is null."""
        if self.unmeasured():
            return None
        return CameraGeometry(
            hfov_deg=self.hfov_deg,
            vfov_deg=self.vfov_deg,
            height_m=self.height_m,
            pitch_down_deg=self.pitch_down_deg,
            yaw_deg=self.yaw_deg,
            forward_offset_m=self.forward_offset_m,
            right_offset_m=self.right_offset_m,
            max_range_m=self.max_range_m,
        )


def detections_off_reason(settings: DetectionSettings) -> str | None:
    """Why no detection goes up the uplink, or None when they do."""
    unmeasured = settings.unmeasured()
    if not unmeasured:
        return None
    return f"camera geometry not measured ({', '.join(unmeasured)} null in {CONFIG_FILE})"


class ThorLinkSettings(BaseModel):
    """Everything configurable about the link; the defaults are OFF and closed."""

    # ``hide_input_in_errors``: even a bare ``ThorLinkSettings(...)`` must not print what it
    # rejected (a link key pasted into the wrong setting).
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    enabled: bool = False
    # Where uplinks go (IPv4 literal: a hostname lookup must never block the link loop).
    thor_host: str | None = None
    thor_port: int = Field(47101, ge=1, le=65535)
    # Where the Pi listens. Loopback by default so a forgotten setting is closed, not open:
    # set it to the Pi's HaLow address (audit RS-2).
    bind_host: str = "127.0.0.1"
    bind_port: int = Field(47101, ge=0, le=65535)
    # Source addresses a datagram must come from. Unset: the Thor's address only;
    # "any" switches the allowlist off (HMAC is then the only control). Entries are parsed
    # strictly (``parse_allowed_sources``): host bits, /0 and anything wider than one LAN
    # (IPv4 shorter than /16) are errors, the last unless ``allow_wide_sources`` says it is meant.
    allowed_sources: list[str] | Literal["any"] | None = None
    allow_wide_sources: bool = False
    # Timings are finite and positive: an infinite timeout would mean "never time out".
    timeout_s: float = Field(0.5, gt=0, allow_inf_nan=False)
    plan_max_age_s: float = Field(1.0, gt=0, allow_inf_nan=False)
    uplink_hz: float = Field(UPLINK_HZ, gt=0, le=MAX_UPLINK_HZ)
    neutral_timeout_s: float = Field(1.0, gt=0, allow_inf_nan=False)
    # The Thor can only ask for the blade; the Pi grants it only if this is true.
    allow_blade: bool = False
    # UNVALIDATED: equals the mission default (share of NavigationService.max_speed).
    speed_percent: int = Field(50, ge=1, le=100)
    require_fix: list[Literal["gps", "dgps", "rtk_float", "rtk_fixed"]] = Field(
        default_factory=lambda: ["rtk_fixed"], min_length=1
    )
    max_position_age_s: float = Field(1.0, gt=0, allow_inf_nan=False)
    geofence: FenceSettings | None = None
    detections: DetectionSettings = Field(default_factory=DetectionSettings)

    @model_validator(mode="before")
    @classmethod
    def _no_secret_material(cls, data: Any) -> Any:
        return _refuse_secret_names(data)

    @field_validator("thor_host", "bind_host")
    @classmethod
    def _addresses(cls, value: str | None, info: Any):
        return value if value is None else _ipv4(value, info.field_name)

    @model_validator(mode="after")
    def _sources_say_what_they_mean(self) -> ThorLinkSettings:
        # The same strict parser the link uses: host bits, /0 and too-wide networks are errors
        # here, at config time, not a silently widened allowlist.
        if isinstance(self.allowed_sources, list):
            parse_allowed_sources(self.allowed_sources, allow_wide=self.allow_wide_sources)
        return self

    @model_validator(mode="after")
    def _enabled_needs_a_thor(self) -> ThorLinkSettings:
        if self.enabled and self.thor_host is None:
            raise ValueError("thor_host is required when enabled is true")
        return self

    def sources(self) -> list[str] | None:
        """The allowlist handed to the link: the Thor's address unless overridden."""
        if self.allowed_sources == "any" or self.thor_host is None:
            return None
        if self.allowed_sources is None:
            return [self.thor_host]
        return list(self.allowed_sources)


def _read_document(path: Path) -> dict[Any, Any] | None:
    """The mapping in ``path``; None when there is no such file. Raises ``ThorLinkConfigError``,
    quoting nothing the file holds."""
    why: str
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return None
    except yaml.YAMLError as exc:
        why = _yaml_problem(exc)
    except UnicodeDecodeError:
        why = "not valid UTF-8 text"
    except OSError as exc:
        why = f"cannot be read ({exc.strerror or type(exc).__name__})"
    else:
        if isinstance(raw, dict):
            return raw
        raise ThorLinkConfigError(f"invalid {path}: it must hold a mapping")
    raise ThorLinkConfigError(f"cannot read {path}: {why}")


def thor_link_document(config_dir: str | os.PathLike[str] | None = None) -> dict[Any, Any]:
    """``thor_link.yaml`` with ``thor_link.local.yaml`` over it; {} when neither is there."""
    base = Path(config_dir or os.getenv("LAWNBERRY_CONFIG_DIR", "config"))
    tracked = _read_document(base / CONFIG_FILE) or {}
    local = _read_document(base / LOCAL_FILE)
    return tracked if local is None else deep_merge(tracked, local)


def load_thor_link_settings(config_dir: str | os.PathLike[str] | None = None) -> ThorLinkSettings:
    """The link's settings (``thor_link_document``); no file means the defaults (disabled).

    Every error says where the files are wrong and why, and quotes nothing they contain: see
    the module docstring. The errors are raised outside the ``except`` blocks, so no exception
    that holds the offending text (a pydantic ``ValidationError``, a PyYAML scanner error) is
    chained to them, for a traceback or an error reporter to print.
    """
    document = thor_link_document(config_dir)
    try:
        return ThorLinkSettings.model_validate(document)
    except ValidationError as exc:
        problems = describe_validation_error(exc)
    base = Path(config_dir or os.getenv("LAWNBERRY_CONFIG_DIR", "config"))
    files = str(base / CONFIG_FILE)
    if (base / LOCAL_FILE).exists():
        files = f"{files} with {base / LOCAL_FILE}"
    raise ThorLinkConfigError(f"invalid {files}: {problems}")


def build_fence(fence: FenceSettings) -> GeofenceShape:
    """The enforced fence: boundary pulled in by the margin, no-go zones excluded."""
    own = FenceLimits.load().margin_m
    margin = own if fence.margin_m is None else max(fence.margin_m, own)
    if fence.margin_m is not None and fence.margin_m < own:
        logger.warning(
            "%s link: geofence.margin_m %.2f is less than the mower's reach and clearance; "
            "%.2f m is used",
            site().gpu_host_name,
            fence.margin_m,
            own,
        )
    try:
        boundary = [LatLng(latitude=lat, longitude=lon) for lat, lon in fence.boundary]
        zones = [[LatLng(latitude=lat, longitude=lon) for lat, lon in z] for z in fence.no_go]
        fence_geofence = Geofence(geofence_id="thor_link", boundary=boundary)
        return build_shape(fence_geofence, no_go=zones, inset_m=margin)
    except Exception as exc:
        raise ThorLinkStartError(f"geofence is not usable: {exc}") from exc


@dataclass
class ThorLinkRuntime:
    """The running link and its consumer."""

    link: ThorLinkService
    follower: ThorPlanFollower
    settings: ThorLinkSettings
    detections: DetectionFeed | None = None  # None: no detections on the uplink

    def status(self) -> dict[str, Any]:
        link = self.link
        return {
            "session_id": link.session_id,
            "safe_hold": link.safe_hold,
            "hold_reason": link.hold_reason.value if link.hold_reason else None,
            "hold_fault": link.hold_fault,
            "hold_error": link.hold_error,
            "rejected": link.rejected,
            "rejects": dict(link.rejects),
            "verifications": link.verifications,
            "bytes_sent": link.bytes_sent,
            "bytes_received": link.bytes_received,
            "uplink_errors": link.uplink_errors,
            "builder_errors": link.builder_errors,
            "uplinks_degraded": link.uplinks_degraded,
            "detections_dropped": link.detections_dropped,
            "follower": self.follower.status(),
            "detections": (
                self.detections.status()
                if self.detections is not None
                else {"reason": detections_off_reason(self.settings.detections)}
            ),
        }


def _with_detector_state(
    build: Callable[[], Uplink], feed: DetectionFeed | None
) -> Callable[[], Uplink]:
    """``build``'s uplink plus the detector's state: without it "nothing detected" and "nothing
    was looking" are the same message. No feed (no camera geometry) is a detector that is
    ``off``."""

    def compose() -> Uplink:
        message = build()
        detector = DetectorStatus(state="off") if feed is None else feed.detector()
        return message.model_copy(update={"detector": detector})

    return compose


async def start_thor_link(
    tractor: TractorControlService,
    *,
    safety_monitor_running: bool,
    gnss: GnssProvider,
    nav: NavigationService | None = None,
    settings: ThorLinkSettings | None = None,
) -> ThorLinkRuntime | None:
    """Start the link and its follower if, and only if, it is enabled and safe to.

    Returns None when the config says disabled. Raises ``ThorLinkStartError`` when it is
    enabled but a precondition fails or the socket cannot be bound: log it loudly and carry
    on without the link, never with a weaker one.
    """
    cfg = settings if settings is not None else load_thor_link_settings()
    gpu = site().gpu_host_name
    if not cfg.enabled:
        logger.info("%s link is off (%s: enabled is false)", gpu, CONFIG_FILE)
        return None
    if not tractor.enabled:
        raise ThorLinkStartError(
            f"tractor.enabled is false: the {gpu} link drives the tractor platform only"
        )
    if not safety_monitor_running:
        raise ThorLinkStartError(
            "the tractor safety monitor (tilt cutoff, watchdog heartbeat) is not running"
        )
    try:
        key = resolve_link_key()
    except LinkKeyError as exc:
        raise ThorLinkStartError(str(exc)) from exc
    simulated = is_simulation_mode()
    if cfg.geofence is None and not simulated:
        raise ThorLinkStartError(
            "no geofence configured: outside SIM_MODE a plan is never accepted unbounded"
        )
    fence = build_fence(cfg.geofence) if cfg.geofence is not None else None
    if cfg.bind_host == "0.0.0.0" and not simulated:
        logger.warning("%s link binds 0.0.0.0: prefer the Pi's HaLow address (bind_host)", gpu)
    if cfg.allowed_sources == "any":
        logger.warning(
            "%s link source allowlist is off: only the HMAC authenticates datagrams", gpu
        )

    if nav is None:
        from .navigation_service import NavigationService

        nav = NavigationService.get_instance()
    det = cfg.detections
    geometry = det.geometry()
    feed = None
    if geometry is not None:
        feed = DetectionFeed(
            geometry,
            min_conf=det.min_conf,
            max_age_s=det.max_age_s,
            period_s=1.0 / det.poll_hz,
            # The Thor's own stereo depth, when it is running: a box's range then comes from
            # measured depth rather than from the flat-ground assumption.
            depth_source=get_thor_stereo_service(),
        )
    else:
        logger.info("%s link: no detections on the uplink: %s", gpu, detections_off_reason(det))
    follower = ThorPlanFollower(
        nav,
        tractor,
        gnss,
        FollowerConfig(
            allow_blade=cfg.allow_blade,
            speed_percent=cfg.speed_percent,
            require_fix=tuple(cfg.require_fix),
            max_position_age_s=cfg.max_position_age_s,
            neutral_timeout_s=cfg.neutral_timeout_s,
        ),
        fence,
        detections=feed.uplink_detections if feed is not None else None,
    )
    try:
        link = ThorLinkService(
            tractor,
            (str(cfg.thor_host), cfg.thor_port),
            bind_addr=(cfg.bind_host, cfg.bind_port),
            timeout_s=cfg.timeout_s,
            uplink_hz=cfg.uplink_hz,
            build_uplink=_with_detector_state(follower.build_uplink, feed),
            key=key,
            plan_max_age_s=cfg.plan_max_age_s,
            neutral_timeout_s=cfg.neutral_timeout_s,
            allowed_sources=cfg.sources(),
            allow_wide_sources=cfg.allow_wide_sources,
            geofence=fence,
        )
    except ValueError as exc:  # includes LinkKeyError
        raise ThorLinkStartError(f"{gpu} link refused its configuration: {exc}") from exc
    follower.bind(link)
    try:
        await link.start()
    except OSError as exc:
        raise ThorLinkStartError(
            f"cannot bind the {gpu} link to {cfg.bind_host}:{cfg.bind_port}: {exc}"
        ) from exc
    try:
        await follower.start()
        if feed is not None:
            await feed.start()
    except BaseException:
        await link.stop()
        raise
    logger.info(
        "%s link on: blade %s, speed %d%%, fix %s, fence %s",
        gpu,
        "allowed" if cfg.allow_blade else "forbidden",
        cfg.speed_percent,
        "/".join(cfg.require_fix),
        "on" if fence is not None else "off",
    )
    return ThorLinkRuntime(link=link, follower=follower, settings=cfg, detections=feed)


async def stop_thor_link(runtime: ThorLinkRuntime | None) -> None:
    """Stop following, then close the link. Never raises: it runs inside shutdown."""
    if runtime is None:
        return
    stops = [("follower", runtime.follower.stop), ("link", runtime.link.stop)]
    if runtime.detections is not None:
        stops.append(("detection feed", runtime.detections.stop))
    for name, stop in stops:
        try:
            await stop()
        except Exception:
            logger.exception("%s link: stopping the %s failed", site().gpu_host_name, name)


_SAME_VERTEX_DEG = 1e-7  # about 1 cm


def _near(p: tuple[float, float], q: tuple[float, float]) -> bool:
    return abs(p[0] - q[0]) <= _SAME_VERTEX_DEG and abs(p[1] - q[1]) <= _SAME_VERTEX_DEG


def _open_ring(ring: Any) -> list[tuple[float, float]]:
    points = [(float(a), float(b)) for a, b in ring]
    if len(points) > 1 and _near(points[0], points[-1]):
        points.pop()  # a closed ring repeats its first vertex
    return points


def _same_ring(a: Any, b: Any) -> bool:
    """The same polygon: the same vertices in the same cyclic order, from any start, either way."""
    a, b = _open_ring(a), _open_ring(b)
    if not a or len(a) != len(b):
        return False
    for ring in (b, b[::-1]):
        for shift in range(len(ring)):
            if all(_near(p, ring[(i + shift) % len(ring)]) for i, p in enumerate(a)):
                return True
    return False


def _same_rings(a: Any, b: Any) -> bool:
    """The same set of polygons, in any order."""
    rest = list(b)
    if len(a) != len(rest):
        return False
    for ring in a:
        match = next((i for i, other in enumerate(rest) if _same_ring(ring, other)), None)
        if match is None:
            return False
        rest.pop(match)
    return True


def compare_fence_with_saved_map(
    fence: FenceSettings | None, data_dir: str | None = None
) -> dict[str, Any]:
    """Whether the link's geofence (plan acceptance) is the saved map's mowing area.

    A Thor plan passes two fences: the link's ``geofence`` (every waypoint) and the saved map
    (every leg, through the navigation gates). Nothing makes them the same; this says whether
    they are: one boundary and the no-go zones equal to the map's boundary and exclusion zones,
    vertex for vertex within about 1 cm, from any starting vertex and in either direction.
    """
    if fence is None:
        return {"equal": None, "reason": "the link has no geofence"}
    try:
        boundaries, exclusions = load_zone_rings(data_dir)
    except (OSError, ValueError) as exc:
        return {"equal": None, "reason": f"the saved map cannot be read: {exc}"}
    if not boundaries:
        return {"equal": None, "reason": "no saved boundary"}
    if len(boundaries) != 1 or not _same_ring(fence.boundary, boundaries[0]):
        return {"equal": False, "reason": "the link's boundary is not the saved boundary"}
    if not _same_rings(fence.no_go, exclusions):
        return {
            "equal": False,
            "reason": "the link's no-go zones are not the saved exclusion zones",
        }
    return {"equal": True, "reason": None}


def tractor_safety_running(safety: Any) -> bool:
    """True when the tractor's watchdog and its tilt monitor are both running.

    ``safety`` is the lifespan's ``TractorSafety``: an object that exists but did not start (or
    a monitor whose task has ended) is not a running monitor (audit SAF-12).
    """
    watchdog = getattr(safety, "watchdog", None)
    monitor = getattr(safety, "monitor", None)
    return bool(
        watchdog is not None
        and getattr(watchdog, "running", False)
        and getattr(monitor, "running", False)
    )


async def start_thor_link_for_app(app: Any) -> None:
    """The lifespan hook: start the link if ``thor_link.yaml`` enables it. Never raises.

    Sets ``app.state.thor_link`` (the runtime, or None) and ``app.state.thor_link_error`` (why
    an enabled link did not start, or None). A refusal (``ThorLinkStartError``) is one CRITICAL
    line; anything else is a bug and keeps its traceback.
    """
    app.state.thor_link = None
    app.state.thor_link_error = None
    try:
        from .tractor_service import get_tractor_service

        app.state.thor_link = await start_thor_link(
            get_tractor_service(),
            safety_monitor_running=tractor_safety_running(
                getattr(app.state, "tractor_safety", None)
            ),
            gnss=lambda: gnss_from_sensor_manager(getattr(app.state, "sensor_manager", None)),
        )
    except Exception as exc:
        app.state.thor_link_error = str(exc)
        logger.critical(
            "%s link NOT started, the mower stays on local control only: %s",
            site().gpu_host_name,
            exc,
            exc_info=not isinstance(exc, ThorLinkStartError),
        )


async def stop_thor_link_for_app(app: Any) -> None:
    """The lifespan hook: stop the follower, then the link. Never raises; runs before the park."""
    runtime = getattr(app.state, "thor_link", None)
    app.state.thor_link = None
    await stop_thor_link(runtime)


__all__ = [
    "CONFIG_FILE",
    "LOCAL_FILE",
    "FenceSettings",
    "ThorLinkConfigError",
    "ThorLinkRuntime",
    "ThorLinkSettings",
    "ThorLinkStartError",
    "build_fence",
    "load_thor_link_settings",
    "thor_link_document",
    "start_thor_link",
    "start_thor_link_for_app",
    "stop_thor_link",
    "stop_thor_link_for_app",
    "tractor_safety_running",
]
