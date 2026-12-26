"""Start and stop the Thor stereo layer from the lifespan (``config/stereo.yaml``).

Three things are read here and nowhere else: the file's ``result`` block (who may post, how big a
body, how old a frame may be), ``guard`` (whether the navigation-level vision guard speaks at
all) and ``mount`` (the camera on the mower, which the guard compares with the Thor's numbers and
measures the distance from). The rest of ``config/stereo.yaml`` belongs to the Thor
(``thor/stereo_sense``), which reads its own copy.

The mount is measured on each mower, so ``stereo.local.yaml`` beside the file (not in git, a deploy
keeps it) may hold a ``mount`` block laid over the tracked one, key by key. A local file that cannot
be read or holds anything else is logged and ignored: the tracked file then applies alone.

No key, no results: ``LAWNBERRY_CONTROLLER_LINK_KEY`` is the same shared secret the controller
link and the Alta NPU use, because the relay signs with it. A missing or malformed key installs
a service that refuses every result (503) rather than one that accepts unauthenticated bytes;
the vision guard then fails open and the ToF chain stays authoritative.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core.secrets_manager import SecretsManager
from ..core.site import site
from .thor_stereo_service import (
    DEFAULT_MAX_AGE_MS,
    ThorStereoService,
    set_thor_stereo_service,
)

logger = logging.getLogger(__name__)

CONFIG_FILE = "stereo.yaml"
#: This mower's measured mount, over the tracked file (``scripts/stereo_geometry.py`` writes it).
LOCAL_FILE = "stereo.local.yaml"
KEY_ENV = "LAWNBERRY_CONTROLLER_LINK_KEY"
CONFIG_DIR_ENV = "LAWNBERRY_CONFIG_DIR"


class StereoMountConfig(BaseModel):
    """The camera on the mower (``mount`` in ``config/stereo.yaml``), as the Pi holds it.

    None is a number this Pi does not hold; the guard then gives no verdict. The Thor echoes the
    numbers it used with every result, and they must be these.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    height_m: float | None = Field(None, ge=0.01, le=5.0)
    pitch_down_deg: float | None = Field(None, ge=-89.0, le=89.0)
    yaw_deg: float | None = Field(None, ge=-180.0, le=180.0)
    forward_offset_m: float | None = Field(None, ge=-5.0, le=5.0)
    right_offset_m: float | None = Field(None, ge=-5.0, le=5.0)
    front_edge_m: float | None = Field(
        None,
        ge=0.1,
        le=5.0,
        description="The mower's foremost point ahead of the left lens; null until measured",
    )


class StereoGuardConfig(BaseModel):
    """The navigation-level vision guard's policy (``guard`` in ``config/stereo.yaml``)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(True, description="False: no vision verdict at all")
    max_age_s: float = Field(0.5, gt=0, le=10.0, description="A newer result is required to act")
    #: A cluster's cell fill, not a confidence: the Thor has already admitted it through
    #: ``obstacles.min_cells``. The default admits every admitted cluster; raise it only to
    #: ignore sparse clusters on purpose.
    min_score: float = Field(
        0.0, ge=0.0, le=1.0, description="Clusters below this fill are ignored"
    )
    apply_to_manual: bool = Field(
        False, description="Also limit operator/teleop commands (default: autonomy only)"
    )
    #: Filled from the file's ``mount`` block, never written in ``guard``.
    mount: StereoMountConfig = Field(default_factory=StereoMountConfig)


class StereoResultConfig(BaseModel):
    """Who may post a result, and how large or old one may be (``result`` in the file)."""

    model_config = ConfigDict(extra="forbid")

    peer: str = Field("10.73.56.2", min_length=1, description="The Alta's address on the cable")
    max_body_bytes: int = Field(65536, ge=1024, le=1_048_576)
    max_age_ms: int = Field(DEFAULT_MAX_AGE_MS, ge=100, le=60_000)


class StereoConfig(BaseModel):
    """What the Pi reads of ``config/stereo.yaml``; the ``mount`` block is ``guard.mount``."""

    model_config = ConfigDict(extra="ignore")

    guard: StereoGuardConfig = Field(default_factory=StereoGuardConfig)
    result: StereoResultConfig = Field(default_factory=StereoResultConfig)
    #: Why ``stereo.local.yaml`` is not used; None when it is, or when there is none.
    local_problem: str | None = None


def stereo_config_path() -> Path:
    """``$LAWNBERRY_CONFIG_DIR/stereo.yaml``, else ``./config/stereo.yaml``."""
    directory = os.getenv(CONFIG_DIR_ENV) or os.path.join(os.getcwd(), "config")
    return Path(directory) / CONFIG_FILE


def read_local_mount(path: Path) -> tuple[dict[str, Any], str | None]:
    """(the mount values of ``stereo.local.yaml`` beside ``path``, why that file is not used)."""
    local = path.with_name(LOCAL_FILE)
    try:
        data = yaml.safe_load(local.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return {}, None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        return {}, f"{local} cannot be read: {exc}"
    if not isinstance(data, dict):
        return {}, f"{local} must hold a mapping"
    other = sorted(str(key) for key in data if key != "mount")
    if other:
        return {}, f"{local} may hold only the mount block, not {', '.join(other)}"
    mount = data.get("mount") or {}
    try:
        StereoMountConfig.model_validate(mount)
    except ValidationError as exc:
        why = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return {}, f"the mount block of {local} is not valid ({why})"
    return mount, None


def _read_tracked(file: Path) -> dict[str, Any]:
    """The tracked file; {} (logged) when it is absent or cannot be used."""
    try:
        raw = file.read_text(encoding="utf-8")
    except OSError:
        logger.info("%s stereo: %s is absent; using the defaults", site().gpu_host_name, file)
        return {}
    except UnicodeDecodeError as exc:
        gpu = site().gpu_host_name
        logger.error("%s stereo: %s is not UTF-8 (%s); using the defaults", gpu, file, exc)
        return {}
    try:
        data = yaml.safe_load(raw) or {}
    except yaml.YAMLError as exc:
        gpu = site().gpu_host_name
        logger.error("%s stereo: %s is not YAML (%s); using the defaults", gpu, file, exc)
        return {}
    if not isinstance(data, dict):
        gpu = site().gpu_host_name
        logger.error("%s stereo: %s must hold a mapping; using the defaults", gpu, file)
        return {}
    return data


def load_stereo_config(path: str | Path | None = None) -> StereoConfig:
    """The Pi's blocks of the file, the local mount over it; the defaults for what is absent or
    unreadable.

    A missing file is normal on a Pi that has not been updated yet, and the defaults are the
    safe ones (guard on, the Alta's address, 2 s, no mount and so no verdict). A file that
    exists but cannot be parsed is a loud error and still falls back, so a typo cannot keep the
    mower from booting.
    """
    file = Path(path) if path is not None else stereo_config_path()
    data = _read_tracked(file)
    gpu = site().gpu_host_name
    try:
        config = StereoConfig.model_validate(
            {"guard": data.get("guard") or {}, "result": data.get("result") or {}}
        )
    except ValidationError as exc:
        logger.error("%s stereo: %s is not valid (%s); using the defaults", gpu, file, exc)
        config = StereoConfig()
    try:
        mount = StereoMountConfig.model_validate(data.get("mount") or {})
    except ValidationError as exc:
        logger.error("%s stereo: the mount block of %s is not valid (%s)", gpu, file, exc)
        mount = StereoMountConfig()
    local, problem = read_local_mount(file)
    if problem:
        logger.error("%s stereo: %s; the file is ignored", gpu, problem)
    elif local:
        mount = StereoMountConfig.model_validate({**mount.model_dump(), **local})
    config.guard.mount = mount
    config.local_problem = problem
    return config


def resolve_link_key(secrets_manager: SecretsManager | None = None) -> bytes | None:
    """The 32-byte shared key, or None (logged) when it is absent or malformed."""
    raw = os.getenv(KEY_ENV) or None
    if not raw:
        try:
            manager = secrets_manager or SecretsManager()
            raw = manager.get(KEY_ENV, default=None, purpose="thor_stereo")
        except Exception:  # a secrets file that cannot be read is "no key", not a crash
            gpu = site().gpu_host_name
            logger.exception("%s stereo: reading %s from the secrets store failed", gpu, KEY_ENV)
            raw = None
    if not raw:
        return None
    try:
        key = bytes.fromhex(str(raw).strip())
    except ValueError:
        gpu = site().gpu_host_name
        logger.error("%s stereo: %s is not hex; results will be refused", gpu, KEY_ENV)
        return None
    if len(key) != 32:
        logger.error(
            "%s stereo: %s decodes to %d bytes, not 32; results will be refused",
            site().gpu_host_name,
            KEY_ENV,
            len(key),
        )
        return None
    return key


def start_thor_stereo_for_app(app: Any) -> ThorStereoService:
    """Install the process-wide service; never raises, so the lifespan carries on."""
    config = load_stereo_config()
    key = resolve_link_key()
    service = ThorStereoService(
        key,
        config.result.peer,
        max_age_ms=config.result.max_age_ms,
        max_body_bytes=config.result.max_body_bytes,
        # One knob for both readers: the guard ages a result by `guard.max_age_s` before it
        # caps a speed, and `fresh()` ages the same grid by this. Two defaults would let a
        # grid be fresh enough to range a box but too old to act on.
        fresh_age_ms=int(config.guard.max_age_s * 1000),
    )
    set_thor_stereo_service(service)
    app.state.thor_stereo = service
    app.state.stereo_config = config
    gpu = site().gpu_host_name
    if key is None:
        logger.warning(
            "%s stereo: no usable %s, so every result is refused; the vision guard fails open "
            "and the ToF obstacle guard remains authoritative",
            gpu,
            KEY_ENV,
        )
    else:
        logger.info(
            "%s stereo: results accepted from %s (max age %d ms); vision guard %s",
            gpu,
            config.result.peer,
            config.result.max_age_ms,
            "on" if config.guard.enabled else "off",
        )
    return service


def stop_thor_stereo_for_app(app: Any) -> None:
    """Drop the service (nothing to close: it holds no socket and no task)."""
    set_thor_stereo_service(None)
    app.state.thor_stereo = None


__all__ = [
    "CONFIG_FILE",
    "KEY_ENV",
    "LOCAL_FILE",
    "StereoConfig",
    "StereoGuardConfig",
    "StereoMountConfig",
    "StereoResultConfig",
    "load_stereo_config",
    "read_local_mount",
    "resolve_link_key",
    "start_thor_stereo_for_app",
    "stereo_config_path",
    "stop_thor_stereo_for_app",
]
