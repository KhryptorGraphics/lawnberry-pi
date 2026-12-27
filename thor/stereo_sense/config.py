"""The sensing service's settings: one YAML file, validated strictly.

The install script writes ``/home/kp/mower/stereo_sense/config.yaml`` (``installed_config``) from
``config/stereo.yaml`` in the repository, with this mower's measured mount over it
(``config/stereo.local.yaml``), its own file paths, the relay URLs (the GPU machine pulls from the
Alta's Wi-Fi address; the Pi is on the cable behind it) and the processor threads of the machine.
Everything a wrong value could silently break -- a grid that does not divide the frame, a corridor
wider than the mower, a model path that does not exist -- is refused at startup with the reason.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

#: The frames the relay serves: the Pi's composed ``both`` stream, split at x=640.
EYE_SIZE = (640, 480)
#: ``semantic.device``: the card when it has room, else the processor; only the card; never it.
DEVICES = ("auto", "gpu", "cpu")


class ConfigError(ValueError):
    """The configuration file is missing, unreadable or says something unusable."""


def _get(data: dict[str, Any], key: str, default: Any) -> Any:
    value = data.get(key, default)
    return default if value is None else value


def _number(data: dict[str, Any], key: str, default: float, *, low: float, high: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key} must be a number, not {value!r}")
    if not low <= float(value) <= high:
        raise ConfigError(f"{key} is {value}, outside {low}..{high}")
    return float(value)


@dataclass(frozen=True, slots=True)
class RelaySettings:
    stream_url: str = "http://192.168.1.63:8090/stereo.mjpeg"
    result_url: str = "http://192.168.1.63:8090/detections"
    timeout_s: float = 10.0
    result_timeout_s: float = 3.0
    retry_s: float = 2.0
    log_every_s: float = 10.0


@dataclass(frozen=True, slots=True)
class Mount:
    """Where the camera sits on the mower: the same numbers as ``config/stereo.yaml``."""

    height_m: float = 0.55
    pitch_down_deg: float = 12.0
    yaw_deg: float = 0.0
    forward_offset_m: float = 0.0
    right_offset_m: float = 0.0
    #: The mower's foremost point ahead of the left lens, along the mower's forward axis.
    #: None until measured: the mower is then not masked, and the Pi gives no verdict.
    front_edge_m: float | None = None


@dataclass(frozen=True, slots=True)
class DepthSettings:
    num_disparities: int = 128
    block_size: int = 5
    min_depth_m: float = 0.3
    max_depth_m: float = 10.0
    grid_w: int = 32
    grid_h: int = 24

    def __post_init__(self) -> None:
        if self.num_disparities <= 0 or self.num_disparities % 16:
            raise ConfigError(
                f"num_disparities is {self.num_disparities}: SGBM needs a positive multiple of 16"
            )
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ConfigError(f"block_size is {self.block_size}: SGBM needs an odd number >= 3")
        if not 0 < self.min_depth_m < self.max_depth_m:
            raise ConfigError(
                f"min_depth_m {self.min_depth_m} is not below max_depth_m {self.max_depth_m}"
            )
        width, height = EYE_SIZE
        if not (0 < self.grid_w <= width and 0 < self.grid_h <= height):
            raise ConfigError(f"the grid {self.grid_w}x{self.grid_h} does not fit {EYE_SIZE}")
        if width % self.grid_w or height % self.grid_h:
            raise ConfigError(
                f"the grid {self.grid_w}x{self.grid_h} does not divide {EYE_SIZE}: a cell must "
                "cover whole pixels (the Pi maps a Hailo box onto cell centres)"
            )


@dataclass(frozen=True, slots=True)
class ObstacleSettings:
    corridor_half_width_m: float = 0.75
    min_height_m: float = 0.10
    max_range_m: float = 8.0
    min_cells: int = 2

    def __post_init__(self) -> None:
        if self.corridor_half_width_m <= 0:
            raise ConfigError("corridor_half_width_m must be positive")
        if self.max_range_m <= 0:
            raise ConfigError("max_range_m must be positive")
        if self.min_cells < 1:
            raise ConfigError("min_cells must be at least 1")


@dataclass(frozen=True, slots=True)
class SemanticSettings:
    enabled: bool = True
    #: An ``.onnx`` model; its sidecar is ``spec_path``.
    model_path: str = "models/detector.onnx"
    #: The model's sidecar; None: ``<model>.json`` beside it.
    spec_path: str | None = None
    #: One of ``DEVICES``: where the model runs.
    device: str = "auto"
    #: Our limit on the card's memory, and the room asked for before starting there.
    gpu_mib: int = 1500
    #: Without a picture for this long the card's memory is given back: nobody watches it then.
    idle_release_s: float = 10.0
    #: Processor threads, and pictures a second at most. The detector skips frames, not the depth.
    threads: int = 4
    rate_hz: float = 5.0
    #: Boxes of an older picture are not reported: the detector is "stale".
    max_age_s: float = 1.5

    def __post_init__(self) -> None:
        if self.device not in DEVICES:
            raise ConfigError(f"semantic.device is {self.device!r}: one of {', '.join(DEVICES)}")


@dataclass(frozen=True, slots=True)
class ServiceConfig:
    calibration_file: str
    relay: RelaySettings = field(default_factory=RelaySettings)
    mount: Mount = field(default_factory=Mount)
    depth: DepthSettings = field(default_factory=DepthSettings)
    obstacles: ObstacleSettings = field(default_factory=ObstacleSettings)
    semantic: SemanticSettings = field(default_factory=SemanticSettings)

    @classmethod
    def load(cls, path: str | Path) -> ServiceConfig:
        file = Path(path)
        try:
            raw = file.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"{file} cannot be read: {exc}") from exc
        try:
            data = yaml.safe_load(raw) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"{file} is not YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError(f"{file} must hold a mapping")

        calibration = str(_get(data, "calibration_file", ""))
        if not calibration:
            raise ConfigError(f"{file} has no calibration_file")

        relay_raw = data.get("relay") or {}
        stream_raw = data.get("stream") or {}
        if not isinstance(relay_raw, dict):
            raise ConfigError("relay must be a mapping")
        defaults = RelaySettings()  # a slotted class holds no defaults of its own
        relay = RelaySettings(
            stream_url=str(
                _get(relay_raw, "stream_url", _get(stream_raw, "url", defaults.stream_url))
            ),
            result_url=str(_get(relay_raw, "result_url", defaults.result_url)),
            timeout_s=_number(relay_raw, "timeout_s", 10.0, low=0.1, high=600.0),
            result_timeout_s=_number(relay_raw, "result_timeout_s", 3.0, low=0.1, high=60.0),
            retry_s=_number(relay_raw, "retry_s", 2.0, low=0.1, high=600.0),
            log_every_s=_number(relay_raw, "log_every_s", 10.0, low=1.0, high=3600.0),
        )
        if not relay.result_url:
            raise ConfigError("relay.result_url must not be empty")

        mount = _mount(data.get("mount") or {})

        depth_raw = data.get("depth") or {}
        obstacles_raw = data.get("obstacles") or {}
        semantic_raw = data.get("semantic") or {}
        for name, block in (
            ("depth", depth_raw),
            ("obstacles", obstacles_raw),
            ("semantic", semantic_raw),
        ):
            if not isinstance(block, dict):
                raise ConfigError(f"{name} must be a mapping")
        depth = DepthSettings(
            num_disparities=int(_number(depth_raw, "num_disparities", 128, low=16, high=1024)),
            block_size=int(_number(depth_raw, "block_size", 5, low=3, high=99)),
            min_depth_m=_number(depth_raw, "min_depth_m", 0.3, low=0.01, high=100.0),
            max_depth_m=_number(depth_raw, "max_depth_m", 10.0, low=0.01, high=200.0),
            grid_w=int(_number(depth_raw, "grid_w", 32, low=1, high=EYE_SIZE[0])),
            grid_h=int(_number(depth_raw, "grid_h", 24, low=1, high=EYE_SIZE[1])),
        )
        obstacles = ObstacleSettings(
            corridor_half_width_m=_number(
                obstacles_raw, "corridor_half_width_m", 0.75, low=0.05, high=10.0
            ),
            min_height_m=_number(obstacles_raw, "min_height_m", 0.10, low=0.0, high=5.0),
            max_range_m=_number(obstacles_raw, "max_range_m", 8.0, low=0.1, high=200.0),
            min_cells=int(_number(obstacles_raw, "min_cells", 2, low=1, high=10000)),
        )
        spec_path = semantic_raw.get("spec_path")
        semantic = SemanticSettings(
            enabled=bool(_get(semantic_raw, "enabled", True)),
            model_path=str(_get(semantic_raw, "model_path", "models/detector.onnx")),
            spec_path=None if spec_path is None else str(spec_path),
            device=str(_get(semantic_raw, "device", "auto")),
            gpu_mib=int(_number(semantic_raw, "gpu_mib", 1500, low=256, high=65536)),
            idle_release_s=_number(semantic_raw, "idle_release_s", 10.0, low=1.0, high=86400.0),
            threads=int(_number(semantic_raw, "threads", 4, low=1, high=64)),
            rate_hz=_number(semantic_raw, "rate_hz", 5.0, low=0.1, high=30.0),
            max_age_s=_number(semantic_raw, "max_age_s", 1.5, low=0.1, high=10.0),
        )
        return cls(
            calibration_file=calibration,
            relay=relay,
            mount=mount,
            depth=depth,
            obstacles=obstacles,
            semantic=semantic,
        )


def _mount(raw: Any) -> Mount:
    if not isinstance(raw, dict):
        raise ConfigError("mount must be a mapping")
    return Mount(
        height_m=_number(raw, "height_m", 0.55, low=0.01, high=5.0),
        pitch_down_deg=_number(raw, "pitch_down_deg", 12.0, low=-89.0, high=89.0),
        yaw_deg=_number(raw, "yaw_deg", 0.0, low=-180.0, high=180.0),
        forward_offset_m=_number(raw, "forward_offset_m", 0.0, low=-5.0, high=5.0),
        right_offset_m=_number(raw, "right_offset_m", 0.0, low=-5.0, high=5.0),
        front_edge_m=None
        if raw.get("front_edge_m") is None
        else _number(raw, "front_edge_m", 0.0, low=0.1, high=5.0),
    )


def local_mount(path: str | Path) -> dict[str, Any]:
    """The mount measured on this mower (``config/stereo.local.yaml``); empty without the file.

    The file holds ``mount:`` and nothing else, as the Pi demands of it."""
    file = Path(path)
    if not file.exists():
        return {}
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"{file} cannot be read: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{file} must hold a mapping with mount:")
    others = [str(key) for key in data if key != "mount"]
    if others:
        raise ConfigError(f"{file} may hold only mount:, not {', '.join(others)}")
    mount = data.get("mount") or {}
    try:
        _mount(mount)  # a value the service would refuse at its start
    except ConfigError as exc:
        raise ConfigError(f"{file}: {exc}") from exc
    return mount


def installed_config(
    shipped: str | Path,
    local: str | Path,
    *,
    folder: str,
    relay_host: str,
    semantic: bool,
    model_path: str,
    threads: int,
) -> dict[str, Any]:
    """The installed service's ``config.yaml``: ``shipped`` (``config/stereo.yaml``) with the
    mower's mount from ``local`` over it, the files in ``folder``, the relay and the machine's
    processor threads."""
    with Path(shipped).open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle) or {}
    detector = {**document.get("semantic", {}), "enabled": semantic, "threads": threads}
    if model_path:
        detector["model_path"] = model_path
    return {
        "calibration_file": f"{folder}/stereo_calibration.yaml",
        "relay": {
            "stream_url": f"http://{relay_host}:8090/stereo.mjpeg",
            "result_url": f"http://{relay_host}:8090/detections",
            "timeout_s": 10,
            "result_timeout_s": 3,
            "retry_s": 2,
            "log_every_s": 10,
        },
        "mount": {**document.get("mount", {}), **local_mount(local)},
        "depth": document.get("depth", {}),
        "obstacles": document.get("obstacles", {}),
        "semantic": detector,
    }


def calibration_id(path: str | Path) -> str:
    """First 12 hex digits of the calibration file's SHA-256: which calibration a result used."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()[:12]


__all__ = [
    "DEVICES",
    "ConfigError",
    "DepthSettings",
    "EYE_SIZE",
    "Mount",
    "ObstacleSettings",
    "RelaySettings",
    "SemanticSettings",
    "ServiceConfig",
    "calibration_id",
    "installed_config",
    "local_mount",
]
