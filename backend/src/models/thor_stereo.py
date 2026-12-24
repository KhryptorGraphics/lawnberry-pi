"""The Thor's stereo result, protocol v1: depth grid, obstacles, ranged detections.

One JSON body per frame (5 Hz) over HTTP, signed by the Alta's relay with the controller link
key (``services/thor_stereo_service.py`` verifies it). Small by construction: the relay refuses
anything over 64 KiB and the grid is bounded at 4096 cells, so a hostile or broken Thor cannot
make the Pi parse a large document.

The grid is millimetres, row-major, ``w*h`` values, 0 where a cell had no valid depth. It is
kept OUT of every API payload (``status()``), because 768 numbers per response at 5 Hz is a lot
of bytes for a dashboard that only needs the obstacles; the Pi reads it internally to range the
Hailo's boxes.

Field names are the Thor's wire names, unchanged, so the two services are read side by side
(``thor/stereo_sense/service.py`` builds this dict).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .thor_link import DetectorState

#: The largest result body the relay forwards (``config/stereo.yaml`` ``result.max_body_bytes``).
MAX_BODY_BYTES = 65536
#: A 32x24 grid is 768 cells; 4096 leaves room for a finer grid without bounding the body badly.
MAX_GRID_CELLS = 4096
MAX_OBSTACLES = 64
MAX_DETECTIONS = 64


class ThorObstacle(BaseModel):
    """One cluster of cells in the corridor ahead, placed in the mower's frame."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["obstacle"] = "obstacle"
    label: str | None = Field(default=None, max_length=48)
    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    distance_m: float = Field(gt=0.0, le=200.0, allow_inf_nan=False)
    bearing_deg: float = Field(ge=-180.0, le=180.0, allow_inf_nan=False)
    width_m: float = Field(ge=0.0, le=50.0, allow_inf_nan=False)
    height_m: float = Field(ge=0.0, le=50.0, allow_inf_nan=False)
    bbox: list[float] | None = None


class ThorDetection(BaseModel):
    """One semantic detection, its range read from the same frame's depth grid."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["detection"] = "detection"
    label: str = Field(min_length=1, max_length=48)
    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    bbox: list[float] = Field(min_length=4, max_length=4)
    distance_m: float | None = Field(default=None, gt=0.0, le=200.0, allow_inf_nan=False)

    @field_validator("bbox")
    @classmethod
    def _normalised(cls, box: list[float]) -> list[float]:
        if not all(0.0 <= value <= 1.0 for value in box):
            raise ValueError(f"bbox {box} is not normalised to 0..1")
        x1, y1, x2, y2 = box
        if x2 < x1 or y2 < y1:
            raise ValueError(f"bbox {box} has its corners reversed")
        return box


class ThorMount(BaseModel):
    """The mount numbers the Thor placed this frame's obstacles and masked the mower with.

    The Pi compares them with its own before it trusts a distance: a Thor and a Pi with
    different numbers would put the same obstacle at different places.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    height_m: float
    pitch_down_deg: float
    yaw_deg: float
    forward_offset_m: float
    right_offset_m: float
    #: None until measured on the Thor: it then masks no part of the mower.
    front_edge_m: float | None


class ThorDetector(BaseModel):
    """What the Thor's semantic detector did for this result; unless ``live``, an empty
    ``detections`` says nothing about what is there."""

    model_config = ConfigDict(extra="forbid")

    state: DetectorState
    reason: str | None = Field(default=None, max_length=200)


class DepthGrid(BaseModel):
    """The depth grid: ``w*h`` millimetres, row-major, 0 where a cell had no valid depth."""

    model_config = ConfigDict(extra="forbid")

    w: int = Field(ge=1, le=256)
    h: int = Field(ge=1, le=256)
    mm: list[int] = Field(min_length=1, max_length=MAX_GRID_CELLS)

    @model_validator(mode="after")
    def _cells(self) -> DepthGrid:
        if self.w * self.h > MAX_GRID_CELLS:
            raise ValueError(f"a {self.w}x{self.h} grid is over the {MAX_GRID_CELLS}-cell limit")
        if len(self.mm) != self.w * self.h:
            raise ValueError(f"{len(self.mm)} values for a {self.w}x{self.h} grid")
        if any(value < 0 or value > 65535 for value in self.mm):
            raise ValueError("a depth is outside 0..65535 mm")
        return self


class ThorStereoResult(BaseModel):
    """One frame's result, exactly as the Thor posts it."""

    model_config = ConfigDict(extra="forbid")

    v: Literal[1]
    #: 0 is refused by the service (409): a session needs an id it can tell apart.
    #: The identity fields are strict: a string that happens to parse must not become a
    #: session id, a counter or a clock reading on the wire.
    boot_id: int = Field(ge=0, le=2**32 - 1, strict=True)
    seq: int = Field(ge=0, le=2**32 - 1, strict=True)
    frame_id: str = Field(default="", max_length=64)
    #: The Pi's monotonic clock when the part was written (``X-Frame-Mono-Ms``), echoed back.
    frame_mono_ms: int = Field(ge=0, le=2**63 - 1, strict=True)
    infer_ms: float = Field(ge=0.0, le=60_000.0, allow_inf_nan=False)
    model: str | None = Field(default=None, max_length=64)
    calibration_id: str = Field(default="", max_length=32)
    #: Strict: this one decides whether the guard may use the grid at all.
    depth_valid: bool = Field(strict=True)
    #: Absent from a Thor service that does not say: the Pi's guard then gives no verdict.
    mount: ThorMount | None = None
    depth_grid: DepthGrid
    obstacles: list[ThorObstacle] = Field(default_factory=list, max_length=MAX_OBSTACLES)
    detections: list[ThorDetection] = Field(default_factory=list, max_length=MAX_DETECTIONS)
    #: Absent from a Thor service that does not say.
    detector: ThorDetector | None = None

    def summary(self) -> dict[str, Any]:
        """What the API reports about this frame: everything but the grid."""
        return {
            "frame_id": self.frame_id,
            "frame_mono_ms": self.frame_mono_ms,
            "boot_id": self.boot_id,
            "seq": self.seq,
            "infer_ms": self.infer_ms,
            "model": self.model,
            "calibration_id": self.calibration_id,
            "depth_valid": self.depth_valid,
            "mount": None if self.mount is None else self.mount.model_dump(),
            "obstacles": [obstacle.model_dump() for obstacle in self.obstacles],
            "detections": [detection.model_dump() for detection in self.detections],
            "detector": None if self.detector is None else self.detector.model_dump(),
        }


__all__ = [
    "MAX_BODY_BYTES",
    "MAX_DETECTIONS",
    "MAX_GRID_CELLS",
    "MAX_OBSTACLES",
    "DepthGrid",
    "ThorDetection",
    "ThorDetector",
    "ThorMount",
    "ThorObstacle",
    "ThorStereoResult",
]
