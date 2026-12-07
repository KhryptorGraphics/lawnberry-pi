"""Actuation model for the Toro TimeCutter 77603 (60 in) zero-turn mower conversion.

The mower's gas engine and hydrostatic transaxles are kept completely
intact; two high-torque servos physically push/pull the existing twin drive
levers instead of an Ackermann steering rack. The actuation model is:

- **left_lever** / **right_lever** — continuous, -1 (full reverse) .. +1
  (full forward), 0 = neutral detent
- **throttle**    — continuous, 0 (idle) .. 1 (full engine RPM)
- **blade** (PTO) — on/off power take-off clutch
- **starter**     — press-and-hold engine-crank relay: on only while the operator
  holds, bounded by a keepalive deadman and a maximum crank time

Positional actuators (levers, throttle) are driven as PCA9685 I2C PWM
channels; starter and blade PTO are GPIO relays. See
``services/tractor_service.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field

# Lever magnitude below which a lever reads as "neutral" (in its detent).
LEVER_NEUTRAL_EPS = 0.05


class EngineState(StrEnum):
    """Engine running state."""

    OFF = "off"
    STARTING = "starting"
    RUNNING = "running"


class EngineMark(StrEnum):
    """What the software believes about the engine. There is no engine-run sensor."""

    OFF = "off"
    CRANKING = "cranking"
    ASSUMED_RUNNING = "assumed_running"


class GateState(StrEnum):
    """``inactive``: the protection is not working or is switched off, so it gates nothing."""

    MET = "met"
    UNMET = "unmet"
    INACTIVE = "inactive"


class TractorInterlock(BaseModel):
    """One gate, evaluated by the same code that refuses the commands in ``blocks``."""

    id: str
    label: str
    state: GateState
    met: bool  # state == "met"; false for both unmet and inactive
    blocks: list[str]  # commands refused while unmet; empty while inactive
    detail: str


class TiltSource(StrEnum):
    REAL = "real"
    SIMULATED = "simulated"
    UNAVAILABLE = "unavailable"


class TiltStatus(BaseModel):
    """Roll/pitch as the tilt cutoff sees them. Values are null unless a reading is fresh."""

    source: TiltSource = TiltSource.UNAVAILABLE
    roll_deg: float | None = None
    pitch_deg: float | None = None
    limit_deg: float | None = None  # config/limits.yaml tilt_threshold_degrees
    age_s: float | None = None
    tilt_protection_active: bool = False
    detail: str | None = None


class TractorCommand(BaseModel):
    """A complete desired actuation state for the mower.

    Each field is independent; partial updates are applied via the per-actuator
    service methods.
    """

    left_lever: float = Field(0.0, ge=-1.0, le=1.0)
    right_lever: float = Field(0.0, ge=-1.0, le=1.0)
    throttle: float = Field(0.0, ge=0.0, le=1.0)
    blade_engaged: bool = False
    # How long the levers and the throttle stay in force without a refresh (the
    # command deadman; clamped to config/tractor.yaml command_deadman.max_hold_ms).
    duration_ms: int | None = Field(None, ge=1, le=60_000)


class TractorState(BaseModel):
    """Observed/last-commanded actuator state plus interlock status."""

    left_lever: float = 0.0
    right_lever: float = 0.0
    throttle: float = 0.0
    blade_engaged: bool = False
    engine: EngineState = EngineState.OFF
    enabled: bool = False  # platform-detection flag: is a tractor actually configured

    # Safety / interlock status
    emergency_stop_active: bool = False
    authorized: bool = False
    interlock_reason: str | None = None

    # Press-and-hold starter. ``crank_end_reason`` is one of: released,
    # too_short, keepalive_timeout, max_time, emergency_stop, interlock,
    # revoked, shutdown, stop_engine. Only ``released`` marks the engine running.
    cranking: bool = False
    crank_id: int = 0  # increments on every crank start
    crank_elapsed_s: float = 0.0  # live while cranking, else 0
    last_crank_s: float | None = None  # duration of the crank that last ended
    crank_end_reason: str | None = None
    min_crank_s: float = 0.0  # a release sooner than this is ``too_short``
    max_crank_s: float = 0.0
    keepalive_timeout_s: float = 0.0
    rest_s: float = 0.0
    rest_remaining_s: float = 0.0

    # Honesty flags: constants until the hardware exists.
    engine_run_sensor: bool = False  # nothing measures whether the engine runs
    engine_kill_output: bool = False  # nothing can stop the engine from software

    tilt: TiltStatus = Field(default_factory=TiltStatus)
    tilt_protection_active: bool = False  # same value as tilt.tilt_protection_active
    # Filled by TractorControlService.get_state(); empty on a bare model.
    interlocks: list[TractorInterlock] = Field(default_factory=list)
    # Operator attestation (R17, services/tractor_attestation.py), filled by get_state(): one
    # is in force; how long one nothing has taken yet has left; its clear distance; what took
    # it (blade, mission, ai, caller_leg). Null while there is none.
    attested: bool = False
    attestation_expires_in_s: float | None = None
    attestation_distance_m: float | None = None
    attestation_in_use_by: str | None = None

    last_updated: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def engine_running(self) -> bool:
        return self.engine == EngineState.RUNNING

    @computed_field  # type: ignore[prop-decorator]
    @property
    def engine_state(self) -> EngineMark:
        """``engine`` without the claim: "running" is only ever assumed."""
        return {
            EngineState.OFF: EngineMark.OFF,
            EngineState.STARTING: EngineMark.CRANKING,
            EngineState.RUNNING: EngineMark.ASSUMED_RUNNING,
        }[self.engine]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def moving(self) -> bool:
        """Whether the drivetrain is delivering motion."""
        return self.engine_running and (
            abs(self.left_lever) > LEVER_NEUTRAL_EPS or abs(self.right_lever) > LEVER_NEUTRAL_EPS
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def reversing(self) -> bool:
        """True only when BOTH levers are pulled back past neutral.

        A single lever going negative while the other stays forward is a
        routine zero-radius pivot turn while mowing forward, not reverse --
        treating that as reverse would drop the blade on every pivot turn.
        Reverse is deliberately defined as both levers pulled back together.
        """
        return self.left_lever < -LEVER_NEUTRAL_EPS and self.right_lever < -LEVER_NEUTRAL_EPS


__all__ = [
    "LEVER_NEUTRAL_EPS",
    "EngineMark",
    "EngineState",
    "GateState",
    "TiltSource",
    "TiltStatus",
    "TractorCommand",
    "TractorInterlock",
    "TractorState",
]
