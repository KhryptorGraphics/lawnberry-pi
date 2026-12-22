"""Operator attestation, owner ruling R17 (decision brief D-05).

Before the blade engages or an autonomous run starts, the person at the mower confirms one fixed
sentence (``attestation_sentence``) that names the clear distance N, ``config/limits.yaml``
``attestation_clear_distance_m``. While N is ``null`` (the owner has not given it) no attestation
can be given, so blade-on and every autonomous start stay refused ("attestation distance not
set").

An attestation is good for ONE use: one blade engagement, or one autonomous start (a mission
start or resume, the AI drive loop, a caller-leg run such as the Thor plan follower's). The use
that takes it holds it for as long as that use lasts, so a run that started under it may engage
the blade on its own later: the blade while it stays engaged, a run until it ends. It is void on
an E-stop, on every loss of authorisation (revoke, the E-stop's own revoke, a clear) and
``ATTESTATION_VALID_S`` after it was given if nothing took it.

``TractorControlService`` mixes this in; ``_init_attestation`` sets its state up from
``__init__``. The ``attested`` gate (``tractor_gates.build_gates``) reads ``attestation_view`` and
refuses blade-on; ``attestation_blocker`` is the start check of the mission service, the AI loop
and ``drive_caller_leg``. The backend's lifespan arms it (``arm_attestation``, main.py) before the
outputs come up; a rig that never arms it (a unit test about something else) runs without it, and
the gate then reads inactive, as the blade permit does with no permit attached.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ..safety.estop_handler import estop_active

# The service's logger, so the records sit with the rest of the actuation log.
logger = logging.getLogger(__package__ + ".tractor_service")

#: Version of the sentence below; logged with every attestation and every use of one. Raise it
#: whenever the wording changes, so an old row is never read as agreeing to the new text.
ATTESTATION_WORDING_VERSION = 1
#: The owner's wording (D-05, ruling R17). ``{distance}`` is N in metres.
ATTESTATION_TEMPLATE = (
    "I confirm nobody is on the seat, and nobody is within {distance} m of the mower or in "
    "line with the deck discharge. I can see the mower and reach the E-STOP control."
)
#: An attestation nothing has taken is void this long after it was given (D-05: "60 s unused").
ATTESTATION_VALID_S = 60.0

ATTESTATION_REQUIRED = "operator attestation required"
DISTANCE_NOT_SET = "attestation distance not set"
DISTANCE_NOT_SET_DETAIL = (
    f"{DISTANCE_NOT_SET}: config/limits.yaml attestation_clear_distance_m is null until the "
    "owner gives the clear distance N, so no attestation can be given and blade-on and every "
    "autonomous start are refused"
)
NOT_ARMED = (
    "not armed: the backend arms it at start from config/limits.yaml "
    "attestation_clear_distance_m; this rig never did, so it gates nothing"
)

#: What may hold an attestation, in words (the gate's detail, the dashboard).
USES = {
    "blade": "the blade engagement",
    "mission": "mission",
    "ai": "the AI drive loop",
    "caller_leg": "the caller-leg run",
}


def format_distance(distance_m: float) -> str:
    """N as the sentence prints it: ``5.0`` reads "5", ``2.5`` reads "2.5"."""
    return f"{distance_m:g}"


def attestation_sentence(distance_m: float | None) -> str | None:
    """The sentence the operator confirms for clear distance ``distance_m``; None while unset."""
    if distance_m is None:
        return None
    return ATTESTATION_TEMPLATE.format(distance=format_distance(distance_m))


class AttestationRefused(ValueError):
    """The attestation was not accepted; the message says why (the route answers it)."""


@dataclass
class Attestation:
    """One operator attestation: who gave it, for which distance, and what holds it now."""

    id: int
    distance_m: float
    wording_version: int
    given_at: float  # the service clock (monotonic seconds)
    given_utc: str
    client: str | None
    user: str | None
    use: str | None = None  # what took it (USES); None while nothing has
    mission_id: str | None = None
    alive: Callable[[], bool] | None = None  # how long the use that took it lasts

    def audit(self) -> dict[str, Any]:
        """The fields every audit row about this attestation carries."""
        return {
            "attestation_id": self.id,
            "distance_m": self.distance_m,
            "wording_version": self.wording_version,
            "given_at": self.given_utc,
            "user": self.user,
        }


@dataclass(frozen=True)
class AttestationView:
    """The attestation as the gate and the state report it, evaluated once."""

    armed: bool
    valid: bool
    detail: str
    refusal: str
    distance_m: float | None  # of the attestation in force
    expires_in_s: float | None  # while nothing has taken it
    in_use_by: str | None


class TractorAttestationMixin:
    """The attestation slots, the start check, the claim and the voiding."""

    def _init_attestation(self) -> None:
        self.attestation_armed = False
        # config/limits.yaml attestation_clear_distance_m (set by arm_attestation); None: not given.
        self.attestation_distance_m: float | None = None
        self._attestation_seq = 0
        # Given, nothing has taken it yet: void ATTESTATION_VALID_S after it was given.
        self._attestation_pending: Attestation | None = None
        # Taken by a use (blade, mission, ai, caller_leg): in force while that use lasts.
        self._attestation_held: Attestation | None = None
        self._attestation_void_reason: str | None = None

    def arm_attestation(self, distance_m: float | None) -> None:
        """Turn the attestation gate on with clear distance N (None: N not given, gate unmet).

        Called by the lifespan before the outputs come up. A distance that is not a positive
        finite number is treated as not given: the gate fails closed.
        """
        if distance_m is not None and not (math.isfinite(distance_m) and distance_m > 0):
            logger.error("Attestation distance %r is not usable: treated as not set", distance_m)
            distance_m = None
        self.attestation_distance_m = distance_m
        self.attestation_armed = True
        if distance_m is None:
            logger.warning("Operator attestation armed WITHOUT a distance: %s", DISTANCE_NOT_SET)

    def attestation_refusal(self) -> str:
        """The refusal while no attestation is in force (a start, blade-on)."""
        if self.attestation_distance_m is None:
            return f"{ATTESTATION_REQUIRED} ({DISTANCE_NOT_SET})"
        return ATTESTATION_REQUIRED

    # ------------------------------ give one ------------------------------

    def attest(
        self, sentence: str, distance_m: float, *, client: str | None, user: str | None
    ) -> Attestation:
        """Record the operator's attestation; raises ``AttestationRefused`` saying why not.

        ``sentence`` must be the current wording exactly (the route serves it, the client echoes
        it back) and ``distance_m`` the clear distance in it: the number the operator typed.
        A new attestation replaces one nothing has taken yet; one a running use holds stays
        with it.
        """
        required = self.attestation_distance_m
        if required is None:
            raise AttestationRefused(DISTANCE_NOT_SET_DETAIL)
        if estop_active():
            raise AttestationRefused(
                "emergency stop active: an E-stop voids an attestation; clear it, then attest"
            )
        if sentence != attestation_sentence(required):
            raise AttestationRefused(
                "the sentence is not the current wording "
                f"(version {ATTESTATION_WORDING_VERSION}): fetch it again and confirm that"
            )
        if not math.isfinite(distance_m) or abs(distance_m - required) > 1e-6:
            raise AttestationRefused(
                f"the distance given ({format_distance(distance_m)} m) is not the clear distance "
                f"in the sentence ({format_distance(required)} m)"
            )
        self._attestation_seq += 1
        attestation = Attestation(
            id=self._attestation_seq,
            distance_m=required,
            wording_version=ATTESTATION_WORDING_VERSION,
            given_at=self._clock(),
            given_utc=datetime.now(UTC).isoformat(),
            client=client,
            user=user,
        )
        self._attestation_pending = attestation
        self._attestation_void_reason = None
        self._touch()
        logger.info(
            "Operator attestation %d given (%s m, from %s)",
            attestation.id,
            format_distance(required),
            user or client or "unknown",
        )
        return attestation

    def void_attestation(self, why: str) -> None:
        """Drop every attestation, given or held (an E-stop, a loss of authorisation)."""
        voided = [a for a in (self._attestation_pending, self._attestation_held) if a is not None]
        self._attestation_pending = self._attestation_held = None
        if voided:
            self._attestation_void_reason = why
            self._touch()
            logger.warning(
                "Operator attestation %s void: %s", ", ".join(str(a.id) for a in voided), why
            )

    # ------------------------------ the slots ------------------------------

    def _attestations(self) -> tuple[Attestation | None, Attestation | None]:
        """``(pending, held)`` after the lapses that need no event: the E-stop, the 60 s, a use
        that ended. Each one found here is dropped for good."""
        if estop_active():
            self.void_attestation("emergency stop")
            return None, None
        pending = self._attestation_pending
        if pending is not None and self._clock() - pending.given_at >= ATTESTATION_VALID_S:
            self._attestation_pending = None
            self._attestation_void_reason = f"unused for {ATTESTATION_VALID_S:g} s"
            self._touch()
            logger.info("Operator attestation %d expired unused", pending.id)
            pending = None
        held = self._attestation_held
        if held is not None and not self._held_alive(held):
            self._attestation_held = None
            self._attestation_void_reason = f"used by {self._use_words(held)}, which has ended"
            self._touch()
            logger.info("Operator attestation %d spent (%s ended)", held.id, held.use)
            held = None
        return pending, held

    @staticmethod
    def _held_alive(held: Attestation) -> bool:
        if held.alive is None:
            return False
        try:
            return bool(held.alive())
        except Exception:
            logger.exception("Attestation %d: its use cannot say it still runs: spent", held.id)
            return False

    @staticmethod
    def _use_words(attestation: Attestation) -> str:
        words = USES.get(attestation.use or "", attestation.use or "nothing")
        if attestation.use == "mission" and attestation.mission_id:
            return f"{words} {attestation.mission_id}"
        return words

    # ------------------------------ use one ------------------------------

    def attestation_blocker(self, continue_use: str | None = None) -> str | None:
        """Why an autonomous start may not go ahead for lack of an attestation; None if it may.

        A start needs an attestation nothing has taken yet. ``continue_use`` lets a run that
        already holds one go on under it (the next leg of a caller-leg run). None while the gate
        is not armed.
        """
        if not self.attestation_armed:
            return None
        pending, held = self._attestations()
        if pending is not None:
            return None
        if continue_use is not None and held is not None and held.use == continue_use:
            return None
        return self.attestation_refusal()

    def claim_attestation(
        self,
        use: str,
        alive: Callable[[], bool],
        *,
        mission_id: str | None = None,
        continue_use: bool = False,
        source: str | None = None,
    ) -> Attestation | None:
        """Take the attestation nothing has taken for ``use``; it stays in force while ``alive()``.

        With ``continue_use`` a run that already holds one keeps it (nothing new is taken).
        Returns the attestation now in force for the use, None when there is none (not armed,
        or nothing to take: the caller checked ``attestation_blocker`` first, with no ``await``
        since). Each take writes one audit row (D-05: what for, the mission id; ``source`` is
        the command source that took it).
        """
        if not self.attestation_armed:
            return None
        pending, held = self._attestations()
        if continue_use and held is not None and held.use == use:
            return held
        if pending is None:
            return None
        pending.use, pending.mission_id, pending.alive = use, mission_id, alive
        self._attestation_pending = None
        self._attestation_held = pending
        self._touch()
        logger.info("Operator attestation %d taken by %s", pending.id, self._use_words(pending))
        self._audit_use(pending, source)
        return pending

    def _take_attestation_for_blade(self, source: str) -> None:
        """A blade engagement that no running use covers takes the attestation given for it."""
        if not self.attestation_armed:
            return
        _, held = self._attestations()
        if held is None:
            self.claim_attestation("blade", lambda: self.state.blade_engaged, source=source)

    def _audit_use(self, attestation: Attestation, source: str | None) -> None:
        """One audit row per use; a failing audit store never changes the actuation."""
        try:
            from ..core.persistence import persistence

            persistence.add_audit_log(
                "tractor.attestation_used",
                client_id=attestation.client,
                resource="tractor_attestation",
                details={
                    **attestation.audit(),
                    "used_for": attestation.use,
                    "mission_id": attestation.mission_id,
                    "source": source,
                    "at": datetime.now(UTC).isoformat(),
                },
            )
        except Exception:
            logger.exception("Attestation %d: its use is not in the audit log", attestation.id)

    # ------------------------------ report ------------------------------

    def attestation_view(self) -> AttestationView:
        """What the ``attested`` gate and the tractor state say about the attestation now."""
        if not self.attestation_armed:
            return AttestationView(False, False, NOT_ARMED, ATTESTATION_REQUIRED, None, None, None)
        refusal = self.attestation_refusal()
        if self.attestation_distance_m is None:
            return AttestationView(True, False, DISTANCE_NOT_SET_DETAIL, refusal, None, None, None)
        pending, held = self._attestations()
        if held is not None:
            use = self._use_words(held)
            return AttestationView(
                True,
                True,
                f"attested clear for {format_distance(held.distance_m)} m, in use by {use}",
                refusal,
                held.distance_m,
                None,
                held.use,
            )
        if pending is not None:
            left = max(0.0, ATTESTATION_VALID_S - (self._clock() - pending.given_at))
            return AttestationView(
                True,
                True,
                f"attested clear for {format_distance(pending.distance_m)} m: good for one blade "
                f"engagement or one autonomous start ({math.ceil(left)} s left)",
                refusal,
                pending.distance_m,
                round(left, 1),
                None,
            )
        last = self._attestation_void_reason
        why = f" (the last one: {last})" if last else ""
        distance = format_distance(self.attestation_distance_m)
        return AttestationView(
            True,
            False,
            f"{ATTESTATION_REQUIRED}{why}: blade-on and every autonomous start are refused until "
            f"the operator attests the area clear for {distance} m (one use each; void after an "
            f"E-stop, a revoke or {ATTESTATION_VALID_S:g} s unused)",
            refusal,
            None,
            None,
            None,
        )
