"""The AI drive loop of NavigationService: start, the fix-gated inference loop, stop.

Moved unchanged out of ``navigation_service.py``; the methods run on NavigationService.
"""

import asyncio
import logging
import time
from datetime import UTC, datetime

from ..core.simulation import is_simulation_mode
from ..models import (
    NavigationMode,
)
from ..nav.home_route import HomeError, load_home
from ..nav.location_features import CoverageMap
from ..nav.motion_watch import MotionWatch
from .ai_inference_service import missing_model_input
from .navigation_obstacle import AI_SOURCE, limit_speeds

logger = logging.getLogger(__name__)

#: A model output that is not a finite number (``ActionPrediction.unusable``) stands the platform
#: down at once (blade off, levers neutral); this many in a row end the AI run (audit NAV-07).
MAX_CONSECUTIVE_UNUSABLE_PREDICTIONS = 5


class AiDriveMixin:
    """start/stop_ai_navigation, the inference loop and apply_ai_prediction."""

    #: Why the last ``start_ai_navigation`` refused, in words (None after a start).
    ai_start_refusal: str | None = None
    #: What the AI run's local frame starts at: ``home`` (the Home saved on the map), or the
    #: stand-in used without one (``fence_origin``, ``mower_position``, ``none``).
    ai_datum_source: str | None = None

    def _refuse_ai(self, reason: str) -> bool:
        """Log and keep why AI navigation does not start; False, for ``return``."""
        logger.error("Refusing AI navigation: %s", reason)
        self.ai_start_refusal = reason
        return False

    def _ai_input_missing(self, frame) -> bool:
        """True when ``frame`` lacks one of the model's inputs (``missing_model_input``).

        Such a frame is not inferred and nothing is filled in for it: the tick applies no
        prediction, so the levers go neutral as on any tick without one (and after
        ``ai_no_prediction_stop_s`` of them AI mode ends), and a prediction from a made-up IMU
        never fights the IMU-loss safe state (R29). Counted per reason in ``ai_input_skips``;
        ``ai_input_missing`` is the newest reason (None once a frame is complete).
        """
        missing = missing_model_input(frame)
        if missing is not None:
            self.ai_input_skips[missing] = self.ai_input_skips.get(missing, 0) + 1
            if missing != self.ai_input_missing:
                logger.warning("AI navigation: frame not inferred: %s", missing)
        self.ai_input_missing = missing
        return missing is not None

    async def start_ai_navigation(self) -> bool:
        """Start AI-controlled autonomous navigation.

        Enables the AI inference service to control steering, throttle,
        and blade based on VLA model predictions.

        Returns:
            True if AI mode started successfully. On False, ``ai_start_refusal`` says why.
        """
        from ..safety.estop_handler import estop_active
        from .ai_inference_service import get_ai_inference_service

        if estop_active():
            return self._refuse_ai("emergency stop active")
        unauthorized = self.authorization_blocker()
        if unauthorized:
            return self._refuse_ai(unauthorized)
        from .mission_service import current_mission_service

        missions = current_mission_service()
        driver = missions.driver() if missions is not None else None
        if driver is not None or self.ai_driving():  # only one thing may drive
            return self._refuse_ai(f"{driver or 'the AI loop'} is already driving")

        blocker = self.run_blocker()  # the engine, the battery, the interlocks
        if blocker:
            return self._refuse_ai(blocker.why)
        silent = self.obstacle_sensor_blocker()  # an obstacle itself is no refusal
        if silent:
            return self._refuse_ai(silent)

        # The same fix requirement as a mission: no position or heading, no motion.
        missing = self.fix_blocker()
        if missing:
            return self._refuse_ai(missing[1])

        # The same containment as a mission: no saved boundary, no AI driving.
        try:
            self._containment = self.load_containment()
        except Exception as exc:
            return self._refuse_ai(f"no mowing boundary can be checked ({exc})")
        here = self.navigation_state.current_position
        outside = self._containment.breach(here.latitude, here.longitude)
        if outside:  # a refused start, like a mission's: no latch for not having moved
            return self._refuse_ai(f"the mower is {outside}")
        # The operator's attestation (R17), last of the refusals, as for a mission.
        unattested = self.attestation_blocker()
        if unattested:
            return self._refuse_ai(unattested)

        ai_service = get_ai_inference_service()

        # Initialize AI service if needed
        if not ai_service.initialized:
            await ai_service.initialize()
            await ai_service.start()

        # Safety: never drive real motors from placeholder/simulated inference.
        # On hardware, require a real VLA model to be loaded before autonomy.
        sim_mode = is_simulation_mode()
        if not sim_mode and not getattr(ai_service, "_model_loaded", False):
            return self._refuse_ai(
                "no VLA model loaded (would drive motors from placeholder inference); "
                "deploy a model first"
            )

        # Enable AI control (on hardware: the camera service must run the model now)
        success = await ai_service.enable()
        if not success:
            why = getattr(ai_service, "not_ready_reason", None) or "it refused"
            return self._refuse_ai(f"the AI inference service could not be enabled: {why}")

        # The awaits above may have outlived a sensor or the attestation (an E-stop, a revoke,
        # its 60 s): look again, then take it with no await in between.
        late = self.obstacle_sensor_blocker() or self.attestation_blocker()
        if late:
            await ai_service.disable()
            return self._refuse_ai(late)

        self.ai_start_refusal = None

        self.navigation_state.navigation_mode = NavigationMode.AI
        self.navigation_state.target_velocity = 0.6  # Default AI velocity
        self._ai_velocity = 0.6
        self.navigation_state.operation_start_time = datetime.now(UTC)

        # Establish the local frame (yard datum) and a fresh coverage map for
        # this run, then start the inference loop.
        self._ai_datum = self._select_ai_datum()
        self._coverage = CoverageMap(self._ai_datum)
        self._reset_fix_gate()
        self._ai_holding = False
        self._ai_hold_since = None
        self._ai_idle_since = None
        self._watch = MotionWatch(self.max_speed)
        self.ai_stop_reason = None
        self._unusable_predictions = 0
        self._ai_task = asyncio.create_task(self._ai_inference_loop())
        self.claim_attestation("ai", self.ai_driving, source=AI_SOURCE)  # held while it runs

        logger.info(
            "Started AI-controlled navigation (datum=%s from %s)",
            self._ai_datum,
            self.ai_datum_source,
        )
        return True

    def _select_ai_datum(self) -> tuple[float, float]:
        """Local-frame origin: the Home saved on the map, else the geofence origin, else the
        current position; ``ai_datum_source`` names which. Must match the training datum
        (config/training.yaml yard_datum) for the location features to be in the same frame:
        only Home can."""
        try:
            home = load_home()
        except HomeError as exc:
            logger.warning("AI navigation: %s", exc)
            home = None
        boundaries = self.navigation_state.safety_boundaries
        cp = self.navigation_state.current_position
        if home is not None:
            self.ai_datum_source, datum = "home", home
        elif boundaries and boundaries[0]:
            origin = boundaries[0][0]
            self.ai_datum_source, datum = "fence_origin", (origin.latitude, origin.longitude)
        elif cp is not None:
            self.ai_datum_source, datum = "mower_position", (cp.latitude, cp.longitude)
        else:
            self.ai_datum_source, datum = "none", (0.0, 0.0)
        if home is None:
            logger.warning(
                "AI navigation: no Home on the map, so the local frame starts at the %s, "
                "which is not the frame the model was trained in",
                self.ai_datum_source.replace("_", " "),
            )
        return datum

    async def _ai_inference_loop(self) -> None:
        """Drive autonomous mowing from the VLA model.

        Each tick: build a live multi-modal frame, run inference with the current
        location features + causal coverage snapshot, apply the prediction, then
        (causally, after applying) mark the just-mowed cell. Every iteration is
        gated by the existing safety checks in ``apply_ai_prediction`` and stops
        on E-stop / mode change. A tick that applies no fresh prediction (no frame, a
        failed inference, low confidence, a hold) commands neutral: the PCA9685 holds
        its last pulse, so the last command must never outlive the tick that made it.
        """
        from .ai_inference_service import get_ai_inference_service
        from .perimeter_recorder import get_perimeter_recorder

        ai_service = get_ai_inference_service()
        recorder = get_perimeter_recorder()
        interval = 1.0 / max(self._ai_loop_hz, 0.1)
        logger.info("AI inference loop started at %.1f Hz", self._ai_loop_hz)

        try:
            while self.navigation_state.navigation_mode == NavigationMode.AI:
                loop_start = time.perf_counter()
                applied = drive = False
                try:
                    if self.authorization_blocker():  # also on ticks with no frame
                        await self._stop_platform()
                        self.halt_for_estop()
                        continue
                    drive = await self._ai_may_drive()  # also on ticks with no frame
                    if drive:
                        # The obstacle stop: a hold drives nothing and runs no inference, and
                        # (like a fix-gate hold) it is not the model going silent.
                        obstacle = self.obstacle_gate()
                        if obstacle.hold:
                            await self._obstacle_stand_down(obstacle)
                            drive = False
                    frame = await recorder.capture_frame() if drive else None
                    if frame is not None and self._ai_input_missing(frame):
                        frame = None  # not inferred: nothing is made up for a missing input
                    if frame is not None:
                        snapshot = self._coverage.snapshot() if self._coverage is not None else None
                        prediction = await ai_service.infer(
                            frame, coverage_grid=snapshot, datum=self._ai_datum
                        )
                        applied = await self.apply_ai_prediction(prediction)
                        # Causally record coverage only after the action is applied,
                        # when the blade is cutting and we have a usable RTK fix.
                        if (
                            applied
                            and self._coverage is not None
                            and prediction.blade
                            and frame.gps is not None
                            and frame.gps.latitude != 0.0
                            and frame.gps.longitude != 0.0
                        ):
                            self._coverage.mark(frame.gps.latitude, frame.gps.longitude)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # never let one bad tick kill the loop
                    logger.warning("AI inference tick failed: %s", exc)
                if applied:
                    self._ai_idle_since = None
                else:
                    # A hold that began between the loop's check and apply_ai_prediction's
                    # own (the guard stood the run down) counts as a hold too.
                    held = not drive or self._obstacle_stood_down
                    await self._ai_no_fresh_prediction(held_by_gate=held)

                elapsed = time.perf_counter() - loop_start
                await asyncio.sleep(max(0.0, interval - elapsed))
        except asyncio.CancelledError:
            logger.info("AI inference loop cancelled")
            raise
        finally:
            self._forget_obstacle_hold()
            # However the loop ends: levers neutral, PTO off, throttle idle.
            await self.safe_stop("ai_loop")

    async def _ai_no_fresh_prediction(self, held_by_gate: bool) -> None:
        """A tick that applied no fresh prediction: neutral levers now, and AI mode ends
        when such ticks have run for ``ai_no_prediction_stop_s``.

        A hold by the fix gate or the obstacle stop is not counted and restarts the count
        when it ends: the fix gate has its own grace and blade rule (``_ai_may_drive``), an
        obstacle hold lasts as long as the obstacle (blade off, levers neutral). Ending AI
        mode cancels this loop, whose ``finally`` is the safe stop: levers neutral, PTO off,
        throttle idle. Starting again is the operator's act; ``ai_stop_reason`` (in the
        navigation status) says why it ended.
        """
        await self._stop_platform()
        now = self._clock()
        if held_by_gate:
            self._ai_idle_since = None
            return
        if self._ai_idle_since is None:
            self._ai_idle_since = now
        if now - self._ai_idle_since < self.ai_no_prediction_stop_s:
            return
        await self._end_ai_run(
            f"no usable prediction for {self.ai_no_prediction_stop_s:g} s "
            "(no camera frame, a failed inference or low confidence)"
        )

    async def _end_ai_run(self, why: str) -> None:
        """End AI mode for good: blade off, levers neutral, throttle idle, and ``why`` for the
        operator, who alone starts it again. Cancels the loop, whose own end is the same stop."""
        self.ai_stop_reason = why
        logger.error("AI navigation: %s; stopping AI mode.", why)
        self.halt_for_estop()
        await self.safe_stop("ai_loop")

    async def _ai_may_drive(self) -> bool:
        """The guards of a mission leg for AI motion: False means no motion this tick.

        Whatever ends a mission (``run_blocker``) ends AI mode, on a held tick too.
        While the position or heading is missing (or degraded past the limit in force,
        or inside the hold-off after a loss) the levers go neutral once. A loss that
        adds up to the grace leaves AI mode, as a revoked authorisation does: starting
        again is the operator's act.
        """
        blocker = self.run_blocker()
        if blocker:
            await self._end_ai_run(blocker.why)
            return False
        may_drive, pause = self._fix_gate()
        if pause:
            await self._end_ai_run(pause[1])
            return False
        if not may_drive:
            if not self._ai_holding:
                self._ai_holding, self._ai_hold_since = True, self._clock()
                logger.warning("AI navigation: no usable position/heading; holding neutral.")
                await self._stop_platform()
            self._ai_hold_since = await self._blade_off_if_held(self._ai_hold_since)
            return False
        self._ai_holding = False
        # Inside the saved boundary (less the margin), outside every exclusion zone: a
        # breach latches the E-stop, which cancels this loop.
        return not await self._geofence_breach()

    def _ai_scale(self) -> float:
        """The speed the AI run was started with (``target_velocity`` for a rig that set the
        mode by hand): a hold's neutral must not leave the run driving at 0."""
        if self._ai_velocity is not None:
            return self._ai_velocity
        return self.navigation_state.target_velocity or 0.0

    def halt_for_estop(self) -> None:
        """Cancel the AI drive loop; called synchronously from the E-stop latch.

        Without this the loop keeps calling ``apply_ai_prediction`` (rejected
        while latched) and would move the levers again the moment the latch is
        cleared. AI navigation must be started again explicitly.
        """
        if self.navigation_state.navigation_mode in (NavigationMode.AI, NavigationMode.AI_ASSISTED):
            self.navigation_state.navigation_mode = NavigationMode.MANUAL
            self.navigation_state.target_velocity = 0.0
            self._ai_velocity = None
        if self._ai_task is not None and not self._ai_task.done():
            self._ai_task.cancel()

    async def stop_ai_navigation(self) -> bool:
        """Stop AI-controlled navigation and return to manual.

        Returns:
            True if AI mode stopped successfully.
        """
        from .ai_inference_service import get_ai_inference_service

        # Flip mode first so the loop's while-condition exits, then cancel it.
        self.navigation_state.navigation_mode = NavigationMode.MANUAL
        self.navigation_state.target_velocity = 0.0
        self._ai_velocity = None

        if self._ai_task is not None:
            self._ai_task.cancel()
            try:
                await self._ai_task
            except (asyncio.CancelledError, Exception):
                pass
            self._ai_task = None
        self._coverage = None
        self._ai_datum = None

        ai_service = get_ai_inference_service()
        await ai_service.disable()

        await self.safe_stop("ai_stop")  # levers neutral, PTO off, throttle idle

        logger.info("Stopped AI navigation, returning to manual mode")
        return True

    async def apply_ai_prediction(self, prediction: "ActionPrediction") -> bool:  # noqa: F821
        """Apply an AI action prediction to motor control.

        Called by the AI inference loop to execute predicted actions.
        Respects safety overrides and confidence thresholds.

        Args:
            prediction: ActionPrediction from VLA model.

        Returns:
            True if prediction was applied successfully.
        """
        if self.navigation_state.navigation_mode not in (
            NavigationMode.AI,
            NavigationMode.AI_ASSISTED,
        ):
            return False

        if self.authorization_blocker():
            # Revoked while the loop is live: neutral levers and leave AI mode,
            # so that authorising again does not restart the motion.
            logger.warning("Tractor authorisation lost - stopping AI navigation")
            await self._stop_platform()
            self.halt_for_estop()
            return False

        # A model run whose output is not a finite number is not a prediction: the confidence
        # gate below would drop it as "low confidence" with only the levers neutral, and the PTO
        # the last tick engaged would stay on (audit NAV-07). It is checked before the safety
        # override, which such a prediction also carries: a broken model is a hold, not a latch.
        if getattr(prediction, "unusable", False) is True:
            return await self._stand_down_for_unusable_prediction()
        self._unusable_predictions = 0

        from .tractor_service import get_tractor_service

        tractor = get_tractor_service()

        # A safety override is a stop, not a suggestion: it is honoured whatever the model's
        # confidence is (a low-confidence tick used to drop it with the rest).
        if prediction.safety_override:
            logger.warning("AI prediction has safety override - stopping")
            await tractor.emergency_stop()
            return True

        # Check confidence threshold
        if prediction.confidence < 0.5:
            logger.warning(f"AI prediction confidence too low: {prediction.confidence:.2f}")
            await self._stop_platform()  # not applied: never leave the last command standing
            return False

        # Motion needs a position and a heading, like a mission. The stops above
        # (authorisation, the model's own safety override) never wait for it.
        if not await self._ai_may_drive():
            return False
        # The obstacle stop (an attached guard): a hold applies nothing, blade off and levers
        # neutral; otherwise the forward lever demand is capped below.
        obstacle = self.obstacle_gate()
        if obstacle.hold:
            await self._obstacle_stand_down(obstacle)
            return False
        self._obstacle_released()

        if tractor.enabled:
            # Zero-turn mower: twin drive levers + blade PTO. Interlocks (engine
            # running, authorized) in the service gate actual motion.
            cmd = prediction.to_tractor_command()
            scale = self._ai_scale()
            # TractorCommand's ge=/le= fields reject out-of-range values instead
            # of clamping, and assignment isn't re-validated, so clamp by hand.
            cmd.left_lever = max(-1.0, min(1.0, cmd.left_lever * scale))
            cmd.right_lever = max(-1.0, min(1.0, cmd.right_lever * scale))
            cmd.left_lever, cmd.right_lever = limit_speeds(
                cmd.left_lever, cmd.right_lever, obstacle.lever_cap
            )
            cmd.blade_engaged = self._blade_now(tractor, cmd.blade_engaged)
            blocker = await self.drive(cmd, AI_SOURCE)
            if blocker:
                await self._end_ai_run(blocker.why)
            return blocker is None

        # Differential-drive path: convert prediction to left/right motor speeds.
        motor_commands = prediction.to_motor_commands()
        scale = self._ai_scale()
        left_speed = motor_commands["left_speed"] * scale
        right_speed = motor_commands["right_speed"] * scale
        left_speed, right_speed = limit_speeds(left_speed, right_speed, obstacle.cap_mps)

        await self.set_speed(left_speed, right_speed)

        return True

    async def _stand_down_for_unusable_prediction(self) -> bool:
        """A NaN or infinite model output: blade off, then levers neutral; the run ends if it
        goes on.

        A prediction that could not be read says nothing about what the last command should
        have been: neither its blade nor its levers may stay in force. A single bad tick is a
        hold; ``MAX_CONSECUTIVE_UNUSABLE_PREDICTIONS`` of them in a row end the run (the
        operator starts it again once the model is fixed). It is not an E-stop: nothing latches
        and no clear is needed. Returns ``False``: nothing was applied.
        """
        from .tractor_service import get_tractor_service

        self._unusable_predictions += 1
        count = self._unusable_predictions
        logger.error(
            "AI model output is not a finite number (%d in a row): standing the platform down",
            count,
        )
        tractor = get_tractor_service()
        if tractor.enabled and tractor.state.blade_engaged:
            result = await tractor.engage_blade(False, source="navigation")
            if not isinstance(result, dict) or result.get("status") != "ok":
                # An unconfirmed blade-off is escalated like every other stop-like path.
                await self.safe_stop("ai_unusable_prediction")
        await self._stop_platform()  # levers neutral; an unconfirmed neutral is escalated
        if count >= MAX_CONSECUTIVE_UNUSABLE_PREDICTIONS:
            self._unusable_predictions = 0
            await self._end_ai_run(
                f"the AI model output was not a finite number {count} times in a row"
            )
        return False
