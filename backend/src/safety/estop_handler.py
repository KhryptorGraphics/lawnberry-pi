from __future__ import annotations

"""Emergency stop handler (T030).

Immediate, thread-safe revocation of motor authorization, plus the ONE
software E-stop latch. There is no hardware watchdog or physical E-stop on
this machine, so every stop entry point funnels through the functions below.

The latch itself is ``core.globals._safety_state["emergency_stop_active"]``
(the flag telemetry already reports). ``RobotState.navigation_mode`` and
``TractorState.emergency_stop_active`` are derived views of it, never
independent states.
"""

import asyncio  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from typing import Any  # noqa: E402

from ..core.globals import _safety_state  # noqa: E402
from .motor_authorization import MotorAuthorization  # noqa: E402

logger = logging.getLogger(__name__)


# Persistence store for the latch. None = the process-wide ``core.persistence``
# layer (resolved lazily); tests point this at a temporary database.
_latch_store = None

UNREADABLE_LATCH_REASON = "persisted latch unreadable"

_latch_reason: str | None = None
# Wall-clock time of the latch edge; None for a latch restored after a restart.
_latched_at: float | None = None
AUDIT_LATCH = "estop.latch"
AUDIT_CLEAR = "estop.clear"
_persist_lock = threading.Lock()
# The off-loop write started by the last latch edge; stop flows await it.
_persist_future: asyncio.Future | None = None
# One dedicated writer thread for the latch rows (created lazily, started at boot by
# ``warm_up_latch_writer``), so a stop never needs a new thread. Tests replace it.
_writer: ThreadPoolExecutor | None = None
# An edge whose write could not be handed to the writer: ``latch_durable`` writes it.
_pending_edge: tuple[str, dict[str, Any]] | None = None
# Why the last latch write did not land (None when it did).
_persist_error: str | None = None


class EstopClearRefused(RuntimeError):
    """The latch may not be cleared while a stop-class interlock is still active."""


def estop_active() -> bool:
    """True while the shared E-stop latch is set."""
    return bool(_safety_state.get("emergency_stop_active", False))


def latch_reason() -> str | None:
    """Why the latch is set (None while clear)."""
    return _latch_reason if estop_active() else None


def _store():
    if _latch_store is not None:
        return _latch_store
    from ..core.persistence import persistence

    return persistence


def _persist_latch(store: Any) -> str | None:
    """Write the CURRENT latch state so a backend restart comes up in the same state.

    Writes what is true when it runs, not what was true when it was queued, so a
    late write from the worker thread can never overwrite a newer state. Called
    after the in-memory latch is set: a database error is logged and returned,
    never raised, because it must never stop a stop.
    """
    with _persist_lock:
        active = estop_active()
        try:
            if store is None:
                store = _store()
            store.save_estop_latch(active, _latch_reason if active else None)
            return None
        except Exception as exc:
            logger.exception("E-stop: could not persist the latch (active=%s)", active)
            return repr(exc)


def _entry_point() -> str:
    """``module.function`` of the first caller outside this module: who asked."""
    try:
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_filename == __file__:
            frame = frame.f_back
        if frame is None:
            return "unknown"
        module = str(frame.f_globals.get("__name__", "unknown")).rsplit(".", 1)[-1]
        return f"{module}.{frame.f_code.co_name}"
    except Exception:  # the audit detail must never cost a stop
        return "unknown"


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).isoformat()


def _write_edge(store: Any, action: str, details: dict[str, Any]) -> None:
    """The latch row, then one audit row for the edge. Never raises.

    ``details`` was captured at the edge (the latch row is the CURRENT state, the
    audit row is the event). ``store`` None resolves the store here. A store that
    cannot take the row is logged and recorded (``latch_persist_error``): the
    audit trail must never stop a stop or a clear.
    """
    global _persist_error
    error = _persist_latch(store)
    try:
        (store if store is not None else _store()).add_audit_log(
            action, resource="estop", details=details
        )
    except Exception:
        logger.exception("E-stop: could not write the %s audit row (%s)", action, details)
    _persist_error = error


def _latch_writer() -> ThreadPoolExecutor:
    global _writer
    if _writer is None:
        _writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="estop-latch")
    return _writer


def warm_up_latch_writer() -> bool:
    """Start the latch writer's thread now (lifespan start-up). Never raises.

    The first stop of a process would otherwise be the first submit, and a process
    out of threads (``MemoryMax``) cannot start one then. With the thread made at
    start-up the stop reuses it. Returns False (and records why) when it cannot.
    """
    global _persist_error
    try:
        _latch_writer().submit(lambda: None).result(timeout=5.0)
        return True
    except Exception as exc:
        _persist_error = f"latch writer could not start: {exc!r}"
        logger.exception("E-stop: the latch writer could not be started")
        return False


def latch_persist_error() -> str | None:
    """Why the last latch write did not land; None when it did."""
    return _persist_error


def _persist_latch_off_loop(action: str, details: dict[str, Any]) -> None:
    """Persist without blocking the event loop (the SQLite commit can take seconds).

    With a running loop the writes go to the latch writer's thread, started here
    at the latch edge so no caller can forget it; ``latch_durable`` waits for
    them. Without a loop (CLI, sync tests) they are written before returning.

    Never raises (NAV-01): this runs inside ``latch_estop``, BEFORE the relays.
    A writer that cannot take the job (no thread can be started, executor shut
    down) or a store that cannot be resolved leaves the edge pending, and
    ``latch_durable`` writes it on the loop once the outputs are safe.
    """
    global _persist_future, _pending_edge
    _persist_future = None
    try:
        store = _store()  # resolved on the caller's thread
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            _write_edge(store, action, details)
            return
        _persist_future = loop.run_in_executor(_latch_writer(), _write_edge, store, action, details)
        _pending_edge = None
    except Exception as exc:
        _record_unstarted_write(action, details, exc)


async def latch_durable() -> None:
    """Wait until the write started by the last latch edge has finished.

    An edge the writer could not take is written here, on the loop: callers await
    this after the outputs are safe, so the commit cannot delay them.
    """
    global _pending_edge
    pending, _pending_edge = _pending_edge, None
    if pending is not None:
        _write_edge(None, *pending)
        return
    fut = _persist_future
    if fut is None or fut.done() or fut.get_loop() is not asyncio.get_running_loop():
        return
    await asyncio.shield(fut)


def restore_latch() -> bool:
    """Re-latch at startup if the previous process ended latched.

    Fails SAFE: no row means clear; a row that cannot be read or is not a
    well-formed ``{"active": bool}`` means come up latched.
    """
    global _latch_reason
    try:
        saved = _store().load_estop_latch()
        if saved is None:
            return False
        active = saved["active"]
        if not isinstance(active, bool):
            raise ValueError(f"latch row has a non-boolean 'active': {active!r}")
        reason = saved.get("reason")
    except Exception:
        logger.exception("E-stop: could not read the persisted latch; starting LATCHED")
        _safety_state["emergency_stop_active"] = False  # force the edge: record the reason
        latch_estop(UNREADABLE_LATCH_REASON)
        return True
    if not active:
        return False
    # Same state as before the restart: the stored row (and its reason) is left as it is,
    # and no audit row is written (the latch edge was recorded by the previous process).
    _set_latch()
    _latch_reason = reason or "unknown"
    logger.warning("EMERGENCY STOP latch restored after restart (reason=%s)", _latch_reason)
    return True


def halt_autonomy(revoked: str | None = None) -> None:
    """Stop every loop that would command motion again once the latch clears.

    Synchronous on purpose (runs inside ``latch_estop``, and inside the
    tractor's ``revoke``): a running mission is parked as ``paused`` and its
    task cancelled, the AI drive loop is cancelled. Neither restarts by itself;
    the operator must resume or start explicitly. ``revoked`` says why the
    authorisation went when the cause is not an E-stop.
    """
    try:
        from ..services.mission_service import current_mission_service

        missions = current_mission_service()
        if missions is not None:
            missions.halt_for_estop() if revoked is None else missions.halt_unauthorized(revoked)
    except Exception:
        logger.exception("E-stop: could not halt the running mission")
    try:
        from ..services.navigation_service import NavigationService

        nav = NavigationService._instance
        if nav is not None:
            nav.halt_for_estop()
    except Exception:
        logger.exception("E-stop: could not halt AI navigation")


def _set_latch() -> None:
    """In-memory latch, autonomy halt and RobotState label. No I/O."""
    _safety_state["emergency_stop_active"] = True  # first: nothing may precede the latch
    halt_autonomy()
    try:  # the label is cosmetic; it must never abort the caller's safing sequence
        from ..core.robot_state_manager import get_robot_state_manager
        from ..models.robot_state import NavigationMode

        get_robot_state_manager().get_state().navigation_mode = NavigationMode.EMERGENCY_STOP
    except Exception:
        logger.exception("E-stop: could not set the RobotState label")


def latch_estop(reason: str = "unknown") -> None:
    """Set the latch and its RobotState label. Synchronous, no actuation.

    Callers that stop hardware must call this BEFORE their first ``await`` so
    no command can slip in between the decision to stop and the latch.

    The halt may cancel the task that is calling (a mission that raises its own
    stop), so whatever the caller does next must not depend on that task
    surviving its next ``await``: see ``TractorControlService.emergency_stop``.
    On an edge the database writes (the latch row and one ``estop.latch`` audit
    row: reason, entry point, time) are started off the event loop; stop flows
    ``await latch_durable()`` after the actuators are safe.
    """
    global _latch_reason, _latched_at
    was_active = estop_active()
    if not was_active:
        _latch_reason = reason
    _set_latch()
    if not was_active:
        logger.warning("EMERGENCY STOP latched (reason=%s)", reason)
        _latched_at = time.time()
        details = {"reason": reason, "source": _entry_point(), "at": _iso(_latched_at)}
        try:  # the latch is set; nothing here may keep the caller from its outputs
            _persist_latch_off_loop(AUDIT_LATCH, details)
        except Exception as exc:
            _record_unstarted_write(AUDIT_LATCH, details, exc)


def _record_unstarted_write(action: str, details: dict[str, Any], exc: Exception) -> None:
    global _pending_edge, _persist_error
    _persist_error = f"latch write not started: {exc!r}"
    _pending_edge = (action, details)
    logger.exception("E-stop: the latch write could not be started; written after the stop")


def unlatch_estop(cleared_by: str | None = None, note: str | None = None) -> None:
    """Clear the latch; the RobotState label drops back to IDLE.

    Unconditional. Operator-facing clears go through ``clear_emergency_stop``,
    which refuses while a stop-class interlock is still active or a stop is still
    driving the outputs. On an edge one ``estop.clear`` audit row is written:
    ``cleared_by`` (the calling ``module.function`` when the caller does not say),
    the operator's ``note``, the time, the reason that was latched and how long it
    was latched (None for a latch restored after a restart, whose start is not known).
    """
    global _latched_at
    was_active = estop_active()
    reason, since = _latch_reason, _latched_at
    _safety_state["emergency_stop_active"] = False
    if was_active:
        _latched_at = None
        now = time.time()
        details = {
            "cleared_by": cleared_by or _entry_point(),
            "at": _iso(now),
            "reason": reason,
            "latched_s": round(now - since, 3) if since is not None else None,
        }
        if note:
            details["note"] = note
        # Synchronous: a clear is not time-critical.
        _write_edge(None, AUDIT_CLEAR, details)
    try:
        from ..core.robot_state_manager import get_robot_state_manager
        from ..models.robot_state import NavigationMode

        st = get_robot_state_manager().get_state()
        if st.navigation_mode == NavigationMode.EMERGENCY_STOP:
            st.navigation_mode = NavigationMode.IDLE
    except Exception:
        logger.exception("E-stop clear: could not reset the RobotState label")


_stop_tasks: set[asyncio.Task] = set()  # strong references: a caller may be destroyed


async def run_to_completion(coro: Any) -> Any:
    """Run ``coro`` in its own task and wait for it, whatever happens to the caller.

    A stop raised from inside a mission or the AI loop cancels that very task
    (``latch_estop`` halts autonomy), a task's ``finally`` can be cancelled a
    second time (abort after pause), and either cancellation lands on the next
    ``await``. A stop therefore runs in a task of its own; the caller's
    cancellation is held until it has finished and then re-raised.
    """
    task = asyncio.get_running_loop().create_task(coro)
    _stop_tasks.add(task)
    task.add_done_callback(_stop_tasks.discard)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            break  # the task's own failure; re-raised by result() below
    if cancelled:
        raise asyncio.CancelledError
    return task.result()


async def trigger_emergency_stop(reason: str = "operator") -> dict[str, Any]:
    """Latch, then safe the tractor actuators. Returns the tractor's safing result.

    ``status`` is ``emergency_stop`` when every actuator was confirmed safe and
    ``partial`` (with ``failed``) when one was not; the latch holds either way.
    """
    latch_estop(reason)
    try:
        from ..services.tractor_service import get_tractor_service

        # Runs regardless of tractor.enabled: off/neutral is the safe direction.
        return await get_tractor_service().emergency_stop()
    except Exception:
        logger.exception("E-stop: tractor safing failed")
        return {"status": "partial", "failed": ["tractor_service"]}
    finally:
        await latch_durable()


async def levers_neutral_or_estop(tractor: Any, source: str) -> bool:
    """Send neutral levers; a refused or failed write is logged and escalated to the E-stop.

    The PCA9685 holds its last pulse, so a neutral that did not land must never
    be swallowed. Escalates once: while the latch is already set it only logs.
    Bounded like the stop writes (one timeout per lever): on a hung bus the
    call returns and escalates, and the neutral it queued still lands later.
    """
    limit = 2 * float(getattr(tractor, "safing_write_timeout_s", 0.5))
    write = asyncio.ensure_future(tractor.set_levers(0.0, 0.0, source=source))
    write.add_done_callback(lambda t: t.cancelled() or t.exception())
    try:
        result = await asyncio.wait_for(asyncio.shield(write), limit)
        if result.get("status") == "ok":
            return True
        why = str(result.get("reason"))
    except TimeoutError:
        why = f"not confirmed in {limit:.1f} s"
    except Exception as exc:
        why = repr(exc)
    logger.error("Neutral lever command NOT CONFIRMED (%s; source=%s)", why, source)
    if not estop_active():
        await trigger_emergency_stop(f"neutral_not_confirmed:{source}")
    return False


def stop_failure_detail(result: dict[str, Any]) -> str | None:
    """One operator-readable line when a stop was not fully confirmed, else None."""
    if result.get("status") != "partial":
        return None
    failed = ", ".join(result.get("failed") or ["unknown"])
    return (
        f"Emergency stop latched, but not confirmed for: {failed}. "
        "Treat the mower as still live and stop it at the machine."
    )


def clear_blockers() -> list[str]:
    """Stop-class interlocks that are still active (the clear is refused while any is)."""
    try:
        from .safety_triggers import get_safety_trigger_manager

        return get_safety_trigger_manager().active_stop_interlocks()
    except Exception:
        logger.exception("E-stop clear: could not read the interlocks; refusing the clear")
        return ["interlock_state_unavailable"]


def stop_in_flight() -> str | None:
    """Why a clear would undo a stop that is still driving the outputs, else None.

    A stop that is running (or that could not confirm an output and is being
    re-asserted) has just set the latch; a clear arriving in that window would
    release it while the outputs are still moving (SEC-12). Fails closed.
    """
    try:
        from ..services.tractor_service import get_tractor_service

        tractor = get_tractor_service()
        if not tractor.stop_pending:
            return None
        outputs = ", ".join(sorted(tractor._unconfirmed)) or "the stop that is running"
        return f"a stop is still driving the outputs ({outputs})"
    except Exception:
        logger.exception("E-stop clear: could not read the tractor stop state; refusing")
        return "the tractor stop state cannot be read"


async def clear_emergency_stop(
    cleared_by: str | None = None, note: str | None = None
) -> dict[str, Any]:
    """Explicit operator clear of the one latch (tractor stays de-authorized).

    Raises ``EstopClearRefused`` while a stop-class interlock is still active
    (its trigger is edge-based, so clearing under it would never re-latch) and
    while a stop is still driving the outputs. ``cleared_by`` and the operator's
    ``note`` go into the audit row; without ``cleared_by`` the row names the
    caller. Returns the tractor's clear result (``blade_hold`` says what the
    clear did not release).
    """
    blockers = clear_blockers()
    if (pending := stop_in_flight()) is not None:
        blockers.append(pending)
    if blockers:
        raise EstopClearRefused(", ".join(blockers))
    unlatch_estop(cleared_by or _entry_point(), note)
    try:
        from ..services.tractor_service import get_tractor_service

        return await get_tractor_service().clear_emergency()
    except Exception as exc:
        logger.exception("E-stop clear: tractor clear failed")
        return {"status": "ok", "blade_hold": None, "tractor_clear_error": repr(exc)}


class EstopHandler:
    def __init__(self, auth: MotorAuthorization) -> None:
        self._auth = auth
        self._last_reason: str | None = None

    def trigger_estop(self, reason: str = "unknown") -> None:
        self._last_reason = reason
        # Immediate disable
        self._auth.revoke()

    @property
    def last_reason(self) -> str | None:
        return self._last_reason
