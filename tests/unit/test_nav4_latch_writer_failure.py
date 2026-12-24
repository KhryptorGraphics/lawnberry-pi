"""A latch writer that cannot take the job never stops an E-stop from stopping (NAV-01).

``latch_estop`` runs BEFORE the relays (``TractorStopMixin.emergency_stop``: latch, then the
PTO and engine-kill relays, all before the first ``await``). It starts the off-loop database
write at
the edge. That start used to be unguarded: a ``RuntimeError("can't start new thread")`` from the
executor (the first stop of a process is the first submit; the unit runs under ``MemoryMax``), or
a store that could not be resolved, left the stop after the in-memory latch and BEFORE the PTO
relay, the engine-kill relay, the levers and the throttle. The machine kept running under a
stop that said it was latched.

Faults are injected at the writer (an executor whose ``submit`` raises, and a real executor whose
thread refuses to start); the tractor is the real service on the SIM bus.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from _tractor_fakes import alta_heard

from backend.src.core.globals import _safety_state
from backend.src.safety import estop_handler
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_service import TractorControlService


class DeadWriter(ThreadPoolExecutor):
    """An executor that cannot take a job (no thread can be started, or it was shut down)."""

    def submit(self, *_args, **_kwargs):
        raise RuntimeError("can't start new thread")


@pytest.fixture
def dead_writer(monkeypatch) -> DeadWriter:
    writer = DeadWriter(max_workers=1)
    monkeypatch.setattr(estop_handler, "_writer", writer)
    return writer


@pytest.fixture
def writer_threads(monkeypatch):
    """A fresh, cold writer whose thread can be made to fail to start: ``(executor, switch)``.

    ``switch["exhausted"]`` makes ``Thread.start`` raise for the writer's own threads only, exactly
    what a process out of threads sees; everything else keeps working.
    """
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="estop-latch-test")
    monkeypatch.setattr(estop_handler, "_writer", executor)
    switch = {"exhausted": False}
    real_start = threading.Thread.start

    def start(self, *args, **kwargs):
        if switch["exhausted"] and self.name.startswith("estop-latch-test"):
            raise RuntimeError("can't start new thread")
        return real_start(self, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", start)
    yield executor, switch
    switch["exhausted"] = False
    executor.shutdown(wait=True)


@pytest.fixture
def tractor(monkeypatch):
    svc = alta_heard(TractorControlService(config={"enabled": True}))
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    return svc


async def _mowing(svc: TractorControlService) -> None:
    """Engine running (charging voltage), blade on, levers forward, throttle up."""
    svc.authorize()
    svc.engine_running_voltage = 13.5
    svc.engine_running_sustain_s = 0.0
    svc.note_charging_voltage(14.2)
    assert svc.state.engine_running
    assert (await svc.engage_blade(True))["status"] == "ok"
    assert (await svc.set_throttle(0.8))["status"] == "ok"
    assert (await svc.set_levers(0.6, 0.6))["status"] == "ok"
    svc.engine_kill.set(True)


def _assert_stopped(svc: TractorControlService) -> None:
    assert _safety_state["emergency_stop_active"] is True
    assert svc.blade_pto.state is False and svc.state.blade_engaged is False
    assert svc.engine_kill.state is False
    assert svc.left_lever.value == 0.0 and svc.right_lever.value == 0.0
    assert svc.throttle.value == 0.0
    assert svc.state.authorized is False


def _stored_latch() -> dict | None:
    return estop_handler._store().load_estop_latch()


# ------------------------------------------------------------------- the writer itself


async def test_latch_estop_does_not_raise_when_the_writer_cannot_take_the_job(dead_writer):
    estop_handler.latch_estop("api")  # used to raise RuntimeError out of run_in_executor

    assert estop_handler.estop_active() is True
    assert "can't start new thread" in (estop_handler.latch_persist_error() or "")


async def test_latch_estop_does_not_raise_when_the_store_cannot_be_resolved(monkeypatch):
    def boom():
        raise OSError("persistence import exploded")

    monkeypatch.setattr(estop_handler, "_store", boom)

    estop_handler.latch_estop("api")  # _store() used to sit outside every guard

    assert estop_handler.estop_active() is True
    await estop_handler.latch_durable()
    assert "persistence import exploded" in (estop_handler.latch_persist_error() or "")


async def test_latch_durable_writes_the_row_itself_when_the_writer_could_not(dead_writer):
    estop_handler.latch_estop("api")
    assert _stored_latch() in (None, {"active": False, "reason": None})

    await estop_handler.latch_durable()  # after the outputs: the commit runs on the loop

    assert _stored_latch()["active"] is True
    assert estop_handler.latch_persist_error() is None


async def test_warm_up_reports_a_writer_that_cannot_start_and_does_not_raise(dead_writer):
    assert estop_handler.warm_up_latch_writer() is False
    assert "can't start new thread" in (estop_handler.latch_persist_error() or "")


# ------------------------------------------------------------------------------ the stops


async def test_a_tractor_estop_stops_every_output_when_the_latch_writer_cannot_start(
    dead_writer, tractor
):
    await _mowing(tractor)

    result = await tractor.emergency_stop(source="api")  # used to raise before any output

    assert result["status"] == "emergency_stop", result
    _assert_stopped(tractor)
    assert result["latch_persisted"] is True, "written on the loop after the outputs"
    assert _stored_latch()["active"] is True


async def test_the_shared_trigger_stops_the_tractor_when_the_latch_writer_cannot_start(
    dead_writer, tractor
):
    await _mowing(tractor)

    result = await estop_handler.trigger_emergency_stop("api")

    assert result["status"] == "emergency_stop", result
    _assert_stopped(tractor)


async def test_the_relays_open_even_when_starting_the_latch_write_blows_up(monkeypatch, tractor):
    """Nothing that can fail sits between the latch and the first output: the order is pinned.

    ``_persist_latch_off_loop`` is made to blow up (it cannot, by contract; this is the regression
    guard for whoever edits the sequence between the latch and the outputs).
    """
    await _mowing(tractor)

    def boom(*_a, **_k):
        raise RuntimeError("the latch queue exploded")

    monkeypatch.setattr(estop_handler, "_persist_latch_off_loop", boom)

    result = await tractor.emergency_stop(source="api")

    assert result["status"] == "emergency_stop", result
    _assert_stopped(tractor)
    assert result["latch_persisted"] is True, "written on the loop once the outputs were safe"
    assert _stored_latch()["active"] is True


# ----------------------------------------------------------------- a thread that cannot start


async def test_a_cold_writer_that_cannot_start_a_thread_is_reported_and_the_stop_still_stops(
    writer_threads, tractor
):
    _executor, switch = writer_threads
    switch["exhausted"] = True  # no warm-up ran: the first stop is the first submit
    await _mowing(tractor)

    result = await tractor.emergency_stop(source="api")

    assert result["status"] == "emergency_stop", result
    _assert_stopped(tractor)


async def test_a_warmed_writer_saves_the_latch_after_the_thread_budget_is_gone(
    writer_threads, tractor
):
    """The writer's thread is made at start-up (``warm_up_latch_writer``, called by the lifespan),
    so an E-stop never asks an exhausted process for a new one."""
    _executor, switch = writer_threads
    assert estop_handler.warm_up_latch_writer() is True
    switch["exhausted"] = True  # start-up is over; no thread can be made from now on
    await _mowing(tractor)

    result = await tractor.emergency_stop(source="api")

    assert result["status"] == "emergency_stop" and result["latch_persisted"] is True, result
    assert _stored_latch()["active"] is True
    _assert_stopped(tractor)
