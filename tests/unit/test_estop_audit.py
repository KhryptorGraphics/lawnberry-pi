"""E-stop audit trail: one row when the latch is set, one when it is cleared."""

from __future__ import annotations

import asyncio
import time
import types
from datetime import datetime

import pytest

from backend.src.core.persistence import PersistenceLayer
from backend.src.safety import estop_handler
from backend.src.safety.estop_handler import (
    clear_emergency_stop,
    estop_active,
    latch_estop,
    trigger_emergency_stop,
    unlatch_estop,
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    layer = PersistenceLayer(str(tmp_path / "audit.db"))
    monkeypatch.setattr(estop_handler, "_latch_store", layer)
    return layer


def _rows(layer) -> list[dict]:
    rows = [r for r in layer.load_audit_logs(limit=100) if r["action"].startswith("estop.")]
    return rows[::-1]  # oldest first


def test_a_latch_writes_one_row_with_reason_entry_point_and_time(store):
    latch_estop("tilt_detected")
    latch_estop("operator")  # already latched: not an edge, no second row
    (row,) = _rows(store)
    assert row["action"] == "estop.latch" and row["resource"] == "estop"
    details = row["details"]
    assert details["reason"] == "tilt_detected"
    assert (
        details["source"]
        == "test_estop_audit.test_a_latch_writes_one_row_with_reason_entry_point_and_time"
    )
    assert datetime.fromisoformat(details["at"]).tzinfo is not None


def test_a_clear_writes_one_row_with_who_when_and_how_long(store, monkeypatch):
    # The handler's own clock only: patching the shared ``time.time`` also fed logging and
    # asyncio, which used up a two-value iterator (StopIteration) before the clear read it.
    now = [1000.0]
    clock = types.SimpleNamespace(**{n: getattr(time, n) for n in dir(time) if not n[0] == "_"})
    clock.time = lambda: now[0]
    monkeypatch.setattr(estop_handler, "time", clock)
    latch_estop("operator")
    now[0] = 1012.5
    unlatch_estop(cleared_by="operator at the dashboard")
    unlatch_estop()  # already clear: no row
    latch, clear = _rows(store)
    assert latch["action"] == "estop.latch" and clear["action"] == "estop.clear"
    details = clear["details"]
    assert details["cleared_by"] == "operator at the dashboard"
    assert details["latched_s"] == 12.5 and details["reason"] == "operator"
    assert datetime.fromisoformat(details["at"]).timestamp() == 1012.5


async def test_the_operator_clear_writes_exactly_one_row_naming_its_caller(store):
    await trigger_emergency_stop("operator")
    await clear_emergency_stop()  # also reaches unlatch_estop through the tractor
    actions = [r["action"] for r in _rows(store)]
    assert actions == ["estop.latch", "estop.clear"]
    clear = _rows(store)[-1]["details"]
    assert clear["cleared_by"].startswith("test_estop_audit.")
    assert isinstance(clear["latched_s"], float)


async def test_on_the_loop_the_audit_row_is_written_off_it_and_awaited_by_the_stop(store):
    await trigger_emergency_stop("watchdog_timeout")
    (row,) = _rows(store)  # durable when the stop returns
    assert row["details"]["reason"] == "watchdog_timeout"


def test_a_latch_restored_after_restart_has_no_duration(store):
    store.save_estop_latch(True, "operator")
    assert estop_handler.restore_latch() is True
    assert _rows(store) == []  # the same latch as before the restart: no new row
    unlatch_estop(cleared_by="operator")
    (clear,) = _rows(store)
    assert clear["details"]["latched_s"] is None and clear["details"]["reason"] == "operator"


class _NoAudit:
    """Keeps the latch row; every audit write fails."""

    def __init__(self):
        self.row = None

    def save_estop_latch(self, active, reason=None):
        self.row = {"active": bool(active), "reason": reason}

    def load_estop_latch(self):
        return self.row

    def add_audit_log(self, *args, **kwargs):
        raise OSError("disk full")


async def test_audit_storage_failing_does_not_prevent_latch_or_clear(monkeypatch, caplog):
    broken = _NoAudit()
    monkeypatch.setattr(estop_handler, "_latch_store", broken)
    result = await trigger_emergency_stop("operator")  # on the loop
    assert estop_active() and result["status"] == "emergency_stop"
    assert broken.row == {"active": True, "reason": "operator"}  # the latch row still landed
    await clear_emergency_stop()
    assert not estop_active() and broken.row == {"active": False, "reason": None}
    latch_estop("again")  # and without a loop-side wait
    await asyncio.sleep(0)
    assert estop_active()
    assert "audit row" in caplog.text


def test_a_store_without_an_audit_log_does_not_prevent_latch_or_clear(monkeypatch):
    class LatchOnly:
        def save_estop_latch(self, *a, **k):
            raise OSError("disk full")

    monkeypatch.setattr(estop_handler, "_latch_store", LatchOnly())
    latch_estop("operator")
    assert estop_active()
    unlatch_estop()
    assert not estop_active()
