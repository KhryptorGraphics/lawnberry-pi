"""What runs by itself, and what a stop calls, does not hold the event loop.

The tilt check runs on the loop every 50 ms and has 200 ms to stop the blade; the E-stop path has
100 ms. Each test makes the disk, the database or a program slow and measures the loop.
"""

from __future__ import annotations

import asyncio
import base64
import json
import linecache
import logging
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import bcrypt
import httpx
import pytest
from fastapi import FastAPI
from uvicorn.logging import AccessFormatter, DefaultFormatter

from backend.src.core import observability as observability_module
from backend.src.core import persistence as persistence_module
from backend.src.core import tls_status
from backend.src.core.observability import LogConfig, ObservabilityManager
from backend.src.core.persistence import PersistenceLayer
from backend.src.nav import gps_degradation
from backend.src.nav.gps_degradation import GPSDegradationMonitor, GPSPolicy
from backend.src.safety import loop_delay
from backend.src.safety.loop_delay import LoopDelayWatch
from backend.src.safety.obstacle_stop import ObstacleStopMonitor
from backend.src.services import auth_service, websocket_topics
from backend.src.services.capture_service import CaptureService
from backend.src.services.halow_link_service import HaLowLinkConfig, HaLowLinkService
from backend.src.services.websocket_hub import WebSocketHub
from tests.unit.loop_gap import longest_gap

LATE_S = 0.3  # what the slow disk takes
HELD_S = 0.1  # the E-stop path's limit


# ---- capture ---------------------------------------------------------------------------------


async def _frames(count: int):
    for n in range(count):
        yield {
            "data": base64.b64encode(b"jpeg %d" % n).decode(),
            "metadata": {"sequence_number": n, "width": 1, "height": 1},
        }
    await asyncio.Event().wait()


@pytest.fixture
def slow_writes(monkeypatch):
    real = Path.write_bytes

    def late(self: Path, data: bytes) -> int:
        time.sleep(LATE_S)
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", late)


async def test_a_capture_frame_on_a_slow_disk_does_not_hold_the_loop(tmp_path, slow_writes):
    service = CaptureService(tmp_path, frame_source=lambda: _frames(3))
    await service.start_session("s")
    longest, _ = await longest_gap(asyncio.sleep(2 * LATE_S))
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    longest, _ = await longest_gap(service.stop_session())
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    [session] = (tmp_path / "captures").iterdir()
    rows = [json.loads(line) for line in (session / "camera.jsonl").read_text().splitlines()]
    assert rows and {r["path"] for r in rows} == {
        f"frames/{p.name}" for p in (session / "frames").iterdir()
    }, "a picture without a row, or a row without a picture"


async def test_a_lever_command_does_not_wait_for_the_capture_file(tmp_path):
    tractor = SimpleNamespace(on_change=None)
    service = CaptureService(
        tmp_path, tractor_provider=lambda: tractor, frame_source=lambda: _frames(0), flush_every=1
    )
    await service.start_session("s")
    file = service._writers["commands"]._fh
    slow = SimpleNamespace(
        writelines=lambda rows: (time.sleep(LATE_S), file.writelines(rows)),
        flush=file.flush,
        close=file.close,
    )
    service._writers["commands"]._fh = slow
    started = time.perf_counter()
    tractor.on_change("levers", {"left": 0.4, "right": -0.1}, "teleop")
    assert time.perf_counter() - started < HELD_S
    await service.stop_session()
    [session] = (tmp_path / "captures").iterdir()
    rows = [json.loads(line) for line in (session / "commands.jsonl").read_text().splitlines()]
    assert [r["left"] for r in rows if r["kind"] == "change"] == [0.4]


async def test_a_full_disk_ends_the_capture_stream_and_is_reported(tmp_path, monkeypatch):
    def full(self: Path, data: bytes) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", full)
    service = CaptureService(tmp_path, frame_source=lambda: _frames(3))
    await service.start_session("s")
    async with asyncio.timeout(5):
        while service.status()["camera_error"] is None:
            await asyncio.sleep(0.01)
    assert "No space left" in service.status()["camera_error"]
    await service.stop_session()


# ---- audit rows ------------------------------------------------------------------------------


@pytest.fixture
def database(tmp_path, monkeypatch) -> PersistenceLayer:
    return PersistenceLayer(str(tmp_path / "audit.db"))


async def test_an_audit_row_does_not_wait_for_a_busy_database(database):
    """A stop writes one. Another connection holding the database blocks a commit for up to 30 s."""
    other = sqlite3.connect(database.db_path, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")

    async def stop_twice():
        for n in range(2):
            details = {"n": n}
            database.add_audit_log("control.emergency_stop", client_id="10.0.0.9", details=details)
            details["n"] = "changed later"
        await asyncio.sleep(LATE_S)

    before = time.time()
    longest, _ = await longest_gap(stop_twice())
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    other.rollback()
    other.close()
    rows = await asyncio.to_thread(database.load_audit_logs)
    assert [r["details"] for r in rows] == [{"n": 1}, {"n": 0}], "newest first, as they were asked"
    assert rows[0]["client_id"] == "10.0.0.9"
    at = time.mktime(time.strptime(rows[0]["timestamp"], "%Y-%m-%d %H:%M:%S")) - time.timezone
    assert -1 <= at - before <= 1, "the time of the stop, not of the late write"


def test_without_a_loop_the_row_is_there_when_the_call_returns(database):
    database.add_audit_log("settings.update", resource="r")
    with sqlite3.connect(database.db_path) as conn:
        row = conn.execute("SELECT action, resource, details_json, timestamp FROM audit_logs")
        action, resource, details, at = row.fetchone()
    assert (action, resource, details) == ("settings.update", "r", "{}")
    time.strptime(at, "%Y-%m-%d %H:%M:%S")


async def test_a_lost_audit_row_is_logged(database, monkeypatch, caplog):
    def broken(row):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(database, "_insert_audit_row", broken)
    database.add_audit_log("control.emergency_stop")
    await asyncio.to_thread(persistence_module._AUDIT.submit(lambda: None).result)
    assert "An audit row could not be written" in caplog.text


# ---- the periodic services -------------------------------------------------------------------


async def test_telemetry_goes_on_when_the_remote_access_files_come_late(monkeypatch):
    """The telemetry loop reads the sensors, so it may not wait for a disk either."""
    said = websocket_topics.RemoteAccessStatus(
        provider="ngrok", configured_provider="ngrok", enabled=True, active=True
    )

    def late(path, **kwargs):
        time.sleep(LATE_S)
        return said

    monkeypatch.setattr(websocket_topics.RemoteAccessService, "load_status_from_disk", late)
    hub = WebSocketHub()
    sent = []

    async def keep(topic, data):
        if topic == "system.connectivity":
            sent.append((time.perf_counter(), data["remote_access_active"]))

    monkeypatch.setattr(hub, "broadcast_to_topic", keep)

    async def broadcasts():
        while not sent or not sent[-1][1]:
            await hub._broadcast_additional_topics({})

    longest, _ = await longest_gap(asyncio.wait_for(broadcasts(), timeout=20))
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    assert sent[0][1] is False and sent[-1][1] is True, "first unknown, then what the file says"
    assert len(sent) >= 3, "the broadcasts waited for the disk"


async def test_telemetry_goes_on_while_the_wifi_driver_scans(monkeypatch):
    """The kernel answers a read of /proc/net/wireless when the driver is free again: 12 s seen."""

    def late():
        time.sleep(LATE_S)
        return "wlan0", -56

    monkeypatch.setattr(websocket_topics, "wireless_signal", late)
    hub = WebSocketHub()
    sent = []

    async def keep(topic, data):
        if topic == "system.connectivity":
            sent.append(data["wifi_signal_strength"])

    monkeypatch.setattr(hub, "broadcast_to_topic", keep)

    async def broadcasts():
        while not sent or sent[-1] != -56:
            await hub._broadcast_additional_topics({})

    longest, _ = await longest_gap(asyncio.wait_for(broadcasts(), timeout=20))
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    assert len(sent) >= 3, "the broadcasts waited for the driver"


async def test_the_gps_check_does_not_wait_for_its_policy_file(monkeypatch):
    """The check that takes an autonomous mower back to manual uses the policy it read last."""
    saved = GPSPolicy(max_accuracy_m=0.25)

    def late() -> GPSPolicy:
        time.sleep(LATE_S)
        return saved

    monkeypatch.setattr(gps_degradation, "load_gps_policy", late)
    monitor = GPSDegradationMonitor()
    monitor.cfg.check_interval_s = 0.02
    checks: list[GPSPolicy] = []
    monkeypatch.setattr(monitor, "_tick", checks.append)
    await monitor.start()
    longest, _ = await longest_gap(asyncio.sleep(3 * LATE_S))
    await monitor.stop()
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    assert checks[0] == GPSPolicy() and checks[-1] == saved
    assert len(checks) >= 6, "the check waited for the disk"


async def test_a_radio_that_does_not_answer_leaves_the_shared_threads_free():
    """The servo board's set-up and the sensor reads use asyncio's shared threads."""

    def silent(cmd, timeout):
        time.sleep(LATE_S)
        return 124, "timed out"

    services = [
        HaLowLinkService(HaLowLinkConfig(interface="halow0", peer_addr="192.0.2.1"), run=silent)
        for _ in range(40)
    ]
    checks = [asyncio.create_task(s.check_once(recover=False)) for s in services]
    await asyncio.sleep(0.05)
    started = time.perf_counter()
    longest, _ = await longest_gap(asyncio.to_thread(lambda: None))
    assert time.perf_counter() - started < HELD_S and longest < HELD_S
    for check in checks:
        check.cancel()
    await asyncio.gather(*checks, return_exceptions=True)


# ---- login -----------------------------------------------------------------------------------


def _login_service(monkeypatch, rounds: int):
    service = type(auth_service.primary_auth_service)()
    monkeypatch.setattr(service, "_simulation_mode", False)
    service.operator_credential_hash = bcrypt.hashpw(b"right", bcrypt.gensalt(rounds)).decode()
    return service


async def test_a_password_check_does_not_hold_the_loop(monkeypatch):
    service = _login_service(monkeypatch, rounds=12)
    started = time.perf_counter()
    bcrypt.checkpw(b"wrong", service.operator_credential_hash.encode())
    one_check = time.perf_counter() - started
    gaps = []
    for client in ("a", "b", "c"):
        longest, _ = await longest_gap(service.authenticate("right", client_identifier=client))
        gaps.append(longest)
    assert min(gaps) < one_check / 3, f"held {min(gaps):.3f} s of {one_check:.3f} s"


async def test_guesses_sent_at_once_are_locked_out_like_guesses_sent_one_by_one(monkeypatch):
    monkeypatch.setenv("AUTH_LOCKOUT_FAILURES", "2")
    monkeypatch.setenv("AUTH_LOCKOUT_SECONDS", "30")
    service = _login_service(monkeypatch, rounds=4)
    guesses = ("wrong", "worse", "right")
    results = await asyncio.gather(
        *(service.authenticate(g, client_identifier="thief") for g in guesses),
        return_exceptions=True,
    )
    assert [getattr(r, "status_code", None) for r in results] == [401, 401, 429]
    assert service.active_sessions == {}


# ---- programs and logs -----------------------------------------------------------------------


def test_the_certificate_is_asked_once_until_its_file_changes(tmp_path, monkeypatch):
    asked = []

    def openssl(args, timeout=2.0):
        asked.append(args[2])
        return None if len(asked) == 1 else "notAfter=Jul 13 12:00:00 2126 GMT"

    monkeypatch.setattr(tls_status, "_run_openssl", openssl)
    monkeypatch.setattr(tls_status, "_answers", {})
    pem = tmp_path / "cert.pem"
    assert tls_status._parse_not_after(pem) == (None, None) and asked == [], "no file, no question"
    pem.write_text("one")
    assert tls_status._parse_not_after(pem) == (None, None), "openssl gave no answer"
    for _ in range(3):
        assert tls_status._parse_not_after(pem)[1] > 0
    assert len(asked) == 2, "a failure is asked again, an answer is kept"
    pem.write_text("renewed")
    tls_status._parse_not_after(pem)
    assert len(asked) == 3


async def test_a_log_line_does_not_wait_for_the_disk(tmp_path, monkeypatch):
    root = logging.getLogger()
    before, level = root.handlers[:], root.level
    path = tmp_path / "logs" / "backend.log"
    manager = ObservabilityManager(
        LogConfig(log_file_path=str(path), log_to_console=False, enable_metrics=False)
    )
    try:
        real = observability_module.StructuredFormatter.format

        def late(self, record):
            time.sleep(LATE_S / 10)
            return real(self, record)

        monkeypatch.setattr(observability_module.StructuredFormatter, "format", late)
        monkeypatch.setattr(observability_module, "get_correlation_id", lambda: "from the caller")
        log = logging.getLogger("stop")

        async def stop():
            told = {"n": 0}
            for n in range(20):
                told["n"] = n
                log.warning("stopped %s", told)
            try:
                raise ValueError("relay")
            except ValueError:
                log.exception("with password=hunter2")

        longest, _ = await longest_gap(stop())
        assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
        manager._stop_log_writer()
    finally:
        root.handlers[:] = before
        root.setLevel(level)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [x["message"] for x in lines[:20]] == [f"stopped {{'n': {n}}}" for n in range(20)]
    assert lines[-1]["exception"]["type"] == "ValueError" and "hunter2" not in path.read_text()
    assert {x["correlation_id"] for x in lines} == {"from the caller"}
    assert lines == sorted(lines, key=lambda x: x["timestamp"])


async def test_the_web_servers_own_log_lines_do_not_wait_for_the_disk(tmp_path):
    """uvicorn writes a line per request and the traceback of a cancelled stream, for which every
    source file in it is read. On a slow disk the outputs guard took a backend that was stopping
    for one that hung."""
    written = []

    class Late(logging.Handler):
        def emit(self, record):
            time.sleep(LATE_S)
            written.append(self.format(record))

    root = logging.getLogger()
    before, level = root.handlers[:], root.level
    logs = {name: logging.getLogger(name) for name in ("uvicorn", "uvicorn.access")}
    errors = logging.getLogger("uvicorn.error")  # a server another test started set its level
    kept = {log: (log.handlers[:], log.propagate, log.level) for log in (*logs.values(), errors)}
    errors.setLevel("INFO")
    for name, form in (("uvicorn", DefaultFormatter), ("uvicorn.access", AccessFormatter)):
        handler = Late()
        fields = "%(request_line)s %(status_code)s" if name == "uvicorn.access" else "%(message)s"
        handler.setFormatter(form(fields, use_colors=False))
        logs[name].handlers[:] = [handler]
        logs[name].propagate = False
        logs[name].setLevel("INFO")
    config = LogConfig(log_to_console=False, log_to_file=False, enable_metrics=False)
    manager = ObservabilityManager(config)
    try:
        manager.configure(config)  # a second set-up must not queue the queue

        async def serve():
            logs["uvicorn.access"].info(
                '%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", "/health", "1.1", 200
            )
            try:
                raise ValueError("cancelled")
            except ValueError:
                logging.getLogger("uvicorn.error").exception("Exception in ASGI application")

        longest, _ = await longest_gap(serve())
        assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
        manager._stop_log_writer()
    finally:
        root.handlers[:] = before
        root.setLevel(level)
        for log, (handlers, propagate, was) in kept.items():
            log.handlers[:], log.propagate = handlers, propagate
            log.setLevel(was)
    assert "GET /health HTTP/1.1 200 OK" in written
    assert any(
        "Exception in ASGI application" in x and "ValueError: cancelled" in x for x in written
    )


async def test_a_dead_disk_costs_log_lines_and_neither_time_nor_memory(monkeypatch, caplog):
    answers = threading.Event()
    written = []

    class Dead(logging.Handler):
        def emit(self, record):
            answers.wait(20)
            written.append(record.getMessage())

    monkeypatch.setattr(observability_module, "QUEUE_LINES", 50)
    monkeypatch.setattr(observability_module, "FLUSH_S", 0.2)
    writer = observability_module._Writer([Dead()])
    log = logging.Logger("dead")
    log.addHandler(writer)
    writer.start()

    async def many():
        for n in range(500):
            log.error("line %d", n)

    longest, _ = await longest_gap(many())
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    assert writer.queue.qsize() <= 50 and writer.dropped >= 449
    started = time.monotonic()
    writer.stop()
    log.error("after the stop")  # still does not wait for the disk
    assert time.monotonic() - started < 2
    answers.set()
    until = time.monotonic() + 10
    while "log lines were lost" not in caplog.text:
        assert time.monotonic() < until
        await asyncio.sleep(0.01)
    assert written[:2] == ["line 0", "line 1"]
    while writer._thread is not None:
        assert time.monotonic() < until
        await asyncio.sleep(0.01)
    log.error("the disk is back")
    assert written[-1] == "the disk is back"


def test_the_last_lines_before_the_end_are_written_and_later_ones_directly():
    written = []

    class Slow(logging.Handler):
        def emit(self, record):
            time.sleep(0.01)
            written.append(record.getMessage())

    writer = observability_module._Writer([Slow()])
    log = logging.Logger("end")
    log.addHandler(writer)
    for turn in range(2):  # it can be started again
        writer.start()
        for n in range(20):
            log.error("line %d", n)
        writer.stop()
        assert written[-1] == "line 19" and len(written) == 21 * turn + 20
        log.error("after the stop")
        assert written[-1] == "after the stop"


async def test_a_failed_request_is_recorded_without_reading_the_source_files(monkeypatch):
    def late(*args):
        time.sleep(LATE_S)
        return []

    monkeypatch.setattr(linecache, "getlines", late)
    config = LogConfig(log_to_console=False, log_to_file=False, enable_metrics=False)
    root = logging.getLogger()
    before, level = root.handlers[:], root.level
    manager = ObservabilityManager(config)
    try:

        async def fail():
            try:
                int("x")
                raise AssertionError
            except ValueError as exc:
                return manager.record_error(origin="http", message="failed", exception=exc)

        longest, event = await longest_gap(fail())
    finally:
        manager._stop_log_writer()
        root.handlers[:] = before
        root.setLevel(level)
    assert longest < HELD_S, f"the loop stood still {longest:.3f} s"
    trace = "".join(event.metadata["stacktrace"])
    assert ", in fail" in trace and "test_loop_is_not_held.py" in trace
    assert "ValueError: invalid literal" in trace


# ---- and when something holds it all the same ------------------------------------------------


@pytest.fixture
def events(monkeypatch) -> list[dict]:
    kept: list[dict] = []
    monkeypatch.setattr(loop_delay.observability, "record_event", lambda **e: kept.append(e))
    return kept


async def test_a_late_loop_is_recorded_with_its_length(events):
    watch = LoopDelayWatch()
    await watch.start()
    await asyncio.sleep(0.12)
    assert events == []
    time.sleep(0.4)  # what no code on the loop may do
    await asyncio.sleep(0.01)
    [event] = events
    assert 300 <= event["metadata"]["late_ms"] <= 1500 and event["metadata"]["times"] == 1
    assert event["event_type"] == "performance" and event["level"] == "WARNING"
    # Holds in the next second are told together, with the longest.
    for held in (0.15, 0.3, 0.15):
        time.sleep(held)
        await asyncio.sleep(0.06)
    async with asyncio.timeout(5):
        while len(events) < 2:
            await asyncio.sleep(0.05)
    assert events[1]["metadata"]["times"] >= 2 and events[1]["metadata"]["late_ms"] >= 200
    await watch.stop()


async def test_the_watch_runs_with_the_obstacle_monitor_and_stops_nothing(events):
    held = []

    async def hold(assessment):
        held.append(assessment)

    guard = SimpleNamespace(assess=lambda: 1 / 0)  # its cycles fail; the watch does not care
    monitor = ObstacleStopMonitor(guard, lambda: None, hold_handlers=(hold,))
    await monitor.start()
    await asyncio.sleep(0.06)
    time.sleep(0.4)
    await asyncio.sleep(0.06)
    await monitor.stop()
    assert [e["origin"] for e in events] == ["event_loop"] and held == []
    assert monitor.loop_delay._task is None


async def test_an_event_that_cannot_be_recorded_does_not_end_the_watch(monkeypatch):
    def broken(**event):
        raise RuntimeError("no")

    monkeypatch.setattr(loop_delay.observability, "record_event", broken)
    watch = LoopDelayWatch()
    await watch.start()
    await asyncio.sleep(0.06)
    time.sleep(0.3)
    await asyncio.sleep(0.06)
    assert not watch._task.done() and watch.longest_s > 0.15
    await watch.stop()


# ---- the shape of a route in a lane ----------------------------------------------------------


async def test_a_route_in_a_lane_keeps_its_parameters_its_errors_and_its_order():
    from fastapi import APIRouter, HTTPException

    from backend.src.core.off_loop import Lane

    lane, router, done = Lane("test"), APIRouter(), []

    @router.get("/thing/{n}")
    @lane.route
    def thing(n: int, wait: float = 0.0) -> dict[str, int]:
        time.sleep(wait)
        if n == 0:
            raise HTTPException(status_code=404, detail="none")
        done.append(n)
        return {"n": n}

    app = FastAPI()
    app.include_router(router)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = asyncio.create_task(client.get("/thing/1", params={"wait": LATE_S}))
        await asyncio.sleep(0.05)
        longest, second = await longest_gap(client.get("/thing/2"))
        assert (await first).json() == {"n": 1} and second.json() == {"n": 2}
        assert done == [1, 2] and longest < HELD_S
        assert (await client.get("/thing/0")).status_code == 404
        assert (await client.get("/thing/x")).status_code == 422
