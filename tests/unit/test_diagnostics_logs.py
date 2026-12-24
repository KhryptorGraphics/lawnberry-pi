"""/diagnostics/logs (path boundary, filters, paging, redaction) and /diagnostics/summary."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import diagnostics as diag
from backend.src.core.log_redaction import redact_text
from backend.src.core.persistence import PersistenceLayer
from backend.src.safety import estop_handler

LOGS = "/api/v2/diagnostics/logs"
SUMMARY = "/api/v2/diagnostics/summary"


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    path = tmp_path / "logs"
    path.mkdir()
    monkeypatch.setenv("LAWNBERRY_LOG_DIR", str(path))
    return path


@pytest.fixture
def client(log_dir):
    app = FastAPI(version="9.9.9")
    app.include_router(diag.router, prefix="/api/v2")
    return TestClient(app)


def _line(message, level="INFO", logger="t", ts="2026-01-01T00:00:00+00:00"):
    return json.dumps({"timestamp": ts, "level": level, "logger": logger, "message": message})


def _write(path: Path, lines):
    path.write_text("".join(f"{ln}\n" for ln in lines))


# --- path boundary ------------------------------------------------------------------------


def test_only_the_fixed_file_ids_can_be_read(client, log_dir, tmp_path, monkeypatch):
    (tmp_path / "secret.txt").write_text("TOPSECRET-FILE-CONTENT")
    _write(log_dir / "lawnberry.log", [_line("hello")])
    opened: list[Path] = []
    real_open = diag._open_log
    monkeypatch.setattr(diag, "_open_log", lambda p: (opened.append(Path(p)), real_open(p))[1])

    hostile = [
        "../../etc/passwd",
        "..%2F..%2Fetc%2Fpasswd",
        "%2e%2e%2fsecret.txt",
        "/etc/passwd",
        "%2Fetc%2Fpasswd",
        "lawnberry.log",
        "../secret.txt",
        "current/../../secret.txt",
        "6",
        "0",
        "-1",
        "CURRENT",
        "current%00",
        "",
    ]
    for value in hostile:
        resp = client.get(f"{LOGS}?file={value}")
        assert resp.status_code == 422, value
        body = resp.json()
        assert body["errors"][0]["field"] == "file" and "TOPSECRET" not in resp.text
        assert body["detail"] == body["errors"][0]["message"]
    assert opened == []

    assert client.get(LOGS).status_code == 200
    assert opened == [log_dir / "lawnberry.log"]
    for fid in ("1", "2", "3", "4", "5"):
        client.get(f"{LOGS}?file={fid}")  # absent files: stat only, never opened
    assert all(p.parent == log_dir for p in opened)
    assert set(diag.LOG_FILES.values()) == {"lawnberry.log"} | {
        f"lawnberry.log.{n}" for n in range(1, 6)
    }


def test_a_missing_log_is_not_an_error(client):
    body = client.get(LOGS).json()
    assert body["exists"] is False and body["lines"] == [] and body["size_bytes"] == 0
    assert body["next_before"] is None and body["truncated"] is False
    assert [f["id"] for f in body["files"]] == ["current", "1", "2", "3", "4", "5"]
    assert all(f["exists"] is False for f in body["files"])
    assert body["limits"] == {"max_lines": 500, "max_bytes_scanned": 1048576}


def test_rotated_file_is_read_by_id(client, log_dir):
    _write(log_dir / "lawnberry.log", [_line("new")])
    _write(log_dir / "lawnberry.log.1", [_line("old")])
    assert client.get(f"{LOGS}?file=1").json()["lines"][0]["message"] == "old"
    files = {f["id"]: f for f in client.get(LOGS).json()["files"]}
    assert files["current"]["exists"] and files["1"]["exists"] and not files["2"]["exists"]
    assert files["1"]["size_bytes"] > 0


# --- filters ------------------------------------------------------------------------------


def test_lines_are_newest_first_with_parsed_fields(client, log_dir):
    _write(log_dir / "lawnberry.log", [_line("first", logger="a"), _line("second", "ERROR", "b")])
    body = client.get(LOGS).json()
    assert [ln["message"] for ln in body["lines"]] == ["second", "first"]
    top = body["lines"][0]
    assert top["level"] == "ERROR" and top["logger"] == "b" and "raw" not in top
    assert top["timestamp"] == "2026-01-01T00:00:00+00:00" and isinstance(top["offset"], int)
    assert body["lines"][1]["offset"] == 0 and body["next_before"] is None


def test_level_filter_is_at_or_above(client, log_dir):
    lines = [_line(f"m-{lvl}", lvl) for lvl in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")]
    _write(log_dir / "lawnberry.log", lines)
    got = [ln["level"] for ln in client.get(f"{LOGS}?level=WARNING").json()["lines"]]
    assert got == ["CRITICAL", "ERROR", "WARNING"]
    assert len(client.get(f"{LOGS}?level=DEBUG").json()["lines"]) == 5
    assert client.get(f"{LOGS}?level=warning").status_code == 422
    assert client.get(f"{LOGS}?level=TRACE").json()["errors"][0]["field"] == "level"


def test_substring_search_is_plain_and_case_insensitive(client, log_dir):
    _write(
        log_dir / "lawnberry.log",
        [_line("GPS fix lost"), _line("abc"), _line("a.c literal"), _line("battery ok")],
    )
    assert [ln["message"] for ln in client.get(f"{LOGS}?q=gps FIX").json()["lines"]] == [
        "GPS fix lost"
    ]
    # A regex would match "abc"; a plain substring matches only the literal "a.c".
    assert [ln["message"] for ln in client.get(f"{LOGS}?q=a.c").json()["lines"]] == ["a.c literal"]
    assert client.get(f"{LOGS}?q=.*").json()["lines"] == []
    assert client.get(f"{LOGS}?q=" + "x" * 101).status_code == 422
    assert client.get(f"{LOGS}?q=" + "x" * 100).status_code == 200


def test_non_json_lines_carry_raw(client, log_dir):
    (log_dir / "lawnberry.log").write_text(
        _line("json one") + "\nTraceback (most recent call last):\n" + _line("json two") + "\n"
    )
    lines = client.get(LOGS).json()["lines"]
    assert [ln["message"] for ln in lines] == [
        "json two",
        "Traceback (most recent call last):",
        "json one",
    ]
    tb = lines[1]
    assert tb["raw"] == tb["message"] and tb["level"] is None and tb["timestamp"] is None
    assert "raw" not in lines[0]
    assert len(client.get(f"{LOGS}?level=INFO").json()["lines"]) == 2  # no level, so not shown
    assert [ln["message"] for ln in client.get(f"{LOGS}?q=traceback").json()["lines"]] == [
        tb["message"]
    ]


def test_message_is_capped_and_limit_is_applied(client, log_dir):
    _write(log_dir / "lawnberry.log", [_line("x" * 5000)] + [_line(f"n{i}") for i in range(10)])
    body = client.get(f"{LOGS}?limit=3").json()
    assert [ln["message"] for ln in body["lines"]] == ["n9", "n8", "n7"]
    assert body["truncated"] is True and body["next_before"] is not None
    big = client.get(f"{LOGS}?q=xxxx").json()["lines"][0]
    assert len(big["message"]) == 2000 and big["message_truncated"] is True
    for bad in ("0", "501", "abc", "-5", "1.5"):
        resp = client.get(f"{LOGS}?limit={bad}")
        assert resp.status_code == 422 and resp.json()["errors"][0]["field"] == "limit", bad
    assert client.get(f"{LOGS}?limit=500").status_code == 200
    for bad in ("-1", "abc"):
        assert client.get(f"{LOGS}?before={bad}").json()["errors"][0]["field"] == "before"


# --- caps and paging ----------------------------------------------------------------------


def _big_log(log_dir: Path, count=6000):
    pad = "p" * 200
    _write(log_dir / "lawnberry.log", [_line(f"line {i:05d} {pad}") for i in range(count)])
    return count


def test_one_request_scans_at_most_one_mebibyte(client, log_dir):
    _big_log(log_dir)
    size = (log_dir / "lawnberry.log").stat().st_size
    assert size > 1_300_000
    body = client.get(f"{LOGS}?q=no-such-text").json()
    assert body["lines"] == [] and body["truncated"] is True
    scanned = size - body["next_before"]
    assert 1_048_576 - 400 <= scanned <= 1_048_576  # whole lines only, never over the cap
    # The oldest line is beyond the first window: found only with a second, paged request.
    first = client.get(f"{LOGS}?q=line 00000").json()
    assert first["lines"] == [] and first["next_before"] is not None
    older = client.get(f"{LOGS}?q=line 00000&before={body['next_before']}").json()
    assert [ln["message"][:10] for ln in older["lines"]] == ["line 00000"]
    assert older["next_before"] is None and older["truncated"] is False


def test_paging_with_before_covers_the_file_once_in_order(client, log_dir):
    count = _big_log(log_dir)
    seen: list[int] = []
    before = None
    for _ in range(40):
        url = f"{LOGS}?limit=500" + ("" if before is None else f"&before={before}")
        body = client.get(url).json()
        assert len(body["lines"]) <= 500
        seen += [int(ln["message"].split()[1]) for ln in body["lines"]]
        before = body["next_before"]
        if before is None:
            break
        assert body["truncated"] is True
    assert before is None
    assert seen == list(range(count - 1, -1, -1))


def test_tail_follow_is_a_poll_without_before(client, log_dir):
    _write(log_dir / "lawnberry.log", [_line("one")])
    assert client.get(LOGS).json()["lines"][0]["message"] == "one"
    with open(log_dir / "lawnberry.log", "a") as fh:
        fh.write(_line("two") + "\n")
    assert client.get(LOGS).json()["lines"][0]["message"] == "two"


# --- redaction ----------------------------------------------------------------------------


def test_logs_are_redacted_and_search_cannot_probe_a_secret(client, log_dir):
    _write(
        log_dir / "lawnberry.log",
        [_line("login ok password=hunter2 user=kp"), _line("plain line")],
    )
    body = client.get(LOGS).json()
    assert body["redactions"] == 1
    assert body["lines"][1]["message"] == "login ok password=[redacted] user=kp"
    assert "hunter2" not in json.dumps(body)
    assert client.get(f"{LOGS}?q=hunter2").json()["lines"] == []
    assert client.get(f"{LOGS}?q=password=[redacted]").json()["lines"][0]["message"].endswith("kp")


@pytest.mark.parametrize(
    ("text", "secret", "expect"),
    [
        ("password=hunter2 ok", "hunter2", "password=[redacted] ok"),
        ("passwd: hunter2", "hunter2", "passwd: [redacted]"),
        ("secret = hunter2", "hunter2", "secret = [redacted]"),
        (
            '{"password": "hunter2", "user": "kp"}',
            "hunter2",
            '{"password": "[redacted]", "user": "kp"}',
        ),
        ("{'api_key': 'abc123'}", "abc123", "{'api_key': '[redacted]'}"),
        ("api-key=abc123 x", "abc123", "api-key=[redacted] x"),
        ("access_token=abc.def.ghi", "abc.def.ghi", "access_token=[redacted]"),
        ("Cookie: sid=abc; theme=dark", "sid=abc", "Cookie: [redacted]; theme=dark"),
        (
            "NTRIP_PASSWORD=zzz1234 NTRIP_USER=bob",
            "zzz1234",
            "NTRIP_PASSWORD=[redacted] NTRIP_USER=[redacted]",
        ),
        (
            "Authorization: Bearer abcdefgh12345",
            "abcdefgh12345",
            "Authorization: Bearer [redacted]",
        ),
        ("got Bearer eyJhbGciOiJI.payload.sig end", "eyJhbGciOiJI", "got Bearer [redacted] end"),
        (
            "open ntrip://bob:s3cret@caster.example.com:2101/M",
            "s3cret",
            "open ntrip://***@caster.example.com:2101/M",
        ),
        (
            "GET /MOUNT HTTP/1.0\\r\\nAuthorization: Basic dXNlcjpwYXNzd29yZA==\\r\\nAgent: x",
            "dXNlcjpwYXNzd29yZA",
            "GET /MOUNT HTTP/1.0\\r\\nAuthorization: [redacted]\\r\\nAgent: x",
        ),
        (
            "token 0123456789abcdef0123456789abcdef0123",
            "0123456789abcdef0123456789abcdef",
            "token [redacted]",
        ),
    ],
)
def test_redaction_positive_cases(text, secret, expect):
    out, count = redact_text(text)
    assert out == expect and secret not in out and count >= 1


@pytest.mark.parametrize(
    "text",
    [
        "GPS fix lost, 3 satellites",
        "ntrip: connected to caster",
        "Basic training is over, a bearer of news",
        "author=Bob wrote the log",
        "user bob logged in from http://host:8081/path",
        "token=[REDACTED] already filtered",
        "password=[redacted] already filtered",
        "digest 0123456789abcdef0123456789abcdef0123 is a plain hash",
        "ratio 1:2 and key-count=3",
    ],
)
def test_redaction_negative_cases(text):
    out, count = redact_text(text)
    assert out == text and count == 0


def test_redaction_reuses_the_privacy_filter_patterns():
    from backend.src.core import log_redaction
    from backend.src.core import logging as core_logging

    assert log_redaction.DEFAULT_REDACTION_PATTERNS is core_logging.DEFAULT_REDACTION_PATTERNS
    out, _ = redact_text("token=abc,next password=def")
    assert out == "token=[redacted],next password=[redacted]"


# --- summary ------------------------------------------------------------------------------


@pytest.fixture
def quiet_services(monkeypatch, tmp_path):
    """No sensor manager, camera socket, controller link or safety event; a throwaway database."""
    from backend.src.core import persistence as persistence_module
    from backend.src.safety import safety_monitor
    from backend.src.services import camera_ipc_client, controller_link_service
    from backend.src.services.websocket_hub import websocket_hub

    monkeypatch.setattr(websocket_hub, "_sensor_manager", None)
    monkeypatch.setattr(websocket_hub, "_ntrip_forwarder", None)
    monkeypatch.setattr(safety_monitor, "_monitor", None)
    monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", str(tmp_path / "no-such.sock"))
    monkeypatch.setattr(controller_link_service, "_controller_link_service", None)
    layer = PersistenceLayer(str(tmp_path / "t.db"))
    monkeypatch.setattr(persistence_module, "persistence", layer)
    return layer


IDS = [
    "camera",
    "gps",
    "imu",
    "controller_link",
    "power",
    "weather",
    "ntrip",
    "database",
    "telemetry",
]


def test_summary_marks_unreadable_services_unknown_without_creating_a_sensor_manager(
    client, quiet_services
):
    from backend.src.services.websocket_hub import websocket_hub

    body = client.get(SUMMARY).json()
    assert [s["id"] for s in body["services"]] == IDS
    by_id = {s["id"]: s for s in body["services"]}
    for sid in ("camera", "gps", "imu", "controller_link", "power", "weather", "ntrip"):
        row = by_id[sid]
        assert row["state"] == "unknown" and row["available"] is False and row["detail"], sid
        assert row["source"] and row["name"]
    assert by_id["database"]["state"] == "ok" and by_id["database"]["available"] is True
    assert by_id["telemetry"]["state"] in {"idle", "running"}
    assert websocket_hub._sensor_manager is None  # reading never creates one
    backend = body["backend"]
    assert backend["version"] == "9.9.9" and backend["pid"] > 0 and backend["uptime_s"] >= 0
    assert backend["uptime_source"]
    assert isinstance(backend["sim_mode"], bool) and backend["python"].count(".") == 2
    assert body["estop"] == {"latched": False, "reason": None}
    assert body["safety_events"] == [] and "estop_clear" in body["safety_events_note"]
    assert body["generated_at"]


def test_summary_reports_the_state_strings_the_backend_holds(client, quiet_services, monkeypatch):
    from backend.src.services import camera_ipc_client, controller_link_service
    from backend.src.services.websocket_hub import websocket_hub

    async def get_sensor_status():
        return {
            "gps_status": "online",
            "gps_mode": "f9p",
            "imu_status": "degraded",
            "power_status": "online",
        }

    manager = SimpleNamespace(
        get_sensor_status=get_sensor_status, environmental=SimpleNamespace(status="offline")
    )
    monkeypatch.setattr(websocket_hub, "_sensor_manager", manager)
    monkeypatch.setattr(
        websocket_hub,
        "_ntrip_forwarder",
        SimpleNamespace(get_stats=lambda: {"connected": True, "host": "caster"}),
    )

    async def send_command(command):
        data = {"mode": "streaming", "is_active": True, "client_count": 2}
        return {"status": "success", "data": data}

    monkeypatch.setattr(camera_ipc_client, "send_command", send_command)
    peer = SimpleNamespace(status="alive", detail=None)
    link = SimpleNamespace(
        status=lambda: SimpleNamespace(
            peer=peer, local=SimpleNamespace(role="pi5"), source="simulated"
        )
    )
    monkeypatch.setattr(controller_link_service, "_controller_link_service", link)

    by_id = {s["id"]: s for s in client.get(SUMMARY).json()["services"]}
    assert (by_id["camera"]["state"], by_id["camera"]["available"]) == ("streaming", True)
    assert by_id["gps"]["state"] == "online" and "f9p" in by_id["gps"]["detail"]
    assert by_id["imu"]["state"] == "degraded" and by_id["power"]["state"] == "online"
    assert by_id["weather"]["state"] == "offline" and "OpenWeather" in by_id["weather"]["detail"]
    assert by_id["ntrip"]["state"] == "connected" and by_id["controller_link"]["state"] == "alive"
    assert all(s["available"] for s in by_id.values())


def test_a_reader_that_raises_becomes_an_explicit_unknown(client, quiet_services, monkeypatch):
    def boom():
        raise RuntimeError("bus on fire")

    monkeypatch.setattr(diag, "_telemetry", boom)
    row = {s["id"]: s for s in client.get(SUMMARY).json()["services"]}["telemetry"]
    assert (
        row["state"] == "unknown" and row["available"] is False and "bus on fire" in row["detail"]
    )


def test_summary_shows_the_estop_latch(client, quiet_services):
    estop_handler.latch_estop("test_reason")
    assert client.get(SUMMARY).json()["estop"] == {"latched": True, "reason": "test_reason"}


def test_safety_events_come_from_the_audit_log_and_the_safety_monitor(
    client, quiet_services, monkeypatch
):
    from backend.src.safety import safety_monitor

    layer = quiet_services
    layer.add_audit_log("control.emergency_stop", details={"response": {}})
    layer.add_audit_log("settings.update", details={})
    layer.add_audit_log("control.emergency.triggered", details={})

    async def snapshot():
        evt = [
            {
                "timestamp": "2099-01-01T00:00:00+00:00",
                "action": "clear",
                "interlock": {"interlock_type": "tilt_detected", "state": "cleared_pending_ack"},
            },
            {
                "timestamp": "2098-01-01T00:00:00+00:00",
                "action": "activate",
                "interlock": {"interlock_type": "tilt_detected", "state": "active"},
            },
        ]
        return {"recent_events": evt}

    monkeypatch.setattr(
        safety_monitor, "get_safety_monitor", lambda: SimpleNamespace(snapshot=snapshot)
    )
    events = client.get(SUMMARY).json()["safety_events"]
    assert [(e["kind"], e["source"]) for e in events] == [
        ("interlock_clear", "safety_monitor"),
        ("interlock_activate", "safety_monitor"),
        ("estop_trigger", "audit_log"),
        ("estop_trigger", "audit_log"),
    ]
    assert events[0]["reason"] == "tilt_detected" and events[0]["at"].startswith("2099")
    assert all(e["at"] and "T" in e["at"] for e in events)
    assert "settings.update" not in json.dumps(events)
    assert not any(e["kind"] == "estop_clear" for e in events)


def test_safety_events_are_capped_at_fifty(client, quiet_services):
    for _ in range(60):
        quiet_services.add_audit_log("control.emergency_stop", details={})
    assert len(client.get(SUMMARY).json()["safety_events"]) == 50


@pytest.mark.parametrize("layout", ["loose", "packed", "detached", "worktree", "missing"])
def test_commit_is_read_from_git_files_without_running_git(tmp_path, layout):
    sha = "a" * 40
    git = tmp_path / ".git"
    if layout == "missing":
        assert diag._read_commit(tmp_path)[0] is None
        assert "No readable .git" in diag._read_commit(tmp_path)[1]
        return
    if layout == "worktree":
        common = tmp_path / "common.git"
        (common / "refs/heads").mkdir(parents=True)
        (common / "refs/heads/feat").write_text(sha + "\n")
        wt = common / "worktrees/w"
        wt.mkdir(parents=True)
        (wt / "HEAD").write_text("ref: refs/heads/feat\n")
        (wt / "commondir").write_text("../..\n")
        git.write_text(f"gitdir: {wt}\n")
    else:
        git.mkdir()
        (git / "HEAD").write_text(sha if layout == "detached" else "ref: refs/heads/main\n")
        if layout == "loose":
            (git / "refs/heads").mkdir(parents=True)
            (git / "refs/heads/main").write_text(sha + "\n")
        if layout == "packed":
            (git / "packed-refs").write_text(f"# pack-refs\n{sha} refs/heads/main\n")
    assert diag._read_commit(tmp_path) == (sha, None)


def test_summary_notes_when_the_commit_is_unreadable(client, quiet_services, monkeypatch):
    monkeypatch.setattr(diag, "_repo_root", lambda: Path("/nonexistent-root"))
    backend = client.get(SUMMARY).json()["backend"]
    assert backend["commit"] is None and "commit_note" in backend


# ------------------- E-stop audit rows, camera socket, power bus -------------------


def test_estop_latch_and_clear_rows_are_listed_with_reason_who_and_duration(
    client, quiet_services, monkeypatch
):
    monkeypatch.setattr(estop_handler, "_latch_store", quiet_services)  # as in production
    estop_handler.latch_estop("tilt_detected")
    estop_handler.unlatch_estop(cleared_by="operator")
    body = client.get(SUMMARY).json()
    clear, latch = body["safety_events"]  # newest first
    assert (latch["kind"], latch["reason"], latch["source"]) == (
        "estop_latch",
        "tilt_detected",
        "audit_log",
    )
    assert latch["detail"].startswith("latched from test_diagnostics_logs.")
    assert clear["kind"] == "estop_clear" and clear["reason"] == "tilt_detected"
    assert clear["detail"].startswith("cleared by operator after ")
    assert clear["detail"].endswith(" s latched")
    assert latch["at"] <= clear["at"] and "T" in clear["at"]
    assert "estop_clear" in body["safety_events_note"]
    assert "not recorded" not in body["safety_events_note"]


def test_the_camera_row_names_the_socket_it_opens(client, quiet_services, tmp_path):
    row = {s["id"]: s for s in client.get(SUMMARY).json()["services"]}["camera"]
    assert str(tmp_path / "no-such.sock") in row["detail"]


def test_a_reader_error_that_quotes_a_secret_is_redacted(client, quiet_services, monkeypatch):
    def boom():
        raise RuntimeError("connect failed: password=hunter2-very-secret")

    monkeypatch.setattr(diag, "_telemetry", boom)
    row = {s["id"]: s for s in client.get(SUMMARY).json()["services"]}["telemetry"]
    assert "hunter2" not in row["detail"] and "connect failed" in row["detail"]


def test_the_power_row_names_an_i2c_bus_that_is_not_enabled(client, quiet_services, monkeypatch):
    from backend.src.api.routers import sensors
    from backend.src.services.websocket_hub import websocket_hub

    async def status():
        return {"power_status": "offline"}

    manager = SimpleNamespace(
        get_sensor_status=status,
        power=object(),
        environmental=SimpleNamespace(status="offline"),
    )
    monkeypatch.setattr(websocket_hub, "_sensor_manager", manager)
    monkeypatch.setattr(
        sensors, "power_bus_fault", lambda power: "I2C bus 1 is not enabled on this computer"
    )
    row = {s["id"]: s for s in client.get(SUMMARY).json()["services"]}["power"]
    assert row["state"] == "offline"
    assert row["detail"] == "I2C bus 1 is not enabled on this computer"
