"""Backup-controller agent: package constraints, config, daemon behaviour with a fake clock."""

import ast
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from controller_agent import agent as agent_mod
from controller_agent import outputs
from controller_agent.agent import Agent
from controller_agent.cli import main
from controller_agent.config import KEY_ENV, ConfigError, load_key, parse_config
from controller_agent.protocol import Heartbeat, Role, State, pack, unpack

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "controller_agent"
SOURCES = sorted(PACKAGE.glob("*.py"))
KEY = b"unit-key"
PEER, LOCAL = "127.0.0.1", "127.0.0.2"

# ------------------------------- package constraints -------------------------------

# Names that exist on the development machine's Python but not on the Alta's 3.10.12.
NOT_IN_PYTHON_3_10 = {"tomllib", "StrEnum", "UTC", "TaskGroup", "Self", "ExceptionGroup", "Never"}
NOT_IN_PYTHON_3_10 |= {"BaseExceptionGroup", "assert_never", "LiteralString"}
HARDWARE = ("gpio", "i2c", "serial", "smbus", "lgpio", "rpi", "spidev", "periphery", "gpiod")
HARDWARE += ("pca9685", "adafruit", "busio", "board", "wiringpi", "fcntl", "mmap", "ctypes")


def _imports(tree: ast.AST) -> list[tuple[int, str, list[str]]]:
    """(relative level, module, imported names) for every import in the tree."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(0, alias.name, []) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return found


def test_the_package_has_the_expected_modules():
    assert [p.name for p in SOURCES] == [
        "__init__.py",
        "__main__.py",
        "agent.py",
        "cli.py",
        "config.py",
        "outputs.py",
        "protocol.py",
    ]


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_module_parses_as_python_3_10_and_uses_only_the_3_10_standard_library(path):
    source = path.read_text()
    tree = ast.parse(source, filename=str(path), feature_version=(3, 10))
    assert not [n for n in ast.walk(tree) if type(n).__name__ in ("TryStar", "TypeAlias")]
    for level, module, names in _imports(tree):
        if level:  # relative: inside the package
            assert (PACKAGE / f"{module}.py").exists() or module == ""
            continue
        top = module.split(".")[0]
        assert top in sys.stdlib_module_names, f"{path.name} imports non-stdlib '{module}'"
        assert top not in ("backend", "yaml", "pydantic"), f"{path.name} imports '{module}'"
        assert not (NOT_IN_PYTHON_3_10 & {top, *names}), f"{path.name}: {module} {names}"
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not (NOT_IN_PYTHON_3_10 & used), f"{path.name} uses {NOT_IN_PYTHON_3_10 & used}"


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_module_has_no_hardware_import_and_names_no_device_node(path):
    tree = ast.parse(path.read_text())
    for _level, module, names in _imports(tree):
        for word in [*module.lower().split("."), *(n.lower() for n in names)]:
            assert not any(h in word for h in HARDWARE), f"{path.name} imports '{word}'"
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
    code_strings = [s for s in strings if isinstance(s, str) and "\n" not in s]  # not docstrings
    assert not [s for s in code_strings if "/dev/" in s or "/sys/class" in s]


def test_importing_the_package_loads_nothing_outside_the_standard_library():
    """In a clean interpreter with no site-packages (as on a bare Alta)."""
    code = (
        "import sys, controller_agent.cli; "
        "bad = sorted(m for m in sys.modules if m.split('.')[0] not in sys.stdlib_module_names "
        "and not m.startswith(('controller_agent', '_')) and m != '__main__'); "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", "import sys; sys.path.insert(0, '.'); " + code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_output_seam_performs_nothing():
    actions = outputs.fault_response("peer_timeout")
    assert [a["action"] for a in actions] == [
        "revoke_permissions",
        "pto_off",
        "engine_off",
        "throttle_idle",
        "steering_neutral",
    ]
    assert all(a["performed"] is False and a["reason"] == "peer_timeout" for a in actions)
    assert actions[-1]["report"] == "NEUTRAL_NOT_COMMANDABLE"
    assert outputs.AUTHORITY == "observe"


# -------------------------------------- config --------------------------------------


def _raw(tmp_path, **heartbeat) -> dict:
    hb = {"transport": "ethernet", "port": 47010, **heartbeat}
    return {
        "local": {"role": "backup", "name": "Libre Alta", "address": LOCAL},
        "peer": {"name": "Pi 5", "address": PEER},
        "heartbeat": hb,
        "status_dir": str(tmp_path),
        "state_dir": str(tmp_path),
    }


def test_config_defaults_are_the_documented_timing(tmp_path):
    cfg = parse_config(_raw(tmp_path))
    assert (cfg.period_ms, cfg.lost_after_missed, cfg.late_after_missed) == (200, 3, 2)
    assert (cfg.local_address, cfg.peer_address, cfg.port) == (LOCAL, PEER, 47010)


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda r: r["local"].update(role="primary"), "local.role"),
        (lambda r: r["local"].pop("role"), "local.role"),
        (lambda r: r["local"].update(address="alta.local"), "local.address"),
        (lambda r: r["peer"].update(address=LOCAL), "must differ"),
        (lambda r: r["peer"].pop("address"), "peer.address"),
        (lambda r: r["heartbeat"].update(transport="wifi"), "heartbeat.transport"),
        (lambda r: r["heartbeat"].update(port=80), "heartbeat.port"),
        (lambda r: r["heartbeat"].update(port="47010"), "heartbeat.port"),
        (lambda r: r["heartbeat"].update(period_ms=0), "heartbeat.period_ms"),
        (lambda r: r["heartbeat"].update(period_ms=True), "heartbeat.period_ms"),
        (lambda r: r["heartbeat"].update(lost_after_missed=2.5), "heartbeat.lost_after_missed"),
        (lambda r: r["heartbeat"].update(key="secret"), "unknown key 'heartbeat.key'"),
        (lambda r: r.update(key="secret"), "unknown key 'key'"),
        (lambda r: r.update(status_dir="run"), "status_dir"),
        (lambda r: r.update(state_dir="var/lib/agent"), "state_dir"),
    ],
)
def test_config_problems_are_named(tmp_path, change, says):
    raw = _raw(tmp_path)
    change(raw)
    with pytest.raises(ConfigError, match=says):
        parse_config(raw)


def test_the_default_directories_are_the_ones_the_unit_creates(tmp_path):
    """The documented config names no directory, so the defaults must be the unit's own:
    the status in its RuntimeDirectory, the latch in its StateDirectory (kept on a restart)."""
    settings = {}
    for line in (ROOT / "systemd" / "lawnberry-controller-agent.service").read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.startswith("#"):
            settings[key.strip()] = value.strip()
    raw = _raw(tmp_path)
    del raw["status_dir"], raw["state_dir"]
    cfg = parse_config(raw)
    assert cfg.status_dir == "/run/" + settings["RuntimeDirectory"]
    assert cfg.state_dir == "/var/lib/" + settings["StateDirectory"]


def test_the_key_comes_only_from_the_environment_and_is_used_verbatim():
    assert load_key({KEY_ENV: "a1b2 c3"}) == b"a1b2 c3"  # exactly as the Pi reads it
    with pytest.raises(ConfigError, match=KEY_ENV):
        load_key({})
    with pytest.raises(ConfigError, match=KEY_ENV):
        load_key({KEY_ENV: ""})


def test_check_mode_exit_codes_and_plain_messages(tmp_path, monkeypatch, capsys):
    path = tmp_path / "agent.json"
    path.write_text(json.dumps(_raw(tmp_path)))
    monkeypatch.delenv(KEY_ENV, raising=False)
    assert main(["--config", str(path), "--check"]) == 2
    assert KEY_ENV in capsys.readouterr().err
    monkeypatch.setenv(KEY_ENV, "0123456789abcdef")
    assert main(["--config", str(path), "--check"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("OK:") and "0123456789abcdef" not in out  # never echoes the key
    path.write_text("{not json")
    assert main(["--config", str(path), "--check"]) == 2
    assert "not valid JSON" in capsys.readouterr().err
    assert main(["--config", str(tmp_path / "absent.json"), "--check"]) == 2
    assert "cannot read" in capsys.readouterr().err
    assert main(["--config", str(tmp_path / "absent.json")]) == 2  # the daemon refuses too


def test_status_and_rearm_without_a_running_agent_fail_plainly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "agent.json"
    path.write_text(json.dumps(_raw(tmp_path)))
    monkeypatch.setattr("controller_agent.cli.REARM_ANSWER_TIMEOUT_S", 0.2)
    assert main(["--config", str(path), "--status"]) == 1
    assert "not running" in capsys.readouterr().err
    assert main(["--config", str(path), "--rearm"]) == 1
    assert "Nothing was re-armed" in capsys.readouterr().err
    assert not (tmp_path / agent_mod.REARM_REQUEST_FILE).exists()  # no request left behind


def test_the_daemon_refuses_a_state_directory_it_cannot_use(tmp_path, monkeypatch, capsys):
    """Running on without a usable place for the latch would let a restart forget a fault."""
    (tmp_path / "file").write_text("")
    path = tmp_path / "agent.json"
    path.write_text(json.dumps({**_raw(tmp_path), "state_dir": str(tmp_path / "file" / "s")}))
    monkeypatch.setenv(KEY_ENV, "0123456789abcdef")
    assert main(["--config", str(path)]) == 2  # systemd does not restart on 2
    assert "Cannot use state_dir" in capsys.readouterr().err


# ------------------------------ the daemon, fake clock ------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000

    def __call__(self) -> int:
        return self.now


class FakeSocket:
    def __init__(self) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.fail: OSError | None = None
        self.closed = False

    def sendto(self, data: bytes, addr: tuple[str, int]) -> None:
        if self.fail:
            raise self.fail
        self.sent.append((data, addr))

    def close(self) -> None:
        self.closed = True


class Rig:
    """An Agent on a fake clock and fake sockets, with a scripted primary."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        self.clock = Clock()
        self.log = io.StringIO()
        self.sockets: list[FakeSocket] = []
        self.bind_error: OSError | None = None
        self.bind_attempts: list[int] = []
        self.agent = Agent(
            parse_config(_raw(tmp_path)),
            KEY,
            clock_ms=self.clock,
            boot_id=0xB2,
            log_stream=self.log,
        )
        monkeypatch.setattr(self.agent, "open_socket", self._open)
        self.dir = tmp_path
        self.seq = 0

    def _open(self) -> FakeSocket:
        self.bind_attempts.append(self.clock.now)
        if self.bind_error:
            raise self.bind_error
        self.sockets.append(FakeSocket())
        return self.sockets[-1]

    def cycle(self, advance_ms: int = 200) -> None:
        self.clock.now += advance_ms
        self.agent.cycle(self.clock.now)

    def primary(self, *, state=State.PEER_VALIDATED, boot=0xA1, hears=0xB2, source=PEER) -> bool:
        self.seq += 1
        packet = pack(Heartbeat(Role.PRIMARY, boot, self.seq, hears, state), KEY)
        return self.agent.handle_datagram(packet, source, self.clock.now)

    def validate(self) -> None:
        self.cycle()
        assert self.primary()
        assert self.agent.sup.state is State.PEER_VALIDATED

    def events(self, name: str) -> list[dict]:
        lines = [json.loads(line) for line in self.log.getvalue().splitlines()]
        return [line for line in lines if line["event"] == name]

    def status_file(self) -> dict:
        return json.loads((self.dir / agent_mod.STATUS_FILE).read_text())


@pytest.fixture
def rig(tmp_path, monkeypatch) -> Rig:
    return Rig(tmp_path, monkeypatch)


def test_each_cycle_sends_one_authentic_heartbeat_with_every_field_true(rig):
    rig.cycle()
    rig.primary(boot=0xA1)
    rig.cycle()
    sent = rig.sockets[0].sent
    assert [addr for _, addr in sent] == [(PEER, 47010)] * 2
    first, second = (unpack(data, KEY) for data, _ in sent)
    assert (first.sender, first.boot_id, first.sequence, first.peer_boot_id) == (
        Role.BACKUP,
        0xB2,
        1,
        0,  # nobody heard yet
    )
    assert (second.sequence, second.peer_boot_id) == (2, 0xA1)  # echoes the primary's session
    assert (first.state, second.state) == (State.BOOT_DISARMED, State.PEER_VALIDATED)
    assert first.fault_bits == second.fault_bits == 0 and first.version == 1


def test_datagrams_from_another_address_or_key_are_counted_and_ignored(rig):
    rig.cycle()
    assert rig.primary(source="127.0.0.9") is False
    assert rig.agent.handle_datagram(b"x" * 52, PEER, rig.clock.now) is False
    wrong_key = pack(Heartbeat(Role.PRIMARY, 0xA1, 9, 0xB2, State.PEER_VALIDATED), b"other")
    assert rig.agent.handle_datagram(wrong_key, PEER, rig.clock.now) is False
    assert rig.agent.sup.peer.rejected == 3 and rig.agent.sup.peer.received == 0
    assert rig.agent.sup.state is State.BOOT_DISARMED


def test_peer_loss_latches_at_600ms_and_only_reports_what_it_would_do(rig):
    rig.validate()
    rig.cycle(200)
    rig.cycle(200)
    assert rig.agent.sup.state is State.PEER_VALIDATED  # 400 ms: late
    assert rig.status_file()["peer"]["status"] == "late"
    rig.cycle(199)
    assert rig.agent.sup.state is State.PEER_VALIDATED  # 599 ms
    rig.cycle(1)
    status = rig.status_file()
    assert status["failover"] == {
        "state": "fault_latched",
        "since_age_s": 0.0,
        "reason": "peer_timeout",
        "rearm_required": True,
        "action_taken": "none",
        "would_do": outputs.fault_response("peer_timeout"),
    }
    assert status["authority"] == "observe" and status["peer"]["status"] == "lost"
    would = rig.events("would_do")
    assert [e["action"] for e in would] == [a[0] for a in outputs.DOCUMENTED_FAULT_RESPONSE]
    assert all(e["performed"] is False and e["authority"] == "observe" for e in would)
    # The latched state is what goes on the wire from now on, and it is logged once.
    rig.cycle()
    assert unpack(rig.sockets[0].sent[-1][0], KEY).state is State.FAULT_LATCHED
    assert len(rig.events("would_do")) == 5 and len(rig.events("failover_state")) == 2


def test_latch_holds_when_the_primary_returns_and_rearm_file_clears_it(rig):
    rig.validate()
    rig.cycle(600)
    assert rig.agent.sup.state is State.FAULT_LATCHED

    def request(nonce: str, confirmed: object = True) -> dict:
        agent_mod.write_json_atomic(
            str(rig.dir / agent_mod.REARM_REQUEST_FILE),
            {"nonce": nonce, "operator_confirmed": confirmed},
        )
        rig.cycle(10)
        assert not (rig.dir / agent_mod.REARM_REQUEST_FILE).exists()
        return json.loads((rig.dir / agent_mod.REARM_RESULT_FILE).read_text())

    refused = request("n1")
    assert (refused["nonce"], refused["outcome"]) == ("n1", "refused")
    assert "still lost" in refused["message"]
    assert rig.primary()  # the primary is back: no automatic recovery
    rig.cycle()
    assert rig.agent.sup.state is State.FAULT_LATCHED
    assert rig.status_file()["peer"]["status"] == "ok"
    assert request("n2", confirmed="yes")["outcome"] == "refused"  # not a confirmation
    assert rig.agent.sup.state is State.FAULT_LATCHED
    assert request("n3")["outcome"] == "rearmed"
    status = rig.status_file()
    assert status["failover"]["state"] == "peer_validated"
    assert status["failover"]["would_do"] == [] and status["last_rearm"]["nonce"] == "n3"
    assert request("n4")["outcome"] == "not_latched"
    assert [e["outcome"] for e in rig.events("rearm")] == [
        "refused",
        "refused",
        "rearmed",
        "not_latched",
    ]


def test_a_latch_survives_the_restart_that_empties_the_run_directory(tmp_path, monkeypatch):
    """systemd deletes RuntimeDirectory= on every stop; the latch is in the state directory."""
    run, state = tmp_path / "run", tmp_path / "state"
    run.mkdir()
    state.mkdir()
    cfg = parse_config({**_raw(tmp_path), "status_dir": str(run), "state_dir": str(state)})
    clock = Clock()
    first = Agent(cfg, KEY, clock_ms=clock, boot_id=0xB2, log_stream=io.StringIO())
    monkeypatch.setattr(first, "open_socket", FakeSocket)
    first.cycle(clock.now)
    hello = pack(Heartbeat(Role.PRIMARY, 0xA1, 1, 0xB2, State.PEER_VALIDATED), KEY)
    assert first.handle_datagram(hello, PEER, clock.now)
    clock.now += 600
    first.cycle(clock.now)
    assert first.sup.state is State.FAULT_LATCHED
    saved = {"active": True, "reason": "peer_timeout"}
    assert json.loads((state / agent_mod.LATCH_FILE).read_text()) == saved
    assert not (run / agent_mod.LATCH_FILE).exists()

    shutil.rmtree(run)  # what systemd does to the RuntimeDirectory when the service stops
    run.mkdir()  # and it is created again, empty, when the service starts
    log = io.StringIO()
    second = Agent(cfg, KEY, clock_ms=clock, boot_id=0xB3, log_stream=log)
    monkeypatch.setattr(second, "open_socket", FakeSocket)
    assert (second.sup.state, second.sup.fault_reason) == (State.FAULT_LATCHED, "peer_timeout")
    second.cycle(clock.now)
    assert unpack(second.sock.sent[-1][0], KEY).state is State.FAULT_LATCHED  # the Pi is told
    status = json.loads((run / agent_mod.STATUS_FILE).read_text())["failover"]
    assert (status["state"], status["reason"]) == ("fault_latched", "peer_timeout")
    assert "latch_restored" in [json.loads(line)["event"] for line in log.getvalue().splitlines()]


def test_a_corrupt_rearm_request_is_refused_not_obeyed(rig):
    rig.validate()
    rig.cycle(600)
    rig.primary()
    (rig.dir / agent_mod.REARM_REQUEST_FILE).write_text("{broken")
    rig.cycle(10)
    assert rig.agent.sup.state is State.FAULT_LATCHED
    assert rig.agent.last_rearm["outcome"] == "refused"


def test_bind_is_retried_with_backoff_and_supervision_continues_meanwhile(rig):
    rig.bind_error = OSError(99, "Cannot assign requested address")
    for _ in range(100):  # 20 s of cycles with the interface down
        rig.cycle()
    attempts = rig.bind_attempts
    gaps = [b - a for a, b in zip(attempts, attempts[1:], strict=False)]
    assert gaps[:3] == [1000, 2000, 4000] and set(gaps[3:]) == {5000}  # capped at 5 s
    assert rig.status_file()["heartbeat"]["state"] == "error"
    assert "cannot bind" in rig.status_file()["heartbeat"]["error"]
    assert rig.agent.sup.sequence == 0  # nothing claimed as sent
    rig.bind_error = None  # the interface is back
    for _ in range(26):
        rig.cycle()
    assert rig.sockets and rig.sockets[0].sent
    assert rig.status_file()["heartbeat"] == {**rig.status_file()["heartbeat"], "error": None}
    assert rig.status_file()["heartbeat"]["state"] == "running"


def test_persistent_send_failure_reopens_the_socket_and_recovers(rig):
    rig.validate()
    first = rig.sockets[0]
    first.fail = OSError(101, "Network is unreachable")
    for _ in range(agent_mod.SEND_FAILURES_BEFORE_REBIND):
        assert not first.closed
        rig.cycle(100)  # 500 ms in all: the primary is not yet lost
    assert first.closed and rig.agent.sock is None
    assert rig.agent.send_errors == agent_mod.SEND_FAILURES_BEFORE_REBIND
    for _ in range(12):
        rig.cycle(100)
    assert len(rig.sockets) == 2 and rig.sockets[1].sent  # sending again on a new socket
    assert rig.agent.sup.state is State.FAULT_LATCHED  # the outage itself is a peer loss


def test_repeating_log_events_are_rate_limited_and_counted(rig):
    rig.cycle()
    for _ in range(500):
        rig.agent.handle_datagram(b"junk", "10.0.0.9", rig.clock.now)
    assert len(rig.events("datagram_rejected")) == 1
    rig.clock.now += agent_mod.LOG_REPEAT_MS
    rig.agent.handle_datagram(b"junk", "10.0.0.9", rig.clock.now)
    events = rig.events("datagram_rejected")
    assert len(events) == 2 and events[1]["suppressed_since_last"] == 499
    assert rig.agent.sup.peer.rejected == 501  # counted even when not logged


def test_status_file_is_rewritten_atomically_and_carries_every_packet_field(rig):
    rig.validate()
    rig.cycle()
    rig.agent.write_status(rig.clock.now)
    status = rig.status_file()
    assert status["running"] is True and status["pid"] == os.getpid()
    assert status["local"] == {
        "role": "backup",
        "name": "Libre Alta",
        "boot_id": "000000b2",
        "uptime_s": 0.4,
    }
    assert status["peer"] == {
        "role": "primary",
        "name": "Pi 5",
        "status": "ok",
        "last_seen_age_ms": 200,
        "missed_heartbeats": 1,
        "received": 1,
        "rejected": 0,
        "sequence": 1,
        "boot_id": "000000a1",
        "reported_state": "peer_validated",
        "reported_fault_bits": 0,
        "hears_us": True,
    }
    assert status["heartbeat"]["sent"] == 2 and status["heartbeat"]["fault_bits_sent"] == 0
    assert status["heartbeat"]["designed_transport"] is True
    assert (status["heartbeat"]["late_after_ms"], status["heartbeat"]["lost_after_ms"]) == (
        400,
        600,
    )
    assert sorted(p.name for p in rig.dir.iterdir()) == ["status.json"]  # no temp file left


@pytest.mark.parametrize(
    ("transport", "designed"), [("ethernet", True), ("halow", True), ("wifi-bench", False)]
)
def test_status_says_whether_the_transport_is_the_designed_link(tmp_path, transport, designed):
    """Same flag, same name and same values as the Pi's heartbeat.designed_transport."""
    agent = Agent(parse_config(_raw(tmp_path, transport=transport)), KEY, log_stream=io.StringIO())
    heartbeat = agent.status(agent.started_ms)["heartbeat"]
    assert (heartbeat["transport"], heartbeat["designed_transport"]) == (transport, designed)


def test_run_loop_sleeps_between_cycles_and_stops_cleanly(tmp_path):
    """Real clock and a real loopback socket for half a second: about 5 Hz, not a spin."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind((LOCAL, 0))
        port = probe.getsockname()[1]
    log = io.StringIO()
    agent = Agent(parse_config(_raw(tmp_path, port=port, period_ms=50)), KEY, log_stream=log)
    cycles = []
    original = agent.cycle
    agent.cycle = lambda now: (cycles.append(now), original(now))
    stop = threading.Event()
    thread = threading.Thread(target=agent.run, args=(stop,))
    thread.start()
    stop.wait(0.5)
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert 4 <= len(cycles) <= 20, cycles  # ~10 expected at 50 ms; a spin would be thousands
    assert agent.sock is None
    assert json.loads((tmp_path / "status.json").read_text())["running"] is False
    assert json.loads(log.getvalue().splitlines()[-1])["event"] == "agent_stopped"


class LinkSocket(FakeSocket):
    """Holds what the primary sent until the agent reads it."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting: list[bytes] = []

    def recvfrom(self, _size: int) -> tuple[bytes, tuple[str, int]]:
        if not self.waiting:
            raise BlockingIOError
        return self.waiting.pop(0), (PEER, 47010)


def _run_against_primary(rig, monkeypatch, sends: list[int], *, until: int, stall=None) -> None:
    """The agent's real loop in virtual time. The primary sends at ``sends`` (ms from now); the
    loop stops at the latch or at ``until``. ``stall`` = (cycle, ms): that cycle takes so long."""
    start, link, stop = rig.clock.now, LinkSocket(), threading.Event()
    due = [start + t for t in sends]
    monkeypatch.setattr(rig.agent, "open_socket", lambda: link)
    cycles, original = [0], rig.agent.cycle

    def arrive(now: int) -> None:
        while due and due[0] <= now:
            due.pop(0)
            rig.seq += 1
            heartbeat = Heartbeat(Role.PRIMARY, 0xA1, rig.seq, 0xB2, State.PEER_VALIDATED)
            link.waiting.append(pack(heartbeat, KEY))

    def cycle(now: int) -> None:
        original(now)
        cycles[0] += 1
        if stall and cycles[0] == stall[0]:
            rig.clock.now += stall[1]
            arrive(rig.clock.now)

    def select(_r, _w, _x, timeout_s: float):
        until_ms = rig.clock.now + max(1, round(timeout_s * 1000))
        rig.clock.now = min(until_ms, due[0]) if due and due[0] > rig.clock.now else until_ms
        arrive(rig.clock.now)
        if rig.agent.sup.state is State.FAULT_LATCHED or rig.clock.now - start >= until:
            stop.set()
        return ([link] if link.waiting else []), [], []

    monkeypatch.setattr(rig.agent, "cycle", cycle)
    monkeypatch.setattr(agent_mod.select, "select", select)
    rig.agent.run(stop)


@pytest.mark.parametrize("phase_ms", range(0, 200, 10))
def test_a_dead_primary_is_noticed_within_r25_whenever_it_dies(rig, monkeypatch, phase_ms):
    """The agent looked only once per 200 ms cycle: up to 800 ms after the last heartbeat."""
    start, last = rig.clock.now, 1000 + phase_ms
    sends = [t + phase_ms for t in range(0, 1001, 200)]
    _run_against_primary(rig, monkeypatch, sends, until=3000)
    assert rig.agent.sup.fault_reason == "peer_timeout"
    assert 600 <= rig.agent.sup.state_since_ms - (start + last) < 700
    assert rig.events("peer_status")[-1]["status"] == "lost"


def test_a_heartbeat_that_waited_out_a_stall_is_not_a_lost_primary(rig, monkeypatch):
    _run_against_primary(rig, monkeypatch, list(range(50, 3000, 200)), until=3000, stall=(5, 700))
    assert rig.agent.sup.state is State.PEER_VALIDATED


def test_a_dead_primary_does_not_make_the_loop_spin(rig, monkeypatch):
    rig.agent.sup.latch("peer_reported_fault", rig.clock.now)
    wakes, start = [0], rig.clock.now
    link, stop = LinkSocket(), threading.Event()
    monkeypatch.setattr(rig.agent, "open_socket", lambda: link)
    rig.primary()

    def select(_r, _w, _x, timeout_s: float):
        wakes[0] += 1
        rig.clock.now += max(1, round(timeout_s * 1000))
        if rig.clock.now - start >= 10_000:
            stop.set()
        return [], [], []

    monkeypatch.setattr(agent_mod.select, "select", select)
    rig.agent.run(stop)
    assert wakes[0] <= 10_000 / 200 + 2


def test_peer_recovery_is_always_logged_even_right_after_other_peer_events(rig):
    rig.validate()
    rig.cycle(200)
    rig.cycle(200)  # late, logged
    rig.cycle(200)  # lost
    assert rig.primary()  # back within the rate-limit window of the "late" line
    edges = [(e["previous"], e["status"]) for e in rig.events("peer_status")]
    assert edges == [("lost", "ok"), ("ok", "late"), ("late", "lost"), ("lost", "ok")]


def test_a_second_agent_cannot_bind_the_same_address_and_port(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind((LOCAL, 0))
        port = probe.getsockname()[1]
    cfg = parse_config(_raw(tmp_path, port=port))
    first = Agent(cfg, KEY, log_stream=io.StringIO()).open_socket()
    try:
        with pytest.raises(OSError):
            Agent(cfg, KEY, log_stream=io.StringIO()).open_socket()
    finally:
        first.close()
