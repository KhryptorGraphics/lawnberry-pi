import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "systemd" / "rtk-base" / "rtk-base-configure"


def load_tool(detect=False):
    loader = importlib.machinery.SourceFileLoader("rtk_base_configure", str(SCRIPT))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    # Hermetic: neither a developer machine's /etc/rtk-base/receiver.env or RTK_BASE_RECEIVER nor
    # its USB devices may decide which port a test opens. Tests of the search (`detect`) plug
    # in their own; the others have the receiver found on /dev/ttyS7.
    module.RECEIVER_ENV_FILE = "/nonexistent/rtk-base/receiver.env"
    os.environ.pop("RTK_BASE_RECEIVER", None)
    if not detect:
        module.find_receiver = lambda: "/dev/ttyS7"
    return module


def test_missing_action_fails_before_hardware_access(monkeypatch):
    tool = load_tool()
    service_calls = []
    monkeypatch.setattr(
        tool.subprocess,
        "run",
        lambda argv, **kwargs: service_calls.append(argv),
    )
    monkeypatch.setattr(
        tool.serial,
        "Serial",
        lambda *args, **kwargs: pytest.fail("opened tty"),
    )

    with pytest.raises(SystemExit) as error:
        tool.main([])

    assert error.value.code == 2
    assert service_calls == []


@pytest.mark.parametrize(
    "coordinates",
    [("nan", "0", "0"), ("not-a-number", "1", "2"), ("0", "0", "0")],
    ids=["nonfinite", "malformed", "zero"],
)
def test_invalid_lock_coordinates_fail_before_hardware_access(monkeypatch, coordinates):
    tool = load_tool()
    service_calls = []
    monkeypatch.setattr(
        tool.subprocess,
        "run",
        lambda argv, **kwargs: service_calls.append(argv),
    )
    monkeypatch.setattr(
        tool.serial,
        "Serial",
        lambda *args, **kwargs: pytest.fail("opened tty"),
    )

    with pytest.raises(SystemExit) as error:
        tool.main(["--lock", *coordinates])

    assert error.value.code == 2
    assert service_calls == []


def test_restore_rtcm_requires_verify_fixed(monkeypatch):
    tool = load_tool()
    service_calls = []
    monkeypatch.setattr(
        tool.subprocess,
        "run",
        lambda argv, **kwargs: service_calls.append(argv),
    )
    monkeypatch.setattr(
        tool.serial,
        "Serial",
        lambda *args, **kwargs: pytest.fail("opened tty"),
    )

    with pytest.raises(SystemExit) as error:
        tool.main(["--status", "--restore-rtcm"])

    assert error.value.code == 2
    assert service_calls == []


def sentence(body):
    checksum = 0
    for character in body:
        checksum ^= ord(character)
    return f"${body}*{checksum:02X}\r\n".encode("ascii")


class FakePort:
    def __init__(self, responses):
        self.responses = responses
        self.buffer = bytearray()
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def reset_input_buffer(self):
        self.buffer.clear()

    def write(self, data):
        command = data[1:].split(b"*", 1)[0].decode("ascii")
        self.sent.append(command)
        self.buffer.extend(self.responses.get(command, b""))

    def flush(self):
        return None

    def read(self, size):
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result


def receiver_responses():
    return {
        "PQTMVERNO": sentence("PQTMVERNO,LC29HBSNR11A01S,2023/02/13,15:22:59"),
        "PQTMCFGSVIN,R": sentence("PQTMCFGSVIN,OK,2,0,0.0,-2472446.4619,4828304.1363,3343730.2653"),
        "PAIR433": (sentence("PAIR001,433,0") + sentence("PAIR433,1")),
        "PAIR435": (sentence("PAIR001,435,0") + sentence("PAIR435,1")),
        "PAIR437": (sentence("PAIR001,437,0") + sentence("PAIR437,1")),
    }


def test_status_records_the_receiver_state_privately_and_restores_service(
    monkeypatch, tmp_path, capsys
):
    """netpanel's "Read receiver status" runs --status and shows receiver-state.json."""
    tool = load_tool()
    port = FakePort(receiver_responses())
    service_calls = []
    serial_options = {}
    clock = [0.0]

    def run(argv, **kwargs):
        service_calls.append(argv)
        return SimpleNamespace(returncode=1 if argv[0] == "fuser" else 0)

    def open_port(*args, **kwargs):
        serial_options.update(kwargs)
        return port

    def monotonic():
        clock[0] += 0.1
        return clock[0]

    monkeypatch.setattr(tool.subprocess, "run", run)
    monkeypatch.setattr(tool.serial, "Serial", open_port)
    monkeypatch.setattr(tool.time, "monotonic", monotonic)
    monkeypatch.setattr(tool, "STATE_DIR", str(tmp_path / "state"))

    assert tool.frame("PQTMVERNO") == b"$PQTMVERNO*58\r\n"
    assert tool.main(["--status"]) == 0

    assert port.sent == [
        "PQTMVERNO",
        "PQTMCFGSVIN,R",
        "PAIR433",
        "PAIR435",
        "PAIR437",
    ]
    assert service_calls[-1] == ["systemctl", "start", "rtk-base.service"]
    assert serial_options["exclusive"] is True
    state_file = tmp_path / "state" / "receiver-state.json"
    assert state_file.stat().st_mode & 0o777 == 0o600
    assert json.loads(state_file.read_text())["pairs"] == {
        "msm_mode": 1,
        "arp_1005": 1,
        "ephemeris": 1,
    }
    assert "-2472446.4619" not in capsys.readouterr().out


def test_a_failed_status_read_is_recorded_for_the_panel(monkeypatch, tmp_path, capsys):
    """netpanel shows the last failure from last-operation.json, read-only actions included."""
    tool = load_tool()
    monkeypatch.setattr(
        tool,
        "_execute_receiver_operation",
        lambda *args: (_ for _ in ()).throw(tool.ReceiverError("no reply")),
    )
    monkeypatch.setattr(tool, "_service_was_active", lambda: False)
    monkeypatch.setattr(tool, "_require_unowned_port", lambda path: None)
    monkeypatch.setattr(tool, "STATE_DIR", str(tmp_path / "state"))

    assert tool.main(["--status"]) == 1
    record = json.loads((tmp_path / "state" / "last-operation.json").read_text())
    assert record["operation"] == "status"
    assert record["result"] == "failed"
    assert record["write_attempted"] is False
    assert record["error"] == "no reply"
    assert "no reply" in capsys.readouterr().err


class StatefulPort(FakePort):
    def __init__(
        self,
        pairs=None,
        echo_commands=(),
        failed_commands=(),
        svin=None,
        passive_status=None,
    ):
        super().__init__({})
        self.passive_status = passive_status
        self.pairs = pairs or {
            "msm_mode": 1,
            "arp_1005": 1,
            "ephemeris": 1,
        }
        self.svin = svin or [
            "2",
            "0",
            "0.0",
            "-2472446.4619",
            "4828304.1363",
            "3343730.2653",
        ]
        self.echo_commands = set(echo_commands)
        self.failed_commands = set(failed_commands)

    def read(self, size):
        if self.passive_status is not None:
            self.buffer.extend(sentence(self.passive_status))
        return super().read(size)

    def _reply(self, body):
        self.buffer.extend(sentence(body))

    def write(self, data):
        command = data[1:].split(b"*", 1)[0].decode("ascii")
        self.sent.append(command)
        if command in self.echo_commands:
            self.buffer.extend(data)
            return
        if command in self.failed_commands:
            command_id = command.split(",", 1)[0][4:]
            self._reply(f"PAIR001,{command_id},2")
            return
        if command == "PQTMVERNO":
            self._reply("PQTMVERNO,LC29HBSNR11A01S,2023/02/13,15:22:59")
        elif command == "PQTMCFGSVIN,R":
            self._reply("PQTMCFGSVIN,OK," + ",".join(self.svin))
        elif command.startswith("PQTMCFGSVIN,W,"):
            self.svin = command.split(",")[2:]
            self._reply("PQTMCFGSVIN,OK")
        elif command.startswith("PQTMCFGMSGRATE,W,"):
            self._reply("PQTMCFGMSGRATE,OK")
        elif command == "PQTMSAVEPAR":
            self._reply("PQTMSAVEPAR,OK")
        elif command.startswith("PAIR432,"):
            self.pairs["msm_mode"] = int(command.split(",")[1])
            self._reply("PAIR001,432,0")
        elif command.startswith("PAIR434,"):
            self.pairs["arp_1005"] = int(command.split(",")[1])
            self._reply("PAIR001,434,0")
        elif command.startswith("PAIR436,"):
            self.pairs["ephemeris"] = int(command.split(",")[1])
            self._reply("PAIR001,436,0")
        elif command in {"PAIR433", "PAIR435", "PAIR437"}:
            query_id = int(command[4:])
            self._reply(f"PAIR001,{query_id},0")
            key = {433: "msm_mode", 435: "arp_1005", 437: "ephemeris"}[query_id]
            self._reply(f"{command},{self.pairs[key]}")


def patch_execution(monkeypatch, tool, port, tmp_path, active=False, owned=False):
    service_calls = []
    clock = [0.0]
    serial_owned = owned

    def run(argv, **kwargs):
        service_calls.append(argv)
        if argv[:2] == ["systemctl", "stop"]:
            nonlocal serial_owned
            serial_owned = False
        if argv[0] == "fuser":
            return SimpleNamespace(returncode=0 if serial_owned else 1)
        if argv[:3] == ["systemctl", "is-active", "--quiet"]:
            return SimpleNamespace(returncode=0 if active else 3)
        return SimpleNamespace(returncode=0)

    def monotonic():
        clock[0] += 0.1
        return clock[0]

    monkeypatch.setattr(tool.subprocess, "run", run)
    monkeypatch.setattr(tool.serial, "Serial", lambda *a, **kw: port)
    monkeypatch.setattr(tool.time, "monotonic", monotonic)
    monkeypatch.setattr(tool, "STATE_DIR", str(tmp_path / "state"))
    fixed_record = tmp_path / "state" / "fixed-verified"
    monkeypatch.setattr(tool, "FIXED_RECORD", str(fixed_record))
    return service_calls


def test_rtcm_only_changes_only_missing_flags(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(pairs={"msm_mode": 0, "arp_1005": 1, "ephemeris": 1})
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path)

    assert tool.main(["--rtcm-only"]) == 0

    assert port.sent.count("PAIR432,1") == 1
    assert not any(command.startswith("PQTMCFGSVIN,W,") for command in port.sent)
    assert "PQTMSAVEPAR" not in port.sent
    assert port.pairs == {
        "msm_mode": 1,
        "arp_1005": 1,
        "ephemeris": 1,
    }
    assert ["systemctl", "start", "rtk-base.service"] not in service_calls


def test_rtcm_only_rejects_nonfixed_mode_before_writing(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        pairs={"msm_mode": 0, "arp_1005": 0, "ephemeris": 0},
        svin=["1", "43200", "15.0", "0.0", "0.0", "0.0"],
    )
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)

    assert tool.main(["--rtcm-only"]) == 1

    assert not any(command.startswith("PAIR432,") for command in port.sent)
    assert not any(",W," in command for command in port.sent)
    assert ["systemctl", "start", "rtk-base.service"] in service_calls


def test_receiver_echo_blocks_all_setting_writes(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(echo_commands={"PQTMVERNO"})
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)

    assert tool.main(["--survey"]) == 1

    assert port.sent == ["PQTMVERNO"]
    assert not any(",W," in command for command in port.sent)
    assert ["systemctl", "start", "rtk-base.service"] in service_calls


def test_wrong_receiver_model_blocks_configuration_writes(monkeypatch, tmp_path):
    tool = load_tool()
    responses = receiver_responses()
    responses["PQTMVERNO"] = sentence("PQTMVERNO,LC29HDA,2023/02/13,15:22:59")
    port = FakePort(responses)
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)

    assert tool.main(["--survey"]) == 1

    assert port.sent == ["PQTMVERNO"]
    assert ["systemctl", "start", "rtk-base.service"] in service_calls


def test_corrupt_firmware_reply_blocks_configuration_writes(monkeypatch, tmp_path):
    tool = load_tool()
    responses = receiver_responses()
    responses["PQTMVERNO"] = responses["PQTMVERNO"][:-4] + b"00\r\n"
    port = FakePort(responses)
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)

    assert tool.main(["--survey"]) == 1

    assert port.sent == ["PQTMVERNO"]
    assert ["systemctl", "start", "rtk-base.service"] in service_calls


def test_failed_rtcm_ack_keeps_forwarder_stopped(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        pairs={"msm_mode": 0, "arp_1005": 1, "ephemeris": 1},
        failed_commands={"PAIR432,1"},
    )
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)

    assert tool.main(["--rtcm-only"]) == 1

    result = json.loads((tmp_path / "state" / "last-operation.json").read_text())
    assert result["write_attempted"] is True
    assert result["rollback"] == "confirmed"
    assert ["systemctl", "start", "rtk-base.service"] not in service_calls


def expected_verification_lifecycle(active, serial_accessed=True):
    calls = [["systemctl", "is-active", "--quiet", "rtk-base.service"]]
    if active:
        calls.extend(
            [
                ["systemctl", "stop", "rtk-base.service"],
                ["fuser", "-s", "/dev/ttyS7"],
                ["fuser", "-s", "/dev/ttyS7"],
                ["systemctl", "start", "rtk-base.service"],
            ]
        )
    elif serial_accessed:
        calls.append(["fuser", "-s", "/dev/ttyS7"])
    return calls


def write_fixed_record(tool, ecef=None, serial_path="/dev/ttyS7"):
    record = {
        "serial_path": serial_path,
        "firmware": "LC29HBSNR11A01S,2023/02/13,15:22:59",
        "ecef_m": ecef or ["-2472446.4619", "4828304.1363", "3343730.2653"],
    }
    path = Path(tool.FIXED_RECORD)
    path.parent.mkdir(mode=0o700)
    path.write_text(json.dumps(record))
    path.chmod(0o600)


def test_verify_fixed_restores_only_missing_rtcm_flags(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(pairs={"msm_mode": 1, "arp_1005": 0, "ephemeris": 1})
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)
    write_fixed_record(tool)

    assert tool.main(["--verify-fixed", "--restore-rtcm", "--port", "/dev/ttyS7"]) == 0

    assert port.sent.count("PAIR434,1") == 1
    assert not any(",W," in command for command in port.sent)
    assert "PQTMSAVEPAR" not in port.sent
    assert service_calls == expected_verification_lifecycle(active=True)


def test_restore_rtcm_rejects_ecef_mismatch_before_setters(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        pairs={"msm_mode": 0, "arp_1005": 0, "ephemeris": 0},
        svin=[
            "2",
            "0",
            "0.0",
            "-2472446.4719",
            "4828304.1363",
            "3343730.2653",
        ],
    )
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)
    write_fixed_record(tool)

    assert tool.main(["--verify-fixed", "--restore-rtcm", "--port", "/dev/ttyS7"]) == 1

    assert not any(command.startswith("PAIR432,") for command in port.sent)
    assert not any(command.startswith("PAIR434,") for command in port.sent)
    assert not any(",W," in command for command in port.sent)
    assert service_calls == expected_verification_lifecycle(active=True)


def test_survey_starts_one_long_survey_without_starting_forwarder(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort()
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)
    write_fixed_record(tool)
    write_accepted_position(tool, "old-boot")

    assert tool.main(["--survey"]) == 0

    assert "PQTMCFGSVIN,W,1,43200,15.0,0.0,0.0,0.0" in port.sent
    assert "PQTMCFGMSGRATE,W,PQTMSVINSTATUS,1,1" in port.sent
    assert "PQTMSAVEPAR" not in port.sent
    assert ["systemctl", "start", "rtk-base.service"] not in service_calls
    assert (tmp_path / "state" / "survey-started.json").exists()
    assert not (tmp_path / "state" / "fixed-verified").exists()
    assert not (tmp_path / "state" / "accepted-position.json").exists()


def test_a_survey_duration_goes_to_the_receiver_and_the_record(monkeypatch, tmp_path, capsys):
    """netpanel offers 1-24 h surveys: --duration sets the receiver's own survey length."""
    tool = load_tool()
    port = StatefulPort()
    patch_execution(monkeypatch, tool, port, tmp_path)

    assert tool.main(["--survey", "--duration", "3600"]) == 0

    assert "PQTMCFGSVIN,W,1,3600,15.0,0.0,0.0,0.0" in port.sent
    started = json.loads((tmp_path / "state" / "survey-started.json").read_text())
    assert started["duration_s"] == 3600
    assert "1-hour survey started" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["--survey", "--duration", "599"],
        ["--survey", "--duration", "86401"],
        ["--survey-status", "--duration", "3600"],
    ],
    ids=["too-short", "too-long", "not-a-survey"],
)
def test_a_bad_duration_fails_before_hardware_access(monkeypatch, argv):
    tool = load_tool()
    service_calls = []
    monkeypatch.setattr(
        tool.subprocess, "run", lambda command, **kwargs: service_calls.append(command)
    )
    monkeypatch.setattr(tool.serial, "Serial", lambda *args, **kwargs: pytest.fail("opened tty"))

    with pytest.raises(SystemExit) as error:
        tool.main([*argv, "--port", "/dev/ttyS7"])

    assert error.value.code == 2
    assert service_calls == []


def test_lock_saves_verified_ecef_without_creating_ready_record(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        svin=["1", "43200", "15.0", "0.0", "0.0", "0.0"],
        passive_status=(
            "PQTMSVINSTATUS,1,1200,2,0,0,15,43200,-2472446.4619,4828304.1363,3343730.2653,0.02"
        ),
    )
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)
    write_fixed_record(tool)
    write_accepted_position(tool, "old-boot")

    assert (
        tool.main(
            [
                "--lock",
                "-2472446.4619",
                "4828304.1363",
                "3343730.2653",
            ]
        )
        == 0
    )

    lock_command = "PQTMCFGSVIN,W,2,0,0.0,-2472446.4619,4828304.1363,3343730.2653"
    assert port.sent.index(lock_command) < port.sent.index("PQTMCFGMSGRATE,W,PQTMSVINSTATUS,0,1")
    assert port.sent.index("PQTMSAVEPAR") > port.sent.index("PQTMCFGMSGRATE,W,PQTMSVINSTATUS,0,1")
    candidate = json.loads((tmp_path / "state" / "accepted-position.json").read_text())
    assert candidate["cold_boot_verified"] is False
    assert candidate["coordinate_source"] == "survey"
    assert candidate["survey_evidence"]["valid"] == 2
    assert candidate["survey_evidence"]["mean_accuracy_m"] == 0.02
    assert candidate["survey_evidence"]["time_of_week"] == 1200.0
    assert candidate["survey_evidence"]["ecef_m"] == candidate["ecef_m"]
    assert candidate["boot_id"] != "old-boot"
    assert not (tmp_path / "state" / "fixed-verified").exists()
    assert ["systemctl", "start", "rtk-base.service"] in service_calls


def test_lock_rejects_incomplete_survey_without_writing(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        svin=["1", "43200", "15.0", "0.0", "0.0", "0.0"],
        passive_status=(
            "PQTMSVINSTATUS,1,1200,1,0,0,15,43200,-2472446.4619,4828304.1363,3343730.2653,4.7"
        ),
    )
    patch_execution(monkeypatch, tool, port, tmp_path, active=False)
    write_fixed_record(tool)

    assert tool.main(["--lock", "-2472446.4619", "4828304.1363", "3343730.2653"]) == 1

    assert not any(
        command.startswith(("PQTMCFGSVIN,W", "PAIR432,", "PAIR434,", "PAIR436,"))
        for command in port.sent
    )
    assert not (tmp_path / "state" / "accepted-position.json").exists()
    assert (tmp_path / "state" / "fixed-verified").exists()


def test_lock_rejects_mismatched_survey_mean_without_writing(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        svin=["1", "43200", "15.0", "0.0", "0.0", "0.0"],
        passive_status=(
            "PQTMSVINSTATUS,1,1200,2,0,0,15,43200,-250912.8510,-5449614.5848,3293386.3507,0.02"
        ),
    )
    patch_execution(monkeypatch, tool, port, tmp_path, active=False)
    write_fixed_record(tool)

    assert tool.main(["--lock", "-2472446.4619", "4828304.1363", "3343730.2653"]) == 1

    assert not any(
        command.startswith(("PQTMCFGSVIN,W", "PAIR432,", "PAIR434,", "PAIR436,"))
        for command in port.sent
    )
    assert not (tmp_path / "state" / "accepted-position.json").exists()


def test_lock_arp_is_explicitly_separate_from_survey_lock(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        svin=["1", "43200", "15.0", "0.0", "0.0", "0.0"],
        passive_status="PQTMSVINSTATUS,1,1200,1,0,0,15,43200,0,0,0,0",
    )
    patch_execution(monkeypatch, tool, port, tmp_path, active=False)

    assert (
        tool.main(
            [
                "--lock-arp",
                "-2472446.4619",
                "4828304.1363",
                "3343730.2653",
                "--arp-source",
                "Registered land survey, monument LB-ARP-01",
            ]
        )
        == 0
    )

    assert "PQTMCFGSVIN,W,2,0,0.0,-2472446.4619,4828304.1363,3343730.2653" in port.sent
    candidate = json.loads((tmp_path / "state" / "accepted-position.json").read_text())
    assert candidate["coordinate_source"] == "arp"
    assert candidate["arp_source"] == "Registered land survey, monument LB-ARP-01"
    assert "survey_evidence" not in candidate


def test_lock_arp_requires_source_before_hardware_access(monkeypatch, capsys):
    tool = load_tool()
    monkeypatch.setattr(
        tool.serial,
        "Serial",
        lambda *args, **kwargs: pytest.fail("opened tty"),
    )

    with pytest.raises(SystemExit) as error:
        tool.main(["--lock-arp", "-2472446.4619", "4828304.1363", "3343730.2653"])

    assert error.value.code == 2
    assert "--arp-source" in capsys.readouterr().err


def test_survey_status_reads_without_sending_commands(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        passive_status=(
            "PQTMSVINSTATUS,1,1200,2,0,0,15,43200,-2472446.4619,4828304.1363,3343730.2653,0.02"
        )
    )
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)

    assert tool.main(["--survey-status"]) == 0

    status = json.loads((tmp_path / "state" / "survey-status.json").read_text())
    assert status["valid"] == 2
    assert status["ecef_m"] == [
        "-2472446.4619",
        "4828304.1363",
        "3343730.2653",
    ]
    assert port.sent == []
    assert ["systemctl", "start", "rtk-base.service"] in service_calls


def test_survey_status_without_a_position_fix_reports_the_observation_count(
    monkeypatch, tmp_path, capsys
):
    """Before its first fix the receiver sends the time, mean and accuracy fields empty."""
    tool = load_tool()
    port = StatefulPort(passive_status="PQTMSVINSTATUS,1,,1,0,0,57,3600,,,,")
    patch_execution(monkeypatch, tool, port, tmp_path)

    assert tool.main(["--survey-status"]) == 0

    status = json.loads((tmp_path / "state" / "survey-status.json").read_text())
    assert status["valid"] == 1
    assert status["observations"] == 57
    assert status["ecef_m"] is None and status["mean_accuracy_m"] is None
    assert "no position fix yet (57 observations)" in capsys.readouterr().out


def test_state_record_preserves_exact_receiver_ecef_text_for_rollback():
    tool = load_tool()
    port = StatefulPort()
    state = tool.read_state(port, "/dev/ttyS7")
    before = tool.state_record(state)

    expected = ["-2472446.4619", "4828304.1363", "3343730.2653"]
    assert before["svin"]["ecef_m"] == expected
    assert before["svin"]["ecef_text"] == expected

    port.sent.clear()
    mutation = {"attempted": False}
    tool._restore_svin(port, before, mutation, save=False)

    assert "PQTMCFGSVIN,W,2,0,0.0," + ",".join(expected) in port.sent


def test_restore_svin_accepts_persisted_string_record():
    tool = load_tool()
    before = {
        "serial_path": "/dev/ttyS7",
        "firmware": "LC29HBSNR11A01S,2023/02/13,15:22:59",
        "svin": {
            "mode": 2,
            "min_duration": 0,
            "accuracy_limit_m": 0.0,
            "ecef_m": [
                "-2472446.4619",
                "4828304.1363",
                "3343730.2653",
            ],
        },
    }
    port = StatefulPort()
    mutation = {"attempted": False}

    tool._restore_svin(port, before, mutation, save=True)

    assert "PQTMCFGSVIN,W,2,0,0.0,-2472446.4619,4828304.1363,3343730.2653" in port.sent
    assert "PQTMSAVEPAR" in port.sent


def test_failed_lock_write_restores_mode_and_keeps_service_stopped(monkeypatch, tmp_path):
    tool = load_tool()
    original_svin = ["1", "43200", "15.0", "0.0", "0.0", "0.0"]
    port = StatefulPort(
        svin=original_svin,
        failed_commands={"PQTMCFGMSGRATE,W,PQTMSVINSTATUS,0,1"},
        passive_status=(
            "PQTMSVINSTATUS,1,1200,2,0,0,15,43200,-2472446.4619,4828304.1363,3343730.2653,0.02"
        ),
    )
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)
    write_fixed_record(tool)
    write_accepted_position(tool, "old-boot")
    previous_fixed = Path(tool.FIXED_RECORD).read_bytes()
    previous_candidate = (tmp_path / "state" / "accepted-position.json").read_bytes()

    assert tool.main(["--lock", "-2472446.4619", "4828304.1363", "3343730.2653"]) == 1

    assert port.svin == original_svin
    assert "PQTMSAVEPAR" not in port.sent
    result = json.loads((tmp_path / "state" / "last-operation.json").read_text())
    assert result["write_attempted"] is True
    assert result["rollback"].startswith("unconfirmed:")
    assert (tmp_path / "state" / "accepted-position.json").read_bytes() == previous_candidate
    assert Path(tool.FIXED_RECORD).read_bytes() == previous_fixed
    assert ["systemctl", "start", "rtk-base.service"] not in service_calls


def write_accepted_position(tool, boot_id):
    path = Path(tool.STATE_DIR) / "accepted-position.json"
    path.parent.mkdir(mode=0o700, exist_ok=True)
    candidate = {
        "serial_path": "/dev/ttyS7",
        "firmware": "LC29HBSNR11A01S,2023/02/13,15:22:59",
        "ecef_m": ["-2472446.4619", "4828304.1363", "3343730.2653"],
        "coordinate_source": "survey",
        "survey_evidence": {
            "valid": 2,
            "ecef_m": ["-2472446.4619", "4828304.1363", "3343730.2653"],
            "mean_accuracy_m": 0.02,
            "time_of_week": 1200.0,
        },
        "accepted_at": "2026-11-24T00:00:00+00:00",
        "boot_id": boot_id,
        "cold_boot_verified": False,
    }
    path.write_text(json.dumps(candidate))
    path.chmod(0o600)


def test_verify_fixed_promotes_candidate_after_cold_boot(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort()
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)
    boot_id_path = tmp_path / "boot_id"
    boot_id_path.write_text("new-boot\n")
    monkeypatch.setattr(tool, "BOOT_ID_PATH", str(boot_id_path), raising=False)
    write_accepted_position(tool, "old-boot")

    assert (
        tool.main(
            [
                "--verify-fixed",
                "--attest-receiver-cold-cycle",
                "--port",
                "/dev/ttyS7",
            ]
        )
        == 0
    )

    fixed = json.loads(Path(tool.FIXED_RECORD).read_text())
    assert set(fixed) == {"serial_path", "firmware", "ecef_m"}
    assert fixed["ecef_m"] == [
        "-2472446.4619",
        "4828304.1363",
        "3343730.2653",
    ]
    candidate = json.loads((tmp_path / "state" / "accepted-position.json").read_text())
    assert candidate["cold_boot_verified"] is True
    assert service_calls == expected_verification_lifecycle(active=True)


def test_verify_fixed_rejects_mismatched_survey_evidence(monkeypatch, tmp_path, capsys):
    tool = load_tool()
    port = StatefulPort()
    patch_execution(monkeypatch, tool, port, tmp_path)
    boot_id_path = tmp_path / "boot_id"
    boot_id_path.write_text("new-boot\n")
    monkeypatch.setattr(tool, "BOOT_ID_PATH", str(boot_id_path), raising=False)
    write_accepted_position(tool, "old-boot")
    candidate_path = tmp_path / "state" / "accepted-position.json"
    candidate = json.loads(candidate_path.read_text())
    candidate["survey_evidence"]["ecef_m"][0] = "-2472446.4719"
    candidate_path.write_text(json.dumps(candidate))
    candidate_path.chmod(0o600)

    assert (
        tool.main(
            [
                "--verify-fixed",
                "--attest-receiver-cold-cycle",
                "--port",
                "/dev/ttyS7",
            ]
        )
        == 1
    )

    assert port.sent == []
    assert not Path(tool.FIXED_RECORD).exists()
    assert "invalid survey evidence" in capsys.readouterr().err


def test_verify_fixed_does_not_promote_before_boot_id_changes(monkeypatch, tmp_path, capsys):
    tool = load_tool()
    port = StatefulPort()
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path)
    boot_id_path = tmp_path / "boot_id"
    boot_id_path.write_text("same-boot\n")
    monkeypatch.setattr(tool, "BOOT_ID_PATH", str(boot_id_path), raising=False)
    write_accepted_position(tool, "same-boot")

    assert (
        tool.main(
            [
                "--verify-fixed",
                "--attest-receiver-cold-cycle",
                "--port",
                "/dev/ttyS7",
            ]
        )
        == 1
    )

    assert port.sent == []
    assert service_calls == expected_verification_lifecycle(active=False, serial_accessed=False)
    assert not Path(tool.FIXED_RECORD).exists()
    assert "cold boot has not occurred" in capsys.readouterr().err


def test_warm_boot_id_change_cannot_promote_candidate(monkeypatch, tmp_path, capsys):
    tool = load_tool()
    port = StatefulPort()
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path)
    boot_id_path = tmp_path / "boot_id"
    boot_id_path.write_text("new-boot\n")
    monkeypatch.setattr(tool, "BOOT_ID_PATH", str(boot_id_path), raising=False)
    write_accepted_position(tool, "old-boot")

    assert tool.main(["--verify-fixed", "--port", "/dev/ttyS7"]) == 1

    assert port.sent == []
    assert service_calls == expected_verification_lifecycle(active=False, serial_accessed=False)
    assert not Path(tool.FIXED_RECORD).exists()
    assert "--attest-receiver-cold-cycle" in capsys.readouterr().err


def test_restore_rtcm_promotes_only_after_readback(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(pairs={"msm_mode": 1, "arp_1005": 0, "ephemeris": 1})
    patch_execution(monkeypatch, tool, port, tmp_path)
    boot_id_path = tmp_path / "boot_id"
    boot_id_path.write_text("new-boot\n")
    monkeypatch.setattr(tool, "BOOT_ID_PATH", str(boot_id_path), raising=False)
    write_accepted_position(tool, "old-boot")

    assert (
        tool.main(
            [
                "--verify-fixed",
                "--restore-rtcm",
                "--attest-receiver-cold-cycle",
                "--port",
                "/dev/ttyS7",
            ]
        )
        == 0
    )

    fixed = json.loads(Path(tool.FIXED_RECORD).read_text())
    assert fixed["ecef_m"][0] == "-2472446.4619"
    assert port.sent.count("PAIR434,1") == 1
    assert "PQTMCFGSVIN,W" not in port.sent
    assert "PQTMSAVEPAR" not in port.sent


def test_failed_fixed_restore_returns_original_flags(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort(
        pairs={"msm_mode": 0, "arp_1005": 0, "ephemeris": 1},
        failed_commands={"PAIR434,1"},
    )
    patch_execution(monkeypatch, tool, port, tmp_path)
    boot_id_path = tmp_path / "boot_id"
    boot_id_path.write_text("new-boot\n")
    monkeypatch.setattr(tool, "BOOT_ID_PATH", str(boot_id_path), raising=False)
    write_accepted_position(tool, "old-boot")

    assert (
        tool.main(
            [
                "--verify-fixed",
                "--restore-rtcm",
                "--attest-receiver-cold-cycle",
                "--port",
                "/dev/ttyS7",
            ]
        )
        == 1
    )

    assert port.pairs == {
        "msm_mode": 0,
        "arp_1005": 0,
        "ephemeris": 1,
    }
    result = json.loads((tmp_path / "state" / "last-operation.json").read_text())
    assert result["rollback"] == "confirmed"
    assert not Path(tool.FIXED_RECORD).exists()
    assert "PQTMSAVEPAR" not in port.sent


def test_verify_fixed_stops_active_serial_owner(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort()
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True, owned=True)
    write_fixed_record(tool)

    assert tool.main(["--verify-fixed", "--port", "/dev/ttyS7"]) == 0

    assert ["systemctl", "stop", "rtk-base.service"] in service_calls
    assert ["systemctl", "start", "rtk-base.service"] in service_calls
    assert service_calls.count(["fuser", "-s", "/dev/ttyS7"]) == 2


def test_pre_start_verify_never_calls_systemctl(monkeypatch, tmp_path):
    tool = load_tool()
    port = StatefulPort()
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path, active=True)
    write_fixed_record(tool)
    monkeypatch.setenv("RTK_BASE_PRE_START", "1")

    assert tool.main(["--verify-fixed", "--port", "/dev/ttyS7"]) == 0

    assert service_calls == [["fuser", "-s", "/dev/ttyS7"]]


# ---- the receiver port is one setting: RTK_BASE_RECEIVER (environment, else receiver.env);
# without it, the one CP210x bridge plugged in ----

BY_ID = (  # an invented unit's
    "/dev/serial/by-id/usb-Silicon_Labs_CP2102N_USB_to_UART_Bridge_Controller_"
    "0123456789abcdef0123456789abcdef-if00-port0"
)
CP210X = ("10c4", "ea60")


def settings_file(tmp_path, text, mode=0o644):
    path = tmp_path / "receiver.env"
    path.write_text(text)
    path.chmod(mode)
    return str(path)


def plug(tmp_path, tool, *adapters):
    """A /dev and /sys with USB serial adapters plugged in, (vendor, product, serial number)
    each; returns their /dev/serial/by-id paths."""
    dev, sys_tty = tmp_path / "dev", tmp_path / "sys" / "class" / "tty"
    (dev / "serial" / "by-id").mkdir(parents=True, exist_ok=True)
    sys_tty.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, (vendor, product, serial_number) in enumerate(adapters):
        name = f"ttyUSB{number}"
        usb = tmp_path / "sys" / "devices" / f"1-{number}"
        port = usb / f"1-{number}:1.0" / name
        port.mkdir(parents=True)
        (usb / "idVendor").write_text(f"{vendor}\n")
        (usb / "idProduct").write_text(f"{product}\n")
        (sys_tty / name).mkdir()
        (sys_tty / name / "device").symlink_to(port)
        (dev / name).touch()
        link = dev / "serial" / "by-id" / f"usb-{serial_number}-if00-port0"
        link.symlink_to(dev / name)
        paths.append(str(link))
    tool.SYS_TTY, tool.DEV = str(sys_tty), str(dev)
    return paths


def test_without_a_setting_the_one_cp210x_bridge_is_the_receiver(monkeypatch, tmp_path):
    tool = load_tool(detect=True)
    _, receiver = plug(tmp_path, tool, ("0403", "6001", "other"), (*CP210X, "base"))
    port = FakePort(receiver_responses())
    patch_execution(monkeypatch, tool, port, tmp_path)
    opened = []
    monkeypatch.setattr(tool.serial, "Serial", lambda *a, **kw: opened.append(a[0]) or port)

    assert tool.main(["--status"]) == 0

    assert opened == [receiver]
    state = json.loads((tmp_path / "state" / "receiver-state.json").read_text())
    assert state["serial_path"] == receiver


@pytest.mark.parametrize(
    "adapters, said",
    [
        ((), ["no receiver found", "RTK_BASE_RECEIVER"]),
        (((*CP210X, "one"), (*CP210X, "two")), ["2 CP210x", "usb-one", "usb-two", "set RTK"]),
    ],
    ids=["none", "two"],
)
def test_with_no_or_two_bridges_it_says_what_to_do_and_touches_nothing(
    monkeypatch, tmp_path, capsys, adapters, said
):
    tool = load_tool(detect=True)
    plug(tmp_path, tool, *adapters)
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    monkeypatch.setattr(tool.serial, "Serial", lambda *a, **k: pytest.fail("opened tty"))

    assert tool.main(["--status"]) == 1

    error = capsys.readouterr().err
    assert all(words in error for words in said), error


def test_a_setting_that_names_a_receiver_still_wins_over_the_search(tmp_path):
    tool = load_tool(detect=True)
    named, _ = plug(tmp_path, tool, (*CP210X, "base"), (*CP210X, "spare"))
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, f"RTK_BASE_RECEIVER={named}\n")
    assert tool.build_parser().parse_args(["--status"]).port == named


def test_an_empty_setting_searches(tmp_path, capsys):
    tool = load_tool(detect=True)
    (receiver,) = plug(tmp_path, tool, (*CP210X, "base"))
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, "RTK_BASE_RECEIVER=\n")
    # --port "" is what a script passes after reading the empty setting from the file.
    for argv in (["--find-receiver"], ["--find-receiver", "--port", ""]):
        assert tool.main(argv) == 0
        assert capsys.readouterr().out == f"{receiver}\n"


def test_find_receiver_waits_for_the_chip_to_appear(monkeypatch, tmp_path, capsys):
    tool = load_tool(detect=True)
    plug(tmp_path, tool)
    plugged = []

    def plug_later(_seconds):
        plugged.extend(plug(tmp_path, tool, (*CP210X, "base")))

    monkeypatch.setattr(tool.time, "sleep", plug_later)

    assert tool.main(["--find-receiver", "60"]) == 0

    assert capsys.readouterr().out == f"{plugged[0]}\n"


def test_find_receiver_gives_up_after_the_wait_and_says_why(monkeypatch, tmp_path, capsys):
    tool = load_tool(detect=True)
    plug(tmp_path, tool)
    clock = [0.0]
    monkeypatch.setattr(tool.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tool.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    assert tool.main(["--find-receiver", "60"]) == 1

    assert clock[0] == 60
    assert "no receiver found" in capsys.readouterr().err


@pytest.mark.parametrize(
    "receiver, said",
    [("/tmp/receiver", "must be a /dev/ path"), ("/dev/absent-receiver", "is not there")],
)
def test_find_receiver_refuses_a_setting_that_is_no_device(monkeypatch, capsys, receiver, said):
    tool = load_tool()
    monkeypatch.setenv("RTK_BASE_RECEIVER", receiver)
    assert tool.main(["--find-receiver"]) == 1
    assert said in capsys.readouterr().err


def test_the_settings_file_names_the_default_port(monkeypatch, tmp_path):
    tool = load_tool()
    tool.RECEIVER_ENV_FILE = settings_file(
        tmp_path, "# comment\nOTHER=1\nRTK_BASE_RECEIVER=/dev/ttyS0\n"
    )
    assert tool.build_parser().parse_args(["--status"]).port == "/dev/ttyS0"
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, 'RTK_BASE_RECEIVER="/dev/ttyS0"\n')
    assert tool.default_port() == "/dev/ttyS0"


def test_the_environment_beats_the_file_and_an_explicit_port_beats_both(monkeypatch, tmp_path):
    tool = load_tool()
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, "RTK_BASE_RECEIVER=/dev/ttyS0\n")
    monkeypatch.setenv("RTK_BASE_RECEIVER", "/dev/ttyAMA0")
    assert tool.build_parser().parse_args(["--status"]).port == "/dev/ttyAMA0"
    assert tool.build_parser().parse_args(["--status", "--port", "/dev/ttyS7"]).port == "/dev/ttyS7"
    monkeypatch.setenv("RTK_BASE_RECEIVER", "")  # an empty value is "not set"
    assert tool.default_port() == "/dev/ttyS0"


@pytest.mark.parametrize(
    "text, mode",
    [("RTK_BASE_RECEIVER=ttyS0\n", 0o644), ("RTK_BASE_RECEIVER=/dev/ttyS0\n", 0o666)],
    ids=["relative", "world-writable"],
)
def test_a_bad_settings_file_fails_before_hardware_access(monkeypatch, tmp_path, text, mode):
    tool = load_tool()
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, text, mode)
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    monkeypatch.setattr(tool.serial, "Serial", lambda *a, **k: pytest.fail("opened tty"))
    with pytest.raises(SystemExit) as error:
        tool.main(["--survey-status"])
    assert error.value.code == 2


def test_a_read_only_command_reaches_the_receiver_the_settings_name(monkeypatch, tmp_path):
    tool = load_tool()
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, "RTK_BASE_RECEIVER=/dev/ttyS0\n")
    port = FakePort(receiver_responses())
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path)
    opened = []
    monkeypatch.setattr(tool.serial, "Serial", lambda *a, **kw: opened.append((a, kw)) or port)

    assert tool.main(["--status"]) == 0

    assert opened[0][0][0] == "/dev/ttyS0" and opened[0][1]["exclusive"] is True
    assert ["fuser", "-s", "/dev/ttyS0"] in service_calls
    state = json.loads((tmp_path / "state" / "receiver-state.json").read_text())
    assert state["serial_path"] == "/dev/ttyS0"


def test_a_record_made_on_the_usb_bridge_is_refused_on_the_header_uart(
    monkeypatch, tmp_path, capsys
):
    tool = load_tool()
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, "RTK_BASE_RECEIVER=/dev/ttyS0\n")
    port = StatefulPort()
    service_calls = patch_execution(monkeypatch, tool, port, tmp_path)
    write_fixed_record(tool, serial_path=BY_ID)

    assert tool.main(["--verify-fixed", "--restore-rtcm"]) == 1

    assert port.sent == []
    assert ["fuser", "-s", "/dev/ttyS0"] not in service_calls
    assert "does not match selected serial path" in capsys.readouterr().err
    assert json.loads(Path(tool.FIXED_RECORD).read_text())["serial_path"] == BY_ID


def test_a_receiver_that_does_not_answer_fails_the_start_check(monkeypatch, tmp_path, capsys):
    """The carrier's L76K GPS on the same UART (9600 baud NMEA read at 115200 baud) gives no
    checksummed LC29HBS reply: --verify-fixed, the unit's second ExecStartPre, exits 1."""
    tool = load_tool()
    tool.RECEIVER_ENV_FILE = settings_file(tmp_path, "RTK_BASE_RECEIVER=/dev/ttyS0\n")
    port = FakePort({"PQTMVERNO": b"\xfb\xfc\xfe$GNGGA,,,,,,0,00,99.99,,,,,,*56\r\n"})
    patch_execution(monkeypatch, tool, port, tmp_path)
    write_fixed_record(tool, serial_path="/dev/ttyS0")

    assert tool.main(["--verify-fixed"]) == 1

    assert "no checksummed LC29HBS firmware response" in capsys.readouterr().err
    assert port.sent == ["PQTMVERNO"]
