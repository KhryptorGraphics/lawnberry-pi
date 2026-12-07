#!/usr/bin/env python3
"""Safely configure and verify a Quectel LC29H(BS) RTK base station."""

import argparse
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime

import serial

DEFAULT_PORT = (
    "/dev/serial/by-id/"
    "usb-Silicon_Labs_CP2102N_USB_to_UART_Bridge_Controller_"
    "de1fc8fe5934f111bbaed94dbe0872e1-if00-port0"
)
BAUD = 115200
STATE_DIR = "/var/lib/rtk-base"
FIXED_RECORD = os.path.join(STATE_DIR, "fixed-verified")
BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
REPLY = re.compile(rb"\$(P[^$*\r\n]*)\*([0-9A-Fa-f]{2})\r\n")


class ReceiverError(RuntimeError):
    """Receiver state or protocol did not meet a safety check."""


def open_serial(path: str) -> serial.Serial:
    try:
        return serial.Serial(path, BAUD, timeout=0.3, exclusive=True)
    except TypeError as exc:
        raise ReceiverError(
            "installed pySerial does not support exclusive POSIX access"
        ) from exc


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _read_boot_id() -> str:
    try:
        with open(BOOT_ID_PATH, encoding="ascii") as source:
            boot_id = source.read().strip()
    except OSError as exc:
        raise ReceiverError("could not read system boot ID") from exc
    if not boot_id:
        raise ReceiverError("system boot ID is empty")
    return boot_id


def frame(body: str) -> bytes:
    checksum = 0
    for character in body:
        checksum ^= ord(character)
    return f"${body}*{checksum:02X}\r\n".encode("ascii")


def parse_frames(data: bytes) -> list[str]:
    replies = []
    for match in REPLY.finditer(data):
        payload = match.group(1)
        if not payload.isascii():
            continue
        body = payload.decode("ascii")
        if frame(body)[-4:-2] == match.group(2).upper():
            replies.append(body)
    return replies


def ask(port: serial.Serial, body: str, wait: float = 1.5) -> tuple[list[str], bool]:
    sent = frame(body)
    port.reset_input_buffer()
    port.write(sent)
    port.flush()
    deadline = time.monotonic() + wait
    buffer = bytearray()
    while time.monotonic() < deadline:
        buffer.extend(port.read(512))
    return parse_frames(buffer), sent in buffer


def read_passively(port: serial.Serial, wait: float) -> list[str]:
    deadline = time.monotonic() + wait
    buffer = bytearray()
    while time.monotonic() < deadline:
        buffer.extend(port.read(512))
    return parse_frames(buffer)


def parse_ecef(values: list[str]) -> tuple[float, float, float]:
    try:
        coordinates = tuple(float(value) for value in values)
    except ValueError as exc:
        raise ValueError("ECEF coordinates must be numeric") from exc
    if len(coordinates) != 3 or not all(math.isfinite(value) for value in coordinates):
        raise ValueError("ECEF coordinates must be three finite values")
    if not 6_000_000 <= math.hypot(*coordinates) <= 6_500_000:
        raise ValueError("ECEF coordinate magnitude is not plausible for Earth")
    return coordinates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--status", action="store_true")
    actions.add_argument("--survey", action="store_true")
    actions.add_argument("--survey-status", action="store_true")
    actions.add_argument("--rtcm-only", action="store_true")
    actions.add_argument("--lock", nargs=3, metavar=("X", "Y", "Z"))
    actions.add_argument("--lock-arp", nargs=3, metavar=("X", "Y", "Z"))
    actions.add_argument("--verify-fixed", action="store_true")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument(
        "--arp-source",
        help="Independent survey reference for --lock-arp (required with that action)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        metavar="SECONDS",
        help="Survey duration for --survey, 600-86400 seconds (default 43200)",
    )
    parser.add_argument("--restore-rtcm", action="store_true")
    parser.add_argument(
        "--attest-receiver-cold-cycle",
        action="store_true",
        help=(
            "Operator attests that both the Orange Pi and LC29H(BS) lost power "
            "and were powered on after the current accepted position was locked"
        ),
    )
    return parser


def _private_state_dir() -> None:
    os.makedirs(STATE_DIR, mode=0o700, exist_ok=True)
    details = os.stat(STATE_DIR, follow_symlinks=False)
    if not stat.S_ISDIR(details.st_mode) or details.st_uid != os.geteuid():
        raise ReceiverError("private state directory has an unexpected owner or type")
    if stat.S_IMODE(details.st_mode) & 0o077:
        raise ReceiverError("private state directory permissions are not root-only")


def write_private_json(name: str, value: dict) -> str:
    _private_state_dir()
    path = os.path.join(STATE_DIR, name)
    descriptor, temporary = tempfile.mkstemp(prefix=".rtk-base-", dir=STATE_DIR)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, sort_keys=True, separators=(",", ":"))
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        return path
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def read_private_json(path: str) -> dict:
    details = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(details.st_mode) or details.st_uid != os.geteuid():
        raise ReceiverError("fixed-position record has an unexpected owner or type")
    if stat.S_IMODE(details.st_mode) & 0o077:
        raise ReceiverError("fixed-position record permissions are not root-only")
    try:
        with open(path, encoding="utf-8") as source:
            value = json.load(source)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReceiverError("fixed-position record is unreadable or invalid") from exc
    if not isinstance(value, dict):
        raise ReceiverError("fixed-position record must be a JSON object")
    return value


def invalidate_position_records() -> None:
    paths = (FIXED_RECORD, os.path.join(STATE_DIR, "accepted-position.json"))
    for path in paths:
        try:
            details = os.stat(path, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(details.st_mode) or details.st_uid != os.geteuid():
            raise ReceiverError("position record has an unexpected owner or type")
        if stat.S_IMODE(details.st_mode) & 0o077:
            raise ReceiverError("position record permissions are not root-only")
        os.unlink(path)


def _checked_replies(port: serial.Serial, command: str) -> list[str]:
    replies, echoed = ask(port, command)
    if echoed:
        raise ReceiverError(f"receiver echoed {command}; refusing further commands")
    return replies


def _query_version(port: serial.Serial) -> str:
    replies = _checked_replies(port, "PQTMVERNO")
    for reply in replies:
        fields = reply.split(",")
        if (
            len(fields) == 4
            and fields[0] == "PQTMVERNO"
            and fields[1].startswith("LC29HBS")
        ):
            return ",".join(fields[1:])
    raise ReceiverError("no checksummed LC29HBS firmware response")


def _query_svin(port: serial.Serial) -> dict:
    replies = _checked_replies(port, "PQTMCFGSVIN,R")
    for reply in replies:
        fields = reply.split(",")
        if len(fields) != 8 or fields[:2] != ["PQTMCFGSVIN", "OK"]:
            continue
        try:
            mode = int(fields[2])
            minimum_duration = int(fields[3])
            accuracy_limit = float(fields[4])
            ecef = tuple(float(value) for value in fields[5:8])
        except ValueError:
            continue
        if not math.isfinite(accuracy_limit) or not all(math.isfinite(v) for v in ecef):
            continue
        if mode not in (0, 1, 2) or minimum_duration < 0:
            continue
        return {
            "mode": mode,
            "min_duration": minimum_duration,
            "accuracy_limit_m": accuracy_limit,
            "accuracy_text": fields[4],
            "ecef_text": tuple(fields[5:8]),
            "ecef_m": ecef,
        }
    raise ReceiverError("no valid PQTMCFGSVIN readback")


def _query_pair(port: serial.Serial, query_id: int, allowed: set[int]) -> int:
    command = f"PAIR{query_id}"
    replies = _checked_replies(port, command)
    if f"PAIR001,{query_id},0" not in replies:
        raise ReceiverError(f"{command} lacks a successful command acknowledgement")
    for reply in replies:
        fields = reply.split(",")
        if len(fields) != 2 or fields[0] != command:
            continue
        try:
            value = int(fields[1])
        except ValueError:
            continue
        if value in allowed:
            return value
    raise ReceiverError(f"{command} lacks a valid query result")


def read_state(port: serial.Serial, serial_path: str) -> dict:
    firmware = _query_version(port)
    svin = _query_svin(port)
    pairs = {
        "msm_mode": _query_pair(port, 433, {-1, 0, 1}),
        "arp_1005": _query_pair(port, 435, {0, 1}),
        "ephemeris": _query_pair(port, 437, {0, 1}),
    }
    return {
        "serial_path": serial_path,
        "firmware": firmware,
        "svin": svin,
        "pairs": pairs,
        "captured_at": utc_now(),
    }


def state_record(state: dict) -> dict:
    svin = state["svin"]
    return {
        "captured_at": state["captured_at"],
        "serial_path": state["serial_path"],
        "firmware": state["firmware"],
        "svin": {
            "mode": svin["mode"],
            "min_duration": svin["min_duration"],
            "accuracy_limit_m": svin["accuracy_limit_m"],
            "accuracy_text": svin["accuracy_text"],
            "ecef_m": list(svin["ecef_text"]),
            "ecef_text": list(svin["ecef_text"]),
        },
        "pairs": state["pairs"],
    }


def _same_ecef(left: tuple[float, ...], right: tuple[float, ...], tolerance: float) -> bool:
    return all(abs(a - b) <= tolerance for a, b in zip(left, right, strict=True))


def _plausible_fixed_state(state: dict) -> bool:
    return (
        state["svin"]["mode"] == 2
        and 6_000_000 <= math.hypot(*state["svin"]["ecef_m"]) <= 6_500_000
    )


def _same_svin(left: dict, right: dict) -> bool:
    return (
        left["mode"] == right["mode"]
        and left["min_duration"] == right["min_duration"]
        and abs(left["accuracy_limit_m"] - right["accuracy_limit_m"]) <= 0.0001
        and _same_ecef(left["ecef_m"], right["ecef_m"], 0.001)
    )


def _command(
    port: serial.Serial,
    body: str,
    expected: str,
    mutation: dict,
) -> None:
    mutation["attempted"] = True
    replies, echoed = ask(port, body)
    if echoed:
        raise ReceiverError(f"receiver echoed {body.split(',', 1)[0]}")
    if expected not in replies:
        raise ReceiverError(f"{body.split(',', 1)[0]} lacks a successful acknowledgement")


def _pair_write(port: serial.Serial, command_id: int, value: int, mutation: dict) -> None:
    body = f"PAIR{command_id},{value}"
    _command(port, body, f"PAIR001,{command_id},0", mutation)


def _read_survey_status(port: serial.Serial) -> dict:
    """Latest PQTMSVINSTATUS. While the receiver has no position fix it sends the time,
    mean and accuracy fields empty; those come back as None with the observation count."""
    for reply in reversed(read_passively(port, 5.0)):
        fields = reply.split(",")
        if len(fields) != 12 or fields[0] != "PQTMSVINSTATUS":
            continue
        try:
            valid = int(fields[3])
            observations = int(fields[6])
        except ValueError:
            continue
        if valid not in (0, 1, 2) or observations < 0:
            continue
        if valid != 2 and not any(fields[index] for index in (2, 8, 9, 10, 11)):
            return {"valid": valid, "ecef_m": None, "mean_accuracy_m": None,
                    "time_of_week": None, "observations": observations}
        try:
            coordinates = tuple(float(value) for value in fields[8:11])
            accuracy = float(fields[11])
            tow = float(fields[2])
        except ValueError:
            continue
        if not all(math.isfinite(value) for value in (*coordinates, accuracy, tow)):
            continue
        if valid == 2 and not 6_000_000 <= math.hypot(*coordinates) <= 6_500_000:
            continue
        return {
            "valid": valid,
            "ecef_m": tuple(f"{value:.4f}" for value in coordinates),
            "mean_accuracy_m": accuracy,
            "time_of_week": tow,
            "observations": observations,
        }
    raise ReceiverError("no checksummed PQTMSVINSTATUS received within 5 seconds")


def _service_was_active() -> bool:
    result = subprocess.run(
        ["systemctl", "is-active", "--quiet", "rtk-base.service"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
    )
    if result.returncode == 0:
        return True
    if result.returncode in (3, 4):
        return False
    raise ReceiverError("could not determine rtk-base.service state")


def _service(action: str) -> None:
    subprocess.run(
        ["systemctl", action, "rtk-base.service"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
    )


def _require_unowned_port(port: str) -> None:
    result = subprocess.run(
        ["fuser", "-s", port],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=10,
    )
    if result.returncode == 0:
        raise ReceiverError(f"serial port is already owned: {port}")
    if result.returncode != 1:
        raise ReceiverError("could not verify exclusive serial-port ownership")


def _restore_svin(port: serial.Serial, before: dict, mutation: dict, save: bool) -> None:
    svin = before["svin"]
    coordinates = tuple(float(value) for value in svin["ecef_m"])
    accuracy = float(svin["accuracy_limit_m"])
    ecef_text = svin.get("ecef_text") or tuple(
        f"{value:.4f}" for value in coordinates
    )
    accuracy_text = svin.get("accuracy_text")
    if accuracy_text is None:
        accuracy_text = (
            f"{accuracy:.1f}"
            if accuracy == int(accuracy)
            else f"{accuracy:.4f}"
        )
    body = (
        f"PQTMCFGSVIN,W,{svin['mode']},{svin['min_duration']},"
        f"{accuracy_text},{','.join(ecef_text)}"
    )
    _command(port, body, "PQTMCFGSVIN,OK", mutation)
    _command(
        port,
        "PQTMCFGMSGRATE,W,PQTMSVINSTATUS,0,1",
        "PQTMCFGMSGRATE,OK",
        mutation,
    )
    if save:
        _command(port, "PQTMSAVEPAR", "PQTMSAVEPAR,OK", mutation)
    after = read_state(port, before["serial_path"])
    if after["firmware"] != before["firmware"] or not _same_svin(
        after["svin"],
        {
            **before["svin"],
            "ecef_m": coordinates,
        },
    ):
        raise ReceiverError("receiver state rollback could not be confirmed")


def _rollback_svin(
    port: serial.Serial,
    before: dict,
    mutation: dict,
    save: bool,
) -> str:
    try:
        current = read_state(port, before["serial_path"])
        if current["firmware"] != before["firmware"]:
            return "skipped: firmware changed"
        _restore_svin(port, before, mutation, save)
        return "confirmed"
    except Exception as exc:
        return f"unconfirmed: {exc}"


def _rollback_pairs(port: serial.Serial, before: dict, mutation: dict) -> str:
    try:
        current = read_state(port, before["serial_path"])
        if current["firmware"] != before["firmware"] or not _same_svin(
            current["svin"], before["svin"]
        ):
            return "skipped: receiver identity or position changed"
        rollback_commands = (
            (433, "msm_mode", before["pairs"]["msm_mode"]),
            (435, "arp_1005", before["pairs"]["arp_1005"]),
            (437, "ephemeris", before["pairs"]["ephemeris"]),
        )
        for command_id, key, old_value in rollback_commands:
            if current["pairs"][key] != old_value:
                _pair_write(port, command_id - 1, old_value, mutation)
        after = read_state(port, before["serial_path"])
        if after["pairs"] != before["pairs"] or not _same_svin(
            after["svin"], before["svin"]
        ):
            return "unconfirmed: original RTCM settings did not read back"
        return "confirmed"
    except Exception as exc:
        return f"unconfirmed: {exc}"


def _survey_lock_ecef(
    port: serial.Serial, coordinates: tuple[float, ...]
) -> tuple[tuple[str, ...], dict]:
    survey = _read_survey_status(port)
    if survey["valid"] != 2:
        raise ReceiverError(
            "--lock requires valid=2 survey status; use --lock-arp only for an "
            "independently surveyed antenna reference point"
        )
    survey_ecef = parse_ecef(survey["ecef_m"])
    if not _same_ecef(survey_ecef, coordinates, 0.001):
        raise ReceiverError("--lock coordinates do not match the completed survey mean")
    evidence = {key: survey[key] for key in ("valid", "ecef_m", "mean_accuracy_m", "time_of_week")}
    return tuple(survey["ecef_m"]), evidence


def _apply_missing_pairs(
    port: serial.Serial,
    state: dict,
    mutation: dict,
) -> dict:
    wanted = (
        ("msm_mode", 1, 432),
        ("arp_1005", 1, 434),
        ("ephemeris", 1, 436),
    )
    for key, value, command_id in wanted:
        if state["pairs"][key] != value:
            _pair_write(port, command_id, value, mutation)
    after = read_state(port, state["serial_path"])
    if after["firmware"] != state["firmware"] or not _same_svin(
        after["svin"], state["svin"]
    ):
        raise ReceiverError("RTCM update changed receiver identity or base position")
    if any(after["pairs"][key] != 1 for key, _, _ in wanted):
        raise ReceiverError("requested RTCM settings did not read back")
    return after


def _validate_fixed_record(record: dict) -> tuple[float, float, float]:
    if set(record) != {"serial_path", "firmware", "ecef_m"}:
        raise ReceiverError("fixed-position record has unexpected JSON keys")
    if not isinstance(record["serial_path"], str) or not isinstance(record["firmware"], str):
        raise ReceiverError("fixed-position record fields have invalid types")
    coordinates = record["ecef_m"]
    if (
        not isinstance(coordinates, list)
        or len(coordinates) != 3
        or any(
            not isinstance(value, str)
            or re.fullmatch(r"-?\d+(?:\.\d+)?", value) is None
            for value in coordinates
        )
    ):
        raise ReceiverError("fixed-position ECEF must be three decimal strings")
    try:
        parsed = tuple(float(value) for value in coordinates)
        parse_ecef([str(value) for value in parsed])
    except ValueError as exc:
        raise ReceiverError("fixed-position ECEF is invalid") from exc
    return parsed

def _candidate_fixed_record(candidate: dict) -> tuple[dict, tuple[float, ...]]:
    required = {
        "serial_path",
        "firmware",
        "ecef_m",
        "accepted_at",
        "boot_id",
        "cold_boot_verified",
    }
    if not required.issubset(candidate) or candidate["cold_boot_verified"] is not False:
        raise ReceiverError("accepted-position record is invalid or already promoted")
    source = candidate.get("coordinate_source")
    if source == "survey":
        if set(candidate) != required | {"coordinate_source", "survey_evidence"}:
            raise ReceiverError("survey candidate has unexpected JSON keys")
        evidence = candidate["survey_evidence"]
        if (
            not isinstance(evidence, dict)
            or set(evidence) != {"valid", "ecef_m", "mean_accuracy_m", "time_of_week"}
            or evidence["valid"] != 2
            or evidence["ecef_m"] != candidate["ecef_m"]
            or not isinstance(evidence["mean_accuracy_m"], (int, float))
            or not math.isfinite(evidence["mean_accuracy_m"])
            or evidence["mean_accuracy_m"] < 0
            or not isinstance(evidence["time_of_week"], (int, float))
            or not math.isfinite(evidence["time_of_week"])
        ):
            raise ReceiverError("survey-backed candidate has invalid survey evidence")
    elif source == "arp":
        if set(candidate) != required | {"coordinate_source", "arp_source"}:
            raise ReceiverError("ARP candidate has unexpected JSON keys")
        if not isinstance(candidate["arp_source"], str) or not candidate["arp_source"].strip():
            raise ReceiverError("ARP candidate has no independent survey reference")
    else:
        raise ReceiverError("accepted-position coordinate source is missing or invalid")
    if not isinstance(candidate["accepted_at"], str) or not candidate["accepted_at"]:
        raise ReceiverError("accepted-position record has no acceptance time")
    previous_boot_id = candidate["boot_id"]
    if not isinstance(previous_boot_id, str) or not previous_boot_id:
        raise ReceiverError("accepted-position record has no boot ID")
    if previous_boot_id == _read_boot_id():
        raise ReceiverError("cold boot has not occurred since the position was locked")
    record = {
        "serial_path": candidate["serial_path"],
        "firmware": candidate["firmware"],
        "ecef_m": candidate["ecef_m"],
    }
    return record, _validate_fixed_record(record)


def _run_verify_fixed(args: argparse.Namespace) -> int:
    candidate = None
    try:
        record = read_private_json(FIXED_RECORD)
        expected_ecef = _validate_fixed_record(record)
    except FileNotFoundError:
        candidate_path = os.path.join(STATE_DIR, "accepted-position.json")
        try:
            candidate = read_private_json(candidate_path)
        except FileNotFoundError as exc:
            raise ReceiverError(
                "no fixed-position record or accepted candidate"
            ) from exc
        if not args.attest_receiver_cold_cycle:
            raise ReceiverError(
                "candidate promotion requires --attest-receiver-cold-cycle "
                "after an operator-verified receiver power cycle"
            ) from None
        record, expected_ecef = _candidate_fixed_record(candidate)
    if record["serial_path"] != args.port:
        raise ReceiverError("fixed-position record does not match selected serial path")
    _require_unowned_port(args.port)
    mutation = {"attempted": False}
    with open_serial(args.port) as port:
        state = read_state(port, args.port)
        if state["firmware"] != record["firmware"]:
            raise ReceiverError("receiver firmware does not match fixed-position record")
        if not _plausible_fixed_state(state):
            raise ReceiverError("receiver is not in a plausible fixed-position mode")
        if not _same_ecef(state["svin"]["ecef_m"], expected_ecef, 0.001):
            raise ReceiverError("receiver ECEF does not match fixed-position record")
        missing = any(
            state["pairs"][key] != expected
            for key, expected in (
                ("msm_mode", 1),
                ("arp_1005", 1),
                ("ephemeris", 1),
            )
        )
        if missing and not args.restore_rtcm:
            raise ReceiverError("expected RTCM flags are missing")
        if missing:
            write_private_json("pre-write.json", state_record(state))
            try:
                state = _apply_missing_pairs(port, state, mutation)
            except Exception:
                rollback = _rollback_pairs(port, state, mutation)
                mutation["rollback"] = rollback
                write_private_json(
                    "last-operation.json",
                    {
                        "operation": "verify-fixed",
                        "result": "failed",
                        "rollback": rollback,
                        "at": utc_now(),
                    },
                )
                raise
            if state["firmware"] != record["firmware"] or not _same_ecef(
                state["svin"]["ecef_m"], expected_ecef, 0.001
            ):
                raise ReceiverError("receiver changed while restoring RTCM flags")
        write_private_json("receiver-state.json", state_record(state))

    if candidate is not None:
        write_private_json("fixed-verified", record)
        candidate["cold_boot_verified"] = True
        write_private_json("accepted-position.json", candidate)
    print("fixed receiver state verified; coordinates retained privately")
    return 0


def _execute_receiver_operation(
    args: argparse.Namespace,
    mutation: dict,
) -> tuple[int, bool]:
    with open_serial(args.port) as port:
        if args.survey_status:
            survey = _read_survey_status(port)
            write_private_json(
                "survey-status.json",
                {"serial_path": args.port, "captured_at": utc_now(), **survey},
            )
            if survey["ecef_m"] is None:
                print(f"survey status valid={survey['valid']}; no position fix yet "
                      f"({survey['observations']} observations)")
            else:
                print(f"survey status valid={survey['valid']}; details stored privately")
            return 0, False

        state = read_state(port, args.port)
        if args.status:
            write_private_json("receiver-state.json", state_record(state))
            print(
                f"firmware={state['firmware'].split(',')[0]} "
                f"mode={state['svin']['mode']} "
                f"MSM={state['pairs']['msm_mode']} "
                f"1005={state['pairs']['arp_1005']} "
                f"ephemeris={state['pairs']['ephemeris']}"
            )
            return 0, False

        write_private_json("pre-write.json", state_record(state))
        if args.survey:
            invalidate_position_records()
            try:
                _command(
                    port,
                    f"PQTMCFGSVIN,W,1,{args.duration},15.0,0.0,0.0,0.0",
                    "PQTMCFGSVIN,OK",
                    mutation,
                )
                _command(
                    port,
                    "PQTMCFGMSGRATE,W,PQTMSVINSTATUS,1,1",
                    "PQTMCFGMSGRATE,OK",
                    mutation,
                )
            except Exception:
                rollback = _rollback_svin(port, state, mutation, save=False)
                mutation["rollback"] = rollback
                write_private_json(
                    "last-operation.json",
                    {
                        "operation": "survey",
                        "result": "failed",
                        "rollback": rollback,
                        "at": utc_now(),
                    },
                )
                raise
            write_private_json(
                "survey-started.json",
                {
                    "serial_path": args.port,
                    "firmware": state["firmware"],
                    "started_at": utc_now(),
                    "duration_s": args.duration,
                    "sample_limit_m": 15.0,
                },
            )
            hours, seconds = divmod(args.duration, 3600)
            length = f"{hours}-hour" if not seconds else f"{args.duration}-second"
            print(f"{length} survey started; forwarding remains stopped")
            return 0, False

        if args.lock is not None or args.lock_arp is not None:
            coordinates = parse_ecef(args.lock or args.lock_arp)
            if args.lock is not None:
                ecef_text, survey_evidence = _survey_lock_ecef(port, coordinates)
                coordinate_source = "survey"
            else:
                ecef_text = tuple(f"{value:.4f}" for value in coordinates)
                coordinate_source = "arp"
                survey_evidence = None
            body = (
                "PQTMCFGSVIN,W,2,0,0.0,"
                + ",".join(ecef_text)
            )
            save_attempted = False
            try:
                _command(port, body, "PQTMCFGSVIN,OK", mutation)
                _command(
                    port,
                    "PQTMCFGMSGRATE,W,PQTMSVINSTATUS,0,1",
                    "PQTMCFGMSGRATE,OK",
                    mutation,
                )
                save_attempted = True
                _command(port, "PQTMSAVEPAR", "PQTMSAVEPAR,OK", mutation)
                after = read_state(port, args.port)
                if after["firmware"] != state["firmware"]:
                    raise ReceiverError("receiver firmware changed during lock")
                if not _plausible_fixed_state(after) or not _same_ecef(
                    after["svin"]["ecef_m"], coordinates, 0.001
                ):
                    raise ReceiverError("fixed ECEF did not read back")
            except Exception:
                rollback = _rollback_svin(port, state, mutation, save_attempted)
                mutation["rollback"] = rollback
                write_private_json(
                    "last-operation.json",
                    {
                        "operation": "lock",
                        "result": "failed",
                        "rollback": rollback,
                        "at": utc_now(),
                    },
                )
                raise
            invalidate_position_records()
            candidate = {
                "serial_path": args.port,
                "firmware": after["firmware"],
                "ecef_m": list(ecef_text),
                "coordinate_source": coordinate_source,
                "accepted_at": utc_now(),
                "boot_id": _read_boot_id(),
                "cold_boot_verified": False,
            }
            if survey_evidence is not None:
                candidate["survey_evidence"] = survey_evidence
            else:
                candidate["arp_source"] = args.arp_source.strip()
            write_private_json("accepted-position.json", candidate)
            print("fixed ECEF read back and saved; cold-boot verification still required")
            return 0, True

        if args.rtcm_only:
            if not _plausible_fixed_state(state):
                raise ReceiverError("--rtcm-only requires a plausible mode-2 position")
            try:
                after = _apply_missing_pairs(port, state, mutation)
            except Exception:
                rollback = _rollback_pairs(port, state, mutation)
                mutation["rollback"] = rollback
                write_private_json(
                    "last-operation.json",
                    {
                        "operation": "rtcm-only",
                        "result": "failed",
                        "rollback": rollback,
                        "at": utc_now(),
                    },
                )
                raise
            write_private_json("receiver-state.json", state_record(after))
            print("RTCM flags verified; base position unchanged")
            return 0, True

    raise ReceiverError("no receiver operation selected")


def _run_verify_pre_start(args: argparse.Namespace) -> int:
    if os.environ.get("RTK_BASE_PRE_START") == "1":
        return _run_verify_fixed(args)
    return _run_verify_with_service_guard(args)


def _run_verify_with_service_guard(args: argparse.Namespace) -> int:
    was_active = _service_was_active()
    stop_error = None
    try:
        if was_active:
            _service("stop")
    except (OSError, subprocess.SubprocessError) as exc:
        stop_error = exc
    if stop_error is not None:
        if was_active:
            try:
                _service("start")
            except (OSError, subprocess.SubprocessError) as recovery_error:
                print(
                    f"rtk-base-configure: could not restore base service: "
                    f"{recovery_error}",
                    file=sys.stderr,
                )
        raise stop_error
    try:
        if was_active:
            _require_unowned_port(args.port)
        return _run_verify_fixed(args)
    finally:
        if was_active:
            _service("start")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.restore_rtcm and not args.verify_fixed:
        parser.error("--restore-rtcm requires --verify-fixed")
    if args.attest_receiver_cold_cycle and not args.verify_fixed:
        parser.error("--attest-receiver-cold-cycle requires --verify-fixed")
    if not os.path.isabs(args.port):
        parser.error("--port must be an absolute device path")
    if args.lock_arp is not None and not (
        args.arp_source and args.arp_source.strip()
    ):
        parser.error("--lock-arp requires a non-empty --arp-source reference")
    if args.arp_source is not None and args.lock_arp is None:
        parser.error("--arp-source requires --lock-arp")
    if args.duration is not None and not args.survey:
        parser.error("--duration requires --survey")
    if args.duration is not None and not 600 <= args.duration <= 86400:
        parser.error("--duration must be between 600 and 86400 seconds")
    if args.survey and args.duration is None:
        args.duration = 43200
    if args.lock is not None or args.lock_arp is not None:
        try:
            parse_ecef(args.lock or args.lock_arp)
        except ValueError as exc:
            parser.error(str(exc))

    if args.verify_fixed:
        try:
            return _run_verify_pre_start(args)
        except (ReceiverError, OSError, serial.SerialException, subprocess.SubprocessError) as exc:
            print(f"rtk-base-configure: {exc}", file=sys.stderr)
            return 1

    read_only = args.status or args.survey_status
    was_active = False
    try:
        was_active = _service_was_active()
        if was_active:
            _service("stop")
    except (ReceiverError, OSError, subprocess.SubprocessError) as exc:
        if was_active:
            try:
                _service("start")
            except (OSError, subprocess.SubprocessError) as recovery_error:
                print(
                    f"rtk-base-configure: failed to restore base service: "
                    f"{recovery_error}",
                    file=sys.stderr,
                )
        print(f"rtk-base-configure: {exc}", file=sys.stderr)
        return 1

    mutation = {"attempted": False}
    exit_code = 0
    success = False
    fixed_verified = False
    try:
        _require_unowned_port(args.port)
        exit_code, fixed_verified = _execute_receiver_operation(args, mutation)
        success = exit_code == 0
    except (ReceiverError, OSError, serial.SerialException, subprocess.SubprocessError) as exc:
        try:
            write_private_json(
                "last-operation.json",
                {
                    "operation": (
                        "status" if args.status else "survey-status" if args.survey_status
                        else "survey" if args.survey
                        else "lock" if args.lock
                        else "lock-arp" if args.lock_arp else "rtcm-only"
                    ),
                    "result": "failed",
                    "rollback": mutation.get("rollback"),
                    "write_attempted": mutation["attempted"],
                    "at": utc_now(),
                    "error": str(exc),
                },
            )
        except (ReceiverError, OSError, TypeError) as record_error:
            print(
                f"rtk-base-configure: could not persist failure record: "
                f"{record_error}",
                file=sys.stderr,
            )
        print(f"rtk-base-configure: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        restore_service = was_active and (
            read_only or not mutation["attempted"] or (success and fixed_verified)
        )
        if restore_service:
            try:
                _service("start")
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"rtk-base-configure: could not restore base service: {exc}", file=sys.stderr)
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
