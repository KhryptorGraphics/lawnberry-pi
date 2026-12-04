#!/usr/bin/env python3
"""Validate raw RTCM3 capture content without printing site coordinates."""

import argparse
import io
import json
import math
import os
import re
import stat
import sys
from pathlib import Path

try:
    from pyrtcm import (
        RTCMMessageError,
        RTCMParseError,
        RTCMReader,
        RTCMStreamError,
        RTCMTypeError,
    )
    from pyrtcm.rtcmhelpers import crc2bytes
except ImportError as exc:
    raise SystemExit(
        "install pyrtcm==1.2.1 in an isolated environment"
    ) from exc

MSM_IDS = {"1077", "1087", "1097", "1117", "1127"}
EPHEMERIS_IDS = {"1019", "1020", "1042", "1044", "1046"}


def read_expected_position(path: Path) -> tuple[float, float, float]:
    details = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(details.st_mode) or details.st_uid != os.geteuid():
        raise ValueError("position record has an unexpected owner or type")
    if stat.S_IMODE(details.st_mode) & 0o077:
        raise ValueError("position record permissions are not owner-only")
    with path.open(encoding="utf-8") as source:
        record = json.load(source)
    if not isinstance(record, dict) or set(record) != {
        "serial_path",
        "firmware",
        "ecef_m",
    }:
        raise ValueError(
            "position record must contain exactly three expected keys"
        )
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
        raise ValueError("position record ECEF must be three decimal strings")
    result = tuple(float(value) for value in coordinates)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("position record ECEF is non-finite")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--expected-position", type=Path, required=True)
    parser.add_argument(
        "--require-msm",
        action="append",
        choices=sorted(MSM_IDS),
        help=(
            "required MSM7 message; may be repeated "
            "(1077 is always required)"
        ),
    )
    parser.add_argument(
        "--require-ephemeris",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "require supported broadcast ephemerides; "
            "disable only for a non-acceptance diagnostic"
        ),
    )
    parser.add_argument(
        "--minimum-span-s",
        type=float,
        default=60.0,
        help=(
            "minimum MSM epoch span in seconds; a 60-second capture's "
            "first-to-last epoch span is 59 seconds (default: 60)"
        ),
    )
    parser.add_argument(
        "--allow-short-diagnostic",
        action="store_true",
        help="disable duration gate for a non-acceptance diagnostic",
    )
    return parser


EPOCH_FIELDS = {
    "1077": "DF004",
    "1087": "DF034",
    "1097": "DF248",
    "1117": "DF428",
    "1127": "DF427",
}


def valid_frame_at(data: bytes, offset: int) -> int | None:
    if offset + 3 > len(data) or data[offset] != 0xD3:
        return None
    payload_length = int.from_bytes(data[offset + 1:offset + 3], "big") & 0x3FF
    frame_length = payload_length + 6
    if offset + frame_length > len(data):
        return None
    frame = data[offset:offset + frame_length]
    if crc2bytes(frame[:-3]) != frame[-3:]:
        return None
    return frame_length


def first_valid_frame(data: bytes) -> int:
    for offset, byte in enumerate(data):
        if byte == 0xD3 and valid_frame_at(data, offset) is not None:
            return offset
    raise ValueError("capture has no complete CRC-valid RTCM frame")


def trim_truncated_final_frame(data: bytes) -> bytes:
    start = first_valid_frame(data)
    offset = start
    while offset < len(data):
        if data[offset] != 0xD3:
            raise ValueError("invalid data between complete RTCM frames")
        frame_length = valid_frame_at(data, offset)
        if frame_length is None:
            payload_length = (
                int.from_bytes(data[offset + 1:offset + 3], "big") & 0x3FF
                if offset + 3 <= len(data)
                else None
            )
            if (
                payload_length is not None
                and offset + payload_length + 6 > len(data)
            ):
                return data[:offset]
            raise RTCMParseError(
                "RTCM3 message invalid - failed CRC"
            )
        offset += frame_length
    return data[start:]


def read_capture(
    capture: Path,
    expected_position: tuple[float, float, float] | None = None,
) -> dict:
    result = {
        "counts": {},
        "station_ids": set(),
        "epochs": {},
        "position_seen": False,
    }
    bounded_data = trim_truncated_final_frame(capture.read_bytes())
    with io.BytesIO(bounded_data) as stream:
        reader = RTCMReader(stream, validate=1, quitonerror=2)
        while True:
            raw, message = reader.read()
            if raw is None:
                break
            identity = message.identity
            counts = result["counts"]
            counts[identity] = counts.get(identity, 0) + 1
            if hasattr(message, "DF003"):
                result["station_ids"].add(message.DF003)
            if identity == "1005":
                result["position_seen"] = True
                result["position"] = (
                    message.DF025,
                    message.DF026,
                    message.DF027,
                )
                if expected_position is not None and any(
                    abs(actual - expected) > 0.001
                    for actual, expected in zip(
                        result["position"],
                        expected_position,
                        strict=True,
                    )
                ):
                    raise ValueError(
                        "RTCM 1005 position differs from expected ECEF"
                    )
            if identity in MSM_IDS:
                epoch_field = EPOCH_FIELDS[identity]
                if hasattr(message, epoch_field):
                    result["epochs"].setdefault(identity, set()).add(
                        getattr(message, epoch_field)
                    )
    return result


def epoch_spans(epochs: dict[str, set[float]]) -> dict[str, float]:
    return {
        identity: (max(values) - min(values)) / 1000.0
        for identity, values in epochs.items()
    }


def validate_capture(
    capture: Path,
    expected_position: tuple[float, float, float],
    required_msm: set[str],
    require_ephemeris: bool,
    minimum_span_s: float | None = None,
) -> dict:
    parsed = read_capture(capture, expected_position)
    counts = parsed["counts"]
    station_ids = parsed["station_ids"]
    epochs = parsed["epochs"]
    if not counts:
        raise ValueError("capture contains no RTCM messages")
    if not parsed["position_seen"]:
        raise ValueError("capture is missing RTCM 1005 station position")
    if any(
        abs(actual - expected) > 0.001
        for actual, expected in zip(
            parsed["position"], expected_position, strict=True
        )
    ):
        raise ValueError("RTCM 1005 position differs from expected ECEF")
    missing_msm = required_msm - counts.keys()
    if missing_msm:
        raise ValueError(
            "capture is missing required MSM messages: "
            + ",".join(sorted(missing_msm))
        )
    if len(station_ids) != 1:
        raise ValueError(
            "capture does not have one common reference station ID"
        )
    for identity in required_msm:
        if len(epochs.get(identity, set())) < 2:
            raise ValueError(
                f"capture does not show {identity} epoch progression"
            )
    spans = epoch_spans(epochs)
    if minimum_span_s is not None and any(
        span < minimum_span_s for span in spans.values()
    ):
        raise ValueError(
            f"capture span is shorter than {minimum_span_s} seconds"
        )
    ephemeris = sorted(EPHEMERIS_IDS & counts.keys())
    if require_ephemeris and not ephemeris:
        raise ValueError(
            "capture has no supported broadcast ephemeris message"
        )
    return {
        "messages": sum(counts.values()),
        "station_id": next(iter(station_ids)),
        "epochs": sum(len(values) for values in epochs.values()),
        "span_s": min(spans.values()) if spans else None,
        "position_matches": True,
        "required_msm": sorted(required_msm),
        "msm_present": sorted(MSM_IDS & counts.keys()),
        "ephemeris": ephemeris,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        expected = read_expected_position(args.expected_position)
        required = {"1077", *(args.require_msm or [])}
        if args.minimum_span_s <= 0:
            raise ValueError("--minimum-span-s must be positive")
        minimum_span = (
            None
            if args.allow_short_diagnostic
            else max(0.0, args.minimum_span_s - 1.0)
        )
        result = validate_capture(
            args.capture,
            expected,
            required,
            args.require_ephemeris,
            minimum_span_s=minimum_span,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        RTCMMessageError,
        RTCMParseError,
        RTCMStreamError,
        RTCMTypeError,
    ) as exc:
        print(f"RTCM capture validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
