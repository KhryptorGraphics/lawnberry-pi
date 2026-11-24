import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("pyrtcm", reason="optional RTCM validator dependency")
from pyrtcm import RTCMMessage, RTCMParseError

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "validate_rtcm_capture.py"
)
SPEC = importlib.util.spec_from_file_location("validate_rtcm_capture", SCRIPT)
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)

POSITION = (-2472446.4619, 4828304.1363, 3343730.2653)


class BitWriter:
    def __init__(self):
        self.value = 0
        self.width = 0

    def unsigned(self, value, width):
        assert 0 <= value < (1 << width)
        self.value = (self.value << width) | value
        self.width += width

    def signed(self, value, width):
        assert -(1 << (width - 1)) <= value < (1 << (width - 1))
        self.unsigned(value & ((1 << width) - 1), width)

    def payload(self):
        padding = -self.width % 8
        value = self.value << padding
        return value.to_bytes((self.width + padding) // 8, "big")


def station(x=-2472446.4619, station_id=42):
    writer = BitWriter()
    for value, width in (
        (1005, 12),
        (station_id, 12),
        (0, 6),
        (1, 1),
        (0, 1),
        (0, 1),
        (1, 1),
    ):
        writer.unsigned(value, width)
    writer.signed(round(x * 10_000), 38)
    writer.unsigned(0, 1)
    writer.unsigned(0, 1)
    writer.signed(round(POSITION[1] * 10_000), 38)
    writer.unsigned(0, 2)
    writer.signed(round(POSITION[2] * 10_000), 38)
    return RTCMMessage(writer.payload()).serialize()


def msm(tow, station_id=42):
    writer = BitWriter()
    for value, width in (
        (1077, 12),
        (station_id, 12),
        (tow, 30),
        (0, 1),
        (0, 3),
        (0, 7),
        (0, 2),
        (0, 2),
        (0, 1),
        (0, 3),
    ):
        writer.unsigned(value, width)
    writer.unsigned(1 << 63, 64)
    writer.unsigned(1 << 31, 32)
    writer.unsigned(1, 1)
    writer.unsigned(0, 8)
    writer.unsigned(0, 10)
    writer.unsigned(0, 4)
    writer.unsigned(0, 14)
    writer.signed(0, 20)
    writer.signed(0, 24)
    writer.unsigned(0, 10)
    writer.unsigned(0, 1)
    writer.unsigned(0, 10)
    writer.signed(0, 15)
    writer.unsigned(0, 1)
    return RTCMMessage(writer.payload()).serialize()


def test_accepts_crc_valid_station_and_progressing_msm_epochs(tmp_path):
    capture = tmp_path / "capture.rtcm"
    capture.write_bytes(station() + msm(1000) + msm(2000))

    result = VALIDATOR.validate_capture(
        capture,
        POSITION,
        {"1077"},
        require_ephemeris=False,
    )

    assert result["position_matches"] is True
    assert result["epochs"] == 2
    assert result["station_id"] == 42
    assert result["msm_present"] == ["1077"]


def test_rejects_crc_corruption(tmp_path):
    capture = tmp_path / "capture.rtcm"
    valid = bytearray(station() + msm(1000) + msm(2000))
    valid[-1] ^= 1
    capture.write_bytes(valid)

    with pytest.raises(RTCMParseError, match="failed CRC"):
        VALIDATOR.validate_capture(capture, POSITION, {"1077"}, False)


def test_rejects_position_mismatch(tmp_path):
    capture = tmp_path / "capture.rtcm"
    capture.write_bytes(
        station(x=POSITION[0] + 0.01) + msm(1000) + msm(2000)
    )

    with pytest.raises(ValueError, match="position differs"):
        VALIDATOR.validate_capture(capture, POSITION, {"1077"}, False)


def test_rejects_single_epoch(tmp_path):
    capture = tmp_path / "capture.rtcm"
    capture.write_bytes(station() + msm(1000))

    with pytest.raises(ValueError, match="epoch progression"):
        VALIDATOR.validate_capture(capture, POSITION, {"1077"}, False)


def test_rejects_any_mismatched_1005(tmp_path):
    capture = tmp_path / "capture.rtcm"
    capture.write_bytes(
        station(x=POSITION[0] + 0.01) + station() + msm(1000) + msm(2000)
    )

    with pytest.raises(ValueError, match="position differs"):
        VALIDATOR.validate_capture(capture, POSITION, {"1077"}, False)


def test_accepts_explicit_sixty_second_acceptance_capture(tmp_path):
    capture = tmp_path / "capture.rtcm"
    frames = [station()]
    frames.extend(msm(tow) for tow in range(0, 60_000, 1000))
    capture.write_bytes(b"".join(frames))

    result = VALIDATOR.validate_capture(
        capture,
        POSITION,
        {"1077"},
        require_ephemeris=False,
        minimum_span_s=59.0,
    )

    assert result["span_s"] == 59.0


def test_rejects_short_acceptance_capture(tmp_path):
    capture = tmp_path / "capture.rtcm"
    capture.write_bytes(station() + b"".join(msm(tow) for tow in (0, 1000)))

    with pytest.raises(ValueError, match="span"):
        VALIDATOR.validate_capture(
            capture,
            POSITION,
            {"1077"},
            require_ephemeris=False,
            minimum_span_s=59.0,
        )


def write_position_record(tmp_path):
    path = tmp_path / "fixed-verified"
    path.write_text(
        json.dumps(
            {
                "serial_path": "/dev/ttyS7",
                "firmware": "LC29HBSNR11A01S",
                "ecef_m": [str(value) for value in POSITION],
            }
        )
    )
    path.chmod(0o600)
    return path


def test_cli_rejects_missing_ephemeris_and_short_capture(tmp_path):
    capture = tmp_path / "capture.rtcm"
    capture.write_bytes(station() + b"".join(msm(tow) for tow in (0, 1000)))
    expected = write_position_record(tmp_path)

    assert VALIDATOR.main(
        [str(capture), "--expected-position", str(expected)]
    ) == 1


def test_resynchronizes_after_leading_partial_frame(tmp_path):
    capture = tmp_path / "capture.rtcm"
    valid = station() + msm(1000) + msm(2000)
    capture.write_bytes(valid[17:63] + valid)

    result = VALIDATOR.validate_capture(
        capture,
        POSITION,
        {"1077"},
        require_ephemeris=False,
    )

    assert result["epochs"] == 2


def test_discards_only_truncated_final_frame(tmp_path):
    capture = tmp_path / "capture.rtcm"
    complete = station() + msm(1000) + msm(2000)
    capture.write_bytes(complete + msm(3000)[:40])

    result = VALIDATOR.validate_capture(
        capture,
        POSITION,
        {"1077"},
        require_ephemeris=False,
    )

    assert result["epochs"] == 2


def test_truncated_frame_with_inner_preamble_keeps_complete_prefix(tmp_path):
    capture = tmp_path / "capture.rtcm"
    complete = station() + msm(1000) + msm(2000)
    partial = msm(3000)
    capture.write_bytes(complete + partial[:10] + b"\xd3\xff\xff")

    result = VALIDATOR.validate_capture(
        capture,
        POSITION,
        {"1077"},
        require_ephemeris=False,
    )

    assert result["epochs"] == 2


def test_cli_diagnostic_opt_out_is_explicit(tmp_path):
    capture = tmp_path / "capture.rtcm"
    capture.write_bytes(station() + msm(0) + msm(1000))
    expected = write_position_record(tmp_path)

    assert VALIDATOR.main(
        [
            str(capture),
            "--expected-position",
            str(expected),
            "--no-require-ephemeris",
            "--allow-short-diagnostic",
        ]
    ) == 0
