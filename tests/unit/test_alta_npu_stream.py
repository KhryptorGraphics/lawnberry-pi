"""LBDT v1, the Alta's detection datagram: layout, authentication and the values it refuses."""

from __future__ import annotations

import hashlib
import hmac
import struct

import pytest

from alta_npu import stream
from alta_npu.stream import WireDetection, WireError

KEY = bytes(range(32))
PERSON = WireDetection(class_id=0, score_pct=87, box=(1000, 2000, 30000, 40000))
DOG = WireDetection(class_id=17, score_pct=41, box=(0, 0, 65535, 65535))


def _pack(**overrides):
    args = dict(
        boot_id=0x0A0B0C0D,
        seq=1,
        frame_mono_ms=123_456_789,
        infer_ms=31,
        npu=True,
        detections=[PERSON, DOG],
    )
    args.update(overrides)
    return stream.pack(KEY, **args)


def test_the_layout_is_the_one_the_pi_reads():
    data = _pack()
    assert len(data) == 28 + 2 * 10 + 32 == stream.datagram_length(2)
    assert data[:28] == struct.pack(
        "!4sBBHIIQHH", b"LBDT", 1, 1, 2, 0x0A0B0C0D, 1, 123_456_789, 31, 0
    )
    assert data[28:38] == struct.pack("!BB4H", 0, 87, 1000, 2000, 30000, 40000)
    assert data[38:48] == struct.pack("!BB4H", 17, 41, 0, 0, 65535, 65535)
    assert data[48:] == hmac.new(KEY, data[:48], hashlib.sha256).digest()


def test_a_datagram_reads_back_as_it_was_written():
    back = stream.unpack(_pack(npu=False, detections=[DOG]), KEY)
    assert back == stream.Datagram(
        npu=False,
        boot_id=0x0A0B0C0D,
        seq=1,
        frame_mono_ms=123_456_789,
        infer_ms=31,
        detections=(DOG,),
    )


def test_a_frame_with_nothing_in_it_is_still_sent():
    data = _pack(detections=[])
    assert len(data) == 60
    assert stream.unpack(data, KEY).detections == ()


@pytest.mark.parametrize(
    "damage, words",
    [
        (lambda d: d[:-1] + bytes([d[-1] ^ 1]), "MAC"),
        (lambda d: b"LBIM" + d[4:], "not an LBDT"),
        (lambda d: d[:4] + b"\x02" + d[5:], "not an LBDT"),
        (lambda d: d[:-10], "bytes for 2 detections"),
        (lambda d: d[:20], "shorter than an empty datagram"),
    ],
)
def test_a_damaged_datagram_is_refused(damage, words):
    with pytest.raises(WireError, match=words):
        stream.unpack(damage(_pack()), KEY)


def test_another_key_does_not_verify():
    with pytest.raises(WireError, match="MAC"):
        stream.unpack(_pack(), bytes(32))


@pytest.mark.parametrize(
    "overrides, words",
    [
        ({"boot_id": 0}, "boot_id"),
        ({"seq": 2**32}, "seq"),
        ({"frame_mono_ms": 0}, "frame_mono_ms"),
        ({"infer_ms": 70_000}, "infer_ms"),
        ({"detections": [PERSON] * 17}, "more than 16"),
        ({"detections": [WireDetection(256, 50, (0, 0, 1, 1))]}, "class_id"),
        ({"detections": [WireDetection(1, 101, (0, 0, 1, 1))]}, "score"),
        ({"detections": [WireDetection(1, 50, (0, 0, 1, 65536))]}, "box side"),
    ],
)
def test_a_value_the_format_cannot_carry_is_refused(overrides, words):
    with pytest.raises(WireError, match=words):
        _pack(**overrides)


def test_sixteen_detections_fit():
    data = _pack(detections=[PERSON] * 16)
    assert len(data) == 28 + 160 + 32
    assert len(stream.unpack(data, KEY).detections) == 16


def test_the_list_and_the_model_ride_in_bytes_a_receiver_may_ignore():
    """Today's Pi checks length, version and MAC, reads flags bit 0 and skips the last field."""
    said = _pack(detections=[PERSON] * 16, name_list=stream.LIST_COCO, model_id=0x32C4)
    silent = _pack(detections=[PERSON] * 16)

    assert len(said) == len(silent) == 220  # the largest set fits as before
    assert said[:4] == silent[:4] and said[4] == 1 and said[5] == 0x01 | 2 << 1
    assert said[6:26] == silent[6:26] and said[28:-32] == silent[28:-32]
    assert (said[26:28], silent[26:28]) == (b"\x32\xc4", b"\x00\x00")
    assert said[-32:] == hmac.new(KEY, said[:-32], hashlib.sha256).digest()
    back = stream.unpack(said, KEY)
    assert (back.name_list, back.model_id, back.npu) == (stream.LIST_COCO, 0x32C4, True)
    assert stream.unpack(silent, KEY).name_list == stream.LIST_UNSAID


@pytest.mark.parametrize("damage", [(5, 0x02), (26, 0x01)])
def test_the_mac_covers_the_list_and_the_model(damage):
    at, bit = damage
    data = bytearray(_pack(name_list=stream.LIST_YARD, model_id=0x32C4))
    data[at] ^= bit
    with pytest.raises(WireError, match="MAC"):
        stream.unpack(bytes(data), KEY)


@pytest.mark.parametrize("overrides", [{"name_list": 8}, {"model_id": 0x10000}])
def test_a_list_or_model_the_fields_cannot_hold_is_refused(overrides):
    with pytest.raises(WireError):
        _pack(**overrides)


def test_the_session_id_is_never_zero():
    assert all(stream.new_boot_id() for _ in range(1000))


@pytest.mark.parametrize(
    "value, words",
    [
        (None, "is not set"),
        ("", "is not set"),
        ("ab" * 31, "62 characters"),
        ("zz" * 32, "not hexadecimal"),
    ],
)
def test_a_missing_or_malformed_link_key_says_why(value, words):
    environ = {} if value is None else {stream.KEY_ENV: value}
    key, why = stream.load_key(environ)
    assert key is None and words in why


def test_the_link_key_is_64_hex_digits():
    key, why = stream.load_key({stream.KEY_ENV: f" {'0f' * 32}\n"})
    assert key == bytes([0x0F] * 32) and why is None
