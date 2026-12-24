"""The Pi's half of the Alta cut line: LBCL v1 acceptance, the fitted line and its ground position.

Datagrams are built here with ``struct`` and ``hmac`` straight from the wire contract
(docs/alta-cutline.md), so the receiver's decoder is checked against an independent encoder;
one test also feeds it the Alta's own encoder (``alta_npu/cutline_stream.py``).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import math
import socket
import struct

import pytest

from alta_npu import cutline_stream
from backend.src.nav.camera_ground import CameraConfig, Intrinsics, Mount, ground_point
from backend.src.services.cutline_service import (
    STALE_AFTER_MS,
    CutlineConfig,
    CutlineService,
    DatagramRejected,
    EstimatorConfig,
    datagram_length,
    decode,
    estimate,
    load_cutline_config,
    monotonic_ms,
)

KEY = hashlib.sha256(b"placeholder_value").digest()
OTHER_KEY = hashlib.sha256(b"another_placeholder").digest()
CUT, UNCUT, NOT_GRASS = 0, 1, 2


def grid_cells(rows: int, cols: int, code_at, level: int = 3) -> list[int]:
    """Nibble values ``level << 2 | code`` for every cell, row-major."""
    return [level << 2 | code_at(r, c) for r in range(rows) for c in range(cols)]


def datagram(
    cells: list[int],
    rows: int,
    cols: int,
    *,
    key: bytes = KEY,
    boot_id: int = 0x01020304,
    seq: int = 1,
    frame_mono_ms: int | None = None,
    flags: int = 0x03,  # NPU, trained
    magic: bytes = b"LBCL",
    version: int = 1,
    reserved: int = 0,
    model_id: int = 0xA1B2C3D4,
    infer_ms: int = 12,
) -> bytes:
    """A datagram as the contract lays it out: 32-byte header, packed nibbles, HMAC-SHA256."""
    if frame_mono_ms is None:
        frame_mono_ms = monotonic_ms()
    body = struct.pack(
        "!4sBBBBIIQHHI",
        magic,
        version,
        flags,
        rows,
        cols,
        boot_id,
        seq,
        frame_mono_ms,
        infer_ms,
        reserved,
        model_id,
    )
    padded = cells + ([0] if len(cells) % 2 else [])
    body += bytes(padded[i] << 4 | padded[i + 1] for i in range(0, len(padded), 2))
    return body + hmac.new(key, body, hashlib.sha256).digest()


def split_at(column: int):
    """Cut grass left of ``column``, uncut from it on: a vertical boundary."""
    return lambda r, c: CUT if c < column else UNCUT


# -- decode ----------------------------------------------------------------------------------------


def test_decode_known_answer():
    cells = grid_cells(3, 3, lambda r, c: (r + c) % 3, level=2)
    frame = decode(datagram(cells, 3, 3, frame_mono_ms=1234), KEY)
    assert (frame.rows, frame.cols, frame.npu, frame.trained) == (3, 3, True, True)
    assert (frame.boot_id, frame.seq, frame.frame_mono_ms, frame.infer_ms) == (
        0x01020304,
        1,
        1234,
        12,
    )
    assert frame.model_id == 0xA1B2C3D4
    assert list(frame.cells) == cells
    assert frame.hex_cells() == "".join(f"{v:x}" for v in cells)


def test_a_40_by_40_grid_is_one_ethernet_frame():
    assert datagram_length(40, 40) == 32 + 800 + 32 == 864
    assert datagram_length(3, 3) == 32 + 5 + 32


def test_the_alta_encoder_and_this_decoder_agree():
    codes = [(i * 7) % 3 for i in range(40 * 40)]
    levels = [(i * 5) % 4 for i in range(40 * 40)]
    data = cutline_stream.pack(
        KEY,
        boot_id=9,
        seq=4,
        frame_mono_ms=77,
        infer_ms=31,
        npu=False,
        trained=True,
        model_id=0xDEADBEEF,
        rows=40,
        cols=40,
        codes=codes,
        levels=levels,
    )
    frame = decode(data, KEY)
    assert (frame.npu, frame.trained, frame.boot_id, frame.seq) == (False, True, 9, 4)
    assert [v & 3 for v in frame.cells] == codes
    assert [v >> 2 for v in frame.cells] == levels
    assert cutline_stream.unpack(data, KEY).cells == frame.cells


@pytest.mark.parametrize(
    "data, reason",
    [
        (datagram([0] * 4, 2, 2)[:40], "shorter than"),
        (datagram([0] * 4, 2, 2, magic=b"LBDT"), "magic"),
        (datagram([0] * 4, 2, 2, version=2), "version 2"),
        (datagram([0] * 4, 2, 2)[:-1], "bytes for 2 x 2"),
        (datagram([0] * 4, 2, 2, key=OTHER_KEY), "MAC does not match"),
        (datagram([0] * 4, 2, 2, boot_id=0), "boot id 0"),
        (datagram([0] * 4, 2, 2, flags=0x07), "reserved bits"),
        (datagram([0] * 4, 2, 2, reserved=1), "reserved bits"),
        (datagram([0, 3, 0, 0], 2, 2), "code 3"),
        (datagram([0] * (65 * 1), 65, 1), "outside the format"),
        (datagram([0] * (50 * 50), 50, 50), "outside the format"),
    ],
)
def test_decode_refuses(data, reason):
    with pytest.raises(DatagramRejected, match=reason):
        decode(data, KEY)


# -- the line --------------------------------------------------------------------------------------


def frame_of(cells, rows=40, cols=40, trained=True):
    return decode(datagram(cells, rows, cols, flags=0x01 | (0x02 if trained else 0)), KEY)


def test_a_vertical_boundary_is_found_where_it_is():
    line, why = estimate(frame_of(grid_cells(40, 40, split_at(22))), EstimatorConfig())
    assert line is not None, why
    assert line["uncut_side"] == "right"
    assert line["x_at_frame_bottom"] == pytest.approx(22 / 40)
    assert line["top"][0] == pytest.approx(22 / 40) and line["slope"] == pytest.approx(0.0)
    assert line["rows_used"] == 40 and line["residual_cells"] == pytest.approx(0.0)
    assert line["side_agreement"] == 1.0


def test_a_slanted_boundary_has_its_slope_and_the_uncut_side_on_the_left():
    # x = 10 + 0.5 * row: uncut on the left of the line, cut on the right
    cells = grid_cells(40, 40, lambda r, c: UNCUT if c < 10 + r // 2 else CUT)
    line, _ = estimate(frame_of(cells), EstimatorConfig())
    assert line is not None
    assert line["uncut_side"] == "left"
    assert line["slope"] == pytest.approx(0.5, abs=0.03)  # fractions of x per fraction of y
    assert line["x_at_frame_bottom"] == pytest.approx(30 / 40, abs=0.02)


def test_scattered_wrong_cells_do_not_move_the_line():
    noisy = grid_cells(40, 40, split_at(18))
    for k in range(0, 1600, 37):  # about 3 % of the cells flipped, spread over the grid
        noisy[k] ^= 0x1
    line, _ = estimate(frame_of(noisy), EstimatorConfig())
    assert line is not None
    assert line["x_at_frame_bottom"] == pytest.approx(18 / 40, abs=0.02)
    assert line["side_agreement"] > 0.9


@pytest.mark.parametrize(
    "cells, why",
    [
        (grid_cells(40, 40, lambda r, c: CUT), "No row shows"),
        (grid_cells(40, 40, split_at(20), level=0), "No row shows"),  # nothing confident
        (grid_cells(40, 40, lambda r, c: CUT if c < 20 or r > 3 else UNCUT), "Only 4 rows"),
        (
            grid_cells(
                40, 40, lambda r, c: NOT_GRASS if 15 <= c < 25 else (CUT if c < 15 else UNCUT)
            ),
            "No row shows",
        ),
    ],
)
def test_no_line_is_claimed_without_the_evidence(cells, why):
    line, reason = estimate(frame_of(cells), EstimatorConfig())
    assert line is None
    assert why in reason


def test_a_gap_of_other_cells_up_to_max_gap_is_bridged():
    cells = grid_cells(40, 40, lambda r, c: NOT_GRASS if c == 20 else (CUT if c < 20 else UNCUT))
    line, _ = estimate(frame_of(cells), EstimatorConfig(max_gap=1))
    assert line is not None and line["x_at_frame_bottom"] == pytest.approx(20.5 / 40)


def test_an_untrained_model_gets_no_line():
    line, why = estimate(
        frame_of(grid_cells(40, 40, split_at(20)), trained=False), EstimatorConfig()
    )
    assert line is None and "untrained" in why


# -- the ground ------------------------------------------------------------------------------------


def camera(pitch: float = 45.0, height: float = 1.0) -> CameraConfig:
    return CameraConfig(
        frame=(1000, 1000),
        intrinsics=Intrinsics(fx=500.0, fy=500.0, cx=500.0, cy=500.0),
        mount=Mount(height_m=height, pitch_down_deg=pitch),
    )


def test_the_optical_axis_lands_where_the_pitch_says():
    x, y = ground_point(0.5, 0.5, camera(45.0, 1.0))
    assert x == pytest.approx(1.0) and y == pytest.approx(0.0, abs=1e-9)
    x, _ = ground_point(0.5, 0.5, camera(30.0, 0.5))
    assert x == pytest.approx(0.5 / math.tan(math.radians(30.0)))


def test_image_right_is_the_mower_right_and_the_horizon_has_no_ground():
    _, y = ground_point(0.9, 0.5, camera())
    assert y < 0  # y is to the left; the right of the picture is negative y
    assert ground_point(0.5, 0.0, camera(pitch=10.0)) is None  # above the horizon


def test_a_line_right_of_centre_is_a_negative_lateral_offset():
    from backend.src.services.cutline_service import ground_line

    # straight ahead in the frame at three quarters across: parallel to the heading, to the right
    boundary = {"bottom": [0.75, 1.0], "top": [0.75, 0.6]}
    ground, why = ground_line(boundary, camera(pitch=60.0, height=0.6))
    assert ground is not None, why
    assert ground["lateral_m"] < 0
    near_y, far_y = ground["near"][1], ground["far"][1]
    assert near_y < 0 and far_y < near_y  # the rays fan out: farther is farther right


def test_no_ground_position_until_the_camera_is_measured():
    environ = {"LAWNBERRY_DETECT_PEER": "127.0.0.1", "LAWNBERRY_CONTROLLER_LINK_KEY": KEY.hex()}
    service = CutlineService(environ, sim=False, config=CutlineConfig())
    assert service.handle_datagram(datagram(grid_cells(40, 40, split_at(20)), 40, 40), "127.0.0.1")
    status = service.status()
    assert status["boundary"] is not None  # the line is there, in image fractions
    assert status["ground"] is None and "not calibrated" in status["ground_detail"]
    measured_lens = CutlineConfig(
        camera=CameraConfig(intrinsics=Intrinsics(fx=1, fy=1, cx=0, cy=0))
    )
    service = CutlineService(environ, sim=False, config=measured_lens)
    service.handle_datagram(datagram(grid_cells(40, 40, split_at(20)), 40, 40), "127.0.0.1")
    assert service.status()["ground"] is None
    assert "mount is not measured" in service.status()["ground_detail"]


# -- configuration -------------------------------------------------------------------------------


def test_the_shipped_config_has_no_camera_geometry():
    from pathlib import Path

    cfg = load_cutline_config(Path(__file__).resolve().parents[2] / "config" / "cutline.yaml")
    assert cfg.camera.intrinsics is None and cfg.camera.mount is None
    assert cfg.estimator == EstimatorConfig()


def test_an_unusable_config_falls_back_to_the_defaults(tmp_path):
    bad = tmp_path / "cutline.yaml"
    bad.write_text("estimator: {min_rows: 1}\n")
    assert load_cutline_config(bad) == CutlineConfig()
    assert load_cutline_config(tmp_path / "absent.yaml") == CutlineConfig()


# -- the receiver --------------------------------------------------------------------------------


def free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
async def receiver():
    port = free_udp_port()
    environ = {
        "LAWNBERRY_DETECT_LISTEN": "127.0.0.1",
        "LAWNBERRY_CUTLINE_PORT": str(port),
        "LAWNBERRY_DETECT_PEER": "127.0.0.1",
        "LAWNBERRY_CONTROLLER_LINK_KEY": KEY.hex(),
    }
    geometry = CutlineConfig(camera=camera())
    service = CutlineService(environ, sim=False, config=geometry)
    await service.start()
    yield service, port
    await service.stop()


async def send(receiver, data: bytes) -> None:
    service, port = receiver
    before = service.accepted + service.rejected
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind(("127.0.0.1", 0))
        sender.sendto(data, ("127.0.0.1", port))
    for _ in range(400):
        if service.accepted + service.rejected > before:
            return
        await asyncio.sleep(0.005)
    raise AssertionError("the datagram never reached the receiver")


async def test_a_frame_from_the_peer_is_reported_with_its_line(receiver):
    service, _ = receiver
    await send(receiver, datagram(grid_cells(40, 40, split_at(20)), 40, 40))
    status = service.status()
    assert status["online"] and status["accepted"] == 1 and status["rejected"] == 0
    assert status["delegate"] == "npu" and status["trained"] is True
    assert status["model_id"] == "a1b2c3d4" and status["grid"] == [40, 40]
    assert len(status["cells"]) == 1600
    assert status["shares"] == {"cut": 0.5, "uncut": 0.5, "not_grass": 0.0}
    assert status["boundary"]["uncut_side"] == "right"
    # The test camera looks 45 degrees down with a 90-degree field: the frame's bottom row is
    # straight below it and its top row is the horizon, so the line runs straight ahead.
    ground = status["ground"]
    assert ground is not None and ground["look_ahead_m"] == 1.0
    assert ground["lateral_m"] == pytest.approx(0.0, abs=1e-3)
    assert ground["heading_deg"] == pytest.approx(0.0, abs=0.01)
    assert ground["near"] == pytest.approx([0.0, 0.0], abs=1e-3)
    assert 0 < ground["far"][0] <= 5.0
    assert "40 x 40 cells on the NPU (trained model)" in status["detail"]


async def test_replays_old_sessions_and_strangers_are_refused(receiver):
    service, _ = receiver
    cells = grid_cells(4, 4, split_at(2))
    await send(receiver, datagram(cells, 4, 4, seq=5))
    await send(receiver, datagram(cells, 4, 4, seq=5))
    assert "not newer" in service.last_rejection
    await send(receiver, datagram(cells, 4, 4, boot_id=0x0BADF00D, seq=1))
    await send(receiver, datagram(cells, 4, 4, seq=6))  # the first session, now ended
    assert "ended session" in service.last_rejection
    await send(
        receiver,
        datagram(cells, 4, 4, boot_id=0x0BADF00D, seq=1, frame_mono_ms=monotonic_ms() + 60_000),
    )
    assert service.accepted == 2 and service.rejected == 3


async def test_a_stale_frame_goes_offline_with_nothing_shown(receiver):
    service, _ = receiver
    old = monotonic_ms() - STALE_AFTER_MS - 50
    await send(receiver, datagram(grid_cells(40, 40, split_at(20)), 40, 40, frame_mono_ms=old))
    status = service.status()
    assert status["accepted"] == 1 and not status["online"]
    assert status["cells"] == "" and status["boundary"] is None and status["shares"] is None
    assert "offline after" in status["detail"]


@pytest.mark.parametrize(
    "environ, missing",
    [
        ({}, "LAWNBERRY_CONTROLLER_LINK_KEY"),
        (
            {"LAWNBERRY_CONTROLLER_LINK_KEY": KEY.hex(), "LAWNBERRY_CUTLINE_PORT": "x"},
            "LAWNBERRY_CUTLINE_PORT",
        ),
    ],
)
async def test_not_configured_opens_nothing_and_says_why(environ, missing):
    service = CutlineService(environ, sim=False, config=CutlineConfig())
    await service.start()
    assert service._udp is None
    assert missing in service.status()["detail"]


async def test_the_api_and_the_detections_topic_carry_the_entry(receiver, monkeypatch):
    import json

    import httpx

    from backend.src.main import app
    from backend.src.services import cutline_service
    from backend.src.services.websocket_hub import WebSocketHub

    service, _ = receiver
    monkeypatch.setattr(cutline_service, "_cutline_service", service)
    await send(receiver, datagram(grid_cells(40, 40, split_at(20)), 40, 40))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get("/api/v2/ai/cutline")).json()
    assert body["id"] == "alta_cutline" and body["online"] is True and body["advisory"] is True
    assert body["boundary"]["uncut_side"] == "right"

    class Client:
        def __init__(self) -> None:
            self.messages: list[dict] = []

        async def send_text(self, text: str) -> None:
            self.messages.append(json.loads(text))

    hub, client = WebSocketHub(), Client()
    hub.clients["c"] = client
    await hub.subscribe("c", "telemetry.detections")
    await hub._broadcast_additional_topics({})
    data = [m for m in client.messages if m["event"] == "telemetry.data"][0]["data"]
    assert data["alta_cutline"]["id"] == "alta_cutline"
    assert data["alta_cutline"]["boundary"] == body["boundary"]
