"""The Alta NPU's detection datagrams (LBDT v1) on a real loopback UDP socket.

Every datagram is built with ``struct`` and ``hmac`` from the wire contract (``_alta_npu_wire``),
independently of the decoder under test, and sent from a real socket to a running receiver. The
receiver is the production ``PeerDetectorService`` with ``sim=False``; only its addresses are the
loopback's.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import socket
import time

import pytest

from alta_npu import stream
from backend.src.services import peer_detector_service as module
from backend.src.services.peer_detector_service import (
    KEY_ENV,
    LISTEN_ENV,
    PEER_ENV,
    PORT_ENV,
    DatagramRejected,
    Detection,
    PeerDetectorService,
    decode,
    monotonic_ms,
)
from backend.src.services.thor_stereo_service import get_thor_stereo_service
from backend.src.services.websocket_hub import WebSocketHub
from backend.src.services.websocket_topics import DETECTIONS_TOPIC_PERIOD_S
from tests.unit._alta_npu_wire import (
    KEY,
    OTHER_KEY,
    PERSON,
    datagram,
    free_udp_port,
    loopback_environ,
    send,
)


@pytest.fixture
async def receiver():
    port = free_udp_port()
    service = PeerDetectorService(loopback_environ(port), sim=False)
    await service.start()
    assert service.status()["detail"] == (
        f"Listening on 127.0.0.1:{port}; no detection set from 127.0.0.1 yet."
    )
    try:
        yield service, port
    finally:
        await service.stop()


def test_decode_known_answer():
    """Bytes written out by hand from the contract, not by the code under test."""
    body = bytes.fromhex(
        "4c424454"  # magic LBDT
        "01"  # version 1
        "01"  # flags: bit0, inferred on the NPU
        "0001"  # one detection
        "0a0b0c0d"  # boot_id
        "00000001"  # seq 1
        "0000000000000bb8"  # frame_mono_ms 3000
        "0021"  # infer_ms 33
        "0000"  # reserved
        "03"  # class_id 3
        "4b"  # score 75 %
        "0000"
        "4000"
        "8000"
        "ffff"  # ymin, xmin, ymax, xmax
    )
    assert len(body) == 28 + 10
    message = decode(body + hmac.new(KEY, body, hashlib.sha256).digest(), KEY)

    assert (message.npu, message.boot_id, message.seq) == (True, 0x0A0B0C0D, 1)
    assert (message.frame_mono_ms, message.infer_ms) == (3000, 33)
    assert message.detections == (Detection(3, 75, (0, 16384, 32768, 65535)),)
    assert message.detections[0].as_dict() == {
        "class_id": 3,
        "score": 75,
        "box": [0.0, 0.25, 0.50001, 1.0],  # fractions of the frame side
    }


def test_an_empty_set_is_sixty_bytes_and_valid():
    data = datagram(detections=())
    assert len(data) == 60
    assert decode(data, KEY).detections == ()


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (datagram(detections=(PERSON,), count=2), "70 bytes for 2 detections, not 80"),
        (datagram(detections=(PERSON,) * 17), "17 detections, more than 16"),
        (datagram()[:59], "59 bytes, shorter than an empty set"),
        (datagram(magic=b"LBOD"), "magic b'LBOD', not b'LBDT'"),
        (datagram(version=2), "version 2, not 1"),
        (datagram(key=OTHER_KEY), "MAC does not match"),
        (datagram(boot_id=0), "boot id 0"),
        (datagram(detections=((1, 101, 0, 0, 10, 10),)), "score 101 is over 100"),
        (datagram(detections=((1, 50, 900, 0, 100, 10),)), "corners reversed"),
    ],
)
def test_decode_refuses(data, reason):
    with pytest.raises(DatagramRejected, match=re.escape(reason)):
        decode(data, KEY)


async def test_a_set_from_the_peer_is_reported(receiver):
    service, _ = receiver
    await send(receiver, datagram(detections=(PERSON, (17, 40, 100, 200, 300, 400))))

    status = service.status()
    assert status["online"] is True and status["delegate"] == "npu"
    assert 0 <= status["age_ms"] < 1000
    assert status["detections"] == [
        {"class_id": 0, "class": None, "score": 75, "box": [0.0, 0.25, 0.50001, 1.0]},
        {"class_id": 17, "class": None, "score": 40, "box": [0.00153, 0.00305, 0.00458, 0.0061]},
    ]
    assert (status["accepted"], status["rejected"], status["last_rejection"]) == (1, 0, None)
    assert (status["boot_id"], status["infer_ms"]) == (0x0A0B0C0D, 42)
    assert status["detail"].startswith("2 detections on the NPU, frame ")
    json.dumps(status, allow_nan=False)  # the API and the topic serialise it as it is


CAR = (2, 80, 0, 0, 30000, 30000)  # COCO id 2; the yard's id 2 is "wildlife"


@pytest.mark.parametrize(
    "flags, model_id, shown, listed, name",
    [
        (0x01, 0, None, None, None),  # today's detector says neither: the id, no name
        (0x01 | 2 << 1, 0x32C4, "32c4", "coco", "car"),  # the COCO model
        (0x01 | 1 << 1, 0x3BD2, "3bd2", "yard", "wildlife"),  # the yard model
        (0x01 | 7 << 1, 0x1A2B, "1a2b", None, None),  # a list this host does not know
        (0x01 | 3 << 1, 0x1A2B, "1a2b", None, None),  # a code of a later detector
    ],
)
async def test_a_box_is_named_only_from_the_list_its_datagram_says(
    receiver, flags, model_id, shown, listed, name
):
    service, _ = receiver
    await send(receiver, datagram(flags=flags, model_id=model_id, detections=(CAR,)))

    status = service.status()
    assert (status["model_id"], status["class_list"]) == (shown, listed)
    assert [(d["class_id"], d["class"]) for d in status["detections"]] == [(2, name)]
    assert status["delegate"] == "npu"


async def test_the_alta_sender_and_this_receiver_agree(receiver):
    """``alta_npu.stream`` packs what the receiver reads, unused COCO ids without a name."""
    service, _ = receiver
    boxes = [stream.WireDetection(i, 50, (0, 0, 10, 10)) for i in (2, 11, 89, 90)]
    await send(
        receiver,
        stream.pack(
            KEY,
            boot_id=9,
            seq=1,
            frame_mono_ms=monotonic_ms(),
            infer_ms=30,
            npu=True,
            detections=boxes,
            name_list=stream.LIST_COCO,
            model_id=0x32C4,
        ),
    )

    names = [d["class"] for d in service.status()["detections"]]
    assert names == ["car", None, "toothbrush", None]


async def test_flag_bit0_clear_is_the_cpu(receiver):
    service, _ = receiver
    await send(receiver, datagram(flags=0x00, detections=()))
    status = service.status()
    assert status["online"] is True and status["delegate"] == "cpu"
    assert status["detail"].startswith("0 detections on the CPU")


async def test_a_bad_mac_is_rejected_and_reported(receiver):
    service, _ = receiver
    data = bytearray(datagram())
    data[-1] ^= 0x01
    await send(receiver, bytes(data))

    status = service.status()
    assert (status["accepted"], status["rejected"]) == (0, 1)
    assert "MAC does not match" in status["last_rejection"]
    assert status["online"] is False and status["detections"] == []
    assert status["detail"] == f"Listening on 127.0.0.1:{receiver[1]}; " + (
        "no detection set from 127.0.0.1 yet."
    )


@pytest.mark.parametrize(
    "data",
    [
        datagram(detections=(PERSON,), count=2),
        datagram(magic=b"LBOD"),
        datagram(version=2),
        b"\x00\x01\x02",
    ],
    ids=["length-for-count", "magic", "version", "garbage"],
)
async def test_malformed_datagrams_are_counted_and_the_receiver_keeps_going(receiver, data):
    service, _ = receiver
    await send(receiver, data)
    assert (service.accepted, service.rejected) == (0, 1)
    await send(receiver, datagram())
    assert (service.accepted, service.rejected) == (1, 1)
    assert service.status()["online"] is True


async def test_another_sender_is_rejected(receiver):
    service, _ = receiver
    await send(receiver, datagram(), source="127.0.0.2")
    assert (service.accepted, service.rejected) == (0, 1)
    assert service.last_rejection == "from 127.0.0.2, not the peer 127.0.0.1"


async def test_a_replayed_datagram_is_rejected(receiver):
    service, _ = receiver
    data = datagram(seq=7)
    await send(receiver, data)
    await send(receiver, data)
    assert (service.accepted, service.rejected) == (1, 1)
    assert "sequence 7 is not newer than 7" in service.last_rejection
    await send(receiver, datagram(seq=6))  # an older one, arriving late
    assert (service.accepted, service.rejected) == (1, 2)


async def test_a_new_boot_id_retires_the_old_session(receiver):
    service, _ = receiver
    await send(receiver, datagram(boot_id=0xAAAA0001, seq=40))
    await send(receiver, datagram(boot_id=0xBBBB0002, seq=1))  # the detector restarted
    assert service.accepted == 2 and service.status()["boot_id"] == 0xBBBB0002

    await send(receiver, datagram(boot_id=0xAAAA0001, seq=41))  # a late one of the old process
    assert (service.accepted, service.rejected) == (2, 1)
    assert service.last_rejection == "boot id 0xaaaa0001 is an ended session"

    await send(receiver, datagram(boot_id=0xBBBB0002, seq=2))
    assert service.accepted == 3 and service.status()["boot_id"] == 0xBBBB0002


async def test_the_sequence_wraps_by_rfc_1982(receiver):
    service, _ = receiver
    await send(receiver, datagram(seq=0xFFFFFFFF))
    await send(receiver, datagram(seq=0))  # 2^32 - 1 is followed by 0
    assert (service.accepted, service.rejected) == (2, 0)

    await send(receiver, datagram(seq=0xFFFFFFFE))  # before the wrap: older
    await send(receiver, datagram(seq=0x80000000))  # half way round: not newer either
    assert (service.accepted, service.rejected) == (2, 2)

    await send(receiver, datagram(seq=0x7FFFFFFF))  # just under half way: newer
    assert (service.accepted, service.rejected) == (3, 2)


async def test_a_frame_time_ahead_of_this_clock_is_rejected(receiver):
    service, _ = receiver
    await send(receiver, datagram(frame_mono_ms=monotonic_ms() + 60_000))
    assert (service.accepted, service.rejected) == (0, 1)
    assert "ahead of this host's clock" in service.last_rejection


async def test_a_stale_set_goes_offline_with_no_detections(receiver):
    service, _ = receiver
    await send(receiver, datagram(frame_mono_ms=monotonic_ms() - 1700))
    assert service.status()["online"] is True

    await asyncio.sleep(0.35)  # the frame is now older than 2 s
    status = service.status()
    assert status["online"] is False and status["detections"] == []
    assert status["age_ms"] > 2000 and status["delegate"] == "npu"
    assert status["detail"].endswith("ms old: offline after 2000 ms.")


async def test_a_failed_bind_is_retried_until_the_address_is_free():
    port = free_udp_port()
    blocker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    blocker.bind(("127.0.0.1", port))
    service = PeerDetectorService(loopback_environ(port), sim=False)
    service.bind_retry_s = 0.02
    try:
        await service.start()
        detail = service.status()["detail"]
        assert detail.startswith(f"Cannot listen on 127.0.0.1:{port}: ")
        assert detail.endswith("(retrying).")

        blocker.close()
        for _ in range(200):
            if service.status()["detail"].startswith("Listening on"):
                break
            await asyncio.sleep(0.01)
        await send((service, port), datagram())
        assert service.accepted == 1
    finally:
        blocker.close()
        await service.stop()


@pytest.mark.parametrize(
    ("environ", "missing"),
    [
        ({KEY_ENV: ""}, "LAWNBERRY_CONTROLLER_LINK_KEY (64 hex characters)"),
        ({KEY_ENV: "zz" * 32}, "LAWNBERRY_CONTROLLER_LINK_KEY (64 hex characters)"),
        ({KEY_ENV: KEY.hex()[:62]}, "LAWNBERRY_CONTROLLER_LINK_KEY (64 hex characters)"),
        ({LISTEN_ENV: ""}, "LAWNBERRY_DETECT_LISTEN (this host's address, an IP address)"),
        ({PEER_ENV: "alta"}, "LAWNBERRY_DETECT_PEER (the Alta's address, an IP address)"),
        ({PORT_ENV: "0"}, "LAWNBERRY_DETECT_PORT (a port number, 1-65535)"),
        ({PORT_ENV: "70000"}, "LAWNBERRY_DETECT_PORT (a port number, 1-65535)"),
    ],
)
async def test_not_configured_opens_nothing_and_says_why(environ, missing):
    port = free_udp_port()
    service = PeerDetectorService({**loopback_environ(port), **environ}, sim=False)
    await service.start()
    status = service.status()
    assert service.configured is False
    assert status["online"] is False and status["detail"] == f"Not configured: {missing}."
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", port))  # nothing took the port
    await service.stop()


async def test_the_defaults_are_the_cable_addresses():
    service = PeerDetectorService({KEY_ENV: KEY.hex()}, sim=True)
    assert (service.listen_address, service.port, service.peer_address) == (
        "10.73.56.1",
        47802,
        "10.73.56.2",
    )
    await service.start()  # SIM: never opens a socket
    assert service.status() == {
        "id": "alta_npu",
        "online": False,
        "delegate": None,
        "age_ms": None,
        "model_id": None,
        "class_list": None,
        "detections": [],
        "accepted": 0,
        "rejected": 0,
        "boot_id": None,
        "infer_ms": None,
        "last_rejection": None,
        "detail": "SIM_MODE: the link to the Alta NPU is not opened in simulation.",
    }


class _Client:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def send_text(self, text: str) -> None:
        self.messages.append(json.loads(text))


async def test_the_detections_topic_carries_the_alta_npu_entry_at_5_hz(receiver, monkeypatch):
    service, _ = receiver
    monkeypatch.setattr(module, "_peer_detector_service", service)
    await send(receiver, datagram())
    hub, client = WebSocketHub(), _Client()
    hub.clients["c"] = client
    await hub.subscribe("c", "telemetry.detections")

    def sent() -> list[dict]:
        return [m for m in client.messages if m["event"] == "telemetry.data"]

    before = time.monotonic()
    await hub._broadcast_additional_topics({})
    after = time.monotonic()
    assert len(sent()) == 1 and sent()[0]["topic"] == "telemetry.detections"
    data = sent()[0]["data"]
    # The Alta NPU's entry, plus the Thor's stereo layer and the Alta's cut line under their
    # own keys (5 Hz too).
    assert data.keys() == service.status().keys() | {"thor_stereo", "alta_cutline"}
    assert data["alta_cutline"]["id"] == "alta_cutline"
    assert data["id"] == "alta_npu"
    assert data["thor_stereo"] == get_thor_stereo_service().status()
    assert data["online"] is True and data["detections"][0]["class_id"] == 0
    # The next one is due one period (5 Hz) after this one, whatever the callers' cadence.
    assert DETECTIONS_TOPIC_PERIOD_S == 0.2
    assert before + 0.2 <= hub._detections_due <= after + 0.2

    hub._detections_due = time.monotonic() + 60  # not due yet: a telemetry cycle sends nothing
    await hub._broadcast_additional_topics({})
    assert len(sent()) == 1

    hub._detections_due = time.monotonic()  # due
    await hub._broadcast_additional_topics({})
    assert len(sent()) == 2
