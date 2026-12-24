"""The Alta relay and the Thor's stream client, against local fake servers.

The relay is the one hop where the Thor's video and the Thor's result meet, so what is pinned
here is exactly the contract between the two ends: the Pi's part headers are copied through
unchanged, a result is signed with the link key over the exact bytes, only the Thor's address may
post one, and the video budget reopens the upstream at the fallback quality rather than starving
the control link.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from backend.src.services.thor_stereo_service import ThorStereoService
from stereo_relay import forward, proxy
from stereo_relay.config import ConfigError, RelayConfig
from stereo_relay.proxy import RelayHTTPServer
from thor.stereo_sense.relay import StreamError, iter_frames

KEY = bytes(range(32))
#: Loopback stand-ins for the two ends of the cable (10.73.56.1 the Pi, .2 the Alta), the Thor on
#: the Alta's Wi-Fi side, and somebody else.
PI_END, ALTA_END, THOR, STRANGER = "127.0.73.1", "127.0.73.2", "127.0.73.64", "127.0.73.3"
BOUNDARY = "lawnberryframe"
STREAM_PATH = "/api/v2/camera/stereo/stream.mjpeg"
CAMERA_PATH = "/api/v2/camera/stream.mjpeg"
RESULT_PATH = "/api/v2/ai/thor/stereo"


def _part(frame_id: str, mono: int, jpeg: bytes) -> bytes:
    head = (
        f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
        f"X-Frame-Id: {frame_id}\r\nX-Frame-Mono-Ms: {mono}\r\n\r\n"
    ).encode()
    return head + jpeg + b"\r\n"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _serve(handler) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _upstream(parts: int = 2, *, delay: float = 0.0) -> tuple[ThreadingHTTPServer, dict]:
    """The Pi's stream: ``parts`` stamped parts, then the connection closes."""
    state: dict = {"queries": [], "parts": parts, "delay": delay, "refuse": 0}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            state["queries"].append(self.path)
            if self.path.split("?")[0] not in (STREAM_PATH, CAMERA_PATH):
                self.send_response(404)
                self.end_headers()
                return
            if state["refuse"]:
                body = b'{"detail": "camera offline"}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Connection", "close")
            self.end_headers()
            for index in range(state["parts"]):
                self.wfile.write(_part(f"stereo_{index:06d}", 1_000 + index, b"\xff\xd8\xff\xd9"))
                if state["delay"]:
                    self.wfile.flush()
                    time.sleep(state["delay"])
            self.close_connection = True

    return _serve(Handler), state


def _pi(answer: int = 202) -> tuple[ThreadingHTTPServer, dict]:
    """The Pi's result endpoint: records what it was sent, answers ``answer``."""
    seen: dict = {"posts": []}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            signature = self.headers.get("X-Link-Signature", "")
            seen["posts"].append(
                {
                    "path": self.path,
                    "body": body,
                    "signature": signature,
                    "valid": hmac.compare_digest(
                        signature, hmac.new(KEY, body, hashlib.sha256).hexdigest()
                    ),
                }
            )
            payload = b'{"ok": true}'
            self.send_response(answer)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return _serve(Handler), seen


def _config(tmp_path, upstream_port: int, pi_port: int, **overrides) -> RelayConfig:
    key_file = tmp_path / "link.env"
    key_file.write_text(f"LAWNBERRY_CONTROLLER_LINK_KEY={KEY.hex()}\n", encoding="utf-8")
    settings = {
        "upstream_url": (
            f"http://127.0.0.1:{upstream_port}{STREAM_PATH}?eye=both&fps=5&quality=45"
        ),
        "camera_url": f"http://127.0.0.1:{upstream_port}{CAMERA_PATH}",
        "listen_host": "127.0.0.1",
        "listen_port": _free_port(),
        "pi_result_url": f"http://127.0.0.1:{pi_port}{RESULT_PATH}",
        "source_address": "127.0.0.1",
        "thor_address": "127.0.0.1",
        "key_file": str(key_file),
        "max_bitrate_mbps": 100.0,
        "upstream_timeout_s": 5.0,
        "result_timeout_s": 3.0,
    }
    settings.update(overrides)
    return RelayConfig(**settings)


def _relay(config: RelayConfig) -> RelayHTTPServer:
    server = RelayHTTPServer(config, forward.load_key(config.key_file))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _post(port: int, body: bytes, *, signature: str | None = None) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    if signature is not None:
        headers["X-Link-Signature"] = signature
    try:
        connection.request("POST", "/detections", body=body, headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read() or b"{}")
    finally:
        connection.close()


# ------------------------------------------------------------------------- config


def test_the_defaults_are_the_documented_ones():
    config = RelayConfig()
    assert config.listen_port == 8090
    assert config.fallback_quality == 35
    # The Pi is reached over the cable, and the Alta speaks from its own end of it.
    assert config.upstream_url.startswith("http://10.73.56.1:8081/")
    assert config.pi_result_url == "http://10.73.56.1:8081/api/v2/ai/thor/stereo"
    assert config.source_address == "10.73.56.2"
    assert config.thor_address == "192.168.1.64"
    assert config.url_at_quality(35).endswith("quality=35")


def _cable_pi(service: ThorStereoService) -> tuple[ThreadingHTTPServer, list[str]]:
    """The Pi's end of the cable: the stream, and the result through the real ingest."""
    peers: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            peers.append(self.client_address[0])
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.end_headers()
            self.wfile.write(_part("stereo_000000", 1_000, b"\xff\xd8\xff\xd9"))

        def do_POST(self) -> None:
            peers.append(self.client_address[0])
            body = self.rfile.read(int(self.headers["Content-Length"]))
            status, answer = service.ingest(
                body, self.headers.get("X-Link-Signature", ""), self.client_address[0]
            )
            payload = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer((PI_END, 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, peers


def _from(source: str, port: int, path: str, body: bytes, headers: dict) -> tuple[int, dict]:
    connection = http.client.HTTPConnection(
        "127.0.0.1" if source == THOR else PI_END, port, timeout=5, source_address=(source, 0)
    )
    try:
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read() or b"{}")
    finally:
        connection.close()


def test_over_the_cable_both_directions_speak_from_the_altas_end(tmp_path):
    """The stream is pulled and the signed result posted from the Alta's cable address, and the
    Pi takes a result from that address only; the Thor's mount numbers arrive with it."""
    service = ThorStereoService(KEY, ALTA_END)
    pi, peers = _cable_pi(service)
    port = pi.server_address[1]
    relay = _relay(
        _config(
            tmp_path,
            port,
            port,
            upstream_url=f"http://{PI_END}:{port}{STREAM_PATH}?eye=both&fps=5&quality=45",
            pi_result_url=f"http://{PI_END}:{port}{RESULT_PATH}",
            source_address=ALTA_END,
            thor_address=THOR,
        )
    )
    mount = {
        "height_m": 1.5,
        "pitch_down_deg": 25.0,
        "yaw_deg": 0.0,
        "forward_offset_m": 0.25,
        "right_offset_m": 0.0,
        "front_edge_m": 2.1,
    }
    result = {
        "v": 1,
        "boot_id": 7,
        "seq": 1,
        "frame_id": "stereo_000000",
        "frame_mono_ms": time.monotonic_ns() // 1_000_000,
        "infer_ms": 40.0,
        "calibration_id": "abc",
        "depth_valid": True,
        "mount": mount,
        "depth_grid": {"w": 2, "h": 1, "mm": [1500, 1600]},
    }
    body = json.dumps(result, separators=(",", ":")).encode()
    try:
        url = f"http://127.0.0.1:{relay.server_address[1]}/stereo.mjpeg"
        with requests.get(url, timeout=5) as response:
            assert b"X-Frame-Id: stereo_000000" in response.content
        headers = {"Content-Type": "application/json"}
        assert _from(THOR, relay.server_address[1], "/detections", body, headers)[0] == 200
        assert peers == [ALTA_END, ALTA_END]
        assert service.latest().mount.model_dump() == mount

        signed = {"X-Link-Signature": forward.signature(KEY, body), **headers}
        status, answer = _from(STRANGER, port, RESULT_PATH, body, signed)
        assert status == 401 and ALTA_END in answer["error"]
    finally:
        relay.shutdown()
        pi.shutdown()


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"listen_port": 0}, "listen_port"),
        ({"fallback_quality": 4}, "fallback_quality"),
        ({"upstream_url": "https://192.168.1.197/stream"}, "upstream_url"),
        ({"pi_result_url": "not-a-url"}, "pi_result_url"),
    ],
)
def test_a_config_that_cannot_work_is_refused(overrides, needle):
    with pytest.raises(ConfigError, match=needle):
        RelayConfig(**overrides)


def test_a_missing_or_bad_key_is_refused(tmp_path):
    with pytest.raises(forward.LinkKeyError, match="cannot be read"):
        forward.load_key(tmp_path / "absent.env")
    short = tmp_path / "short.env"
    short.write_text("LAWNBERRY_CONTROLLER_LINK_KEY=00ff\n", encoding="utf-8")
    with pytest.raises(forward.LinkKeyError, match="not 32"):
        forward.load_key(short)
    not_hex = tmp_path / "hex.env"
    not_hex.write_text("LAWNBERRY_CONTROLLER_LINK_KEY=zz\n", encoding="utf-8")
    with pytest.raises(forward.LinkKeyError, match="not hex"):
        forward.load_key(not_hex)
    absent = tmp_path / "empty.env"
    absent.write_text("OTHER=1\n", encoding="utf-8")
    with pytest.raises(forward.LinkKeyError, match="no LAWNBERRY_CONTROLLER_LINK_KEY"):
        forward.load_key(absent)


def test_the_signature_is_hmac_sha256_of_the_exact_body():
    body = b'{"v":1}'
    assert forward.signature(KEY, body) == hmac.new(KEY, body, hashlib.sha256).hexdigest()


# ------------------------------------------------------------------------- stream


def test_the_stream_copies_the_parts_and_their_headers(tmp_path):
    upstream, state = _upstream(parts=2)
    pi, _ = _pi()
    relay = _relay(_config(tmp_path, upstream.server_address[1], pi.server_address[1]))
    try:
        url = f"http://127.0.0.1:{relay.server_address[1]}/stereo.mjpeg"
        with requests.get(url, stream=True, timeout=5) as response:
            assert response.status_code == 200
            assert "multipart/x-mixed-replace" in response.headers["Content-Type"]
            assert BOUNDARY in response.headers["Content-Type"]
            assert response.headers["Cache-Control"] == "no-store"
            body = response.content
        assert b"X-Frame-Id: stereo_000000" in body
        assert b"X-Frame-Mono-Ms: 1000" in body
        assert b"X-Frame-Id: stereo_000001" in body
        assert body.count(b"\xff\xd8\xff\xd9") == 2  # the JPEGs, byte for byte
        assert state["queries"][0].startswith(STREAM_PATH)
    finally:
        relay.shutdown()


def test_the_health_route_reports_the_budget_and_the_last_result(tmp_path):
    upstream, _ = _upstream(parts=1)
    pi, _ = _pi()
    relay = _relay(_config(tmp_path, upstream.server_address[1], pi.server_address[1]))
    port = relay.server_address[1]
    try:
        health = requests.get(f"http://127.0.0.1:{port}/health", timeout=5).json()
        assert health["ok"] is True
        assert health["upstream_connected"] is False  # nothing streaming yet
        assert health["bitrate_mbps"] == 0.0
        assert health["last_result_at"] is None
        assert _post(port, b'{"v":1}')[0] == 200
        health = requests.get(f"http://127.0.0.1:{port}/health", timeout=5).json()
        assert health["last_result_at"] is not None
    finally:
        relay.shutdown()


def test_an_unreachable_upstream_is_a_502(tmp_path):
    pi, _ = _pi()
    config = _config(tmp_path, _free_port(), pi.server_address[1])
    relay = _relay(config)
    try:
        response = requests.get(
            f"http://127.0.0.1:{relay.server_address[1]}/stereo.mjpeg", timeout=5
        )
        assert response.status_code == 502
        assert "not reachable" in response.json()["error"]
    finally:
        relay.shutdown()


def test_the_stream_downgrades_when_over_budget(tmp_path):
    upstream, state = _upstream(parts=60, delay=0.01)
    pi, _ = _pi()
    config = _config(
        tmp_path,
        upstream.server_address[1],
        pi.server_address[1],
        max_bitrate_mbps=0.000001,
        fallback_quality=35,
    )
    relay = _relay(config)
    try:
        url = f"http://127.0.0.1:{relay.server_address[1]}/stereo.mjpeg"
        with requests.get(url, stream=True, timeout=5) as response:
            assert response.status_code == 200
            deadline = time.monotonic() + 5
            for _ in response.iter_content(chunk_size=64):
                if len(state["queries"]) >= 2 or time.monotonic() > deadline:
                    break
        assert len(state["queries"]) >= 2, state["queries"]
        assert "quality=35" in state["queries"][-1]
        assert "quality=45" in state["queries"][0]
    finally:
        relay.shutdown()


def test_a_pi_without_a_picture_is_asked_every_two_seconds_not_in_a_loop(tmp_path, monkeypatch):
    upstream, state = _upstream(parts=2)
    pi, _ = _pi()
    config = _config(tmp_path, upstream.server_address[1], pi.server_address[1])
    relay = _relay(config)
    relay.state.downgraded = True  # from here on the relay reopens a stream that has ended
    pauses: list[float] = []

    def pause(seconds: float) -> None:
        pauses.append(seconds)
        if len(pauses) == 3:
            state["refuse"] = 0

    monkeypatch.setattr(proxy.time, "sleep", pause)
    try:
        url = f"http://127.0.0.1:{relay.server_address[1]}/stereo.mjpeg"
        with requests.get(url, stream=True, timeout=5) as response:
            state["refuse"] = 1
            body = b""
            for chunk in response.iter_content(chunk_size=64):
                body += chunk
                if len(pauses) >= 3 and body.count(b"stereo_000001") >= 2:
                    break
        assert pauses[:3] == [2.0, 2.0, 2.0]
        assert b"camera offline" not in body  # its error text never enters the picture stream
    finally:
        relay.shutdown()


def test_the_pi_cameras_stream_passes_beside_the_stereo_stream(tmp_path):
    upstream, state = _upstream(parts=2)
    pi, _ = _pi()
    relay = _relay(
        _config(
            tmp_path, upstream.server_address[1], pi.server_address[1], max_bitrate_mbps=0.000001
        )
    )
    url = f"http://127.0.0.1:{relay.server_address[1]}/stream.mjpeg"
    try:
        with requests.get(url, timeout=5) as response:
            assert response.status_code == 200
            assert BOUNDARY in response.headers["Content-Type"]
            assert response.content.count(b"\xff\xd8\xff\xd9") == 2
        assert state["queries"] == [CAMERA_PATH]
        # Watching the camera must not lower the quality of the Thor's stereo pictures.
        assert relay.state.downgraded is False and relay.state.bitrate_mbps() == 0.0
        state["refuse"] = 1
        with requests.get(url, timeout=5) as response:
            assert response.status_code == 502
            assert "503" in response.json()["error"]
        assert relay.state.health()["error"] is None
    finally:
        relay.shutdown()


def test_unknown_routes_are_404(tmp_path):
    upstream, _ = _upstream(parts=1)
    pi, _ = _pi()
    relay = _relay(_config(tmp_path, upstream.server_address[1], pi.server_address[1]))
    port = relay.server_address[1]
    try:
        assert requests.get(f"http://127.0.0.1:{port}/nope", timeout=5).status_code == 404
        assert _post(port, b"{}", signature="00")[0] in (200, 502)
        assert requests.post(f"http://127.0.0.1:{port}/nope", timeout=5).status_code == 404
    finally:
        relay.shutdown()


# ------------------------------------------------------------------------- result


def test_a_result_is_signed_and_forwarded(tmp_path):
    upstream, _ = _upstream(parts=1)
    pi, seen = _pi()
    relay = _relay(_config(tmp_path, upstream.server_address[1], pi.server_address[1]))
    try:
        body = b'{"v":1,"boot_id":7,"seq":1}'
        status, answer = _post(relay.server_address[1], body)
        assert (status, answer["ok"]) == (200, True)
        post = seen["posts"][0]
        assert post["path"] == RESULT_PATH
        assert post["body"] == body  # the exact bytes, so the tag matches at the Pi
        assert post["valid"] is True
    finally:
        relay.shutdown()


def test_a_result_from_another_host_is_refused(tmp_path):
    upstream, _ = _upstream(parts=1)
    pi, seen = _pi()
    config = _config(
        tmp_path,
        upstream.server_address[1],
        pi.server_address[1],
        thor_address="192.168.1.64",
    )
    relay = _relay(config)
    try:
        status, answer = _post(relay.server_address[1], b'{"v":1}')
        assert status == 403 and "192.168.1.64 only" in answer["error"]
        assert seen["posts"] == []
    finally:
        relay.shutdown()


def test_a_result_over_the_limit_is_refused(tmp_path):
    upstream, _ = _upstream(parts=1)
    pi, seen = _pi()
    relay = _relay(_config(tmp_path, upstream.server_address[1], pi.server_address[1]))
    try:
        status, answer = _post(relay.server_address[1], b"x" * (forward.MAX_BODY_BYTES + 1))
        assert status == 413 and "over the" in answer["error"]
        assert seen["posts"] == []
    finally:
        relay.shutdown()


def test_a_pi_refusal_is_a_502_with_the_pis_reason(tmp_path):
    upstream, _ = _upstream(parts=1)
    pi, seen = _pi(answer=409)
    relay = _relay(_config(tmp_path, upstream.server_address[1], pi.server_address[1]))
    try:
        status, answer = _post(relay.server_address[1], b'{"v":1}')
        assert status == 502 and answer["status"] == 409
        assert len(seen["posts"]) == 1
    finally:
        relay.shutdown()


def test_an_unreachable_pi_is_a_502(tmp_path):
    upstream, _ = _upstream(parts=1)
    config = _config(tmp_path, upstream.server_address[1], _free_port())
    relay = _relay(config)
    try:
        status, answer = _post(relay.server_address[1], b'{"v":1}')
        assert status == 502 and "could not be reached" in answer["error"]
    finally:
        relay.shutdown()


# ------------------------------------------------------------- the Thor's client


def test_the_thor_reads_the_pis_stamps():
    upstream, _ = _upstream(parts=2)
    url = f"http://127.0.0.1:{upstream.server_address[1]}{STREAM_PATH}"
    frames = list(iter_frames(url, timeout=5))
    assert len(frames) == 2
    assert frames[0] == ("stereo_000000", 1_000, b"\xff\xd8\xff\xd9")
    assert frames[1][:2] == ("stereo_000001", 1_001)


def test_a_part_without_the_pis_stamp_gets_none_of_this_hosts_clock():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            jpeg = b"\xff\xd8\xff\xd9"
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(
                f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}"
                "\r\n\r\n".encode()
                + jpeg
                + b"\r\n"
            )
            self.close_connection = True

    server = _serve(Handler)
    try:
        frame_id, mono, jpeg = next(
            iter_frames(f"http://127.0.0.1:{server.server_address[1]}{STREAM_PATH}")
        )
        assert frame_id == ""
        assert mono is None and jpeg == b"\xff\xd8\xff\xd9"
    finally:
        server.shutdown()


def test_a_non_mjpeg_answer_is_a_stream_error():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    server = _serve(Handler)
    try:
        with pytest.raises(StreamError, match="not an MJPEG stream"):
            next(iter_frames(f"http://127.0.0.1:{server.server_address[1]}{STREAM_PATH}"))
    finally:
        server.shutdown()
