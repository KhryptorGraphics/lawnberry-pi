"""The Thor's dataset receiver: the Pi's upload protocol, over a real socket.

The wire contract is asserted against the uploader's own headers
(``backend/src/services/thor_uploader.py``): chunk PUTs carrying ``X-Session-ID``/``X-Task-ID``/
``X-SHA256``/``X-Total-Chunks``/``X-Chunk-Index``, then a finalize. The hash is of the
*uncompressed* recording - the uploader hashes before it compresses - so a compressed upload is
joined, decompressed and only then verified.
"""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path

import pytest

from backend.src.services.thor_uploader import ThorUploaderConfig, ThorUploaderService
from thor.dataset_receiver.config import ConfigError, ReceiverConfig
from thor.dataset_receiver.server import build_server

SESSION = "session_2026-12-10T09-00-00"
TASK = "task_abc123"


@pytest.fixture
def server(tmp_path: Path):
    config = ReceiverConfig(
        listen_host="127.0.0.1", listen_port=0, dest_dir=str(tmp_path / "incoming")
    )
    httpd = build_server(config)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield base, tmp_path / "incoming"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _headers(
    digest: str,
    total: int,
    *,
    session: str = SESSION,
    task: str = TASK,
    compressed: bool = False,
    key: str | None = None,
) -> dict[str, str]:
    headers = {
        "X-Session-ID": session,
        "X-Task-ID": task,
        "X-SHA256": digest,
        "X-Total-Chunks": str(total),
        "X-Compressed": "True" if compressed else "False",
    }
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _put(base: str, index: int, data: bytes, headers: dict[str, str]) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{base}/api/upload/chunk",
        data=data,
        method="PUT",
        headers={**headers, "X-Chunk-Index": str(index)},
    )
    return _send(request)


def _finalize(base: str, headers: dict[str, str]) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{base}/api/upload/finalize",
        data=json.dumps({"session_id": SESSION, "task_id": TASK}).encode(),
        method="POST",
        headers={**headers, "Content-Type": "application/json"},
    )
    return _send(request)


def _send(request: urllib.request.Request) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _upload(
    base: str, payload: bytes, chunks: int = 3, *, compressed: bool = False, key: str | None = None
) -> tuple[int, dict]:
    body = payload
    digest = hashlib.sha256(payload).hexdigest()
    headers = _headers(digest, chunks, compressed=compressed, key=key)
    size = max(1, len(body) // chunks)
    parts = [body[i * size : (i + 1) * size] for i in range(chunks - 1)] + [
        body[(chunks - 1) * size :]
    ]
    for index, part in enumerate(parts):
        status, answer = _put(base, index, part, headers)
        assert status == HTTPStatus.OK, answer
    return _finalize(base, headers)


def test_a_session_arrives_as_one_msgpack(server):
    base, dest = server
    payload = b"msgpack-record" * 500
    status, answer = _upload(base, payload)
    assert status == HTTPStatus.OK and answer["ok"] is True
    assert answer["bytes"] == len(payload)
    stored = dest / f"{SESSION}.msgpack"
    assert stored.read_bytes() == payload
    # The parts are gone: one session is one file.
    assert not (dest / SESSION).exists()


@pytest.mark.parametrize(
    ("site_line", "folder"), [("MOWER_NAME=back-yard\n", "back-yard"), ("", "")]
)
async def test_the_pis_uploader_files_a_session_under_its_mower(
    server, tmp_path, monkeypatch, site_line, folder
):
    base, dest = server
    (tmp_path / "site.env").write_text(site_line)
    monkeypatch.setenv("LAWNBERRY_SITE_FILE", str(tmp_path / "site.env"))
    monkeypatch.chdir(tmp_path)  # the uploader keeps its compressed copies under ./data
    recording = tmp_path / "recording.msgpack"
    recording.write_bytes(b"recorded-frames" * 500)
    uploader = ThorUploaderService(
        ThorUploaderConfig(
            thor_base_url=base, queue_persistence_path=tmp_path / "queue.json", max_retries=1
        )
    )
    await uploader.initialize()
    task = uploader._queue[await uploader.queue_upload(str(recording), SESSION)]
    uploader._processing = True  # what start_processing() sets; no queue loop here
    try:
        assert await uploader._upload_file(task), task.last_error
    finally:
        await uploader.shutdown()

    assert (dest / folder / f"{SESSION}.msgpack").read_bytes() == b"recorded-frames" * 500
    _put(base, 0, b"data", _headers("0" * 64, 2, session="session_next"))
    health = _send(urllib.request.Request(f"{base}/health"))[1]
    assert health["sessions"] == 1, "only the session still coming in, not the mower's folder"


@pytest.mark.parametrize("bad", ["../x", "a/b", "a.b", "", "Back"])
def test_a_mower_name_that_is_no_plain_folder_name_is_refused(server, bad):
    base, dest = server
    headers = {**_headers("0" * 64, 1), "X-Mower-Name": bad}
    status, answer = _put(base, 0, b"data", headers)
    assert status == HTTPStatus.BAD_REQUEST, bad
    assert "X-Mower-Name" in answer["detail"]
    assert not dest.exists() or not any(dest.iterdir())


def test_a_retried_chunk_is_accepted_and_a_changed_one_conflicts(server):
    base, _ = server
    payload = b"x" * 300
    digest = hashlib.sha256(payload).hexdigest()
    headers = _headers(digest, 2)
    assert _put(base, 0, payload[:150], headers)[0] == HTTPStatus.OK
    assert _put(base, 0, payload[:150], headers)[0] == HTTPStatus.OK  # the Pi's resume
    status, answer = _put(base, 0, b"different", headers)
    assert status == HTTPStatus.CONFLICT and "different bytes" in answer["detail"]


def test_a_missing_chunk_is_refused_at_finalize(server):
    base, dest = server
    payload = b"y" * 300
    headers = _headers(hashlib.sha256(payload).hexdigest(), 3)
    assert _put(base, 0, payload[:100], headers)[0] == HTTPStatus.OK
    status, answer = _finalize(base, headers)
    assert status == HTTPStatus.CONFLICT
    assert "2 of 3 parts are missing" in answer["detail"]
    assert not (dest / f"{SESSION}.msgpack").exists()


def test_a_hash_mismatch_keeps_the_parts(server):
    base, dest = server
    payload = b"z" * 300
    headers = _headers("0" * 64, 2)
    assert _put(base, 0, payload[:150], headers)[0] == HTTPStatus.OK
    assert _put(base, 1, payload[150:], headers)[0] == HTTPStatus.OK
    status, answer = _finalize(base, headers)
    assert status == HTTPStatus.UNPROCESSABLE_ENTITY
    assert "sha256 mismatch" in answer["detail"]
    # The parts stay: a mismatch is a transport fault the Pi can retry against.
    assert (dest / SESSION / TASK / "0.part").exists()
    assert not (dest / f"{SESSION}.msgpack").exists()


def test_an_id_that_could_leave_the_destination_is_refused(server):
    base, dest = server
    for bad in ("../../etc", "a/b", "", ".hidden"):
        headers = _headers("0" * 64, 1, session=bad)
        status, answer = _put(base, 0, b"data", headers)
        assert status == HTTPStatus.BAD_REQUEST, bad
        assert "X-Session-ID" in answer["detail"]
    assert not dest.exists() or not any(dest.iterdir())


def test_a_missing_or_unusable_header_is_a_400(server):
    base, _ = server
    good = _headers("0" * 64, 1)
    for name in ("X-Session-ID", "X-Task-ID", "X-SHA256", "X-Total-Chunks"):
        headers = {k: v for k, v in good.items() if k != name}
        assert _put(base, 0, b"data", headers)[0] == HTTPStatus.BAD_REQUEST, name
    status, answer = _put(base, 5, b"data", _headers("0" * 64, 2))
    assert status == HTTPStatus.BAD_REQUEST and "outside" in answer["detail"]


def test_an_index_beyond_the_total_is_refused(server):
    base, _ = server
    status, answer = _put(base, 2, b"data", _headers("0" * 64, 2))
    assert status == HTTPStatus.BAD_REQUEST
    assert "X-Chunk-Index 2" in answer["detail"]


def test_the_api_key_is_required_when_configured(tmp_path):
    config = ReceiverConfig(
        listen_host="127.0.0.1", listen_port=0, dest_dir=str(tmp_path / "in"), api_key="s3cret"
    )
    httpd = build_server(config)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        payload = b"k" * 100
        digest = hashlib.sha256(payload).hexdigest()
        status, _ = _put(base, 0, payload, _headers(digest, 1))
        assert status == HTTPStatus.FORBIDDEN
        # The uploader's own form is `Authorization: Bearer`.
        status, answer = _upload(base, payload, chunks=1, key="s3cret")
        assert status == HTTPStatus.OK and answer["ok"] is True
        # `X-Api-Key` carries the same secret.
        headers = {**_headers(digest, 1), "X-Api-Key": "s3cret"}
        assert _put(base, 0, payload, headers)[0] == HTTPStatus.OK
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_a_compressed_upload_is_verified_after_decompression(server):
    """The uploader hashes the recording, then sends lz4 chunks: verify the plain bytes.

    The digest is of the *uncompressed* recording (``queue_upload`` hashes before
    ``_compress_file``), so a receiver that hashed the parts would reject every compressed
    session. This is the test that pins the order: join, decompress, then verify.
    """
    lz4_frame = pytest.importorskip("lz4.frame")
    base, dest = server
    payload = b"msgpack-record" * 400
    compressed = lz4_frame.compress(payload)
    headers = _headers(hashlib.sha256(payload).hexdigest(), 2, compressed=True)
    half = len(compressed) // 2
    assert _put(base, 0, compressed[:half], headers)[0] == HTTPStatus.OK
    assert _put(base, 1, compressed[half:], headers)[0] == HTTPStatus.OK
    status, answer = _finalize(base, headers)
    assert status == HTTPStatus.OK, answer
    assert answer["bytes"] == len(payload)
    assert (dest / f"{SESSION}.msgpack").read_bytes() == payload


def test_health_reports_the_destination(server):
    base, dest = server
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "old-session").mkdir()
    with urllib.request.urlopen(f"{base}/health", timeout=10) as response:
        body = json.loads(response.read())
    assert body["ok"] is True
    assert body["sessions"] == 1
    assert body["free_bytes"] > 0


def test_an_unknown_route_is_a_404(server):
    base, _ = server
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(f"{base}/nope", timeout=10)
    assert caught.value.code == HTTPStatus.NOT_FOUND


def test_a_config_file_is_validated(tmp_path: Path):
    good = tmp_path / "config.yaml"
    good.write_text("listen_port: 16000\ndest_dir: /tmp/x\nmax_bytes: 1024\n", encoding="utf-8")
    config = ReceiverConfig.load(good)
    assert (config.listen_port, config.dest_dir, config.max_bytes) == (16000, "/tmp/x", 1024)

    for body, message in (
        ("listen_port: 70000\n", "not a port"),
        ("max_bytes: -1\n", "must be positive"),
        ("listen_port: not-a-number\n", "must be an integer"),
        ("dest_dir: ''\n", "must not be empty"),
    ):
        bad = tmp_path / "bad.yaml"
        bad.write_text(body, encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            ReceiverConfig.load(bad)


def test_a_missing_config_file_is_the_defaults(tmp_path: Path):
    config = ReceiverConfig.load(tmp_path / "absent.yaml")
    assert config.listen_port == 15454
    assert config.api_key is None
