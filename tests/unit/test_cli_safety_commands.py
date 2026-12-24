"""The safety commands act on the running backend, never on an app of their own.

They used to load the app into their own process: ``stop`` then printed "motors_stopped: True" for
a second backend that drives nothing, while the running one never heard of it.
"""

import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.src.cli import safety_commands
from backend.src.core.globals import _safety_state
from backend.src.main import app


@pytest.fixture
def backend():
    """A backend in a thread of its own: ``answer`` is what it says, ``heard`` what it was asked."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            length = int(self.headers.get("Content-Length") or 0)
            server.heard.append((self.command, self.path, self.rfile.read(length)))
            status, body = server.answer
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _reply

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.heard, server.answer = [], (200, b"{}")
    server.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    thread.join()
    server.server_close()


def test_stop_is_sent_to_the_backend_it_names(backend, monkeypatch, capsys):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # must not stand in between
    assert safety_commands.main(["stop", "--base-url", backend.url]) == 0
    assert backend.heard == [("POST", "/api/v2/control/emergency-stop", b"")]
    assert "Stopped" in capsys.readouterr().out
    assert not _safety_state["emergency_stop_active"]  # and to nobody else


def test_a_stop_the_backend_does_not_confirm_is_not_called_one(backend, capsys):
    backend.answer = (500, b'{"detail":"left lever not confirmed"}')
    assert safety_commands.main(["stop", "--base-url", backend.url]) == 1
    said = capsys.readouterr()
    assert "Stopped" not in said.out
    assert "STOP NOT CONFIRMED" in said.err and "left lever not confirmed" in said.err
    assert "backend.src.cli.safe_outputs" in said.err  # what to do now


@pytest.mark.parametrize(
    ("command", "says"),
    [
        (["stop"], "NOT STOPPED"),
        (["status"], "UNKNOWN"),
        (["clear-estop", "--force"], "NOT CLEARED"),
    ],
)
def test_without_a_backend_nothing_is_reported_as_done(command, says, capsys):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))  # bound but not listening: every connection is refused
        url = f"http://127.0.0.1:{free.getsockname()[1]}"
        assert safety_commands.main([*command, "--base-url", url]) == 1
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith(says) and url in said.err
    assert ("backend.src.cli.safe_outputs" in said.err) == (command == ["stop"])


def test_stop_status_and_clear_on_the_real_routes(capsys):
    def run(*command: str) -> str:
        assert safety_commands.main(list(command), client=TestClient(app)) == 0
        return capsys.readouterr().out

    assert "E-stop: not latched" in run("status")
    run("stop")
    assert _safety_state["emergency_stop_active"] is True
    assert "E-stop: LATCHED" in run("status")

    with pytest.raises(SystemExit) as refused:  # no --force
        safety_commands.main(["clear-estop"], client=TestClient(app))
    assert refused.value.code == 2
    assert _safety_state["emergency_stop_active"] is True

    assert "E-stop cleared" in run("clear-estop", "--force")
    assert _safety_state["emergency_stop_active"] is False
