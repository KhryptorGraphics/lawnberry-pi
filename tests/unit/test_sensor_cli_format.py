"""``sensor_commands test`` says what the running backend says, never an "ok" of its own."""

from fastapi.testclient import TestClient

from backend.src.cli import sensor_commands
from backend.src.main import app


def test_the_table_is_the_backends_own_sensor_health(capsys):
    said = TestClient(app).get("/api/v2/sensors/health").json()["components"]
    assert sensor_commands.main(["test"], client=TestClient(app)) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert rows == [[name, part["status"]] for name, part in said.items()]
    assert "tof_left" in said


def test_without_a_backend_no_sensor_is_called_ok(capsys):
    assert sensor_commands.main(["test", "--base-url", "http://127.0.0.1:1"]) == 1
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.startswith("UNKNOWN")
