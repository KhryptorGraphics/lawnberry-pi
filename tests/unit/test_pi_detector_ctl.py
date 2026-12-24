"""``scripts/pi_detector_ctl.py``: its exit code is what a script swapping the detector goes by."""

from __future__ import annotations

import pytest

from scripts import pi_detector_ctl as ctl


@pytest.mark.parametrize(
    ("command", "state", "code"),
    [
        ("reload", "active", 0),
        ("reload", "failed", 1),  # the camera service itself answers "success" here
        ("release", "released", 0),
        ("status", "failed", 0),  # asking worked; the answer is in the output
    ],
)
def test_a_reload_that_leaves_no_detector_is_a_failure(monkeypatch, capsys, command, state, code):
    async def request(socket_path, name):
        return {"status": "success", "data": {"state": state, "error": "the reason"}}

    monkeypatch.setattr(ctl, "request", request)

    assert ctl.main([command]) == code
    assert "the reason" in capsys.readouterr().out


def test_a_refused_command_is_a_failure(monkeypatch):
    async def request(socket_path, name):
        return {"status": "error", "error": "no"}

    monkeypatch.setattr(ctl, "request", request)

    assert ctl.main(["reload"]) == ctl.main(["status"]) == 1
