"""The RTK diagnostics must not say "no corrections" when a separate service feeds them."""

import asyncio

from backend.src.api.routers import sensors


def test_unit_state_is_unknown_when_systemctl_cannot_be_run(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("no systemctl")

    monkeypatch.setattr(sensors.subprocess, "run", boom)
    assert sensors._unit_state("rtk-corrections.service") == "unknown"


def test_external_state_reports_the_unit_off_sim(monkeypatch):
    monkeypatch.setattr(sensors, "is_simulation_mode", lambda: False)
    monkeypatch.setattr(sensors, "_unit_state", lambda unit: "active")
    monkeypatch.setenv("RTK_CORRECTIONS_UNIT", "my-rtk.service")
    assert asyncio.run(sensors.external_corrections_state()) == {
        "unit": "my-rtk.service",
        "state": "active",
    }


def test_external_state_is_unknown_in_sim(monkeypatch):
    monkeypatch.setattr(sensors, "is_simulation_mode", lambda: True)
    assert asyncio.run(sensors.external_corrections_state())["state"] == "unknown"
