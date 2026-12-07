"""The shipped ``config/tractor.yaml`` passes the strict validation and reaches the service.

Re-parametrised from the finish side for this line: the relay pins are unassigned (``gpio:
null``, an open owner decision) and the ultrasonic checks are gone (D4).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from backend.src.services.tractor_config import validate_tractor_config
from backend.src.services.tractor_service import TractorControlService

SHIPPED = yaml.safe_load(Path("config/tractor.yaml").read_text())


def test_the_shipped_file_passes_the_strict_validation():
    settings = validate_tractor_config(SHIPPED)
    assert settings.enabled is False and isinstance(SHIPPED["enabled"], bool)


def test_the_shipped_relay_pins_are_r23s():
    # R23: the PTO lead on GPIO 26, the engine kill on GPIO 20; no starter at all (R4/R19).
    assert "starter" not in SHIPPED["relays"]
    assert SHIPPED["relays"]["blade_pto"]["gpio"] == 26
    assert SHIPPED["relays"]["engine_kill"]["gpio"] == 20


def test_the_pca9685_address_is_not_the_ina3221s():
    assert SHIPPED["pca9685"]["address"] == 0x41 != 0x40


def test_the_service_loads_the_real_file_disabled(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "1")
    service = TractorControlService()
    assert service.enabled is False and service.misconfigured is None
    assert not hasattr(service, "starter")
    assert service.blade_pto.gpio == 26 and service.engine_kill.gpio == 20


@pytest.mark.asyncio
async def test_the_service_pca9685_config_matches_the_file():
    cfg = SHIPPED["pca9685"]
    health = await TractorControlService()._pca9685.health_check()
    assert health["address"] == hex(cfg["address"]) == "0x41"
    assert health["bus"] == cfg["bus"]
    assert health["frequency_hz"] == float(cfg["frequency_hz"])


def test_the_service_deadman_config_matches_the_file():
    deadman = SHIPPED["command_deadman"]
    service = TractorControlService()
    assert service.default_hold_s == deadman["default_hold_ms"] / 1000.0 == 0.5
    assert service.max_hold_s == deadman["max_hold_ms"] / 1000.0 == 2.0
