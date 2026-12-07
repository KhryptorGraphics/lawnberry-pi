"""The real app's lifespan arms the operator attestation gate (R17), and fails closed if it cannot.

With the shipped ``config/limits.yaml`` (``attestation_clear_distance_m: null``) the gate comes up
active and unmet, saying "attestation distance not set". If arming raised, the lifespan's tractor
block would fail closed (``fail_tractor_closed``: E-stop latched, the actuation self-check
required), so the platform refuses blade-on and authorise rather than running ungated.
"""

from __future__ import annotations

import httpx

from backend.src import main as main_module
from backend.src.main import app
from backend.src.models.tractor_control import EngineState
from backend.src.safety.estop_handler import estop_active
from backend.src.services import tractor_service as tractor_module
from backend.src.services.tractor_attestation import DISTANCE_NOT_SET
from backend.src.services.tractor_service import TractorControlService


def _gates(svc: TractorControlService) -> dict:
    return {i.id: i for i in svc.get_state().interlocks}


async def test_the_lifespan_arms_the_gate_with_the_shipped_null_distance(monkeypatch):
    svc = TractorControlService(config={})  # as shipped: config/tractor.yaml enabled: false
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    assert _gates(svc)["attested"].state == "inactive"
    async with main_module.lifespan(app):
        gate = _gates(svc)["attested"]
        assert svc.attestation_armed and svc.attestation_distance_m is None
        assert gate.state == "unmet" and gate.blocks == ["blade_on"]
        assert gate.detail.startswith(DISTANCE_NOT_SET)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            served = (await http.get("/api/v2/tractor/attest")).json()
        assert served["armed"] is True and served["attested"] is False
        assert served["sentence"] is None and served["required_distance_m"] is None


async def test_a_failure_to_arm_it_leaves_the_platform_refusing_never_ungated(monkeypatch):
    svc = TractorControlService(config={"enabled": True})
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)

    def fail(_distance):
        raise RuntimeError("arming failed")

    monkeypatch.setattr(svc, "arm_attestation", fail)
    async with main_module.lifespan(app):
        assert estop_active(), "the lifespan's tractor block failed closed"
        svc.state.engine = EngineState.RUNNING
        assert (await svc.engage_blade(True))["status"] == "rejected"
        assert svc.authorize()["status"] == "rejected"
        assert _gates(svc)["actuation_verified"].state == "unmet"
        assert svc.state.blade_engaged is False
