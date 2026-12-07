"""Owner ruling R17 (decision brief D-05): the operator attests the area clear first. SIM only.

Blade-on and every autonomous start (a mission start or resume, the AI drive loop, a caller leg)
need one attestation of the owner's sentence with the clear distance N from
``config/limits.yaml`` ``attestation_clear_distance_m``. While N is null none can be given and the
``attested`` gate stays unmet. One attestation is one use: the blade while it stays engaged, a run
until it ends. It is void after an E-stop, a revoke, or 60 s unused. Every attestation given or
refused, and every use, is an audit row. The lifespan arming is in
``tests/integration/test_attestation_lifespan.py``.
"""

from __future__ import annotations

import logging

import httpx
import pytest
from _tractor_fakes import mowing_tractor
from fastapi import FastAPI

from backend.src.api.routers import tractor as tractor_router
from backend.src.core.persistence import persistence
from backend.src.models.mission import MissionReason, MissionWaypoint
from backend.src.safety.estop_handler import latch_estop, unlatch_estop
from backend.src.services import tractor_service as tractor_module
from backend.src.services.mission_service import MissionRefused
from backend.src.services.tractor_attestation import (
    ATTESTATION_REQUIRED,
    DISTANCE_NOT_SET,
    AttestationRefused,
    attestation_sentence,
)

N = 5.0
INSIDE = MissionWaypoint(lat=40.001, lon=-75.0, blade_on=True)
NEAR = MissionWaypoint(lat=40.0002, lon=-75.0, speed=50)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _armed(distance: float | None = N):
    svc, _ = mowing_tractor()
    clock = Clock()
    svc._clock = clock
    svc.arm_attestation(distance)
    return svc, clock


def _gate(svc):
    return {i.id: i for i in svc.get_state().interlocks}["attested"]


def _attest(svc, distance: float = N):
    return svc.attest(attestation_sentence(distance), distance, client="127.0.0.1", user=None)


@pytest.fixture
def audit(monkeypatch) -> list[dict]:
    rows: list[dict] = []

    def record(action, client_id=None, resource=None, details=None):
        rows.append({"action": action, "client_id": client_id, "details": details})

    monkeypatch.setattr(persistence, "add_audit_log", record)
    return rows


# ------------------------------- the gate -------------------------------


async def test_an_armed_gate_is_unmet_without_an_attestation_and_refuses_blade_on():
    svc, _ = _armed()
    gate = _gate(svc)
    assert gate.state == "unmet" and gate.blocks == ["blade_on"]
    assert gate.detail.startswith(ATTESTATION_REQUIRED) and "5 m" in gate.detail
    reply = await svc.engage_blade(True)
    assert reply == {"status": "rejected", "reason": ATTESTATION_REQUIRED}
    assert svc.state.blade_engaged is False and svc.blade_pto.state is False
    assert svc.get_state().attested is False


async def test_with_no_distance_set_nothing_can_be_attested_and_the_gate_stays_unmet():
    svc, _ = _armed(None)
    assert _gate(svc).state == "unmet" and _gate(svc).detail.startswith(DISTANCE_NOT_SET)
    with pytest.raises(AttestationRefused, match=DISTANCE_NOT_SET):
        svc.attest("anything", 5.0, client=None, user=None)
    reply = await svc.engage_blade(True)
    assert reply["reason"] == f"{ATTESTATION_REQUIRED} ({DISTANCE_NOT_SET})"
    assert svc.attestation_blocker() == f"{ATTESTATION_REQUIRED} ({DISTANCE_NOT_SET})"


async def test_an_attestation_is_good_for_one_blade_engagement():
    svc, _ = _armed()
    _attest(svc)
    state = svc.get_state()
    assert _gate(svc).state == "met" and state.attested is True
    assert state.attestation_distance_m == N and state.attestation_expires_in_s == 60.0
    assert (await svc.engage_blade(True))["status"] == "ok"
    assert svc.get_state().attestation_in_use_by == "blade"
    assert (await svc.engage_blade(True))["status"] == "ok", "the engaged blade is still covered"
    await svc.engage_blade(False)
    assert _gate(svc).state == "unmet" and "has ended" in _gate(svc).detail
    assert (await svc.engage_blade(True))["reason"] == ATTESTATION_REQUIRED


def test_only_the_current_sentence_and_its_own_distance_are_accepted():
    svc, _ = _armed()
    with pytest.raises(AttestationRefused, match="not the current wording"):
        svc.attest(attestation_sentence(N).replace("nobody", "no one"), N, client=None, user=None)
    with pytest.raises(AttestationRefused, match="not the clear distance"):
        svc.attest(attestation_sentence(N), 4.0, client=None, user=None)
    assert _gate(svc).state == "unmet"


def test_the_sentence_is_the_owners_wording_with_n_filled_in():
    assert attestation_sentence(None) is None
    assert attestation_sentence(2.5) == (
        "I confirm nobody is on the seat, and nobody is within 2.5 m of the mower or in line "
        "with the deck discharge. I can see the mower and reach the E-STOP control."
    )


# ------------------------------- voiding -------------------------------


async def test_an_emergency_stop_voids_it_given_or_in_use():
    svc, _ = _armed()
    _attest(svc)
    await svc.emergency_stop("operator")
    assert _gate(svc).state == "unmet" and "emergency stop" in _gate(svc).detail
    unlatch_estop()
    assert _gate(svc).state == "unmet", "a clear does not bring it back"

    svc.authorize()
    _attest(svc)
    assert (await svc.engage_blade(True))["status"] == "ok"
    latch_estop("operator")  # the latch alone, before any tractor stop has run
    assert _gate(svc).state == "unmet"
    with pytest.raises(AttestationRefused, match="emergency stop active"):
        _attest(svc)


async def test_a_revoke_voids_it():
    svc, _ = _armed()
    _attest(svc)
    svc.revoke()
    assert _gate(svc).state == "unmet" and "revoked" in _gate(svc).detail
    svc.authorize()
    assert _gate(svc).state == "unmet"


def test_sixty_seconds_unused_voids_it():
    svc, clock = _armed()
    _attest(svc)
    clock.t += 59.9
    assert _gate(svc).state == "met" and svc.attestation_blocker() is None
    clock.t += 0.2
    assert _gate(svc).state == "unmet" and "unused for 60 s" in _gate(svc).detail
    assert svc.attestation_blocker() == ATTESTATION_REQUIRED


def test_unarmed_the_gate_is_inactive_and_gates_nothing():
    svc, _ = mowing_tractor()
    gate = _gate(svc)
    assert gate.state == "inactive" and gate.blocks == [] and "not armed" in gate.detail
    assert svc.attestation_blocker() is None


# ------------------------------- the routes and the audit -------------------------------


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(tractor_router.router, prefix="/api/v2")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_the_routes_serve_the_sentence_and_audit_every_attestation(monkeypatch, audit):
    svc, _ = _armed()
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    async with _client() as http:
        served = (await http.get("/api/v2/tractor/attest")).json()
        assert served["sentence"] == attestation_sentence(N)
        assert served["required_distance_m"] == N and served["cannot_attest"] is None
        wrong = await http.post(
            "/api/v2/tractor/attest", json={"sentence": served["sentence"], "distance_m": 3}
        )
        assert wrong.status_code == 409 and "not the clear distance" in wrong.json()["detail"]
        good = await http.post(
            "/api/v2/tractor/attest", json={"sentence": served["sentence"], "distance_m": N}
        )
        assert good.status_code == 200 and good.json()["status"] == "attested"
        assert (await http.get("/api/v2/tractor/state")).json()["attested"] is True
    refused, accepted = (r for r in audit if r["action"] == "tractor.attest")
    assert refused["details"]["outcome"] == "refused" and refused["client_id"] == "127.0.0.1"
    assert "not the clear distance" in refused["details"]["reason"]
    assert accepted["details"]["outcome"] == "accepted" and accepted["details"]["distance_m"] == N
    assert accepted["details"]["wording_version"] == 1

    assert (await svc.engage_blade(True))["status"] == "ok"
    used = [r for r in audit if r["action"] == "tractor.attestation_used"]
    assert len(used) == 1 and used[0]["details"]["used_for"] == "blade"
    assert used[0]["details"]["attestation_id"] == accepted["details"]["attestation_id"]


async def test_with_no_distance_the_route_refuses_and_audits_the_refusal(monkeypatch, audit):
    svc, _ = _armed(None)
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)
    async with _client() as http:
        served = (await http.get("/api/v2/tractor/attest")).json()
        assert served["sentence"] is None and served["cannot_attest"].startswith(DISTANCE_NOT_SET)
        reply = await http.post("/api/v2/tractor/attest", json={"sentence": "x", "distance_m": 5})
    assert reply.status_code == 409 and reply.json()["detail"].startswith(DISTANCE_NOT_SET)
    assert [r["details"]["outcome"] for r in audit if r["action"] == "tractor.attest"] == [
        "refused"
    ]


async def test_an_attestation_whose_audit_row_cannot_be_written_is_not_accepted(monkeypatch):
    svc, _ = _armed()
    monkeypatch.setattr(tractor_module, "_tractor_service", svc)

    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(persistence, "add_audit_log", broken)
    async with _client() as http:
        reply = await http.post(
            "/api/v2/tractor/attest", json={"sentence": attestation_sentence(N), "distance_m": N}
        )
    assert reply.status_code == 503 and _gate(svc).state == "unmet"


# ------------------------------- the autonomous starts -------------------------------


async def test_a_mission_start_is_refused_without_it_and_its_run_holds_it(drive_rig, audit):
    rig = drive_rig
    rig.tractor.arm_attestation(N)
    mission = await rig.missions.create_mission("m", [INSIDE])
    with pytest.raises(MissionRefused) as info:
        await rig.missions.start_mission(mission.id)
    assert info.value.reason == MissionReason.ATTESTATION_REQUIRED
    assert ATTESTATION_REQUIRED in str(info.value)
    assert rig.missions.mission_statuses[mission.id].status == "idle"

    _attest(rig.tractor)
    await rig.missions.start_mission(mission.id)
    await rig.driving()  # the run engages the blade under the attestation it took
    assert rig.tractor.get_state().attestation_in_use_by == "mission"
    used = [r for r in audit if r["action"] == "tractor.attestation_used"]
    assert [(r["details"]["used_for"], r["details"]["mission_id"]) for r in used] == [
        ("mission", mission.id)
    ]
    await rig.missions.pause_mission(mission.id)
    assert _gate(rig.tractor).state == "unmet", "spent once the run's task has ended"
    with pytest.raises(MissionRefused) as again:
        await rig.missions.resume_mission(mission.id)
    assert again.value.reason == MissionReason.ATTESTATION_REQUIRED


async def test_an_ai_start_is_refused_without_it(drive_rig, caplog):
    rig = drive_rig
    rig.tractor.arm_attestation(N)
    with caplog.at_level(logging.ERROR):
        assert await rig.nav.start_ai_navigation() is False
    assert ATTESTATION_REQUIRED in caplog.text
    _attest(rig.tractor)
    assert await rig.nav.start_ai_navigation() is True
    assert rig.tractor.get_state().attestation_in_use_by == "ai"
    await rig.nav.stop_ai_navigation()
    assert _gate(rig.tractor).state == "unmet"


async def test_a_caller_leg_is_refused_without_it_and_one_covers_a_run_of_legs(drive_rig):
    rig = drive_rig
    rig.tractor.arm_attestation(N)
    assert await rig.nav.drive_caller_leg(NEAR, lambda: False) == ATTESTATION_REQUIRED

    _attest(rig.tractor)
    running = [True]
    assert await rig.nav.drive_caller_leg(NEAR, lambda: False, run_alive=lambda: running[0]) is None
    assert rig.tractor.get_state().attestation_in_use_by == "caller_leg"
    assert await rig.nav.drive_caller_leg(NEAR, lambda: False, run_alive=lambda: running[0]) is None
    running[0] = False  # the caller's run has stood down
    assert await rig.nav.drive_caller_leg(NEAR, lambda: False) == ATTESTATION_REQUIRED
