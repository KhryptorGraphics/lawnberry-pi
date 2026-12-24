"""The per-leg caller gate on the trunk's leg driver, the seam the Thor plan follower drives.

``go_to_waypoint(should_continue=...)``: a leg that belongs to no mission. The gate is polled at
the top of every control tick (before anything is commanded, even while the leg holds for a
fix); the first False soft-stops the platform and returns without arriving; such a leg never
touches the mission-service singleton and never moves the path's waypoint index.

``drive_caller_leg``: the only way the follower uses it. Every gate a mission leg has stays on:
refused while a mission or the AI loop drives, without authorisation or a running engine,
without a usable saved boundary, or when the straight leg leaves it; while it runs it is an
autonomous run (obstacle monitor, blade permit) with the saved boundary as its per-tick fence.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.src.models import Position
from backend.src.models.mission import MissionWaypoint
from backend.src.services.navigation_service import NavigationService

HERE = Position(latitude=40.0, longitude=-83.0)
TARGET = Position(latitude=40.0005, longitude=-83.0005)
# A saved yard around both points, and one that HERE is inside but TARGET is not.
YARD = [(39.999, -83.001), (39.999, -82.999), (40.001, -82.999), (40.001, -83.001)]
SMALL = [(39.9998, -83.0002), (39.9998, -82.9998), (40.0002, -82.9998), (40.0002, -83.0002)]


class _State:
    engine_running = True
    engine_voltage_v = None
    authorized = True
    moving = False
    blade_engaged = False
    left_lever = right_lever = 0.0


class _Tractor:
    enabled = True

    def __init__(self) -> None:
        self.state = _State()
        self.applied: list = []
        self.sources: list[str] = []
        self.levers_calls: list[tuple[float, float]] = []
        self.emergency_stops = 0
        self.on_apply = None

    async def apply(self, cmd, source="operator"):
        self.applied.append(cmd)
        self.sources.append(source)
        if self.on_apply is not None:
            self.on_apply()
        return {"status": "applied"}

    async def set_levers(self, left, right, **_kw):
        self.levers_calls.append((left, right))
        return {"status": "ok"}

    async def engage_blade(self, on, source="operator"):
        return {"status": "ok"}

    async def emergency_stop(self, *_a, **_kw):
        self.emergency_stops += 1
        return {"status": "emergency_stop"}

    def engine_evidence_age_s(self):
        return None  # never judged: the real one is in test_mission_guards.py

    # The operator's attestation (R17) is the tractor's gate: test_tractor_attestation.py.
    def attestation_blocker(self, continue_use=None):
        return None

    def claim_attestation(self, use, alive, **_kw):
        return None


def _wire(monkeypatch, tractor, *, mission_service=None, rings=(YARD,)):
    def no_mission_service():
        raise AssertionError("a gated leg must not call get_mission_service()")

    monkeypatch.setattr("backend.src.services.tractor_service.get_tractor_service", lambda: tractor)
    monkeypatch.setattr(
        "backend.src.services.mission_service.get_mission_service",
        (lambda: mission_service) if mission_service is not None else no_mission_service,
    )
    monkeypatch.setattr(
        "backend.src.nav.zone_coverage.load_zone_rings", lambda: ([list(r) for r in rings], [])
    )


def _nav(position=HERE) -> NavigationService:
    nav = NavigationService()
    nav.navigation_state.current_position = position
    nav.navigation_state.heading = 0.0
    return nav


def _leg() -> MissionWaypoint:
    return MissionWaypoint(lat=TARGET.latitude, lon=TARGET.longitude, speed=50)


# ------------------------------- go_to_waypoint -------------------------------


async def test_a_gate_that_is_false_at_once_stops_the_platform_without_commanding_motion(
    monkeypatch,
):
    tractor = _Tractor()
    _wire(monkeypatch, tractor)
    await _nav().go_to_waypoint(_leg(), should_continue=lambda: False)
    assert tractor.applied == [] and tractor.levers_calls == [(0.0, 0.0)]
    assert tractor.emergency_stops == 0, "a halted leg is a soft stop, not an e-stop"


async def test_the_gate_is_polled_every_tick_and_the_first_false_ends_the_leg(monkeypatch):
    tractor = _Tractor()
    _wire(monkeypatch, tractor)
    polls: list[int] = []

    def gate() -> bool:
        polls.append(len(tractor.applied))
        return len(tractor.applied) < 2

    await _nav().go_to_waypoint(_leg(), should_continue=gate)
    assert len(tractor.applied) == 2, "two ticks were allowed, the third was not"
    assert polls == [0, 1, 2], "polled before each command, never after one"
    assert tractor.levers_calls == [(0.0, 0.0)]


async def test_the_gate_is_polled_even_while_the_leg_holds_for_a_fix(monkeypatch):
    tractor = _Tractor()
    _wire(monkeypatch, tractor)
    nav = _nav(position=None)
    nav._fed = True  # a fed service with no position: the fix gate holds neutral
    gate_open = {"v": True}
    task = asyncio.create_task(nav.go_to_waypoint(_leg(), should_continue=lambda: gate_open["v"]))
    await asyncio.sleep(0.15)
    assert not task.done()
    gate_open["v"] = False
    await asyncio.wait_for(task, timeout=2.0)
    assert tractor.applied == []
    # Held while it waits for a fix: neutral is commanded, a motion command never is.
    assert tractor.levers_calls and set(tractor.levers_calls) == {(0.0, 0.0)}


async def test_a_gated_leg_that_arrives_ends_the_way_every_leg_does_but_moves_no_path_index(
    monkeypatch,
):
    tractor = _Tractor()
    nav = _nav()
    nav.navigation_state.planned_path = [object(), object()]
    tractor.on_apply = lambda: setattr(nav.navigation_state, "current_position", TARGET)
    _wire(monkeypatch, tractor)
    await nav.go_to_waypoint(_leg(), should_continue=lambda: True, source="thor_follower")
    assert len(tractor.applied) == 1 and tractor.levers_calls == [(0.0, 0.0)]
    assert tractor.sources == ["thor_follower"]
    assert nav.navigation_state.current_waypoint_index == 0


async def test_an_ungated_leg_is_still_paused_by_its_mission_and_labelled_autonomous(monkeypatch):
    service = SimpleNamespace(mission_statuses={"m1": SimpleNamespace(status="paused")})
    tractor = _Tractor()
    _wire(monkeypatch, tractor, mission_service=service)
    await _nav().go_to_waypoint(_leg(), mission_id="m1")
    assert tractor.applied == [] and tractor.levers_calls == [(0.0, 0.0)]

    service.mission_statuses["m1"].status = "running"
    nav = _nav()
    tractor.on_apply = lambda: setattr(nav.navigation_state, "current_position", TARGET)
    await nav.go_to_waypoint(_leg(), mission_id="m1")
    assert tractor.sources == ["mission"], "a mission leg is an autonomous source, never manual"


def test_a_gated_leg_belongs_to_no_mission_and_the_gate_is_keyword_only():
    with pytest.raises(ValueError, match="no mission"):
        asyncio.run(_nav().go_to_waypoint(_leg(), mission_id="m1", should_continue=lambda: True))
    with pytest.raises(TypeError):
        asyncio.run(_nav().go_to_waypoint(_leg(), True, None, lambda: True))  # type: ignore[misc]


# ------------------------------ drive_caller_leg ------------------------------


async def test_a_caller_leg_runs_as_an_autonomous_run_inside_the_saved_fence(monkeypatch):
    tractor = _Tractor()
    nav = _nav()
    seen: list = []

    def on_apply():
        seen.append((nav.autonomy_active(), nav._containment))
        nav.navigation_state.current_position = TARGET

    tractor.on_apply = on_apply
    _wire(monkeypatch, tractor)
    assert not nav.autonomy_active()
    refused = await nav.drive_caller_leg(_leg(), lambda: True, source="thor_follower")
    assert refused is None and len(seen) == 1
    active, fence = seen[0]
    assert active, "the obstacle monitor and the blade permit must see the leg"
    assert fence is not None and fence.breach(HERE.latitude, HERE.longitude) is None
    assert tractor.sources == ["thor_follower"]
    assert not nav.autonomy_active() and nav._containment is None, "restored after the leg"


@pytest.mark.parametrize(
    ("setup", "why"),
    [
        (lambda nav, t: setattr(nav, "_mission_driving", True), "mission or the AI loop"),
        (lambda nav, t: setattr(t.state, "authorized", False), "not authorised"),
        (lambda nav, t: setattr(t.state, "engine_running", False), "engine is not running"),
    ],
)
async def test_a_caller_leg_is_refused_while_another_gate_says_no(monkeypatch, setup, why):
    tractor = _Tractor()
    nav = _nav()
    _wire(monkeypatch, tractor)
    setup(nav, tractor)
    refused = await nav.drive_caller_leg(_leg(), lambda: True)
    assert refused is not None and why in refused
    assert tractor.applied == [] and tractor.levers_calls == []


async def test_a_caller_leg_without_a_saved_boundary_is_refused(monkeypatch):
    tractor = _Tractor()
    _wire(monkeypatch, tractor, rings=())
    refused = await _nav().drive_caller_leg(_leg(), lambda: True)
    assert refused is not None and "boundary" in refused and tractor.applied == []


async def test_a_caller_leg_that_leaves_the_saved_boundary_is_refused_before_it_moves(monkeypatch):
    tractor = _Tractor()
    _wire(monkeypatch, tractor, rings=(SMALL,))  # HERE inside, TARGET 55 m outside
    refused = await _nav().drive_caller_leg(_leg(), lambda: True)
    assert refused is not None and "leaves the mowing boundary" in refused
    assert tractor.applied == []


async def test_a_caller_leg_that_breaches_the_per_tick_fence_latches_the_estop(monkeypatch):
    from backend.src.safety.estop_handler import estop_active

    tractor = _Tractor()
    nav = _nav()

    def drift_out():  # GNSS puts the mower outside the yard after the first command
        nav.navigation_state.current_position = Position(latitude=40.01, longitude=-83.0)

    tractor.on_apply = drift_out
    _wire(monkeypatch, tractor)
    ended = await nav.drive_caller_leg(_leg(), lambda: True)
    assert ended is not None and "left its boundary" in ended
    assert estop_active() and tractor.emergency_stops >= 1 and len(tractor.applied) == 1
