"""What a person is told when the obstacle stop keeps a run that drives by itself standing.

A start or a resume is refused, in a sentence that names the sensor, while a distance sensor does
not read: the run would only ever stand. An obstacle in front refuses nothing, the mower waits
and goes on. While a run is held, its status and ``jobs.progress`` say why and since when, and
stop saying it when the hold is released.

Every mover is driven for real on ``nav_rig5``, behind the real ToF obstacle guard joined to the
vision guard as the lifespan joins them; what the two sensors read is set by the test. SIM only.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from nav_rig5 import until
from test_mission_guards import TICK, Monitor, levers, outputs_safe
from test_mover_guards import (
    MOVERS,
    YARD,
    Ai,
    Home,
    Mission,
    Refused,
    TaughtPath,
    ThorPlan,
    attest,
    under_way,
)

from backend.src.api.routers.ai_control import get_ai_status
from backend.src.models.safety_limits import ObstacleStopLimits
from backend.src.safety.obstacle_stop import ObstacleGuard
from backend.src.services.autonomy_service import AutonomyService
from backend.src.services.mission_service import MissionRefused
from backend.src.services.thor_stereo_wiring import StereoGuardConfig
from backend.src.services.vision_obstacle_guard import CompositeObstacleGuard, VisionObstacleGuard
from backend.src.services.websocket_hub import websocket_hub

CLEAR = 3.0
NEAR = 0.3  # inside the stopping envelope, beyond the 0.2 m stop line that latches the E-stop
RUNS = {
    Mission: "mission",
    TaughtPath: "mission",
    Home: "return_home",
    Ai: "ai",
    ThorPlan: "thor_plan",
}

#: What ``AIInferenceService.get_status`` answers, for the AI status route.
AI_SERVICE = SimpleNamespace(
    get_status=lambda: SimpleNamespace(
        enabled=True,
        mode="autonomous",
        model_loaded=True,
        last_prediction=None,
        prediction_age_ms=0.0,
        hailo_available=False,
        hailo_temperature=None,
        using_hardware=False,
        safety_engaged=False,
        safety_reason=None,
        success_rate=1.0,
        avg_latency_ms=1.0,
        current_fps=1.0,
    )
)


class Tofs:
    """The two ToF sensors: what each reads (metres; None: it does not read)."""

    def __init__(self, sim, limits: ObstacleStopLimits | None = None) -> None:
        self.reads: dict[str, float | None] = {"tof_left": CLEAR, "tof_right": CLEAR}
        limits = limits or ObstacleStopLimits(clear_dwell_s=0.0)
        self.guard = ObstacleGuard(limits, clock=lambda: sim.plant.t)
        for source in self.reads:
            self.guard.register_source(source, "tof")
        no_stereo = VisionObstacleGuard(None, limits, StereoGuardConfig(enabled=False))
        sim.nav.attach_obstacle_guard(CompositeObstacleGuard(self, no_stereo))

    def applies_to(self, source: str) -> bool:
        return self.guard.applies_to(source)

    def assess(self):
        for source, metres in self.reads.items():
            if metres is None:
                self.guard.observe_unknown(source, self.guard.now(), "tof sensor offline")
            else:
                self.guard.observe_range(source, metres, self.guard.now())
        return self.guard.assess()


@pytest.fixture(params=MOVERS, ids=lambda m: m.__name__)
async def mover(request, rig5, tmp_path, monkeypatch):
    """A mover on a ready mower (engine running, attestation armed) with both sensors reading."""
    sim = rig5(YARD, tau=0.5)
    sim.monitor = Monitor(sim)
    await sim.plant.idle(3.0)
    sim.tractor.arm_attestation(5.0)
    sim.tofs = Tofs(sim)
    made = request.param(sim, tmp_path, monkeypatch)
    yield made
    await made.end()


async def begin(mover) -> None:
    """Ask for the run. The follower has no start that returns while it waits."""
    if isinstance(mover, ThorPlan):
        await mover.follower.start()
    else:
        await mover.begin()


def _json(hold):
    return (
        None if hold is None else hold if isinstance(hold, dict) else hold.model_dump(mode="json")
    )


async def rest_hold(mover) -> dict | None:
    """The hold as REST says it; every status that shows this run says the same."""
    said = [_json((await AutonomyService().status())["obstacle_hold"])]
    if type(mover) in (Mission, TaughtPath):
        status = await mover.sim.missions.get_mission_status(mover.status.mission_id)
        assert status.status == "running", "the status word does not change"
        said.append(_json(status.obstacle_hold))
    if isinstance(mover, Ai):
        said.append(_json((await get_ai_status(service=AI_SERVICE)).obstacle_hold))
    assert all(other == said[0] for other in said), said
    return said[0]


async def jobs_progress(monkeypatch) -> dict:
    sent: dict[str, dict] = {}

    async def keep(topic, data):
        sent[topic] = data

    monkeypatch.setattr(websocket_hub, "broadcast_to_topic", keep)
    await websocket_hub._broadcast_additional_topics({})
    return sent["jobs.progress"]


def since(hold: dict) -> datetime:
    return datetime.fromisoformat(hold["since"])


async def standing(sim) -> bool:
    return await until(lambda: levers(sim) == (0.0, 0.0), sim.plant, TICK)


async def goes_on(sim) -> bool:
    return await until(lambda: levers(sim)[0] > 0.0, sim.plant, 5.0)


# ------------------------------------------------------------------ the start


async def test_a_sensor_that_does_not_read_refuses_the_start_and_keeps_the_attestation(mover):
    sim = mover.sim
    sim.tofs.reads["tof_left"] = None
    attest(sim.tractor)
    with pytest.raises(Refused, match="the left distance sensor does not read.*check"):
        await mover.begin()
    assert sim.tractor.attestation_blocker() is None, "a refused start used up the attestation"
    assert not mover.running
    await sim.plant.coast(2.0)
    assert outputs_safe(sim)


async def test_an_obstacle_in_front_refuses_no_start_and_the_status_says_it_waits(
    mover, monkeypatch
):
    sim = mover.sim
    sim.tofs.reads["tof_left"] = NEAR
    attest(sim.tractor)
    await begin(mover)
    assert await until(lambda: mover.running, sim.plant, 2.0), mover.why
    await until(lambda: False, sim.plant, 2.0)
    assert mover.running and levers(sim) == (0.0, 0.0)
    hold = await rest_hold(mover)
    assert (hold["run"], hold["cause"], hold["distance_m"]) == (RUNS[type(mover)], "obstacle", NEAR)
    assert (await jobs_progress(monkeypatch))["obstacle_hold"] == hold

    sim.tofs.reads["tof_left"] = CLEAR
    assert await goes_on(sim), mover.why
    assert await rest_hold(mover) is None


@pytest.mark.parametrize("mover", [Mission, TaughtPath], indirect=True)
async def test_a_resume_is_refused_too(mover):
    sim = mover.sim
    await under_way(mover)
    mission_id = mover.status.mission_id
    await sim.missions.pause_mission(mission_id)
    sim.tofs.reads["tof_right"] = None
    attest(sim.tractor)
    with pytest.raises(MissionRefused, match="^Cannot resume: the right distance sensor does not"):
        await sim.missions.resume_mission(mission_id)
    status = sim.missions.mission_statuses[mission_id]
    assert status.status == "paused" and "right distance sensor" in status.reason_detail
    assert sim.tractor.attestation_blocker() is None
    assert outputs_safe(sim)


@pytest.mark.parametrize("mover", [Mission], indirect=True)
async def test_the_refusal_names_every_silent_sensor(mover):
    sim = mover.sim
    sim.tofs.reads.update(tof_left=None, tof_right=None)
    attest(sim.tractor)
    with pytest.raises(Refused, match="the left and right distance sensors do not read"):
        await mover.begin()


@pytest.mark.parametrize("mover", [Mission], indirect=True)
async def test_a_guard_with_no_source_left_refuses_and_names_the_setting(mover):
    sim = mover.sim
    ignored = ObstacleStopLimits(ignored_sources=["tof_left", "tof_right"])
    sim.tofs = Tofs(sim, ignored)
    attest(sim.tractor)
    with pytest.raises(Refused, match="obstacle_stop.ignored_sources"):
        await mover.begin()


@pytest.mark.parametrize("mover", [Mission], indirect=True)
async def test_a_guard_that_cannot_answer_refuses(mover):
    sim = mover.sim

    def broken():
        raise RuntimeError("guard exploded")

    sim.nav.attach_obstacle_guard(SimpleNamespace(assess=broken))
    attest(sim.tractor)
    with pytest.raises(Refused, match="obstacle stop could not be checked"):
        await mover.begin()
    assert sim.tractor.attestation_blocker() is None


@pytest.mark.parametrize("mover", [Ai], indirect=True)
async def test_a_sensor_that_dies_while_the_model_loads_still_refuses(mover):
    sim = mover.sim
    disabled = []

    async def enable() -> bool:
        sim.tofs.reads["tof_left"] = None
        return True

    async def disable() -> None:
        disabled.append(True)

    mover.enable, mover.disable = enable, disable
    attest(sim.tractor)
    with pytest.raises(Refused, match="left distance sensor"):
        await mover.begin()
    assert disabled and not sim.nav.ai_driving()
    assert sim.tractor.attestation_blocker() is None


# ------------------------------------------------------------------ the hold on the way


async def test_a_hold_says_why_and_since_when_until_it_is_released(mover, monkeypatch):
    sim = mover.sim
    await under_way(mover)
    assert await rest_hold(mover) is None
    assert (await jobs_progress(monkeypatch))["obstacle_hold"] is None

    before = datetime.now(UTC)
    sim.tofs.reads["tof_right"] = NEAR
    assert await standing(sim)
    hold = await rest_hold(mover)
    assert (hold["run"], hold["cause"], hold["distance_m"]) == (RUNS[type(mover)], "obstacle", NEAR)
    assert "0.30 m" in hold["detail"]
    assert before <= since(hold) <= datetime.now(UTC)
    progress = await jobs_progress(monkeypatch)
    assert progress["obstacle_hold"] == hold
    if hold["run"] == "mission":
        assert progress["status"] == "running"

    await until(lambda: False, sim.plant, 4.0)
    assert mover.running
    assert (await rest_hold(mover))["since"] == hold["since"], "one hold, one beginning"

    sim.tofs.reads["tof_right"] = CLEAR
    assert await goes_on(sim), mover.why
    assert await rest_hold(mover) is None
    assert (await jobs_progress(monkeypatch))["obstacle_hold"] is None


async def test_a_sensor_that_dies_on_the_way_is_named(mover, monkeypatch):
    sim = mover.sim
    await under_way(mover)
    sim.tofs.reads["tof_right"] = None
    assert await standing(sim)
    hold = await rest_hold(mover)
    assert (hold["cause"], hold["sensors"], hold["distance_m"]) == ("sensor", ["tof_right"], None)
    assert "right distance sensor does not read" in hold["detail"]
    assert (await jobs_progress(monkeypatch))["obstacle_hold"] == hold
    await until(lambda: False, sim.plant, 8.0)
    assert mover.running, "a silent sensor holds the run, it does not end it"

    sim.tofs.reads["tof_right"] = CLEAR
    assert await goes_on(sim), mover.why
    assert await rest_hold(mover) is None


@pytest.mark.parametrize("mover", [Mission], indirect=True)
async def test_a_hold_begins_anew_in_the_next_run(mover):
    sim = mover.sim
    sim.tofs.reads["tof_left"] = NEAR
    attest(sim.tractor)
    await mover.begin()
    await until(lambda: False, sim.plant, 1.0)
    first = await rest_hold(mover)
    await sim.missions.abort_mission(mover.status.mission_id)
    await asyncio.sleep(0.02)

    between = datetime.now(UTC)
    attest(sim.tractor)
    await mover.begin()
    await until(lambda: False, sim.plant, 1.0)
    second = await rest_hold(mover)
    assert since(first) < between <= since(second)
