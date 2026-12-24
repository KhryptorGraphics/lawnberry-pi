"""Everything that moves the mower by itself passes the same guards, not only a mission.

The movers: a mission, a taught path, the return to base, the AI loop and the Thor's plan. Each
is driven for real on ``nav_rig5``; then one thing goes wrong. The mower must stop with the
outputs safe (levers neutral, throttle idle, blade off, the engine left alone), say why, and
stay there when the fault is gone. What ends a run also refuses its start. SIM only.
"""

from types import SimpleNamespace

import pytest
from ai_frames import model_ready_frame
from nav_rig5 import en, ll, rect, save_home, until
from test_mission_guards import STOPPED, TICK, Monitor, levers, outputs_safe, slip

from backend.src.models.action_prediction import ActionPrediction
from backend.src.models.thor_link import Downlink, Waypoint
from backend.src.nav.heading_estimator import HeadingEstimate
from backend.src.safety.estop_handler import trigger_emergency_stop
from backend.src.safety.safety_triggers import get_safety_trigger_manager
from backend.src.services import navigation_mission, thor_plan_follower
from backend.src.services.autonomy_service import AutonomyService
from backend.src.services.mission_service import MissionRefused
from backend.src.services.thor_plan_follower import (
    FollowerConfig,
    GnssSnapshot,
    ThorPlanFollower,
)
from backend.src.services.tractor_attestation import attestation_sentence

YARD = [rect(-200, -200, 200, 200)]
FAR = (0.0, 100.0)  # straight ahead of the mower


class Mission:
    """``begin`` asks for the run (raises ``Refused``); ``running``; ``why`` it ended."""

    def __init__(self, sim, tmp_path, monkeypatch) -> None:
        self.sim, self.tmp_path, self.monkeypatch = sim, tmp_path, monkeypatch
        self.status = None
        self.prepare()

    def prepare(self) -> None:
        pass

    def _points(self) -> list[dict]:
        lat, lon = ll(*FAR)
        return [{"lat": lat, "lon": lon, "blade_on": True, "speed": 50}]

    async def begin(self) -> None:
        from backend.src.models.mission import MissionWaypoint

        points = [MissionWaypoint(**p) for p in self._points()]
        mission = await self.sim.missions.create_mission("m", points)
        try:
            await self.sim.missions.start_mission(mission.id)
        except MissionRefused as exc:
            raise Refused(str(exc)) from exc
        self.status = self.sim.missions.mission_statuses[mission.id]

    @property
    def running(self) -> bool:
        return self.status is not None and self.status.status == "running"

    @property
    def why(self) -> str:
        return self.status.reason_detail or ""

    async def end(self) -> None:
        pass


class Refused(Exception):
    pass


class TaughtPath(Mission):
    """The planning job of a taught path: its waypoints, as saved."""

    async def begin(self) -> None:
        reply = await AutonomyService().start(waypoints=self._points())
        if reply["status"] != "started":
            raise Refused(str(reply))
        self.status = self.sim.missions.mission_statuses[reply["mission_id"]]


class Home(Mission):
    def prepare(self) -> None:
        save_home(self.tmp_path, *FAR)

    async def begin(self) -> None:
        try:
            await self.sim.nav.return_home()
        except MissionRefused as exc:
            raise Refused(str(exc)) from exc

    @property
    def running(self) -> bool:
        return self.sim.nav.returning_home()

    @property
    def why(self) -> str:
        return self.sim.nav.return_home_stop_reason or ""


class Ai(Mission):
    """The AI loop with a model that always wants to drive ahead, blade on."""

    initialized = True

    def prepare(self) -> None:
        for where in (
            "ai_inference_service.get_ai_inference_service",
            "perimeter_recorder.get_perimeter_recorder",
        ):
            self.monkeypatch.setattr(f"backend.src.services.{where}", lambda: self)

    async def capture_frame(self):
        return model_ready_frame()

    async def infer(self, frame, coverage_grid=None, datum=None):
        return ActionPrediction(steering=0.0, throttle=0.8, blade=True, confidence=0.9)

    async def enable(self) -> bool:
        return True

    async def disable(self) -> None:
        pass

    async def begin(self) -> None:
        if not await self.sim.nav.start_ai_navigation():
            raise Refused(self.sim.nav.ai_start_refusal)

    @property
    def running(self) -> bool:
        return self.sim.nav.ai_driving()

    @property
    def why(self) -> str:
        return self.sim.nav.ai_stop_reason or ""


class ThorPlan(Mission):
    """The Thor's plan, followed. It has no start: it drives as soon as the gates let it."""

    def prepare(self) -> None:
        lat, lon = ll(*FAR)
        plan = Downlink(sid=1, ack=1, plan_id="p", waypoints=[Waypoint(lat=lat, lon=lon)])
        self.follower = ThorPlanFollower(
            self.sim.nav,
            self.sim.tractor,
            lambda: GnssSnapshot(*ll(self.sim.plant.e, self.sim.plant.n), "rtk_fixed", 0.05),
            FollowerConfig(),
        )
        self.follower.bind(SimpleNamespace(current_plan=lambda: plan))
        # The follower's own waits move the simulated time too, as the drive loop's do.
        self.monkeypatch.setattr(thor_plan_follower, "asyncio", navigation_mission.asyncio)

    async def begin(self) -> None:
        await self.follower.start()
        moved = await until(lambda: levers(self.sim) != (0.0, 0.0), self.sim.plant, 1.0)
        if not moved:
            raise Refused(self.why)

    @property
    def running(self) -> bool:
        return self.follower.state == "driving"

    @property
    def why(self) -> str:
        return f"{self.follower.reason}: {self.follower.refusal or ''}"

    async def end(self) -> None:
        await self.follower.stop()


MOVERS = [Mission, TaughtPath, Home, Ai, ThorPlan]


@pytest.fixture(params=MOVERS, ids=lambda m: m.__name__)
async def mover(request, rig5, tmp_path, monkeypatch):
    """A mover on a ready mower: engine judged by its voltage and running, attestation armed."""
    sim = rig5(YARD, tau=0.5)
    sim.monitor = Monitor(sim)
    await sim.plant.idle(3.0)
    assert sim.tractor.state.engine_running
    sim.tractor.arm_attestation(5.0)
    made = request.param(sim, tmp_path, monkeypatch)
    yield made
    await made.end()


def attest(tractor) -> None:
    tractor.attest(attestation_sentence(5.0), 5.0, client="test", user=None)


async def under_way(mover) -> None:
    attest(mover.sim.tractor)
    await mover.begin()
    assert await until(lambda: levers(mover.sim)[0] > 0.0, mover.sim.plant, 5.0)
    await until(lambda: False, mover.sim.plant, 6.0)
    assert mover.running and levers(mover.sim)[0] > 0.0, mover.why


# ------------------------------------------------------------------ what goes wrong


class Fault:
    """``strike`` it, ``mend`` it; how soon the outputs are safe; a word of the reason."""

    def __init__(self, strike, mend, within_s, says) -> None:
        self.strike, self.mend, self.within_s, self.says = strike, mend, within_s, says


def _volts(value):
    return lambda sim: setattr(sim.monitor, "volts", value)


def _interlock(fire):
    return lambda sim: fire(get_safety_trigger_manager())


def _refuse(sim) -> None:
    plain = type(sim.tractor)._blocker

    def blocker(command, *, safe=False):
        if command == "levers" and not safe:
            return SimpleNamespace(id="x"), "the servo board does not answer"
        return plain(sim.tractor, command, safe=safe)

    sim.tractor._blocker = blocker


def _no_heading(sim) -> None:
    none = HeadingEstimate(None, None, "none", None, "the IMU went silent")
    sim.nav._heading.estimate = lambda *a, **k: none


FAULTS = {
    "engine stops": Fault(_volts(STOPPED), _volts(14.2), TICK, "engine"),
    "engine unknown": Fault(
        lambda sim: setattr(sim.monitor, "fault", "silent"),
        lambda sim: setattr(sim.monitor, "fault", None),
        2.0 + TICK,
        "engine",
    ),
    "battery interlock": Fault(
        _interlock(lambda m: m.trigger_low_battery(11.4, 11.5)),
        _interlock(lambda m: m.clear_low_battery()),
        TICK,
        "battery",
    ),
    "another interlock": Fault(
        _interlock(lambda m: m.trigger_high_temp(85.0, 80.0)),
        _interlock(lambda m: m.clear_high_temp()),
        TICK,
        "temperature",
    ),
    "tractor refuses": Fault(
        _refuse, lambda sim: sim.tractor.__dict__.pop("_blocker"), TICK, "refuses to drive"
    ),
    "not moving": Fault(
        lambda sim: slip(sim.plant, 0.0), lambda sim: slip(sim.plant, 1.0), 5.5, "not moved"
    ),
    "position lost": Fault(
        lambda sim: setattr(sim.plant, "gps_mode", "nofix"),
        lambda sim: setattr(sim.plant, "gps_mode", "fixed"),
        2.0 + TICK,
        "position",
    ),
    "heading lost": Fault(
        _no_heading, lambda sim: sim.nav._heading.__dict__.pop("estimate"), 2.0 + TICK, "heading"
    ),
}


@pytest.mark.parametrize("name", FAULTS)
async def test_a_fault_on_the_way_ends_every_mover_for_good(mover, name):
    sim, fault = mover.sim, FAULTS[name]
    await under_way(mover)
    struck = sim.plant.t
    fault.strike(sim)
    assert await until(lambda: outputs_safe(sim), sim.plant, 20.0), "it drove on"
    assert sim.plant.t - struck <= fault.within_s
    assert await until(lambda: not mover.running, sim.plant, 5.0)
    assert fault.says in mover.why.replace("_", " "), mover.why
    if name not in ("engine stops", "engine unknown"):
        assert sim.tractor.state.engine_running, "the engine is left alone"

    fault.mend(sim)
    mark = len(sim.plant.log)
    await sim.plant.coast(20.0)
    assert not mover.running
    assert all(row[3:] == (0.0, 0.0, False) for row in sim.plant.log[mark:]), "it went on by itself"


@pytest.mark.parametrize("stop", ["estop", "revoke"])
async def test_an_estop_and_a_revoke_end_every_mover_for_good(mover, stop):
    sim = mover.sim
    await under_way(mover)
    await (trigger_emergency_stop("test") if stop == "estop" else sim.tractor.revoke_and_stop())
    assert outputs_safe(sim)
    assert await until(lambda: not mover.running, sim.plant, 1.0)
    if stop == "estop":
        assert (await sim.tractor.clear_emergency())["status"] == "ok"
    sim.tractor.authorize()
    await sim.plant.coast(20.0)
    assert not mover.running and outputs_safe(sim)


@pytest.mark.parametrize("name", [n for n in FAULTS if n not in ("tractor refuses", "not moving")])
async def test_what_ends_a_run_also_refuses_its_start(mover, name):
    sim = mover.sim
    FAULTS[name].strike(sim)
    await sim.plant.coast(3.0)
    attest(sim.tractor)
    with pytest.raises(Refused) as refused:
        await mover.begin()
    assert FAULTS[name].says in str(refused.value).replace("_", " ")
    await sim.plant.coast(2.0)
    assert outputs_safe(sim) and en(*ll(sim.plant.e, sim.plant.n)) == pytest.approx((0.0, 0.0))


async def test_without_an_attestation_no_mover_starts(mover):
    with pytest.raises(Refused, match="attest"):
        await mover.begin()
    await mover.sim.plant.coast(2.0)
    assert outputs_safe(mover.sim)


@pytest.mark.parametrize("wait", ["obstacle", "fix"])
async def test_a_short_wait_stays_a_wait(mover, wait):
    """An obstacle that goes away and a blink of the RTK fix hold the mower and let it go on by
    itself: these have their own rules, and the guards must not turn them into an end."""
    sim = mover.sim
    if wait == "fix" and isinstance(mover, ThorPlan):
        pytest.skip("the follower ends its leg on any lost fix, by its own rule")
    held = SimpleNamespace(
        hold=False,
        speed_cap_mps=None,
        lever_cap=None,
        reasons=("a dog",),
        faults=(),
        obstacle_m=None,
    )
    sim.nav.attach_obstacle_guard(SimpleNamespace(assess=lambda: held))
    await under_way(mover)
    if wait == "obstacle":
        held.hold = True
        assert await until(lambda: levers(sim) == (0.0, 0.0), sim.plant, TICK)
        await until(lambda: False, sim.plant, 8.0)
        held.hold = False
    else:
        sim.plant.gps_mode = "float"
        assert await until(lambda: levers(sim) == (0.0, 0.0), sim.plant, TICK)
        sim.plant.gps_mode = "fixed"
    assert await until(lambda: levers(sim)[0] > 0.0, sim.plant, 5.0), mover.why
    await until(lambda: False, sim.plant, 6.0)
    assert mover.running
