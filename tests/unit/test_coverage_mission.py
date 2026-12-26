"""Review 5, items 1 and 6: a coverage mission from the map drives to the end by itself.

Item 1 (r3b_coverage_drive.py): a plain rectangle latched the geofence E-stop by itself,
at the row-end turns and at the old 1 m inset, with and without lever lag. Item 6
(r2_fence.py): a flower bed, an L-shaped lawn or two lawns made every start refused,
because the joins between passes crossed what they must not. Closed loop on ``nav_rig5``
(real loops, real sensor feed, fake clock). SIM only: nothing here has been driven.
"""

import gc
import math
import time

import pytest
from nav_rig5 import en, ll, rect, until

from backend.src.models import LatLng
from backend.src.models.mission import Mission, MissionWaypoint
from backend.src.nav.coverage_planner import CoverageError, plan_zones
from backend.src.nav.coverage_route import TransitRouter
from backend.src.nav.zone_coverage import mission_plan
from backend.src.safety.estop_handler import estop_active, latch_reason
from backend.src.services.autonomy_service import AutonomyService

MARGIN = 0.5  # geofence_margin_m (code default; rig5 reads no config file)
YARD, BED = rect(-15, -10, 15, 10), rect(-2, -2, 2, 2)
L_SHAPE = [(-15, -10), (15, -10), (15, 0), (0, 0), (0, 10), (-15, 10)]


def _at_first_waypoint(sim, waypoints) -> None:
    sim.plant.e, sim.plant.n = en(waypoints[0].lat, waypoints[0].lon)


def _outside_box(e: float, n: float, box) -> float:
    """Distance from (e, n) to an axis-aligned rectangle ``rect``; 0 inside it."""
    (e0, n0), _, (e1, n1), _ = box
    return math.hypot(max(e0 - e, 0.0, e - e1), max(n0 - n, 0.0, n - n1))


async def _drive(sim, waypoints, sim_seconds: float):
    await sim.plant.idle(1.0)
    mission = await sim.missions.create_mission("cover", waypoints)
    await sim.missions.start_mission(mission.id)
    status = sim.missions.mission_statuses[mission.id]
    start = len(sim.plant.log)
    await until(lambda: status.status != "running" or estop_active(), sim.plant, sim_seconds)
    return status, sim.plant.log[start:]


# ------------------------------------------------------------------ item 1: by itself


@pytest.mark.parametrize(
    ("half_e", "half_n", "tau"), [(5, 4, 0.0), (5, 4, 1.0), (5, 4, 1.5), (8, 6, 1.5)]
)
async def test_a_coverage_mission_of_a_plain_lawn_finishes_without_latching_itself(
    rig5, half_e, half_n, tau
):
    """r3b: 10 x 8 m and 16 x 12 m, nothing in the way. The old plan latched at a row end
    (tau 0) and at the first turns with lever lag (the arc swung the antenna onto the
    margin)."""
    sim = rig5([rect(-half_e, -half_n, half_e, half_n)], heading=90.0, tau=tau)
    waypoints = mission_plan()[0]
    _at_first_waypoint(sim, waypoints)
    status, log = await _drive(sim, waypoints, 2000.0)
    assert not estop_active(), latch_reason()
    assert status.status == "completed", (status.status, status.pause_reason)
    # The antenna never came onto the margin the drive loop latches on (standing margin).
    worst = max(max(abs(e) - half_e, abs(n) - half_n) for _, e, n, *_ in log)
    assert worst < -MARGIN, worst
    assert not sim.tractor.state.moving and not sim.tractor.state.blade_engaged


# ------------------------------------------------------------------ item 6: round things


def test_a_transit_router_goes_round_a_hole_and_says_when_there_is_no_way():
    from shapely.geometry import Polygon, box

    region = box(-10, -10, 10, 10).difference(box(-2, -2, 2, 2))
    router = TransitRouter(region, corner_clearance_m=0.2)
    assert router.route((-8, -8), (8, -8)) == []  # a straight leg that stays inside
    via = router.route((-5, 0), (5, 0))
    assert via and all(abs(x) >= 2.0 or abs(y) >= 2.0 for x, y in via)
    legs = list(zip([(-5, 0), *via], [*via, (5, 0)], strict=True))
    assert all(router.inside(a, b) for a, b in legs)
    two = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]).union(box(10, 0, 14, 4))
    assert TransitRouter(two, 0.2).route((1, 1), (12, 1)) is None


async def test_a_lawn_with_a_flower_bed_is_planned_round_it_and_mowed(rig5):
    """r2: the passes either side of the bed were joined straight across it, so the
    start check refused every coverage mission of a lawn with a bed in it."""
    sim = rig5([YARD], [BED], heading=90.0)
    waypoints = mission_plan()[0]
    _at_first_waypoint(sim, waypoints)
    await sim.plant.idle(1.0)
    mission = Mission(name="cover", waypoints=waypoints, created_at="now")
    assert sim.nav.mission_path_blocker(mission, 0) is None
    # Every join that is not a step to the next pass is driven with the blade off.
    ens = [en(w.lat, w.lon) for w in waypoints]
    for (a, b), w in zip(zip(ens, ens[1:], strict=False), waypoints[1:], strict=True):
        if w.blade_on and abs(a[1] - b[1]) > 1e-6:  # a mowed leg that is not a pass
            assert math.dist(a, b) <= 2 * 0.6, (a, b)


async def test_the_start_check_of_a_long_mission_does_not_hold_the_event_loop(rig5):
    """The mower is authorised then: a loop held for half a second is taken for a hang and the
    backend is ended. It took 450 ms for 400 waypoints on the Pi, a leg at a time."""
    sim = rig5([rect(-40, -40, 40, 40)], [rect(-2, -20, 2, -16)], heading=90.0)
    await sim.plant.idle(1.0)
    points = [ll(-30 + n % 60, 20 + (n // 60) * 0.2) for n in range(3000)]
    waypoints = [MissionWaypoint(lat=lat, lon=lon) for lat, lon in points]
    mission = Mission(name="long", waypoints=waypoints, created_at="now")
    # As the backend does after its start: one look at all that a test run has loaded takes longer
    # than the check itself.
    gc.freeze()
    try:
        started = time.thread_time()
        assert sim.nav.mission_path_blocker(mission, 0) is None
        assert time.thread_time() - started < 0.1
    finally:
        gc.unfreeze()
    waypoints[2500].lat, waypoints[2500].lon = ll(0, -90)
    assert "from waypoint 2500 to 2501 leaves" in sim.nav.mission_path_blocker(mission, 0)


async def test_a_small_lawn_with_a_bed_is_mowed_round_the_bed_with_lever_lag(rig5):
    yard, bed = rect(-7, -5, 7, 5), rect(-1, -1, 1, 1)
    sim = rig5([yard], [bed], heading=90.0, tau=1.0)
    waypoints = mission_plan()[0]
    _at_first_waypoint(sim, waypoints)
    status, log = await _drive(sim, waypoints, 3000.0)
    assert not estop_active(), latch_reason()
    assert status.status == "completed", (status.status, status.pause_reason)
    assert min(_outside_box(e, n, bed) for _, e, n, *_ in log) > MARGIN


async def test_an_l_shaped_lawn_is_one_mission_that_never_crosses_the_notch(rig5):
    sim = rig5([L_SHAPE], heading=90.0)
    waypoints = mission_plan()[0]
    _at_first_waypoint(sim, waypoints)
    await sim.plant.idle(1.0)
    mission = Mission(name="cover", waypoints=waypoints, created_at="now")
    assert sim.nav.mission_path_blocker(mission, 0) is None


async def test_of_two_lawns_that_do_not_touch_one_is_mowed_and_the_other_is_named(rig5):
    sim = rig5([rect(0, 0, 14, 10), rect(20, 0, 30, 10)], e=5.0, n=5.0, heading=90.0)
    await sim.plant.idle(1.0)
    result = await AutonomyService().start()
    assert result["status"] == "started", result
    assert "no way for the mower to b1" in result["detail"]
    assert "separate job" in result["detail"]
    (mission,) = sim.missions.missions.values()
    assert max(en(w.lat, w.lon)[0] for w in mission.waypoints) < 14.0
    await AutonomyService().stop()
    # Each on its own is one mission.
    assert mission_plan(["b0"])[0] and mission_plan(["b1"])[0]


def test_a_lawn_too_narrow_for_the_inset_is_refused_plainly():
    strip = [(40.0, -75.0), (40.0, -74.9996), (40.000016, -74.9996), (40.000016, -75.0)]
    with pytest.raises(CoverageError, match="too narrow to mow"):
        plan_zones([("strip", strip)], edge_inset_m=1.1)


def test_containment_and_planner_agree_on_the_bed_margin():
    """A plan's mowed legs never come inside the margin the drive loop latches on."""
    from nav_rig5 import ll

    from backend.src.nav.geofence_validator import transit_blocker

    def ring(pts):
        return [LatLng(latitude=ll(e, n)[0], longitude=ll(e, n)[1]) for e, n in pts]

    plan = plan_zones(
        [("y", [ll(e, n) for e, n in YARD])],
        [[ll(e, n) for e, n in BED]],
        spacing_m=0.54,
        edge_inset_m=MARGIN + 0.4 + 0.2,
    )
    for a, b in zip(plan.points, plan.points[1:], strict=False):
        start, end = (
            LatLng(latitude=a.lat, longitude=a.lng),
            LatLng(latitude=b.lat, longitude=b.lng),
        )
        assert transit_blocker([ring(YARD)], [ring(BED)], start, end, MARGIN + 0.4) is None
