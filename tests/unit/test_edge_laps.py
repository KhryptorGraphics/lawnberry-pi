"""A mower whose antenna is measured: steered by the point it turns about, fenced by its outline.

Closed loop on ``nav_rig5`` as the mower is expected to be: one GPS position a second with
centimetre noise, an antenna beside the turning point, wheels that follow the levers a second
late. The judge is always the true pose of the plant, never what the software believed.
SIM only: nothing here has been driven.
"""

import math
import random

import numpy as np
import pytest
import shapely
from nav_rig5 import en, ll, rect, until
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from backend.src.models import LatLng
from backend.src.nav.coverage_planner import plan_zones
from backend.src.nav.fence_limits import FenceLimits
from backend.src.nav.geofence_validator import Containment, Pose
from backend.src.nav.mower_outline import MowerOutline, strips_left
from backend.src.nav.outline_fence import place
from backend.src.nav.zone_coverage import mission_plan
from backend.src.safety.estop_handler import estop_active, latch_reason

FRONT, BACK, LEFT, RIGHT = 1.5, 0.53, 0.775, 1.058
BODY = np.array([(FRONT, RIGHT), (FRONT, -LEFT), (-BACK, -LEFT), (-BACK, RIGHT)])
MEASURED = "antenna_ahead_m: {0}\nantenna_right_m: {1}\nmower_front_m: 1.5\n"
KEEP = 0.5  # geofence_margin_m

LAWNS = {
    "rectangle": ([rect(0, 0, 20, 16)], []),
    "L shape": ([[(0, 0), (24, 0), (24, 10), (12, 10), (12, 18), (0, 18)]], []),
    "flower bed": ([rect(0, 0, 22, 18)], [rect(10, 8, 12, 10)]),
}


class Truth:
    """What the plant really did."""

    def __init__(self, plant, lawns, beds):
        self.poses = []
        self.free = unary_union([Polygon(r) for r in lawns])
        self.lines = unary_union([p.boundary for p in map(Polygon, [*lawns, *beds])])
        self.free = self.free.difference(unary_union([Polygon(b) for b in beds]))
        plant.on_tick = lambda p: self.poses.append((p.e, p.n, p.h, p.tractor.state.blade_engaged))

    def room(self) -> float:
        """The least distance of any part of the machine to a line, at any tick."""
        poses = np.array([p[:3] for p in self.poses])
        bodies = shapely.polygons(place(BODY, poses[:, :2], poses[:, 2]))
        inside = shapely.contains_xy(self.free, poses[:, 0], poses[:, 1])
        return float(np.where(inside, shapely.distance(self.lines, bodies), -1.0).min())

    def share(self) -> float:
        """What the deck cut of the mowable area (R27)."""
        strips, line = [], []
        for e, n, _, blade in [*self.poses, (0, 0, 0, False)]:
            if blade:
                line.append((e, n))
            elif len(line) > 1:
                strips.append(LineString(line).simplify(0.01).buffer(0.762, cap_style="flat"))
                line = []
        mowable = self.free.buffer(-KEEP)
        return unary_union(strips).intersection(mowable).area / mowable.area


def rig(rig5, tmp_path, lawn, arm=(0.0, 0.0), more="", **plant):
    lawns, beds = LAWNS[lawn]
    (tmp_path / "no-config").mkdir()
    (tmp_path / "no-config" / "limits.yaml").write_text(MEASURED.format(*arm) + more)
    values = {"tau": 1.0, "gps_period": 1.0, **plant}
    sim = rig5(lawns, beds, outline=True, antenna_fwd=arm[0], antenna_right=arm[1], **values)
    sim.plant.noise = 0.02
    return sim, Truth(sim.plant, lawns, beds)


async def start(sim, waypoints):
    plant = sim.plant
    (plant.e, plant.n), (e, n) = (en(w.lat, w.lon) for w in waypoints[:2])
    plant.h = math.atan2(e - plant.e, n - plant.n)
    await plant.idle(4.0)
    mission = await sim.missions.create_mission("cover", waypoints)
    await sim.missions.start_mission(mission.id)
    return mission, sim.missions.mission_statuses[mission.id]


async def finished(sim, status, seconds=4000.0):
    await until(lambda: status.status != "running" or estop_active(), sim.plant, seconds)
    assert not estop_active(), latch_reason()
    assert status.status == "completed", (status.status, status.pause_reason, status.reason_detail)


# --------------------------------------------------------------------- driving


@pytest.mark.parametrize(
    ("lawn", "arm"), [("rectangle", (0, 0)), ("L shape", (-0.4, 0.2)), ("flower bed", (0.6, -0.1))]
)
async def test_a_mow_with_edge_laps_keeps_the_whole_machine_off_every_line(
    rig5, tmp_path, lawn, arm
):
    """The plan drives with the deck 0.35 m from the mowable edge, and drives what it plans."""
    sim, truth = rig(rig5, tmp_path, lawn, arm)
    waypoints, plan = mission_plan()
    _, status = await start(sim, waypoints)
    await finished(sim, status)
    assert truth.room() > KEEP, truth.room()
    assert truth.share() == pytest.approx(plan.share, abs=0.01)
    assert plan.share > 0.8  # 0.3 to 0.45 with rows alone


async def test_a_pause_beside_the_fence_can_be_resumed_there(rig5, tmp_path):
    sim, truth = rig(rig5, tmp_path, "rectangle")
    waypoints, _ = mission_plan()
    mission, status = await start(sim, waypoints)
    edge = truth.lines
    beside = lambda: edge.distance(shapely.Point(sim.plant.e, sim.plant.n)) < 1.7  # noqa: E731
    assert await until(beside, sim.plant, 200.0)
    await sim.missions.pause_mission(mission.id)
    await sim.plant.coast(5.0)
    assert not sim.tractor.state.moving
    await sim.missions.resume_mission(mission.id)
    await finished(sim, status)
    assert truth.room() > KEEP, truth.room()


@pytest.mark.parametrize("wrong", [5.0, -5.0])
async def test_a_compass_five_degrees_off_costs_nothing(rig5, tmp_path, wrong):
    """The direction of travel on a straight stretch shows the error and it is taken off."""
    sim, truth = rig(rig5, tmp_path, "rectangle", (-0.4, 0.2))
    sim.plant.imu_err = wrong
    waypoints, plan = mission_plan()
    _, status = await start(sim, waypoints)
    await finished(sim, status)
    assert truth.room() > KEEP, truth.room()
    assert truth.share() == pytest.approx(plan.share, abs=0.01)


async def test_a_compass_far_off_ends_the_run_before_the_fence(rig5, tmp_path):
    sim, truth = rig(rig5, tmp_path, "rectangle")
    sim.plant.imu_err = 15.0
    _, status = await start(sim, mission_plan()[0])
    await until(lambda: status.status != "running", sim.plant, 300.0)
    assert status.status == "paused" and not estop_active(), (status, latch_reason())
    assert "direction of travel" in sim.nav.navigation_state.heading_reason
    await sim.plant.coast(6.0)
    assert truth.room() > KEEP, truth.room()


@pytest.mark.parametrize("jump", [40.0, -40.0, 180.0])
async def test_a_heading_that_breaks_beside_the_fence_stops_the_machine_inside(
    rig5, tmp_path, jump
):
    """Worse than the fence allows for: the clearance itself is what the stop then uses."""
    sim, truth = rig(rig5, tmp_path, "rectangle", tau=1.5)
    _, status = await start(sim, mission_plan()[0])
    where = shapely.Point
    beside = lambda: truth.lines.distance(where(sim.plant.e, sim.plant.n)) < 1.7  # noqa: E731
    assert await until(beside, sim.plant, 200.0)
    sim.plant.imu_err = jump
    assert await until(lambda: status.status != "running", sim.plant, 60.0)
    await sim.plant.coast(8.0)
    assert not sim.tractor.state.moving and truth.room() > 0.0, truth.room()


# -------------------------------------------------------------- the fence itself


def _ring(points):
    return [LatLng(latitude=a, longitude=b) for a, b in (ll(*p) for p in points)]


def _limits(**kw) -> FenceLimits:
    measured = {"antenna_ahead_m": -0.3, "antenna_right_m": 0.1, "mower_front_m": FRONT}
    return FenceLimits.from_limits({**measured, **kw})


def test_the_fence_is_never_less_strict_than_the_true_outline():
    """Brute force over random yards and poses: whatever the fence lets pass, the machine as it
    really stands (heading and position off by all that is allowed for) and as it rolls on until
    it has stopped, straight or in its curve, has every corner and side 0.5 m from every line."""
    rng = random.Random(7)
    limits = _limits()
    passed = refused = 0
    for _ in range(60):
        corners = sorted(rng.uniform(0, math.tau) for _ in range(rng.randint(4, 9)))
        lawn = [(r * math.cos(a), r * math.sin(a)) for a in corners for r in [rng.uniform(5, 14)]]
        yard = Polygon(lawn)
        e0, n0 = rng.uniform(-4, 4), rng.uniform(-4, 4)
        bed = rect(e0, n0, e0 + rng.uniform(0.3, 2), n0 + rng.uniform(0.3, 2))
        if not yard.is_valid or yard.area < 80 or not yard.contains(Polygon(bed)):
            continue
        free = yard.difference(Polygon(bed))
        lines = unary_union([yard.boundary, Polygon(bed).boundary])
        try:
            fence = Containment([_ring(lawn)], [_ring(bed)], limits=limits)
        except ValueError:
            continue  # nowhere wide enough to turn: no run at all
        for _ in range(150):
            e, n = rng.uniform(-13, 13), rng.uniform(-13, 13)
            heading = rng.uniform(0, 360)
            left, right = rng.uniform(0, 0.5), rng.uniform(0, 0.5)
            if fence.breach(*ll(e, n), pose=Pose(heading, left, right)) is not None:
                refused += 1
                continue
            passed += 1
            for wrong in (-limits.heading_error_deg, 0.0, limits.heading_error_deg):
                off = rng.uniform(0, math.tau)
                x = e + limits.position_error_m * math.sin(off)
                y = n + limits.position_error_m * math.cos(off)
                for turn in (0.0, (left - right) / limits.outline.track_m):
                    h, px, py = math.radians(heading + wrong), x, y
                    for _ in range(11):
                        body = Polygon(place(BODY, np.array([[px, py]]), np.array([h]))[0])
                        assert free.contains(body), (e, n, heading, wrong)
                        # 5 mm: the fence's own metres differ from the rig's by 0.2 %.
                        assert body.distance(lines) > KEEP - 0.005, (e, n, heading, wrong)
                        step = (left + right) / 2.0 * limits.reaction_s / 10.0
                        px, py = px + step * math.sin(h), py + step * math.cos(h)
                        h += turn * limits.reaction_s / 10.0
    assert passed > 300 and refused > 300, (passed, refused)


def test_a_turn_on_the_spot_needs_the_whole_circle_and_an_unknown_heading_more():
    limits = _limits()
    fence = Containment([_ring(rect(-9, -9, 9, 9))], [], limits=limits)
    circle = math.hypot(FRONT, RIGHT) + KEEP
    along = Pose(0.0, 0.2, 0.2)
    turning = Pose(0.0, 0.2, -0.2, turning=True)
    for side, pose, needs in ((-1, along, LEFT), (1, along, RIGHT)):
        near = needs + KEEP + 0.1  # the outline facing along the line, and the errors
        assert fence.breach(*ll(side * (9.0 - near - 0.2), 0.0), pose=pose) is None
        assert fence.breach(*ll(side * (9.0 - needs - KEEP), 0.0), pose=pose) is not None
    assert fence.breach(*ll(9.0 - circle, 0.0), pose=turning) is not None
    assert fence.breach(*ll(9.0 - circle - 0.1, 0.0), pose=turning) is None
    # Without a heading the position may be the antenna's: its distance comes on top.
    assert fence.breach(*ll(9.0 - circle - 0.1, 0.0)) is not None
    assert fence.breach(*ll(9.0 - circle - 0.1 - math.hypot(0.3, 0.1), 0.0)) is None


@pytest.mark.parametrize("known", [{"antenna_ahead_m": 0.2}, {"antenna_right_m": 0.0}])
def test_half_a_measurement_is_none(known):
    limits = FenceLimits.from_limits(known)
    assert not limits.outline.measured and not limits.follows_line
    assert limits.margin_m == FenceLimits().margin_m == pytest.approx(3.23, abs=0.01)


def test_the_turning_point_is_found_from_the_antenna_at_every_heading():
    outline = MowerOutline(antenna_ahead_m=-0.5, antenna_right_m=0.2)
    for heading in range(0, 360, 30):
        sin, cos = math.sin(math.radians(heading)), math.cos(math.radians(heading))
        antenna = ll(3.0 - 0.5 * sin + 0.2 * cos, 4.0 - 0.5 * cos - 0.2 * sin)
        assert en(*outline.turning_point(*antenna, heading)) == pytest.approx((3.0, 4.0), abs=1e-4)


# --------------------------------------------------------------------- the plan


@pytest.fixture
def measured(tmp_path, monkeypatch):
    (tmp_path / "limits.yaml").write_text(MEASURED.format(0.0, 0.0))
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))


def plan(lawns, beds=(), **kw):
    rings = [[ll(*p) for p in lawn] for lawn in lawns]
    zones = [(f"lawn {i}", ring) for i, ring in enumerate(rings)]
    return plan_zones(zones, [[ll(*p) for p in b] for b in beds], yard=rings, **kw)


def test_the_mower_may_drive_every_plan_of_a_crooked_lawn(measured):
    """Random lawns with sharp corners, bays and beds, whole or one zone of it. The start check
    refused one plan in five: laps with a bend sharp enough to stop at beside the fence, and
    transits through a gap. And nothing outside a drawn zone is cut."""
    rng = random.Random(1)
    limits, planned, refused = FenceLimits.load(), 0, []
    for case in range(45):
        size = rng.choice([7, 12, 20, 35])
        corners = sorted(rng.uniform(0, math.tau) for _ in range(rng.randint(4, 14)))
        lawn = [
            (r * math.cos(a), r * math.sin(a))
            for a in corners
            for r in [rng.uniform(0.5, 1.2) * size]
        ]
        beds = []
        for _ in range(rng.randint(0, 4)):
            e, n = rng.uniform(-size, size), rng.uniform(-size, size)
            beds.append(rect(e, n, e + rng.uniform(0.2, 5), n + rng.uniform(0.2, 5)))
        yard = Polygon(lawn)
        angle = rng.choice([0, 0, 37, 90])
        if not yard.is_valid or yard.area < 60:
            continue
        beds = [bed for bed in beds if yard.contains(Polygon(bed))]
        ring, zone = [ll(*p) for p in lawn], None
        half = yard.intersection(Polygon(rect(-0.7 * size, -0.6 * size, 0.4 * size, 0.5 * size)))
        if case % 3 == 0 and half.geom_type == "Polygon" and half.area > 20:
            zone = list(half.exterior.coords)[:-1]
        try:
            fence = Containment([_ring(lawn)], [_ring(bed) for bed in beds], limits=limits)
            got = plan_zones(
                [("zone", [ll(*p) for p in zone or lawn])],
                [[ll(*p) for p in bed] for bed in beds],
                angle_deg=angle,
                yard=[ring],
            )
        except ValueError:
            continue  # nowhere wide enough to turn, and it says so
        planned += 1
        path = np.array([en(p.lat, p.lng) for p in got.points])
        first = math.degrees(math.atan2(*(path[1] - path[0])))
        points = [LatLng(latitude=p.lat, longitude=p.lng) for p in got.points]
        speeds = [0.24 if p.slow else 0.4 for p in got.points[1:]]
        why = fence.path_blocker(points, speeds, first, 0.1)
        if why is not None:
            refused.append((case, why))
        if zone:
            legs = [
                LineString([a, b]).buffer(0.762, cap_style="flat")
                for a, b, p in zip(path, path[1:], got.points[1:], strict=False)
                if p.mow and math.dist(a, b) > 1e-3
            ]
            assert unary_union(legs).difference(half.buffer(0.15)).area < 0.05, case
    assert planned > 35 and not refused, refused


def test_a_large_lawn_reaches_the_ninety_seven_percent_of_r27(measured):
    got = plan([rect(0, 0, 60, 80)])
    assert got.share >= 0.97 and got.lost == []
    assert len(got.points) < 300


def _dumbbell(neck: float):
    south, north = 8 - neck / 2, 8 + neck / 2
    lower = [(0, 0), (20, 0), (20, south), (28, south), (28, 0), (46, 0)]
    upper = [(46, 16), (28, 16), (28, north), (20, north), (20, 16), (0, 16)]
    return lower + upper


def test_a_neck_is_mowed_while_the_machine_fits_and_else_the_plan_says_what_is_left(measured):
    wide, narrow = plan([_dumbbell(4.5)]), plan([_dumbbell(3.0)])
    assert wide.lost == [] and wide.share > 0.8
    east = [p for p in wide.points if en(p.lat, p.lng)[0] > 30]
    assert any(p.mow for p in east)
    # A mower that is 1.8 m wide and keeps 0.5 m to both sides does not pass 3.0 m with errors.
    assert narrow.lost == ["part of lawn 0"] and 0.3 < narrow.share < 0.6
    assert "no way for the mower to part of lawn 0" in narrow.summary()
    assert len({en(p.lat, p.lng)[0] > 24 for p in narrow.points}) == 1  # it never tries


def test_a_lawn_that_is_just_wide_enough_to_turn_on_is_mowed(measured):
    """5.2 m: twice the circle of a turn, and nothing to spare for a lap or a corner."""
    strip = plan([rect(0, 0, 30, 5.5)])
    assert strip.lost == [] and strip.length_m > 20.0
    with pytest.raises(ValueError, match=r"more than 5\.2 m wide"):
        plan([rect(0, 0, 30, 5.0)])


def test_the_strips_left_between_rows_are_what_a_mower_at_the_limit_leaves():
    """R28 lets a row be 25 cm off (95 %). Simulated rows against the formula the spacing uses."""
    rng = np.random.default_rng(3)
    cut, spacing = MowerOutline().cutting_width_m, MowerOutline().pass_spacing_m
    off = rng.normal(0.0, 0.25 / 1.96, 400_000)
    gaps = np.maximum(0.0, spacing + np.diff(off) - cut)
    assert gaps.mean() / spacing == pytest.approx(0.005, rel=0.05)
    assert strips_left(cut, 0.1 * cut, 0.25) > 0.014  # the ten percent of before
