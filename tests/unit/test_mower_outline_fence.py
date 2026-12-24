"""The whole machine stays inside the fence, not only its GPS antenna.

Before the outline was part of the margin, a coverage mission of a plain lawn swung the front
corners of the machine 0.6 m past the boundary at the row ends, and as far into a flower bed.
Here the antenna's place is not measured, as shipped; ``test_edge_laps.py`` has the rest.
Closed loop on ``nav_rig5`` with the real outline (real loops, real sensor feed, fake clock).
SIM only: nothing here has been driven.
"""

import json
import math

import pytest
from nav_rig5 import en, ll, rect, until
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from backend.src.models import LatLng
from backend.src.models.mission import MissionWaypoint
from backend.src.nav.coverage_planner import CoverageError, plan_zones
from backend.src.nav.fence_limits import FenceLimits
from backend.src.nav.geofence_validator import Containment, transit_blocker
from backend.src.nav.mower_outline import MowerOutline
from backend.src.nav.zone_coverage import mission_plan
from backend.src.safety.estop_handler import estop_active, latch_reason

CUT, WIDTH, LENGTH = 1.524, 1.82, 2.03  # the 60 inch deck and the manual's outside sizes
# From the point it turns about, between the drive wheels. The deck (1.55 m with the deflector
# up) is centred there and the deflector sticks out on the right. The front is an assumption.
FRONT, BACK, LEFT, RIGHT = 1.58, LENGTH - 1.58, 0.775, WIDTH - 0.775

LAWNS = {
    "rectangle": ([rect(-11, -9, 11, 9)], []),
    "L shape": ([[(-16, -12), (16, -12), (16, 2), (2, 2), (2, 12), (-16, 12)]], []),
    "flower bed": ([rect(-14, -11, 14, 11)], [rect(-1, -1, 1, 1)]),
}


def corners(plant) -> list[tuple[float, float]]:
    """The machine's four corners, from the true pose of the plant."""
    sin, cos = math.sin(plant.h), math.cos(plant.h)
    return [
        (plant.e + fwd * sin + right * cos, plant.n + fwd * cos - right * sin)
        for fwd in (FRONT, -BACK)
        for right in (RIGHT, -LEFT)
    ]


class Watch:
    """The least room any corner had to the boundary and to a bed; negative is past the line."""

    def __init__(self, plant, lawns, beds):
        self.lawn = unary_union([Polygon(r) for r in lawns])
        self.beds = [Polygon(b) for b in beds]
        self.room = math.inf
        plant.on_tick = self.look

    def look(self, plant):
        body = Polygon(corners(plant)[i] for i in (0, 1, 3, 2))
        for x, y in corners(plant):
            gap = self.lawn.boundary.distance(Point(x, y))
            self.room = min(self.room, gap if self.lawn.covers(Point(x, y)) else -gap)
        for bed in self.beds:
            self.room = min(self.room, body.distance(bed) or -body.intersection(bed).area)


async def drive(sim, lawns, beds, waypoints, sim_seconds=6000.0):
    plant = sim.plant
    e, n = en(waypoints[0].lat, waypoints[0].lon)
    plant.e = e - plant.antenna_fwd * math.sin(plant.h)
    plant.n = n - plant.antenna_fwd * math.cos(plant.h)
    watch = Watch(plant, lawns, beds)
    await plant.idle(1.0)
    mission = await sim.missions.create_mission("cover", waypoints)
    await sim.missions.start_mission(mission.id)
    status = sim.missions.mission_statuses[mission.id]
    await until(lambda: status.status != "running" or estop_active(), plant, sim_seconds)
    assert not estop_active(), latch_reason()
    assert status.status == "completed", (status.status, status.pause_reason)
    return watch


# --------------------------------------------------------------------- driving


@pytest.mark.parametrize("antenna_fwd", [0.0, -0.3])
@pytest.mark.parametrize("lawn", LAWNS)
async def test_no_corner_of_the_machine_leaves_the_fence(rig5, lawn, antenna_fwd):
    """One second of lever lag. An antenna that is not above the turning point swings in every
    turn; without room for that the mission latched its own E-stop at the first row end."""
    lawns, beds = LAWNS[lawn]
    sim = rig5(lawns, beds, outline=True, heading=90.0, tau=1.0, antenna_fwd=antenna_fwd)
    watch = await drive(sim, lawns, beds, mission_plan()[0])
    assert watch.room > 0.5, watch.room  # geofence_margin_m, from the machine's own side


async def test_the_fence_stops_the_machine_inside_when_the_heading_is_wrong(rig5):
    """The IMU is 90 degrees off, so the mission drives at the fence. The antenna stopped
    inside before; the front of the machine was over the line."""
    lawn = rect(-10, -10, 10, 10)
    sim = rig5([lawn], outline=True, heading=90.0, tau=1.0)
    plant = sim.plant
    plant.imu_err = -90.0
    watch = Watch(plant, [lawn], [])
    await plant.idle(1.0)
    lat, lon = ll(0.0, 5.0)
    mission = await sim.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=True, speed=50)]
    )
    await sim.missions.start_mission(mission.id)
    assert await until(estop_active, plant, 90.0)
    assert latch_reason().startswith("geofence")
    await plant.coast(6.0)
    assert not sim.tractor.state.moving and watch.room > 0.0, watch.room


# ------------------------------------------------------------------- distances


@pytest.mark.parametrize("front", [None, FRONT])
def test_the_reach_holds_for_an_antenna_anywhere_on_the_machine(front):
    corner = [(e, n) for e in (-LEFT, RIGHT) for n in (FRONT, -BACK)]
    for e in (-0.7, 0.0, 0.4, 1.0):
        for n in (-0.4, 0.0, 0.3, 1.5):
            far = max(math.dist((e, n), c) for c in corner)
            measured = MowerOutline(front_m=front, antenna_ahead_m=n, antenna_right_m=e)
            assert far <= measured.blind_reach_m <= MowerOutline().reach_m
            sweeps = max(math.hypot(*c) for c in corner)
            assert sweeps <= measured.reach_m <= MowerOutline().reach_m


@pytest.mark.parametrize("bad", ["wide", float("nan"), -1.0, True and [], 0.0])
def test_an_unusable_size_never_shrinks_the_fence(bad):
    keys = ("mower_width_m", "mower_length_m", "mower_cutting_width_m")
    assert MowerOutline.from_limits(dict.fromkeys(keys, bad)) == MowerOutline()
    if bad != 0.0:  # an antenna exactly in the middle is a measurement
        antenna = {"antenna_ahead_m": bad, "antenna_right_m": 0.0}
        assert MowerOutline.from_limits(antenna).measured is (bad == -1.0)  # a metre behind


def test_the_start_check_and_the_drive_loop_ask_for_the_same_distance():
    limits = FenceLimits()
    yard = [[LatLng(latitude=a, longitude=b) for a, b in (ll(*p) for p in rect(-9, -9, 9, 9))]]
    fence = Containment(yard, [], limits.margin_m, limits.reaction_s)
    for speed in (0.0, 0.4, 0.8):
        edge = 9.0 - limits.margin_at(speed)
        for east, inside in ((edge - 0.05, True), (edge + 0.05, False)):
            lat, lon = ll(east, 0.0)
            here = LatLng(latitude=lat, longitude=lon)
            assert (fence.breach(lat, lon, speed) is None) is inside
            blocked = transit_blocker(yard, [], here, here, limits.margin_at(speed))
            assert (blocked is None) is inside


# ------------------------------------------------------------------ the plan


def plan(lawns, beds=(), zone=None, **kw):
    """(points as (east, north, mow), what the deck cuts) of a plan."""
    rings = [[ll(*p) for p in lawn] for lawn in lawns]
    zones = (
        [("zone", [ll(*p) for p in zone])] if zone else [(str(i), r) for i, r in enumerate(rings)]
    )
    points = plan_zones(zones, [[ll(*p) for p in b] for b in beds], yard=rings, **kw).points
    path = [(*en(p.lat, p.lng), p.mow) for p in points]
    legs = zip(path, path[1:], strict=False)
    cut = unary_union(
        [LineString([a[:2], b[:2]]).buffer(CUT / 2, cap_style=2) for a, b in legs if b[2]]
    )
    return path, cut


@pytest.mark.parametrize("lawn", LAWNS)
def test_passes_a_deck_apart_leave_nothing_out_of_what_they_can_reach(lawn):
    """The passes are 1.27 m apart, not 0.54, and lie along every level edge, so the deck
    still covers the whole area the antenna may be in."""
    lawns, beds = LAWNS[lawn]
    path, cut = plan(lawns, beds, edge_inset_m=2.0)
    reach = unary_union([Polygon(r) for r in lawns]).buffer(-2.02, join_style=2)
    for bed in beds:
        reach = reach.difference(Polygon(bed).buffer(2.02, join_style=2))
    assert reach.difference(cut.buffer(0.01)).area < 0.01 * reach.area
    heights = sorted({round(n, 3) for (_, n, mow) in path if mow})
    gaps = [b - a for a, b in zip(heights, heights[1:], strict=False)]
    assert 1.0 < max(gaps) <= MowerOutline().pass_spacing_m + 0.01


def test_the_path_keeps_its_distance_from_a_bed_with_sharp_corners():
    bed = [(0.0, 0.0), (6.0, 0.3), (0.0, 0.6)]
    path, _ = plan([rect(-14, -12, 14, 12)], [bed], edge_inset_m=2.5)
    line = LineString([p[:2] for p in path])
    assert line.distance(Polygon(bed)) > 2.48


def test_a_drawn_zone_is_mowed_alone_and_less_its_bed(rig5, tmp_path):
    lawn, bed, west = rect(-30, -20, 30, 20), rect(-16, -1, -15, 1), rect(-28, -18, -2, 18)
    rig5([lawn], [bed], outline=True)
    path = tmp_path / "map_configuration_v2.json"
    saved = json.loads(path.read_text())
    ring = [list(reversed(ll(*p))) for p in west]
    saved["zones"].append(
        {"zone_id": "west", "zone_type": "mow", "name": "West", "geometry": {"coordinates": [ring]}}
    )
    path.write_text(json.dumps(saved))

    zone = [(*en(w.lat, w.lon), w.blade_on) for w in mission_plan(["west"])[0]]
    assert len(zone) >= 8
    inset = FenceLimits().coverage_inset_m()
    legs = [LineString([a[:2], b[:2]]) for a, b in zip(zone, zone[1:], strict=False) if b[2]]
    cut = unary_union([leg.buffer(CUT / 2, cap_style=2) for leg in legs])
    assert Polygon(west).buffer(0.02).covers(cut)
    assert min(leg.distance(Polygon(bed)) for leg in legs) > inset - 0.05

    whole = [en(w.lat, w.lon) for w in mission_plan()[0]]
    assert max(e for e, _ in whole) > 10.0 > max(e for e, _, _ in zone)
    with pytest.raises(CoverageError, match="'gone' is not on the saved map"):
        mission_plan(["west", "gone"])
    with pytest.raises(CoverageError, match="exclusion zone"):
        mission_plan(["x0"])


def test_a_mowing_zone_and_a_lawn_too_small_say_so_and_name_the_missing_measurement():
    lawn = rect(-16, -10, 16, 10)
    with pytest.raises(CoverageError, match="too narrow to mow") as refused:
        plan([lawn], zone=rect(-10, -0.6, 10, 0.6))
    assert "antenna_ahead_m" in str(refused.value)
    with pytest.raises(CoverageError, match=r"more than 8\.7 m wide"):
        plan([rect(0, 0, 30, 7)])


def test_what_lies_behind_too_narrow_a_neck_is_named_never_dropped_silently():
    dumbbell = [(-20, -8), (-4, -8), (-4, -2), (4, -2), (4, -6), (16, -6)]
    dumbbell += [(16, 6), (4, 6), (4, 2), (-4, 2), (-4, 8), (-20, 8)]
    ring = [ll(*p) for p in dumbbell]
    done = plan_zones([("Front", ring)])
    assert done.lost == ["part of Front"] and done.share < 0.5
    assert "There is no way for the mower to part of Front" in done.summary()
    # Two lawns with no way between them: one job mows the larger, and says so.
    apart = [("Small", [ll(*p) for p in rect(0, 0, 12, 12)])]
    apart.append(("Large", [ll(*p) for p in rect(40, 0, 60, 20)]))
    assert plan_zones(apart).lost == ["Small"]


def test_a_plan_longer_than_a_mission_is_refused_not_cut_off(rig5):
    rig5([rect(0, 0, 60, 1500)], outline=True)
    with pytest.raises(CoverageError, match="a mission holds 2000"):
        mission_plan()
    with pytest.raises(CoverageError, match="more than 2000 passes"):
        plan([rect(0, 0, 60, 3000)])


def test_a_map_that_cannot_be_read_is_an_error_not_an_empty_plan(rig5, tmp_path):
    rig5([rect(0, 0, 30, 30)], outline=True)
    (tmp_path / "map_configuration_v2.json").write_text("{not json")
    with pytest.raises(CoverageError, match="cannot be read"):
        mission_plan()
