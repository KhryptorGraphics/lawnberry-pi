"""Review 5, item 4: the fence margin round exclusion zones and the room needed to stop.

Ported from ``temp/review5`` r2_fence.py and r2b_breach.py onto ``nav_rig5``. SIM only.
"""

import pytest
from nav_rig5 import ll, rect, until

from backend.src.models import LatLng
from backend.src.models.mission import MissionWaypoint
from backend.src.nav.fence_limits import FenceLimits, fence_margin_m
from backend.src.nav.geofence_validator import Containment, transit_blocker
from backend.src.safety.estop_handler import estop_active, latch_reason
from backend.src.services.mission_service import MissionRefused

YARD, BED = rect(-15, -10, 15, 10), rect(-2, -2, 2, 2)


def _ring(pts) -> list[LatLng]:
    return [LatLng(latitude=ll(e, n)[0], longitude=ll(e, n)[1]) for e, n in pts]


def _pt(e: float, n: float) -> LatLng:
    return _ring([(e, n)])[0]


def test_the_margin_in_force_is_the_base_plus_the_distance_to_stop():
    assert fence_margin_m(0.5, 0.0, 1.0) == 0.5
    assert fence_margin_m(0.5, 0.4, 1.0) == pytest.approx(0.9)
    assert fence_margin_m(0.5, -0.4, 1.0) == pytest.approx(0.9)  # a speed, not a direction
    limits = FenceLimits.from_limits({})
    assert (limits.clearance_m, limits.reaction_s) == (0.5, 1.0)
    assert limits.margin_at(0.8) - limits.reach_m == pytest.approx(1.3)
    tuned = FenceLimits.from_limits({"geofence_margin_m": 0.8, "geofence_reaction_s": 0.5})
    assert tuned.margin_at(0.4) - tuned.reach_m == pytest.approx(1.0)


def test_an_exclusion_zone_has_the_same_margin_outwards():
    """r2: a point 0.01 m outside a flower bed passed."""
    fence = Containment([_ring(YARD)], [_ring(BED)], margin_m=0.5)
    assert "exclusion" in fence.breach(*ll(2.0, 0.0))  # on its edge
    assert "exclusion" in fence.breach(*ll(2.01, 0.0))
    assert "exclusion" in fence.breach(*ll(2.4, 0.0))
    assert fence.breach(*ll(2.6, 0.0)) is None
    assert fence.breach(*ll(14.4, 0.0)) is None  # the boundary margin is unchanged
    assert "boundary" in fence.breach(*ll(14.6, 0.0))


def test_the_margin_grows_with_the_commanded_speed():
    fence = Containment([_ring(YARD)], [_ring(BED)], margin_m=0.5, reaction_s=1.0)
    assert fence.breach(*ll(14.2, 0.0)) is None  # standing 0.8 m inside
    assert "boundary" in fence.breach(*ll(14.2, 0.0), speed_mps=0.4)  # needs 0.9 m at 0.4 m/s
    assert fence.breach(*ll(14.0, 0.0), speed_mps=0.4) is None
    assert "exclusion" in fence.breach(*ll(2.8, 0.0), speed_mps=0.4)
    assert fence.breach(*ll(3.0, 0.0), speed_mps=0.4) is None


def test_a_leg_that_passes_inside_an_exclusion_zones_margin_is_blocked():
    yard, bed = [_ring(YARD)], [_ring(BED)]
    assert "exclusion" in transit_blocker(yard, bed, _pt(-8, 2.3), _pt(8, 2.3), 0.5)
    assert transit_blocker(yard, bed, _pt(-8, 2.7), _pt(8, 2.7), 0.5) is None
    assert "crosses" in transit_blocker(yard, bed, _pt(-8, 0), _pt(8, 0), 0.5)


async def test_a_mission_whose_leg_skirts_a_bed_inside_the_margin_is_refused(rig5):
    sim = rig5([YARD], [BED], e=-8.0, n=2.6, heading=90.0)
    await sim.plant.idle(1.0)
    lat, lon = ll(8.0, 2.6)  # 0.6 m off the bed: clear of 0.5 m, not of 0.5 + 0.4 m/s x 1 s
    mission = await sim.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=True, speed=50)]
    )
    with pytest.raises(MissionRefused) as refused:
        await sim.missions.start_mission(mission.id)
    assert refused.value.reason == "geofence" and "exclusion" in str(refused.value)
    assert not sim.tractor.state.moving


async def test_a_parked_mower_inside_the_margin_of_its_first_leg_is_refused(rig5):
    sim = rig5([YARD], e=14.3, n=0.0, heading=270.0)  # 0.7 m inside: fine standing still
    await sim.plant.idle(1.0)
    lat, lon = ll(0.0, 0.0)
    mission = await sim.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=True, speed=50)]
    )
    with pytest.raises(MissionRefused) as refused:
        await sim.missions.start_mission(mission.id)
    assert refused.value.reason == "geofence" and "0.9 m" in str(refused.value)


@pytest.mark.parametrize("speed", [50, 60])
@pytest.mark.parametrize("tau", [0.0, 0.5, 1.0, 1.5])
async def test_a_wrong_heading_is_stopped_inside_the_boundary_despite_lever_lag(rig5, tau, speed):
    """r2b: the IMU is 90 degrees off, so the mission drives at the fence. With 1.5 s of
    lever lag the stopped antenna ended 0.12 m OUTSIDE the boundary."""
    sim = rig5([rect(-10, -10, 10, 10)], heading=90.0, tau=tau)
    plant = sim.plant
    plant.imu_err = -90.0  # it believes it faces north
    await plant.idle(1.0)
    lat, lon = ll(0.0, 8.0)
    mission = await sim.missions.create_mission(
        "m", [MissionWaypoint(lat=lat, lon=lon, blade_on=True, speed=speed)]
    )
    await sim.missions.start_mission(mission.id)
    status = sim.missions.mission_statuses[mission.id]
    assert await until(lambda: estop_active() or status.status != "running", plant, 90.0)
    assert estop_active() and latch_reason().startswith("geofence")
    await plant.coast(6.0)  # the wheels follow the neutral levers with the lag
    state = sim.tractor.state
    assert not state.moving and not state.blade_engaged
    assert status.status == "paused" and status.pause_reason == "geofence"
    assert abs(plant.e) < 10.0 and abs(plant.n) < 10.0, (plant.e, plant.n)
