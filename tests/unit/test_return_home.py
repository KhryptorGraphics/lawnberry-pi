"""Return to base (R7), from the Home saved on the map to the mower standing on it.

Closed loop on ``nav_rig5`` (real loops, real sensor feed, fake clock), started and read the
way the operator does: the map route, ``POST /navigation/return``, ``GET
/navigation/status``. Every drive also checks the blade relay on every tick. SIM only.
"""

import json
import math

import httpx
import pytest
from nav_rig5 import LAT0, LON0, M_LAT, M_LON, ll, rect, save_home, until

from backend.src.main import app
from backend.src.models import NavigationMode
from backend.src.models.tractor_control import EngineState
from backend.src.nav.coverage_route import TransitRouter
from backend.src.nav.home_route import HomeError, load_home
from backend.src.safety.estop_handler import estop_active, latch_estop, latch_reason
from backend.src.safety.safety_triggers import get_safety_trigger_manager
from backend.src.services import navigation_home
from backend.src.services.weather_service import weather_service

YARD, BED = rect(-15, -15, 15, 15), rect(-3, 3, 3, 6)
L_SHAPE = [(-15, -10), (15, -10), (15, 0), (0, 0), (0, 10), (-15, 10)]
MARGIN = 0.5  # what a standing mower keeps: the rig's code default, for a mower without a deck


async def api(method: str, path: str, body=None) -> dict:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.request(method, f"/api/v2{path}", json=body)
    assert response.status_code == 200, response.text
    return response.json()


async def ask() -> dict:
    return await api("POST", "/navigation/return")


async def report() -> dict:
    return (await api("GET", "/navigation/status"))["return_home"]


async def finished(sim, seconds: float = 600.0) -> dict:
    assert await until(lambda: not sim.nav.returning_home(), sim.plant, seconds)
    state = sim.tractor.state
    assert not state.moving and not state.blade_engaged and state.throttle == 0.0
    return await report()


def edge_distance(log, box) -> float:
    """How close the antenna came to the outline of an axis-aligned box."""

    def one(e: float, n: float) -> float:
        (e0, n0), _, (e1, n1), _ = box
        out = math.hypot(max(e0 - e, 0.0, e - e1), max(n0 - n, 0.0, n - n1))
        return out or min(e - e0, e1 - e, n - n0, n1 - n)

    return min(one(row[1], row[2]) for row in log)


def never_mowed(sim) -> bool:
    return not any(row[5] for row in sim.plant.log)


# ------------------------------------------------------------------------- the drive


async def test_home_saved_through_the_map_route_is_found_and_reached(rig5, tmp_path):
    """The reviewer's case: Home on the map, and the answer was "No home position set"."""
    sim = rig5([YARD], heading=90.0, tau=1.0)
    await sim.plant.idle(1.0)
    lat, lon = ll(-4, 11)
    marker = {"marker_id": "m1", "marker_type": "home", "is_home": True, "metadata": {}}
    marker["position"] = {"latitude": lat, "longitude": lon}
    zones = json.loads((tmp_path / "map_configuration_v2.json").read_text())["zones"]
    await api("PUT", "/map/configuration", {"zones": zones, "markers": [marker]})

    answer = await ask()
    assert answer["status"] == "returning", answer
    during = await api("GET", "/navigation/status")
    assert during["mode"] == "return_home" and during["active"] is True
    assert during["return_home"]["state"] == "returning"
    ended = await finished(sim)
    assert ended["state"] == "arrived" and "Home is reached" in ended["detail"], ended
    assert math.dist((sim.plant.e, sim.plant.n), (-4, 11)) < 0.6
    assert never_mowed(sim) and not estop_active()
    after = await api("GET", "/navigation/status")
    assert after["mode"] == "idle" and after["active"] is False


@pytest.mark.parametrize("tau", [0.0, 1.5])
async def test_the_way_goes_round_a_flower_bed(rig5, tmp_path, tau):
    """The straight line crosses the bed: it used to be refused."""
    sim = rig5([YARD], [BED], heading=180.0, tau=tau)
    save_home(tmp_path, 0, 11)
    await sim.plant.idle(1.0)
    assert (await ask())["status"] == "returning"
    ended = await finished(sim)
    assert ended["state"] == "arrived" and ended["legs"] >= 3, (ended, latch_reason())
    assert math.dist((sim.plant.e, sim.plant.n), (0, 11)) < 0.6
    assert edge_distance(sim.plant.log, BED) > MARGIN and never_mowed(sim)


async def test_the_way_in_a_concave_yard_never_cuts_the_notch(rig5, tmp_path):
    sim = rig5([L_SHAPE], e=12.0, n=-5.0, heading=0.0, tau=1.0)
    save_home(tmp_path, -4, 8)
    await sim.plant.idle(1.0)
    assert (await ask())["status"] == "returning"
    assert (await finished(sim))["state"] == "arrived", latch_reason()
    assert edge_distance(sim.plant.log, rect(0, 0, 15, 10)) > MARGIN and never_mowed(sim)


async def test_a_mower_and_a_home_near_the_fence_do_not_drive_along_its_margin(rig5, tmp_path):
    """Both stand where a leg may just be driven (0.9 m). The straight line between them
    leaves no room for lag and noise: the fence would latch the E-stop on the way."""
    sim = rig5([YARD], e=-12.0, n=-14.0, heading=0.0, tau=1.5)
    sim.plant.noise = 0.02
    save_home(tmp_path, 12, -14)
    await sim.plant.idle(1.0)
    assert (await ask())["status"] == "returning"
    assert (await finished(sim))["state"] == "arrived", latch_reason()
    middle = [row for row in sim.plant.log if abs(row[1]) < 8.0]
    assert edge_distance(middle, YARD) > 1.0 and never_mowed(sim)


async def test_the_real_machine_keeps_its_deck_off_the_bed_and_the_fence(rig5, tmp_path):
    yard = rect(-30, -30, 30, 30)
    sim = rig5([yard], [BED], outline=True, heading=180.0, tau=1.0, n=-10.0)
    save_home(tmp_path, 0, 20)
    await sim.plant.idle(1.0)
    assert (await ask())["status"] == "returning"
    assert (await finished(sim, 1200.0))["state"] == "arrived", latch_reason()
    keep = sim.nav.fence.margin_at(0.0)
    assert edge_distance(sim.plant.log, BED) > keep and edge_distance(sim.plant.log, yard) > keep


async def test_home_is_read_from_the_map_each_time(rig5, tmp_path):
    sim = rig5([YARD])
    save_home(tmp_path, 0, 6)
    await sim.plant.idle(1.0)
    await ask()
    await finished(sim)
    save_home(tmp_path, 0, -6)
    await ask()
    assert (await finished(sim))["state"] == "arrived"
    assert abs(sim.plant.n + 6.0) < 0.6


# ------------------------------------------------------------------- refused before moving


async def refused(sim, reason: str, *words: str) -> None:
    """Asking for a return is refused for this reason, in these words, and nothing moves."""
    answer = await ask()
    assert answer["status"] == "rejected" and answer["reason"] == reason, answer
    assert answer["detail"].startswith("Cannot return to base: ")
    assert all(word in answer["detail"] for word in words), answer["detail"]
    await sim.plant.idle(2.0)
    assert not sim.nav.returning_home() and not sim.tractor.state.moving
    assert (await api("GET", "/navigation/status"))["mode"] == "idle"


async def test_without_a_saved_home_it_says_so(rig5):
    sim = rig5([YARD])
    await sim.plant.idle(1.0)
    await refused(sim, "invalid_state", "no Home is saved", "Maps page")


@pytest.mark.parametrize(
    ("home", "words"),
    [
        ((0, 40), "Home is outside the mowing boundary"),
        ((0, 4), "Home is inside an exclusion zone"),
        ((0, 14.5), "Home is closer than 0.9 m to the mowing boundary"),
        ((0, 6.5), "Home is closer than 0.9 m to the mowing boundary or an exclusion zone"),
    ],
)
async def test_a_home_the_mower_may_not_stand_on_is_named(rig5, tmp_path, home, words):
    sim = rig5([YARD], [BED])
    save_home(tmp_path, *home)
    await sim.plant.idle(1.0)
    await refused(sim, "geofence", words, "move Home on the Maps page")


async def test_a_mower_too_close_to_the_edge_is_named(rig5, tmp_path):
    sim = rig5([YARD], n=14.4)
    save_home(tmp_path, 0, 0)
    await sim.plant.idle(1.0)
    await refused(sim, "geofence", "the mower is closer than 0.9 m", "by hand")


@pytest.mark.parametrize(
    "yard",
    [
        [rect(-10, -10, 10, 10), rect(20, -10, 40, 10)],  # two lawns that do not touch
        [rect(-10, -10, 10, 10), rect(10, -1, 20, 1), rect(20, -10, 40, 10)],  # a 2 m passage
    ],
)
async def test_no_way_at_all_is_said_plainly(rig5, tmp_path, yard):
    sim = rig5(yard)
    save_home(tmp_path, 30, 0)
    await sim.plant.idle(1.0)
    await refused(sim, "geofence", "there is no way home", "by hand")


async def test_an_unreadable_map_is_refused(rig5, tmp_path):
    sim = rig5([YARD])
    await sim.plant.idle(1.0)
    (tmp_path / "map_configuration_v2.json").write_text("{")
    await refused(sim, "geofence", "saved map")


async def test_a_flat_battery_refuses_a_return_and_rain_does_not(rig5, tmp_path, monkeypatch):
    """Rain forbids mowing, and going home is what a person wants then."""
    sim = rig5([YARD])
    save_home(tmp_path, 0, 6)
    await sim.plant.idle(1.0)
    triggers = get_safety_trigger_manager()
    triggers.trigger_low_battery(11.4, 11.5)
    await refused(sim, "low_battery", "battery is low (11.4 V)")
    triggers.clear_low_battery()
    monkeypatch.setattr(
        weather_service,
        "get_planning_advice",
        lambda current: {"advice": "no-mow", "reasons": ["rain 3 mm"]},
    )
    assert (await ask())["status"] == "returning"
    assert (await finished(sim))["state"] == "arrived"


# ----------------------------------------------------------------- the attestation and the blade


def attest(tractor) -> None:
    from backend.src.services.tractor_attestation import attestation_sentence

    tractor.attest(attestation_sentence(5.0), 5.0, client="test", user=None)


async def test_one_attestation_covers_every_leg_and_none_refuses_the_start(rig5, tmp_path):
    """It answered "returning" without one, and with one stopped before the second leg."""
    sim = rig5([YARD], [BED])
    save_home(tmp_path, 0, 11)
    await sim.plant.idle(1.0)
    sim.tractor.arm_attestation(5.0)
    await refused(sim, "attestation_required", "attestation")
    attest(sim.tractor)
    assert (await ask())["status"] == "returning"
    ended = await finished(sim)
    assert ended["state"] == "arrived" and ended["legs"] >= 3, ended
    await refused(sim, "attestation_required")  # one attestation, one return


async def test_a_blade_engaged_by_hand_goes_off_before_the_mower_moves(rig5, tmp_path):
    sim = rig5([YARD])
    save_home(tmp_path, 0, 11)
    await sim.plant.idle(1.0)
    sim.tractor.attach_blade_permit("navigation", sim.nav.blade_permit)
    await sim.tractor.engage_blade(True)
    assert sim.tractor.state.blade_engaged
    asked = len(sim.plant.log)
    assert (await ask())["status"] == "returning"
    assert await until(lambda: sim.tractor.state.moving, sim.plant, 10.0)
    refusal = await sim.tractor.engage_blade(True)
    assert refusal["status"] != "ok" and "return to base" in refusal["reason"]
    assert (await finished(sim))["state"] == "arrived"
    assert not any(row[5] for row in sim.plant.log[asked:])
    assert sim.nav.blade_permit() is None  # the blade is the operator's again


# ------------------------------------------------------------------------- ended on the way


async def under_way(rig5, tmp_path, **plant_kw):
    sim = rig5([YARD], n=-10.0, **plant_kw)
    save_home(tmp_path, 0, 11)
    await sim.plant.idle(1.0)
    assert (await ask())["status"] == "returning"
    assert await until(lambda: sim.plant.n > -7.0, sim.plant, 60.0)
    return sim


async def stays_put(sim) -> None:
    """Nothing starts again by itself, and the mower is well short of Home."""
    await sim.plant.coast(8.0)
    assert not sim.tractor.state.moving and sim.plant.n < 5.0 and never_mowed(sim)
    assert sim.nav.navigation_state.navigation_mode != NavigationMode.RETURN_HOME


async def test_a_lost_fix_holds_then_ends_the_return(rig5, tmp_path):
    sim = await under_way(rig5, tmp_path)
    sim.plant.gps_mode = "single"
    lost = sim.plant.t
    assert await until(lambda: not sim.tractor.state.moving, sim.plant, 2.0)
    assert sim.plant.t - lost <= 0.5
    ended = await finished(sim, 20.0)
    assert ended["state"] == "stopped" and "RTK" in ended["detail"], ended
    sim.plant.gps_mode = "fixed"
    await stays_put(sim)


async def test_an_engine_that_stops_ends_the_return(rig5, tmp_path):
    sim = await under_way(rig5, tmp_path)
    sim.tractor.state.engine = EngineState.OFF
    ended = await finished(sim, 5.0)
    assert ended["state"] == "stopped" and "engine" in ended["detail"], ended
    sim.tractor.state.engine = EngineState.RUNNING
    await stays_put(sim)


@pytest.mark.parametrize("how", ["stop", "pause"])
async def test_the_operator_ends_it_with_stop_or_pause(rig5, tmp_path, how):
    """A pause answered "idle" while the mower drove on."""
    sim = await under_way(rig5, tmp_path)
    assert (await api("POST", f"/navigation/{how}"))["status"] == "stopped"
    ended = await finished(sim, 5.0)
    assert ended["state"] == "stopped" and "operator" in ended["detail"], ended
    await stays_put(sim)


async def test_the_estop_ends_it(rig5, tmp_path):
    sim = await under_way(rig5, tmp_path)
    await sim.tractor.emergency_stop("test")
    ended = await finished(sim, 5.0)
    assert ended["state"] == "stopped" and "emergency stop" in ended["detail"], ended
    await stays_put(sim)


async def test_a_turn_that_would_lose_the_heading_ends_it(rig5, tmp_path):
    """Without an IMU the heading is the course of travel, and a pivot ends it."""
    sim = rig5([YARD], n=-10.0, imu="off")
    save_home(tmp_path, 11, -4)
    await sim.plant.hand_drive(8.0, 0.5, 0.5)
    assert (await ask())["status"] == "returning"
    ended = await finished(sim, 120.0)
    assert ended["state"] == "stopped" and "turn on the spot" in ended["detail"], ended


async def test_a_mower_that_does_not_move_ends_it(rig5, tmp_path):
    sim = await under_way(rig5, tmp_path)
    sim.plant.physics = lambda dt: None  # the wheels turn on the spot
    ended = await finished(sim, 30.0)
    assert ended["state"] == "stopped" and "mov" in ended["detail"], ended


async def test_an_unexpected_error_ends_it_safely(rig5, tmp_path, monkeypatch):
    sim = rig5([YARD])
    save_home(tmp_path, 0, 11)
    await sim.plant.idle(1.0)

    async def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(sim.nav, "drive_caller_leg", broken)
    assert (await ask())["status"] == "returning"
    ended = await finished(sim, 5.0)
    assert ended["state"] == "stopped" and "boom" in ended["detail"], ended
    assert sim.nav.navigation_state.navigation_mode == NavigationMode.IDLE


@pytest.mark.parametrize("how", ["stop", "estop", "mission"])
async def test_what_happens_while_the_way_is_planned_counts(rig5, tmp_path, monkeypatch, how):
    """Planning runs off the event loop: a stop in that moment must not be lost."""
    sim = rig5([YARD])
    save_home(tmp_path, 0, 11)
    await sim.plant.idle(1.0)
    real = sim.nav._plan_home

    async def slow():
        legs = await real()
        if how == "stop":
            await api("POST", "/navigation/stop")
        elif how == "estop":
            latch_estop("test")
        else:
            await api("POST", "/navigation/start")
        return legs

    monkeypatch.setattr(sim.nav, "_plan_home", slow)
    answer = await ask()
    assert answer["status"] == "rejected", answer
    wanted = {"stop": "operator", "estop": "estop", "mission": "another_mission_active"}
    assert answer["reason"] == wanted[how] and not sim.nav.returning_home()


async def test_planning_does_not_hold_up_the_event_loop(rig5, tmp_path, monkeypatch):
    import threading

    planned_in = []
    plan = navigation_home.plan_home_route

    def spy(*args):
        planned_in.append(threading.current_thread())
        return plan(*args)

    monkeypatch.setattr(navigation_home, "plan_home_route", spy)
    sim = rig5([YARD])
    save_home(tmp_path, 0, 11)
    await sim.plant.idle(1.0)
    await ask()
    assert planned_in and planned_in[0] is not threading.main_thread()


# ---------------------------------------------------------------------------- reading Home


def _map(tmp_path, **config) -> str:
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps(config))
    return str(tmp_path)


def _marker(lat, lon, **kw) -> dict:
    return {"marker_type": "custom", "position": {"latitude": lat, "longitude": lon}, **kw}


def test_home_is_the_point_the_map_page_shows(tmp_path):
    zone = {"zone_type": "home", "geometry": {"type": "Point", "coordinates": [-75.1, 40.1]}}
    assert load_home(str(tmp_path)) is None  # no map at all
    assert load_home(_map(tmp_path, zones=[], markers=[_marker(1, 2)])) is None
    assert load_home(_map(tmp_path, zones=[zone])) == (40.1, -75.1)  # latitude first
    # The page shows the marker when the map holds both.
    both = _map(tmp_path, zones=[zone], markers=[_marker(40.2, -75.2, is_home=True)])
    assert load_home(both) == (40.2, -75.2)
    flagged = _marker(40.3, -75.3, metadata={"is_home": True})
    assert load_home(_map(tmp_path, markers=[flagged])) == (40.3, -75.3)


@pytest.mark.parametrize("lat", [None, "north", float("nan")])
def test_a_home_without_a_position_is_an_error_not_a_missing_home(tmp_path, lat):
    broken = _map(tmp_path, markers=[_marker(lat, -75.0, is_home=True)])
    with pytest.raises(HomeError, match="no usable position"):
        load_home(broken)


def test_the_way_joins_the_region_first_and_never_leaves_the_reach():
    from shapely.geometry import LineString, box

    reach, region = box(0, 0, 20, 10), box(1, 1, 19, 9)
    router = TransitRouter(region, corner_clearance_m=0.2)
    via = router.route_from_edge((2.0, 0.2), (18.0, 0.2), reach)
    assert via == [(2.0, 1.2), (18.0, 1.2)]
    assert reach.covers(LineString([(2.0, 0.2), *via, (18.0, 0.2)]))
    assert router.route_from_edge((2.0, 5.0), (18.0, 5.0), reach) == []
    assert router.route_from_edge((2.0, -1.0), (18.0, 5.0), reach) is None


# ------------------------------------------------------------------------- the AI loop's frame


async def test_the_ai_loops_frame_starts_at_home_and_a_stand_in_is_named(rig5, tmp_path):
    sim = rig5([YARD], e=3.0, n=4.0)
    await sim.plant.idle(1.0)
    assert sim.nav._select_ai_datum() == pytest.approx((LAT0 + 4 / M_LAT, LON0 + 3 / M_LON))
    assert (await sim.nav.get_navigation_status())["ai_datum_source"] == "mower_position"
    save_home(tmp_path, 0, 11)
    assert sim.nav._select_ai_datum() == pytest.approx(ll(0, 11))
    assert sim.nav.ai_datum_source == "home"
