"""Stop paths around the tractor service (review 3, items 1, 4, 5). SIM / fake bus only."""

import asyncio
import json

import pytest
from _tractor_fakes import alta_heard
from yielding_bus import LEFT, SAFE_TICKS, YieldingBus, retire, stalling_service

from backend.src.models import Position
from backend.src.models.mission import MissionWaypoint
from backend.src.safety.estop_handler import estop_active, trigger_emergency_stop
from backend.src.services import mission_service as mission_module
from backend.src.services import tractor_service as tractor_module
from backend.src.services.mission_service import MissionService
from backend.src.services.navigation_service import NavigationService
from backend.src.services.thor_link_service import ThorLinkService

FAR = MissionWaypoint(lat=40.01, lon=-75.0, blade_on=True)

# ----------------------------- item 4: Thor safe hold -----------------------------


@pytest.fixture
def svc(monkeypatch):
    service = alta_heard(tractor_module.TractorControlService(config={"enabled": True}))
    service._state.engine = tractor_module.EngineState.RUNNING
    service.stop_retry_interval_s = 0.05
    monkeypatch.setattr(tractor_module, "_tractor_service", service)
    service.authorize()
    return service


def _stale_link(service) -> ThorLinkService:
    now = [0.0]
    link = ThorLinkService(service, ("127.0.0.1", 9), clock=lambda: now[0])
    link.safe_hold, link._last_rx, link.plan = False, 0.0, object()
    now[0] = 5.0  # the last downlink is long past the timeout
    return link


async def test_thor_safe_hold_is_the_common_safe_stop_and_revokes(svc):
    bus = YieldingBus(svc)
    await svc.set_throttle(0.75)
    await svc.set_levers(0.8, 0.8)
    await svc.engage_blade(True)

    await _stale_link(svc).tick()

    await bus.assert_safe(0.05)  # levers neutral, PTO off AND throttle idle
    assert svc.state.authorized is False  # nothing re-engages on the next command
    assert not estop_active()


async def test_thor_safe_hold_pauses_a_running_mission(drive_rig):
    mission = await drive_rig.missions.create_mission("m", [FAR])
    await drive_rig.missions.start_mission(mission.id)
    await drive_rig.driving()

    await _stale_link(drive_rig.tractor).tick()

    status = drive_rig.missions.mission_statuses[mission.id]
    assert status.status == "paused" and "thor" in status.reason_detail.lower()
    await drive_rig.bus.assert_safe()


async def test_thor_safe_hold_with_a_dead_blade_relay_latches_and_keeps_retrying(svc):
    YieldingBus(svc)
    await svc.set_levers(0.8, 0.8)
    await svc.engage_blade(True)
    real_set, dead = svc.blade_pto.set, [True]

    def relay(on):
        if dead[0]:
            raise RuntimeError("gpio dead")
        real_set(on)

    svc.blade_pto.set = relay
    await _stale_link(svc).tick()
    assert estop_active()  # a blade that did not drop is escalated
    assert svc.stop_unconfirmed and svc.blade_pto.state is True

    dead[0] = False  # the relay answers again: the retry drops the blade by itself
    await asyncio.sleep(0.3)
    assert svc.blade_pto.state is False and svc.state.blade_engaged is False
    assert not svc.stop_unconfirmed


# ------------------- item 5: a second cancel during the mission's stop -------------------


async def test_a_second_cancel_during_the_final_stop_keeps_the_estop_escalation(drive_rig):
    mission = await drive_rig.missions.create_mission("m", [FAR])
    await drive_rig.missions.start_mission(mission.id)
    await drive_rig.driving()
    task = drive_rig.missions.mission_tasks[mission.id]
    drive_rig.bus.fail = {LEFT}  # the final stop will not be confirmed

    task.cancel()  # pause
    await asyncio.sleep(0)  # the task is now inside its finally-path stop
    task.cancel()  # abort after pause
    await asyncio.wait({task})

    assert task.cancelled()
    assert estop_active(), "the unconfirmed final stop was not escalated"
    drive_rig.bus.fail = set()


# -------------------- r18: a real mission, the real driver, an E-stop --------------------


@pytest.mark.parametrize("stall_s", [1.3, 2.5, 4.0])
async def test_estop_mid_mission_on_a_stalled_bus_ends_neutral(
    monkeypatch, tmp_path, request, stall_s
):
    ring = [[-75.01, 39.99], [-74.99, 39.99], [-74.99, 40.02], [-75.01, 40.02]]
    zone = {"zone_id": "yard", "zone_type": "boundary", "geometry": {"coordinates": [ring]}}
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps({"zones": [zone]}))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    tractor, chip = stalling_service(monkeypatch)
    request.addfinalizer(lambda: retire(tractor, chip))
    tractor.stop_retry_interval_s = 0.1
    nav = NavigationService()
    nav.navigation_state.current_position = Position(latitude=40.0, longitude=-75.0)
    nav.navigation_state.heading = 0.0
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)
    mission = await missions.create_mission("m", [FAR])
    await missions.start_mission(mission.id)
    for _ in range(150):
        await asyncio.sleep(0.02)
        if tractor.state.moving:
            break
    assert tractor.state.moving
    await asyncio.sleep(0.3)

    chip.stall(stall_s)  # the next pulse (a mission tick) stalls
    await asyncio.sleep(0.25)
    result = await trigger_emergency_stop("test")
    assert result["status"] in ("partial", "emergency_stop")
    for _ in range(140):
        await asyncio.sleep(0.05)
        if not tractor.stop_pending and chip.last() == SAFE_TICKS:
            break
    await asyncio.sleep(0.3)
    assert chip.last() == SAFE_TICKS
    assert missions.mission_statuses[mission.id].status == "paused"
    state = tractor.state
    assert (state.left_lever, state.right_lever, state.throttle) == (0.0, 0.0, 0.0)
