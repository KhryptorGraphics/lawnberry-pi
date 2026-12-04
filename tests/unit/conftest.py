"""Unit tests configuration for pytest.

This file ignores legacy or superseded test modules that conflict with
integration tests due to identical module basenames.
"""

# Prevent pytest from collecting this legacy file, which conflicts in module
# name with tests/integration/test_auth_security_levels.py
import sys
from pathlib import Path

# Ensure compat stubs are importable for optional deps (bcrypt, pyotp, google, psutil)
stub_path = Path(__file__).resolve().parents[2] / "backend" / "src" / "compat_stubs"
if str(stub_path) not in sys.path:
    sys.path.insert(0, str(stub_path))

collect_ignore = [
    "test_auth_security_levels.py",
]


# ----------------------- yielding-bus rig (review 2) -----------------------

import asyncio  # noqa: E402
import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
from yielding_bus import YieldingBus  # noqa: E402


@pytest.fixture
async def drive_rig(monkeypatch, tmp_path):
    """Real mission + navigation + tractor services on a yielding bus, ready to drive."""
    from backend.src.models import Position
    from backend.src.services import mission_service as mission_module
    from backend.src.services import tractor_service as tractor_module
    from backend.src.services.mission_service import MissionService
    from backend.src.services.navigation_service import NavigationService
    from backend.src.services.tractor_service import TractorControlService

    ring = [[-75.01, 39.99], [-74.99, 39.99], [-74.99, 40.02], [-75.01, 40.02]]
    zone = {"zone_id": "yard", "zone_type": "boundary", "geometry": {"coordinates": [ring]}}
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps({"zones": [zone]}))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))

    tractor = TractorControlService(config={"enabled": True})
    bus = YieldingBus(tractor)
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    tractor.authorize()
    tractor.state.engine = tractor_module.EngineState.RUNNING
    nav = NavigationService()
    nav.navigation_state.current_position = Position(latitude=40.0, longitude=-75.0)
    nav.navigation_state.heading = 0.0
    monkeypatch.setattr(NavigationService, "_instance", nav)
    missions = MissionService(nav)
    monkeypatch.setattr(mission_module, "_mission_service_instance", missions)
    monkeypatch.setattr(mission_module, "get_mission_service", lambda *a, **k: missions)

    async def driving(timeout: float = 3.0) -> None:
        """Wait until the levers are off neutral and the PTO is engaged."""
        deadline = asyncio.get_running_loop().time() + timeout
        while not (tractor.state.moving and tractor.blade_pto.state):
            assert asyncio.get_running_loop().time() < deadline, "the mission never drove"
            await asyncio.sleep(0.02)

    yield SimpleNamespace(tractor=tractor, bus=bus, nav=nav, missions=missions, driving=driving)
    for task in list(missions.mission_tasks.values()):
        task.cancel()
    if nav._ai_task is not None:
        nav._ai_task.cancel()
    await asyncio.sleep(0.05)


@pytest.fixture
async def rig5(monkeypatch, tmp_path):
    """Review 5's rig (``nav_rig5.py``): call it with boundary rings to get services + plant."""
    import nav_rig5

    built: list[SimpleNamespace] = []

    def make(boundaries, exclusions=(), **plant_kw) -> SimpleNamespace:
        built.append(nav_rig5.build(monkeypatch, tmp_path, boundaries, exclusions, **plant_kw))
        return built[-1]

    yield make
    for sim in built:
        for task in list(sim.missions.mission_tasks.values()):
            task.cancel()
        if sim.nav._ai_task is not None:
            sim.nav._ai_task.cancel()
    await asyncio.sleep(0.05)
