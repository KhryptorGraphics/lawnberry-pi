"""Teach-and-repeat only listens: its code has no way to command the mower.

Static proof (this file): no teach module imports or names anything that moves
the mower, engages the blade, cranks, authorises, clears an E-stop or starts a
mission. Runtime proof: ``tests/contract/test_teach_api.py`` runs whole sessions
with every method of the tractor, mission, navigation and autonomy services spied.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "backend" / "src"
TEACH_MODULES = sorted(
    [
        *SRC.glob("services/teach_*.py"),
        SRC / "api" / "routers" / "teach.py",
        SRC / "models" / "teach.py",
    ]
)

# A teach module may not import a module whose dotted path contains one of these.
FORBIDDEN_IMPORTS = (
    "tractor",
    "mission",
    "autonomy",
    "navigation_service",
    "navigation_ai",
    "navigation_feed",
    "safety",
    "drivers",
    "motor",
    "blade",
    "estop",
    "controller",
    "websocket_hub",
    "ai_inference",
    "perimeter_recorder",
    "schedule",
)
# ... nor use an identifier that contains one of these (calls, attributes, names).
FORBIDDEN_NAMES = (
    "tractor",
    "mission",
    "autonomy",
    "navigationservice",
    "start_ai",
    "lever",
    "throttle",
    "blade",
    "crank",
    "starter",
    "authoriz",
    "authoris",
    "estop",
    "emergency",
    "motor",
    "set_mode",
    "navigation_mode",
    "job_action",
    "return_home",
    "safe_stop",
)
# ``blade_on`` is a data key of a saved waypoint (always False), not a command.
ALLOWED_STRINGS = {"blade_on"}


def _imports(tree: ast.AST) -> list[str]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            found += [f"{base}.{alias.name}" for alias in node.names]
    return found


def _identifiers(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    return names


def test_the_teach_modules_are_all_here():
    names = {p.name for p in TEACH_MODULES}
    assert {"teach_service.py", "teach_geometry.py", "teach_store.py", "teach.py"} <= names
    assert all(p.is_file() for p in TEACH_MODULES)


@pytest.mark.parametrize("path", TEACH_MODULES, ids=lambda p: p.name)
def test_no_teach_module_imports_a_command_path(path):
    tree = ast.parse(path.read_text())
    bad = [
        name for name in _imports(tree) if any(word in name.lower() for word in FORBIDDEN_IMPORTS)
    ]
    assert bad == [], f"{path.name} imports {bad}"


@pytest.mark.parametrize("path", TEACH_MODULES, ids=lambda p: p.name)
def test_no_teach_module_names_a_command(path):
    tree = ast.parse(path.read_text())
    bad = sorted(
        name for name in _identifiers(tree) if any(word in name.lower() for word in FORBIDDEN_NAMES)
    )
    assert bad == [], f"{path.name} uses {bad}"
    # getattr(x, "start_mission") would dodge the identifier scan: check string literals too.
    strings = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and " " not in node.value.strip()  # single tokens only; prose is not code
    }
    bad = sorted(
        s for s in strings - ALLOWED_STRINGS if any(word in s.lower() for word in FORBIDDEN_NAMES)
    )
    assert bad == [], f"{path.name} has the string(s) {bad}"


def test_the_scan_would_catch_a_command():
    """The scan is not vacuous: a module that starts a mission fails it."""
    tree = ast.parse(
        "from ..services.mission_service import get_mission_service\n"
        "async def go(mid):\n"
        "    await get_mission_service().start_mission(mid)\n"
        "    getattr(svc, 'emergency_stop')()\n"
    )
    assert any("mission" in name for name in _imports(tree))
    assert {"start_mission", "get_mission_service"} <= _identifiers(tree)


def test_the_router_exposes_only_teach_routes():
    from backend.src.api.routers import teach

    paths = sorted((sorted(route.methods)[0], route.path) for route in teach.router.routes)
    assert paths == [
        ("DELETE", "/teach/recordings/{recording_id}"),
        ("GET", "/teach/recordings"),
        ("GET", "/teach/recordings/{recording_id}"),
        ("GET", "/teach/status"),
        ("POST", "/teach/discard"),
        ("POST", "/teach/pause"),
        ("POST", "/teach/recordings/{recording_id}/review"),
        ("POST", "/teach/recordings/{recording_id}/save"),
        ("POST", "/teach/resume"),
        ("POST", "/teach/start"),
        ("POST", "/teach/stop"),
    ]


def test_the_app_mounts_them_under_api_v2():
    from backend.src.main import app

    mounted = {path for path in app.openapi()["paths"] if "/teach" in path}
    assert "/api/v2/teach/start" in mounted and "/api/v2/teach/status" in mounted
    assert all(path.startswith("/api/v2/teach/") for path in mounted) and len(mounted) == 10
