"""Global test configuration for LawnBerry Pi v2."""

import asyncio
import importlib
import os
import sys
from pathlib import Path

import pytest
import pytest_asyncio

collect_ignore = [
    "unit/test_health_endpoints.py",
    # Avoid module name collision with integration/test_auth_security_levels.py
    "unit/test_auth_security_levels.py",
]


def pytest_ignore_collect(collection_path, config):  # pragma: no cover - hook signature
    try:
        str(collection_path)
        return collection_path.match(
            "tests/unit/test_health_endpoints.py"
        ) or collection_path.match("tests/unit/test_auth_security_levels.py")
    except AttributeError:
        return False


# Ensure repository root on sys.path for 'backend' imports and compat stubs
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Make optional dependency stubs importable in all tests (bcrypt, pyotp, google, psutil)
compat_stubs = ROOT / "backend" / "src" / "compat_stubs"


def _ensure_optional_dependency(module_name: str) -> None:
    if module_name in sys.modules:
        return
    try:
        importlib.import_module(module_name)
        return
    except ImportError:
        if compat_stubs.exists():
            stub_path = str(compat_stubs)
            if stub_path not in sys.path:
                sys.path.insert(0, stub_path)
            importlib.import_module(module_name)


for optional_module in ("bcrypt", "pyotp", "google", "jwt", "psutil", "timezonefinder"):
    try:
        _ensure_optional_dependency(optional_module)
    except ImportError:
        # Allow missing optional dependencies when no stub is present.
        pass

# Ensure SIM_MODE=1 for all tests unless explicitly overridden
os.environ.setdefault("SIM_MODE", "1")
# Operator auth on write endpoints is secure-by-default in production; disable it
# for the suite so existing contract tests can call writes without a token.
os.environ.setdefault("OPERATOR_AUTH_REQUIRED", "0")
os.environ.setdefault("GLOBAL_RATE_LIMIT_RATE", "1000")
os.environ.setdefault("GLOBAL_RATE_LIMIT_BURST", "10000")
os.environ.setdefault("AUTH_RATE_LIMIT_WINDOW", "60")
os.environ.setdefault("AUTH_RATE_LIMIT_MAX_ATTEMPTS", "1000")
os.environ.setdefault("AUTH_LOCKOUT_FAILURES", "1000")
os.environ.setdefault("AUTH_LOCKOUT_SECONDS", "0")


# ---- process-wide state that one test must not leave for the next ----------------------------
# `auth_service` (backend/src/services/auth_service.py, the facade the auth-level unit tests use)
# counts failed logins per user in `_failed_attempts`; five failures lock the user out ("Too many
# attempts"), so test_password_authentication_* failed whenever the tests that fail logins ran
# before them (found with scripts/run_tests_shuffled.py, which is how to check this still holds).
#
# Only modules the test run has already imported are touched: a reset must not import the
# backend for a test that never uses it. tests/unit/test_conftest_isolation.py proves the reset
# and fails when the facade grows state this does not reset.
def reset_shared_backend_state() -> None:
    """Put the auth facade's counters and sessions back to their start."""
    auth = sys.modules.get("backend.src.services.auth_service")
    if auth is not None:
        facade = auth.auth_service
        facade._failed_attempts.clear()
        facade.active_sessions.clear()
        facade._invalidated_session_ids.clear()
        facade._initialized = False
        facade.config = auth.AuthSecurityConfig()


@pytest.fixture(autouse=True)
def _isolate_shared_backend_state():
    reset_shared_backend_state()


def _clear_network_budgets() -> None:
    """Empty the global limiter's buckets and refill the WebSocket handshake budget.

    Every test client is the same peer, so one test's requests and handshakes must not spend the
    next one's budget (a route's own tests drain its bucket and the next test gets a 429). Only
    modules the run has already imported are touched.
    """
    policy = sys.modules.get("backend.src.core.ws_policy")
    if policy is not None:
        policy.ws_registry.reset_budgets()
    main = sys.modules.get("backend.src.main")
    layer = getattr(getattr(main, "app", None), "middleware_stack", None)
    for _ in range(64):  # the middleware stack is a linked chain: walk it, bounded
        if layer is None:
            return
        buckets = getattr(layer, "_buckets", None)
        if type(layer).__name__ == "GlobalRateLimiter" and isinstance(buckets, dict):
            buckets.clear()
        layer = getattr(layer, "app", None)


@pytest.fixture(autouse=True)
def _isolate_network_budgets():
    _clear_network_budgets()


@pytest.fixture(autouse=True)
def _nav_singleton_carries_no_samples_or_guard_into_the_next_test():
    module = sys.modules.get("backend.src.services.navigation_service")
    nav = getattr(getattr(module, "NavigationService", None), "_instance", None)
    if nav is not None:
        nav._imu_stamp = nav._gps_stamp = None
        nav.obstacle_guard = None
    hub_module = sys.modules.get("backend.src.services.websocket_hub")
    hub = getattr(hub_module, "websocket_hub", None)
    if hub is not None:
        hub._telemetry_cache = None  # current_telemetry() serves a 0.5 s shared sample
    yield


@pytest.fixture
def reset_shared_state():
    """The reset the autouse fixture above runs, for a test that wants to call it itself."""
    return reset_shared_backend_state


@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment variables and configurations."""
    # Ensure simulation mode for tests
    os.environ["SIM_MODE"] = "1"
    # Set test database path if needed
    os.environ.setdefault("DB_PATH", ":memory:")
    # Reduce log noise in tests
    os.environ.setdefault("LOG_LEVEL", "WARNING")

    # Make rate limiters permissive for testing
    os.environ["GLOBAL_RATE_LIMIT_RATE"] = "1000"
    os.environ["GLOBAL_RATE_LIMIT_BURST"] = "10000"
    os.environ["AUTH_RATE_LIMIT_WINDOW"] = "60"
    os.environ["AUTH_RATE_LIMIT_MAX_ATTEMPTS"] = "1000"
    os.environ["AUTH_LOCKOUT_FAILURES"] = "1000"
    os.environ["AUTH_LOCKOUT_SECONDS"] = "0"

    print("CONFTEST: Set rate limiting environment variables")

    yield

    # Cleanup if necessary
    pass


@pytest.fixture(scope="session")
def _estop_latch_store(tmp_path_factory):
    """A throwaway database for the persisted latch, so tests never touch data/."""
    from backend.src.core.persistence import PersistenceLayer

    return PersistenceLayer(str(tmp_path_factory.mktemp("estop") / "latch.db"))


@pytest.fixture(autouse=True)
def _reset_estop_latch(_estop_latch_store):
    """The E-stop latch is process-global and persistent; never leak it between tests."""
    from backend.src.safety import estop_handler
    from backend.src.safety.safety_triggers import get_safety_trigger_manager

    def _reset():
        estop_handler.unlatch_estop()
        estop_handler._pending_edge = None  # F15: an edge the latch writer could not take
        estop_handler._persist_error = None  # F15: why the last latch write did not land
        estop_handler._persist_future = None
        triggers = get_safety_trigger_manager()
        triggers._active.clear()
        triggers._sync_robot_state()  # RobotState.active_interlocks is process-global too

    estop_handler._latch_store = _estop_latch_store
    _reset()
    yield
    _reset()


@pytest_asyncio.fixture
async def test_client():
    """Create a test client for the FastAPI application."""
    import httpx

    from backend.src.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
