"""``tests/conftest.py`` hands every test a clean auth facade and E-stop latch.

The failed-login counter of ``auth_service`` used to make tests depend on their predecessors
(audit review of PR #20): five failures lock ``admin`` out, so ``test_password_authentication_*``
failed after the tests that fail logins. ``scripts/run_tests_shuffled.py`` found it; these tests
keep the fix honest. (The finish branch also reset the legacy ``/control/drive`` drive-block window
and the IBT-4 blade service; both were deleted with the differential platform, D4.)
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# The facade's attributes, as the reset in tests/conftest.py knows them. A new one that is not in
# this tuple is state the reset does not clear: add it there and here.
FACADE_ATTRIBUTES = (
    "_core",
    "config",
    "active_sessions",
    "_initialized",
    "_failed_attempts",
    "_invalidated_session_ids",
)


def _dirty_the_auth_facade():
    from backend.src.services.auth_service import auth_service

    auth_service._failed_attempts["admin"] = 99
    auth_service.active_sessions["admin"] = [object()]
    auth_service._invalidated_session_ids.add("session-1")
    auth_service._initialized = True
    auth_service.config.session_timeout_minutes = 1
    return auth_service


def test_the_reset_clears_the_failed_login_counter_and_the_rest_of_the_facade(reset_shared_state):
    from backend.src.models.auth_security_config import AuthSecurityConfig

    auth_service = _dirty_the_auth_facade()

    reset_shared_state()

    assert auth_service._failed_attempts == {}
    assert auth_service.active_sessions == {}
    assert auth_service._invalidated_session_ids == set()
    assert auth_service._initialized is False
    assert auth_service.config == AuthSecurityConfig()


async def test_a_locked_out_user_is_let_in_again_after_the_reset(reset_shared_state):
    # The symptom: five failures locked "admin" out for every later test of the process.
    from backend.src.services.auth_service import AuthenticationError, auth_service

    auth_service._failed_attempts["admin"] = 5
    with pytest.raises(AuthenticationError, match="Too many attempts"):
        await auth_service.authenticate_password("admin", "x")

    reset_shared_state()

    with pytest.raises(AuthenticationError, match="Invalid credentials"):  # no longer locked out
        await auth_service.authenticate_password("admin", "x")


def test_the_facade_has_no_state_the_reset_does_not_know():
    from backend.src.services.auth_service import auth_service

    assert set(vars(auth_service)) == set(FACADE_ATTRIBUTES), (
        "auth_service has state tests/conftest.py::reset_shared_backend_state does not reset: "
        "reset it there and list it in FACADE_ATTRIBUTES"
    )


# A throw-away test module run by a real pytest process with tests/conftest.py loaded as a
# plugin, so what is checked is the autouse fixtures and not just the function they call.
PROBE = textwrap.dedent(
    """
    import sys

    def test_0_a_test_that_never_touches_the_backend_does_not_get_it_imported():
        assert "backend.src.services.auth_service" not in sys.modules

    def test_1_leaves_the_shared_state_dirty():
        from backend.src.safety import estop_handler
        from backend.src.services.auth_service import auth_service

        auth_service._failed_attempts["admin"] = 99
        auth_service.active_sessions["admin"] = [object()]
        from backend.src.core.globals import _safety_state

        _safety_state["emergency_stop_active"] = True  # a latch an E-stop test left set
        assert estop_handler.estop_active()

    def test_2_starts_clean_whatever_the_test_before_it_did():
        from backend.src.safety import estop_handler
        from backend.src.services.auth_service import auth_service

        assert auth_service._failed_attempts == {}
        assert auth_service.active_sessions == {}
        assert not estop_handler.estop_active()
    """
)


def test_every_test_starts_clean_because_the_autouse_fixtures_run(tmp_path):
    probe = tmp_path / "test_probe.py"
    probe.write_text(PROBE)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(REPO / "tests"), str(REPO)]),
        "SIM_MODE": "1",
    }
    env.pop("PYTEST_ADDOPTS", None)

    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider"]
        + ["-p", "no:randomly", "-o", "addopts=", "-W", "ignore", "-q", "--tb=short", str(probe)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
    assert "3 passed" in done.stdout
