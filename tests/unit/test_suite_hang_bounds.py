"""A hung test fails and says where; it must not hold the run (audit review 3, TOOL3-01).

``scripts/run_tests_shuffled.py --seed 202 --mode item`` once sat for 11 minutes in the teardown of
an async generator fixture, and nothing in the repository bounded it: no per-test timeout, no job
timeout. CI would have waited for GitHub's six-hour limit and given no verdict. The bounds are
checked here against the hang they are meant to cut:

* the suite's own ``timeout`` (pytest-timeout, ``pyproject.toml``) fails the stalled test with the
  stacks of every thread, and the run goes on;
* a test that is *meant* to run for hours (the opt-in 8 h soak) is exempt from it.

(The finish branch also bounded the IBT-4 stand-down teardown; that test and its platform were
deleted with the IBT-4 driver, owner decision D4.)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _pytest(tmp_path: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """A real pytest process under the repository's own ``pyproject.toml`` configuration."""
    environment = {**os.environ, "SIM_MODE": "1", **env}
    environment.pop("PYTEST_ADDOPTS", None)
    environment.pop("PYTEST_TIMEOUT", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-c", str(REPO / "pyproject.toml"), "-o", "addopts="]
        + ["--rootdir", str(tmp_path), "-p", "no:cacheprovider", "-W", "ignore", "-q"]
        + ["--tb=short", *args],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


HANGING_TEARDOWN = textwrap.dedent(
    """
    import asyncio
    import pytest_asyncio

    @pytest_asyncio.fixture
    async def platform():
        yield "ready"
        await asyncio.sleep(3600)  # a teardown that never returns, like the one that stalled

    async def test_a_uses_the_fixture(platform):
        assert platform == "ready"

    async def test_b_runs_after_the_hang():
        assert True
    """
)


def test_a_hang_in_an_async_fixture_teardown_fails_that_test_and_the_run_goes_on(tmp_path):
    (tmp_path / "test_probe.py").write_text(HANGING_TEARDOWN)

    done = _pytest(tmp_path, "--timeout=3", str(tmp_path / "test_probe.py"))

    out = done.stdout + done.stderr
    assert "unrecognized arguments: --timeout" not in out, (
        "pytest-timeout is not installed in this environment: install the project's "
        "dependencies (`uv sync --frozen --all-extras --dev`)"
    )
    assert done.returncode == 1, out
    assert "Timeout (>3.0s) from pytest-timeout" in out
    assert "1 error" in out and "2 passed" in out, "the test after the hang must still run"


def test_the_shipped_bound_is_a_real_one(tmp_path):
    """The ``timeout`` of ``pyproject.toml``, as pytest itself resolves it, is finite and short."""
    (tmp_path / "test_probe.py").write_text(
        "def test_probe(request):\n    print('BOUND=' + str(request.config.getini('timeout')))\n"
    )

    done = _pytest(tmp_path, "-s", str(tmp_path / "test_probe.py"))

    assert done.returncode == 0, done.stdout + done.stderr
    raw = re.search(r"BOUND=(\S*)", done.stdout).group(1)
    bound = float(raw) if raw else 0.0  # nothing configured: pytest-timeout's own default is off
    # 0 disables it; the slowest test is 14 s, so anything past 15 minutes is no bound at all
    assert 0 < bound <= 900, f"timeout = {raw!r}: the suite has no per-test bound"


def test_the_opt_in_8_hour_soak_is_not_cut_off_by_the_suite_bound(tmp_path):
    probe = tmp_path / "probe_markers.py"
    probe.write_text(
        "def pytest_collection_modifyitems(items):\n"
        "    for item in items:\n"
        "        marker = item.get_closest_marker('timeout')\n"
        "        print('TIMEOUT_MARKER', item.name, marker.args if marker else None)\n"
    )

    done = _pytest(
        tmp_path,
        "--collect-only",
        "-s",
        "-p",
        "probe_markers",
        str(REPO / "tests" / "soak" / "test_8hour_operation.py"),
        PYTHONPATH=os.pathsep.join([str(tmp_path), str(REPO)]),
    )

    assert done.returncode == 0, done.stdout + done.stderr
    assert "TIMEOUT_MARKER test_long_soak_8h (0,)" in done.stdout
