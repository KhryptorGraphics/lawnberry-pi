"""The backend unit offers no ``reload`` (finish audit BL-05, ported as F12).

``systemctl reload`` sent SIGHUP, which makes uvicorn exit WITHOUT the lifespan shutdown, so the
shutdown that stops autonomy and parks the tractor never ran. The unit has no reload verb; a
restart (SIGTERM) is the only way to apply a change.
"""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UNIT = ROOT / "systemd" / "lawnberry-backend.service"


def _directives() -> list[str]:
    lines = [line.strip() for line in UNIT.read_text().splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def test_the_backend_unit_has_no_reload_verb():
    directives = _directives()
    assert not [d for d in directives if d.startswith("ExecReload")], directives
    comments = "\n".join(
        line.strip() for line in UNIT.read_text().splitlines() if line.strip().startswith("#")
    )
    assert "NO ExecReload" in comments and "systemctl restart" in comments
    assert any(d.startswith("ExecStart=") and "--workers 1" in d for d in directives)
    assert "KillSignal=SIGTERM" in directives


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize(("sig", "shutdown_runs"), [(signal.SIGTERM, True), (signal.SIGHUP, False)])
def test_uvicorn_runs_the_lifespan_shutdown_on_sigterm_but_not_on_sighup(
    tmp_path, sig, shutdown_runs
):
    """Why the unit must not offer ``reload``: its SIGHUP skips the lifespan shutdown (the park)."""
    pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    marker = tmp_path / "marker"
    (tmp_path / "hup_app.py").write_text(
        textwrap.dedent(
            """
            import os
            from contextlib import asynccontextmanager

            from fastapi import FastAPI


            @asynccontextmanager
            async def lifespan(app):
                yield
                open(os.environ["MARKER"], "w").write("shutdown ran")


            app = FastAPI(lifespan=lifespan)
            """
        )
    )
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "hup_app:app", "--port", str(port), "--workers", "1"],
        cwd=tmp_path,
        env={**os.environ, "MARKER": str(marker)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), 0.2):
                break
            assert proc.poll() is None, "uvicorn exited before it listened"
            time.sleep(0.1)
        else:
            pytest.fail("uvicorn never listened")
        proc.send_signal(sig)
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert marker.exists() is shutdown_runs, (sig, proc.returncode)
