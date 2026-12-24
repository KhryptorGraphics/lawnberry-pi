"""Run a script with the real backend in it, in a process and a folder of its own.

For tests that need the whole app as it starts (lifespan, telemetry loop, camera service's socket)
without leaving its singletons behind for the next test.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]


def run_with_the_backend(script: str, folder: Path, **extra_env: str) -> dict[str, Any]:
    """Run ``script`` (a file) in ``folder``; returns the ``report.json`` it wrote there."""
    shutil.copytree(REPO / "config", folder / "config")
    for name in ("data", "logs"):
        (folder / name).mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LAWNBERRY_", "HALOW_"))}
    env.update(
        PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]),
        SIM_MODE="1",
        OPERATOR_AUTH_REQUIRED="0",
        GLOBAL_RATE_LIMIT_RATE="1000000",
        GLOBAL_RATE_LIMIT_BURST="1000000",
        LAWNBERRY_DATA_DIR=str(folder / "data"),
        LAWNBERRY_CONFIG_DIR=str(folder / "config"),
        DB_PATH=str(folder / "data" / "lawnberry.db"),
        **extra_env,
    )
    done = subprocess.run(
        [sys.executable, script], cwd=folder, env=env, capture_output=True, text=True, timeout=240
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads((folder / "report.json").read_text())
