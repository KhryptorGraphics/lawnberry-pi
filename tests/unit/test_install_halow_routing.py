"""scripts/install_halow_routing.sh: a new routing file takes this property's access point.

The real script runs under a real bash with a stub ``id`` (it installs as root); the site file and
the target are temp files (``LAWNBERRY_SITE_FILE``, ``HALOW_ROUTING_FILE``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
INSTALLER = REPO / "scripts" / "install_halow_routing.sh"
SHIPPED = REPO / "systemd" / "halow-pi5" / "halow-routing.pi5"
BASH = shutil.which("bash") or "/usr/bin/bash"


def install(tmp_path: Path, site: str | None) -> tuple[subprocess.CompletedProcess[str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "id").write_text("#!/bin/sh\necho 0\n")
    (bin_dir / "id").chmod(0o755)
    if site is not None:
        (tmp_path / "site.env").write_text(site)
    target = tmp_path / "halow-routing"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "LAWNBERRY_SITE_FILE": str(tmp_path / "site.env"),
        "HALOW_ROUTING_FILE": str(target),
    }
    result = subprocess.run(
        [BASH, str(INSTALLER)], capture_output=True, text=True, env=env, timeout=60
    )
    return result, target


@pytest.mark.parametrize(
    ("site", "peer"),
    [
        (None, None),  # no site file: the shipped file, the first property's
        ("SITE_NAME=home\n#PI_ACCESS_POINT=a,10.0.0.9,b\n", None),
        ('PI_ACCESS_POINT="Some AP, 10.0.0.9, shed-halow"  # the Pi joins it\n', "10.0.0.9"),
    ],
)
def test_the_new_file_names_this_propertys_access_point(tmp_path, site, peer):
    result, target = install(tmp_path, site)

    assert result.returncode == 0, result.stderr
    shipped = SHIPPED.read_text()
    if peer:
        shipped = shipped.replace("HALOW_PEER_ADDR=192.168.1.36", f"HALOW_PEER_ADDR={peer}")
    assert target.read_text() == shipped


@pytest.mark.parametrize(
    "site",
    ["PI_ACCESS_POINT=10.0.0.9\n", 'PI_ACCESS_POINT="Porch,10.0.0.9,porch-halow\n'],
    ids=["no name", "a quote is missing"],
)
def test_a_typo_in_the_access_point_installs_nothing(tmp_path, site):
    result, target = install(tmp_path, site)

    assert result.returncode != 0 and "PI_ACCESS_POINT" in result.stderr
    assert not target.exists(), "the first property's address must not stand in for a typo"
