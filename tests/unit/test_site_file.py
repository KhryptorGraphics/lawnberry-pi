"""The property's site file (``/etc/lawnberry/site.env``), its readers, and where its values show
up. The boards' own programs import nothing from the backend, so each has a reader of its own."""

from __future__ import annotations

import importlib.util
import logging
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import httpx
import pytest

from backend.src.core.site import Site, read_site
from backend.src.main import app
from backend.src.models.mission import ObstacleHold
from backend.src.services import camera_ipc_client
from backend.src.services import peer_detector_service as detector_module
from backend.src.services.peer_detector_service import PeerDetectorService

REPO = Path(__file__).resolve().parents[2]


def test_without_a_file_the_first_property_applies(tmp_path):
    assert read_site(str(tmp_path / "site.env")) == Site()


def test_an_unusable_line_is_logged_by_place_and_the_rest_applies(tmp_path, caplog):
    path = tmp_path / "site.env"
    path.write_text(
        "# the second property\n"
        'GPU_HOST_NAME="Shed box"  # what the dashboard calls it\n'
        "MOWER_NAME=../Two\n"
        "PI_ADDRESS=10.0.0.5 # on the house network\n"
        "secret pasted here\n"
        'ALTA_ACCESS_POINT="Pi Zero 2 W,10.0.0.6,pizero-halow"\n'
    )
    with caplog.at_level(logging.WARNING):
        got = read_site(str(path))

    assert got == Site(
        gpu_host_name="Shed box", pi_address="10.0.0.5", alta_access_point_address="10.0.0.6"
    )
    assert "line 5" in caplog.text and "MOWER_NAME" in caplog.text
    assert "../Two" not in caplog.text and "secret pasted" not in caplog.text


def _panel(name: str) -> ModuleType:
    path = REPO / "panels" / name / name / "sitefile.py"
    spec = importlib.util.spec_from_file_location(f"{name}_sitefile", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _watchdog(path: str) -> str:
    """The Alta's access point as its radio watchdog, a script without ``.py``, reads it."""
    script = REPO / "hardware" / "halow" / "alta-pi" / "halow-watchdog"
    module: dict = {}
    exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), module)
    return module["access_points"](path)[0]


def _shell(path: str, key: str, built_in: str) -> str:
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", '. scripts/site_file.sh; site_address "$@"', "-"]
        + [key, built_in],
        cwd=REPO,
        env={"LAWNBERRY_SITE_FILE": path, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


#: The Alta's address and its access point's in ``text``; None: the built-in one stays.
@pytest.mark.parametrize(
    ("text", "alta", "access_point"),
    [
        (None, None, None),
        (
            "ALTA_ADDRESS=10.0.0.5\nALTA_ACCESS_POINT=Shed AP,10.0.0.6,shed\n",
            "10.0.0.5",
            "10.0.0.6",
        ),
        (
            '  ALTA_ADDRESS = "10.0.0.5"  # by the shed\r\nALTA_ACCESS_POINT="Shed, 10.0.0.6 , x"',
            "10.0.0.5",
            "10.0.0.6",
        ),
        (
            "ALTA_ADDRESS=10.0.0.5 # was .7\nALTA_ACCESS_POINT=a,10.0.0.6,b # c\n",
            "10.0.0.5",
            "10.0.0.6",
        ),
        ("ALTA_ADDRESS=10.0.0.4\nALTA_ADDRESS=10.0.0.5\nALTA_ADDRESS=\n", "10.0.0.5", None),
        # The last value counts, also when it is of no use; a line that cannot be read does not.
        ("ALTA_ACCESS_POINT=a,10.0.0.6,b\nALTA_ACCESS_POINT=junk\n", None, None),
        ('ALTA_ACCESS_POINT=a,10.0.0.6,b\nALTA_ACCESS_POINT="a,10.0.0.7,b\n', None, "10.0.0.6"),
        ("ALTA_ACCESS_POINT=,10.0.0.6,b\n", None, "10.0.0.6"),
        # The panels compare addresses with what their interfaces hold: a name is of no use.
        ("ALTA_ADDRESS=alta.shed\nALTA_ACCESS_POINT=Shed AP,ap.shed,shed\n", None, None),
        ("#ALTA_ADDRESS=10.0.0.5\nALTA_ADDRESS=# later\nALTA_ACCESS_POINT=\n", None, None),
        ('ALTA_ADDRESS="10.0.0.5\nALTA_ACCESS_POINT="a,10.0.0.6,b" c\n', None, None),
        ("ALTA_ADDRESS=10.0.0.5;reboot\nALTA_ACCESS_POINT=10.0.0.6\n", None, None),
        ("ALTA_ADDRESS=a,10.0.0.5,b\nALTA_ACCESS_POINT=a,b,10.0.0.6,c\n", None, None),
        ("OLD_ALTA_ADDRESS=10.0.0.5\nexport ALTA_ACCESS_POINT=a,10.0.0.6,b\n", None, None),
    ],
)
def test_every_reader_of_the_file_takes_the_same_from_it(tmp_path, text, alta, access_point):
    path = tmp_path / "site.env"
    if text is not None:
        path.write_bytes(text.encode())
    path = str(path)
    first = Site()
    alta = alta or first.alta_address
    access_point = access_point or first.alta_access_point_address
    net, board, pi = _panel("netpanel"), _panel("altapanel"), _panel("pi5panel")
    lan = ("ALTA_ADDRESS", first.alta_address)
    base = ("ALTA_ACCESS_POINT", first.alta_access_point_address)
    named = ("ALTA_ACCESS_POINT", ("first", first.alta_access_point_address))

    assert {
        "backend": read_site(path).alta_address,
        "netpanel": net.address(net.read_site(path), *lan),
        "altapanel": board.address(board.read_site(path), *lan),
        "installers": _shell(path, *lan),
    } == dict.fromkeys(("backend", "netpanel", "altapanel", "installers"), alta)
    assert {
        "backend": read_site(path).alta_access_point_address,
        "netpanel": net.access_point_address(net.read_site(path), *base),
        "altapanel": board.access_point(board.read_site(path), *named)[1],
        "pi5panel": pi.access_point(pi.read_site(path), *named)[1],
        "watchdog": _watchdog(path),
        "installers": _shell(path, *base),
    } == dict.fromkeys(
        ("backend", "netpanel", "altapanel", "pi5panel", "watchdog", "installers"), access_point
    )


def test_an_access_point_without_a_name_keeps_the_built_in_one(tmp_path):
    path = tmp_path / "site.env"
    path.write_text("ALTA_ACCESS_POINT=,10.0.0.6,b\n")

    for name in ("altapanel", "pi5panel"):
        panel = _panel(name)
        found = panel.access_point(panel.read_site(str(path)), "ALTA_ACCESS_POINT", ("first", "x"))
        assert found == ("first", "10.0.0.6")


def test_an_installer_says_that_it_cannot_read_the_file(tmp_path):
    folder = tmp_path / "site.env"
    folder.mkdir()

    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", ". scripts/site_file.sh; site_address PI_ADDRESS x"],
        cwd=REPO,
        env={"LAWNBERRY_SITE_FILE": str(folder), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )

    assert (result.returncode, result.stdout) == (0, "x\n")
    assert result.stderr == f"WARNING: cannot read {folder}: PI_ADDRESS is the built-in value\n"


@pytest.mark.asyncio
async def test_the_dashboard_answers_name_the_gpu_machine(tmp_path, monkeypatch):
    site_file = tmp_path / "site.env"
    site_file.write_text('GPU_HOST_NAME="Shed box"\n')
    monkeypatch.setenv("LAWNBERRY_SITE_FILE", str(site_file))
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(camera_ipc_client, "SOCKET_PATH", str(tmp_path / "no-camera.sock"))
    monkeypatch.setattr(
        detector_module, "_peer_detector_service", PeerDetectorService({}, sim=True)
    )
    monkeypatch.setattr(app.state, "thor_link", None, raising=False)
    monkeypatch.setattr(app.state, "thor_link_error", None, raising=False)

    answers = {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for path in (
            "/api/v2/thor/link",
            "/api/v2/thor/uploads",
            "/api/v2/ai/detectors",
            "/api/v2/ops/inventory",
        ):
            answers[path] = (await client.get(path)).json().get("gpu_host_name")
    hold = ObstacleHold(run="thor_plan", cause="sensor", detail="x", since=datetime.now(UTC))
    answers["obstacle hold"] = hold.gpu_host_name

    assert answers == dict.fromkeys(answers, "Shed box")
