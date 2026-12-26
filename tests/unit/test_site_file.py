"""The property's site file (``/etc/lawnberry/site.env``) and where its values show up."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import httpx
import pytest

from backend.src.core.site import Site, read_site
from backend.src.main import app
from backend.src.models.mission import ObstacleHold
from backend.src.services import camera_ipc_client
from backend.src.services import peer_detector_service as detector_module
from backend.src.services.peer_detector_service import PeerDetectorService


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
