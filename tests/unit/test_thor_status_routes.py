"""GET /api/v2/thor/link and /thor/uploads, and the link fence against the saved map (WP9.7)."""

import json

import httpx
import pytest

from backend.src.main import app
from backend.src.services.thor_link_wiring import FenceSettings, compare_fence_with_saved_map

SQUARE = [(39.99, -75.01), (39.99, -74.99), (40.01, -74.99), (40.01, -75.01)]


def _save_map(data_dir, boundary, exclusions=()):
    def zone(zone_id, kind, ring):
        coords = [[lon, lat] for lat, lon in ring] + [[ring[0][1], ring[0][0]]]
        return {"zone_id": zone_id, "zone_type": kind, "geometry": {"coordinates": [coords]}}

    zones = [zone("yard", "boundary", boundary)]
    zones += [zone(f"x{i}", "exclusion", ring) for i, ring in enumerate(exclusions)]
    (data_dir / "map_configuration_v2.json").write_text(json.dumps({"zones": zones}))


def test_the_link_fence_is_compared_vertex_for_vertex_with_the_saved_map(tmp_path):
    _save_map(tmp_path, SQUARE)
    here = str(tmp_path)
    fence = FenceSettings(boundary=SQUARE)
    assert compare_fence_with_saved_map(fence, here)["equal"] is True
    rotated_reversed = FenceSettings(boundary=list(reversed(SQUARE[1:] + SQUARE[:1])))
    assert compare_fence_with_saved_map(rotated_reversed, here)["equal"] is True

    moved = [(39.99, -75.01), (39.99, -74.98), (40.01, -74.99), (40.01, -75.01)]
    assert compare_fence_with_saved_map(FenceSettings(boundary=moved), here) == {
        "equal": False,
        "reason": "the link's boundary is not the saved boundary",
    }
    hole = [(40.0, -75.0), (40.0, -74.999), (40.001, -74.999)]
    with_hole = FenceSettings(boundary=SQUARE, no_go=[hole])
    assert compare_fence_with_saved_map(with_hole, here)["equal"] is False
    assert compare_fence_with_saved_map(None, here)["equal"] is None
    assert compare_fence_with_saved_map(fence, str(tmp_path / "empty"))["equal"] is None


@pytest.mark.asyncio
async def test_link_and_upload_routes_report_an_off_link(monkeypatch, tmp_path):
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))  # no thor_link.yaml: off
    app.state.thor_link = None
    app.state.thor_link_error = None
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        link = (await client.get("/api/v2/thor/link")).json()
        uploads = await client.get("/api/v2/thor/uploads")

    assert link["running"] is False and link["enabled"] is False and link["fresh"] is False
    assert link["geofence"] == {"equal": None, "reason": "the link has no geofence"}
    assert link["detections"]["reason"].startswith("camera geometry not measured")
    assert uploads.status_code == 200 and isinstance(uploads.json()["tasks"], list)
