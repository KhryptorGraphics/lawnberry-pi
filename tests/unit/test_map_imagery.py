"""Locally hosted NAIP imagery: tile maths, cutting, the download job and its limits.

No network: the fetcher is replaced by one that paints a picture.
"""

from __future__ import annotations

import asyncio
import io
import math
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.src.api.routers import map_imagery as mi


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(mi, "_job", mi._Job())
    return tmp_path


def _picture(colour=(40, 160, 60), side=1024) -> bytes:
    image = Image.new("RGB", (side, side), colour)
    # A marker in the top-left tile only, so a mis-cut is visible.
    for px in range(20):
        image.putpixel((px, px), (255, 255, 255))
    out = io.BytesIO()
    image.save(out, "JPEG")
    return out.getvalue()


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(mi.router, prefix="/api/v2")
    return TestClient(app)


def test_tile_maths_matches_the_standard_scheme():
    # Washington Monument at zoom 19 (the XYZ scheme every web map uses).
    assert mi.lonlat_to_tile(-77.0353, 38.8895) == (149953, 200578)
    minx, miny, maxx, maxy = mi.tile_bounds_3857(149953, 200578)
    assert math.isclose(maxx - minx, 2 * math.pi * 6378137.0 / 2**19)
    assert math.isclose(maxy - miny, maxx - minx)
    lon, lat = mi._tile_lonlat(149953, 200578)
    assert lon <= -77.0353 and lat >= 38.8895  # the corner is north-west of the point


def test_blocks_are_aligned_and_cover_the_box():
    blocks = mi.blocks_for_bbox(-77.0360, 38.8890, -77.0346, 38.8900)
    assert blocks and all(x % 4 == 0 and y % 4 == 0 for x, y in blocks)
    x, y = mi.lonlat_to_tile(-77.0353, 38.8895)
    assert (x // 4 * 4, y // 4 * 4) in blocks


def test_slice_block_writes_16_tiles_in_the_right_places(data_dir):
    written, size = mi.slice_block(_picture(), 400, 800)
    assert written == 16 and size > 0
    assert mi.tile_path(400, 800).exists() and mi.tile_path(403, 803).exists()
    top_left = Image.open(mi.tile_path(400, 800))
    other = Image.open(mi.tile_path(401, 800))
    assert top_left.size == (256, 256)
    assert sum(top_left.getpixel((5, 5))) > 600  # the marker
    assert sum(other.getpixel((5, 5))) < 400


def test_blank_or_wrong_size_pictures_are_refused(data_dir):
    with pytest.raises(mi.ImageryError, match="no picture"):
        mi.slice_block(_blank(), 0, 0)
    with pytest.raises(mi.ImageryError, match="not 1024"):
        mi.slice_block(_picture(side=512), 0, 0)
    with pytest.raises(mi.ImageryError, match="did not answer with a picture"):
        mi.slice_block(b"<html>error</html>", 0, 0)
    assert not mi.tiles_dir().exists()


def _blank() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (1024, 1024), (0, 0, 0)).save(out, "JPEG")
    return out.getvalue()


def test_download_job_writes_tiles_and_records_the_region(data_dir, monkeypatch):
    calls = []

    async def fake(bounds, side):
        calls.append((bounds, side))
        return _picture()

    monkeypatch.setattr(mi, "_fetcher", fake)
    bbox = [-77.0360, 38.8890, -77.0346, 38.8900]
    blocks = mi.blocks_for_bbox(*bbox)
    asyncio.run(mi.run_download(bbox, blocks))

    assert mi._job.state == "done" and mi._job.blocks_done == len(blocks)
    assert len(calls) == len(blocks) and all(side == 1024 for _b, side in calls)
    body = _client().get("/api/v2/map/imagery").json()
    region = body["regions"][0]
    assert region["tiles"] == len(blocks) * 16 and region["bytes"] > 0
    west, south, east, north = region["bbox"]
    assert west <= bbox[0] and south <= bbox[1] and east >= bbox[2] and north >= bbox[3]
    assert body["source"]["licence"].startswith("Public domain")
    assert body["tile_url_template"] == "/map-tiles/naip/{z}/{x}/{y}.jpg"

    # A repeat download fetches nothing: every block is already on disk.
    calls.clear()
    asyncio.run(mi.run_download(bbox, blocks))
    assert calls == [] and mi._job.state == "done"


def test_a_failed_fetch_ends_the_job_as_failed_with_the_reason(data_dir, monkeypatch):
    async def broken(bounds, side):
        raise mi.ImageryError("The imagery server could not be reached: timeout")

    monkeypatch.setattr(mi, "_fetcher", broken)
    asyncio.run(mi.run_download([0.0, 0.0, 0.001, 0.001], [(0, 0)]))
    assert mi._job.state == "failed" and "could not be reached" in mi._job.error
    assert _client().get("/api/v2/map/imagery").json()["regions"] == []


def test_one_failed_block_stops_the_others(data_dir, monkeypatch):
    started = []

    async def flaky(bounds, side):
        started.append(bounds)
        if len(started) == 1:
            raise mi.ImageryError("The imagery server could not be reached: timeout")
        await asyncio.sleep(0.2)
        return _picture()

    monkeypatch.setattr(mi, "CONCURRENCY", 1)
    monkeypatch.setattr(mi, "_fetcher", flaky)
    blocks = [(0, 0), (4, 0), (8, 0), (12, 0)]
    asyncio.run(mi.run_download([0.0, 0.0, 0.001, 0.001], blocks))
    assert mi._job.state == "failed" and "could not be reached" in mi._job.error
    # The block already waiting may begin, but it is cancelled mid-fetch; the rest never start.
    assert len(started) <= 2
    assert not mi.tiles_dir().exists()


@pytest.mark.parametrize(
    "bbox",
    [
        [1, 2, 3],
        [-77.0, 38.9, -77.1, 39.0],  # west > east
        [-77.1, 39.0, -77.0, 38.9],  # south > north
        [-77.1, 38.9, -77.0, 95.0],  # latitude out of range
        [-200.0, 0.0, 1.0, 1.0],  # longitude out of range
    ],
)
def test_download_route_refuses_bad_boxes(data_dir, bbox):
    response = _client().post("/api/v2/map/imagery/download", json={"bbox": bbox})
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "bbox"
    assert mi._job.state == "idle"


def test_download_route_refuses_an_area_over_the_limit(data_dir):
    response = _client().post(
        "/api/v2/map/imagery/download", json={"bbox": [-77.10, 38.80, -77.00, 38.90]}
    )
    assert response.status_code == 422 and "too large" in response.json()["detail"]


def test_download_route_refuses_a_second_job(data_dir):
    mi._job.state = "running"
    response = _client().post(
        "/api/v2/map/imagery/download", json={"bbox": [-77.0360, 38.8890, -77.0346, 38.8900]}
    )
    assert response.status_code == 409


def test_download_route_starts_one_job(data_dir, monkeypatch):
    async def fake(bounds, side):
        return _picture()

    monkeypatch.setattr(mi, "_fetcher", fake)
    with _client() as client:
        response = client.post(
            "/api/v2/map/imagery/download", json={"bbox": [-77.0360, 38.8890, -77.0346, 38.8900]}
        )
        assert response.status_code == 202 and response.json()["job"]["state"] == "running"
        for _ in range(100):
            if client.get("/api/v2/map/imagery").json()["job"]["state"] != "running":
                break
            time.sleep(0.05)
        body = client.get("/api/v2/map/imagery").json()
    assert body["job"]["state"] == "done" and len(body["regions"]) == 1


def test_the_upstream_is_a_fixed_public_host():
    # The client never supplies a URL: a path-injection or SSRF boundary.
    assert mi.WMS_URL.startswith("https://imagery.nationalmap.gov/")
    assert "bbox" in mi.DownloadRequest.model_fields and len(mi.DownloadRequest.model_fields) == 1
