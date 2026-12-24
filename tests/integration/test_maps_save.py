"""Saving the map: which zones fit together, a failed write, and round trips.

Coordinates are metres east and north of a point, so a zone reads as it would be drawn.
"""

import asyncio
import json
import math

import httpx
import pytest

from backend.src.api.routers import maps
from backend.src.main import app
from backend.src.nav.zone_coverage import load_zone_rings

URL = "/api/v2/map/configuration"
LAT0, LON0 = 40.0, -75.0
KY = 111_320.0
KX = KY * math.cos(math.radians(LAT0))


def rect(e0, n0, e1, n1):
    return [(e0, n0), (e1, n0), (e1, n1), (e0, n1)]


def zone(zone_id, kind, points, **extra):
    ring = [[LON0 + e / KX, LAT0 + n / KY] for e, n in points]
    geometry = {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}
    return {"zone_id": zone_id, "zone_type": kind, "geometry": geometry, **extra}


YARD = zone("yard", "boundary", rect(0, 0, 40, 30), name="Front lawn")
BED = zone("bed", "exclusion", rect(10, 10, 14, 14), name="Flower bed")
PLOT = zone("plot", "mow", rect(1, 1, 20, 28), name="West half")


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def put(client, *zones, **extra):
    return await client.put(URL, json={"zones": list(zones), **extra})


async def test_a_flower_bed_and_a_mowing_zone_inside_the_boundary_are_saved(client):
    answer = await put(client, YARD, BED, PLOT)
    assert answer.status_code == 200, answer.text
    assert (await client.get(URL)).json()["zones"] == [YARD, BED, PLOT]
    boundaries, exclusions = load_zone_rings()
    assert len(boundaries) == 1 and len(exclusions) == 1


@pytest.mark.parametrize(
    ("zones", "code", "says"),
    [
        (
            [YARD, zone("b2", "boundary", rect(30, 20, 60, 50), name="Back lawn")],
            "GEOMETRY_OVERLAP",
            ["Front lawn", "Back lawn", "overlap"],
        ),
        (
            [YARD, zone("pond", "exclusion", rect(50, 5, 55, 9), name="Pond")],
            "ZONE_OUTSIDE_BOUNDARY",
            ["Exclusion zone 'Pond'", "not completely inside the mowing boundary"],
        ),
        (
            [YARD, zone("pond", "exclusion", rect(38, 5, 42, 9), name="Pond")],
            "ZONE_OUTSIDE_BOUNDARY",
            ["Pond"],
        ),
        (
            [YARD, zone("m", "mow", rect(30, 5, 42, 9))],
            "ZONE_OUTSIDE_BOUNDARY",
            ["Mowing zone 'm'"],
        ),
        (
            [zone("bow", "boundary", [(0, 0), (10, 10), (10, 0), (0, 10)])],
            "BAD_POLYGON",
            ["crosses itself"],
        ),
        ([YARD, zone("line", "exclusion", [(5, 5), (6, 5)])], "BAD_POLYGON", ["three corners"]),
    ],
)
async def test_zones_that_contradict_each_other_are_refused_in_plain_words(
    client, zones, code, says
):
    assert (await put(client, YARD)).status_code == 200
    before = (await client.get(URL)).json()
    answer = await put(client, *zones)
    assert answer.status_code == 400
    assert answer.json()["error_code"] == code
    assert all(words in answer.json()["detail"] for words in says), answer.json()["detail"]
    assert (await client.get(URL)).json() == before


async def test_two_lawns_apart_and_a_bed_on_the_boundary_line_are_saved(client):
    back = zone("b2", "boundary", rect(50, 0, 80, 30))
    on_the_line = zone("wall", "exclusion", rect(0, 5, 2, 9))
    assert (await put(client, YARD, back, on_the_line)).status_code == 200


async def test_a_failed_write_is_an_error_and_keeps_the_old_map(client, tmp_path, monkeypatch):
    assert (await put(client, YARD)).status_code == 200
    before = (await client.get(URL)).json()

    def full_disk(_src, _dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(maps.os, "replace", full_disk)
    answer = await put(client, YARD, BED)
    assert answer.status_code == 500
    assert "could not be written" in answer.json()["detail"]
    assert "No space left on device" in answer.json()["detail"]
    monkeypatch.undo()
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    assert (await client.get(URL)).json() == before
    assert [p.name for p in tmp_path.glob("map_configuration*")] == ["map_configuration_v2.json"]


async def test_what_teach_saved_is_saved_again_unchanged(client):
    from backend.src.services.teach_store import save_zone_to_map

    ring = [(LAT0 + n / KY, LON0 + e / KX) for e, n in rect(0, 0, 40, 30)]
    bed = [(LAT0 + n / KY, LON0 + e / KX) for e, n in rect(10, 10, 14, 14)]
    await save_zone_to_map("boundary", "Taught lawn", "r1", ring)
    await save_zone_to_map("exclusion", "Taught bed", "r2", bed)
    taught = (await client.get(URL)).json()
    assert [z["zone_type"] for z in taught["zones"]] == ["boundary", "exclusion"]
    answer = await client.put(URL, json={**taught, "based_on": taught["updated_at"]})
    assert answer.status_code == 200, answer.text
    assert (await client.get(URL)).json()["zones"] == taught["zones"]


async def test_an_older_copy_of_the_map_does_not_delete_a_zone_taught_since(client):
    from backend.src.services.teach_store import save_zone_to_map

    assert (await put(client, YARD)).status_code == 200
    opened = (await client.get(URL)).json()
    await asyncio.sleep(0.002)
    bed = [(LAT0 + n / KY, LON0 + e / KX) for e, n in rect(10, 10, 14, 14)]
    await save_zone_to_map("exclusion", "Pond", "r9", bed)
    answer = await put(client, YARD, PLOT, based_on=opened["updated_at"])
    assert answer.status_code == 409
    assert "changed" in answer.json()["detail"]
    kept = (await client.get(URL)).json()
    assert [z["zone_id"] for z in kept["zones"]] == ["yard", "teach-r9"]
    again = await put(client, *kept["zones"], PLOT, based_on=kept["updated_at"])
    assert again.status_code == 200


async def test_a_damaged_map_file_can_be_replaced(client, tmp_path):
    (tmp_path / "map_configuration_v2.json").write_text("{not json")
    seen = (await client.get(URL)).json()
    assert (await put(client, YARD, based_on=seen["updated_at"])).status_code == 200
    saved = json.loads((tmp_path / "map_configuration_v2.json").read_text())
    assert saved["zones"] == [YARD]
