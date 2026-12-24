"""Coverage-plan preview: /coverage/patterns and /coverage/preview (read-only)."""

from __future__ import annotations

import inspect
import json
import math

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.api.routers import coverage as coverage_router
from backend.src.nav import coverage_planner as cp
from backend.src.nav import zone_coverage as zc
from backend.src.nav.mower_outline import MowerOutline

LAT0, LNG0 = 52.0, 5.0


def _rect(width_m: float, height_m: float, east_m: float = 0.0, north_m: float = 0.0):
    """GeoJSON ring ([lng, lat]) for a rectangle, offset from the test origin."""
    kx = 111320.0 * math.cos(math.radians(LAT0))
    x0, y0 = LNG0 + east_m / kx, LAT0 + north_m / 111320.0
    x1, y1 = x0 + width_m / kx, y0 + height_m / 111320.0
    return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]


def _zone(zone_id: str, kind: str, ring):
    return {
        "zone_id": zone_id,
        "zone_type": kind,
        "geometry": {"type": "Polygon", "coordinates": ring},
    }


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    # A mower that is a point, 1.1 m from every edge; its size has its own test.
    monkeypatch.setattr(MowerOutline, "reach_m", 0.0)
    monkeypatch.setattr(MowerOutline, "swing_m", 0.0)
    app = FastAPI()
    app.include_router(coverage_router.router, prefix="/api/v2")
    return TestClient(app)


def _save(tmp_path, zones=None, **extra):
    (tmp_path / "map_configuration_v2.json").write_text(json.dumps({"zones": zones, **extra}))


def _preview(client, **body):
    return client.post("/api/v2/coverage/preview", json=body)


def _codes(resp):
    return [e["code"] for e in resp.json()["errors"]]


# --- patterns ---------------------------------------------------------------------------


def test_patterns_list_comes_from_the_planner_registry(client, monkeypatch):
    body = client.get("/api/v2/coverage/patterns").json()
    assert [p["id"] for p in body["patterns"]] == list(cp.PATTERN_REGISTRY)
    serp = body["patterns"][0]
    assert serp["id"] == "serpentine" and serp["available"] and serp["used_by_missions"]
    assert [p["name"] for p in serp["parameters"]] == ["spacing_m", "angle_deg", "overlap"]
    assert {u["name"] for u in body["unsupported_parameters"]} >= {"headland_passes"}

    # An entry added to the registry shows up with no router change: the router holds no list.
    extra = {**cp.PATTERN_REGISTRY["serpentine"], "name": "Test pattern", "used_by_missions": False}
    monkeypatch.setitem(cp.PATTERN_REGISTRY, "test_pattern", extra)
    ids = [p["id"] for p in client.get("/api/v2/coverage/patterns").json()["patterns"]]
    assert ids[-1] == "test_pattern"
    source = inspect.getsource(coverage_router)
    assert '"serpentine": {' not in source and "Parallel passes" not in source


def test_unavailable_pattern_is_reported_with_a_reason(client, monkeypatch):
    monkeypatch.setattr(cp, "module_available", lambda name: False)
    rows = {p["id"]: p for p in client.get("/api/v2/coverage/patterns").json()["patterns"]}
    shapely_row = rows["boustrophedon_shapely"]
    assert shapely_row["available"] is False and "shapely" in shapely_row["reason"]
    assert shapely_row["used_by_missions"] is False
    assert rows["serpentine"]["available"] is True


def test_the_default_spacing_follows_the_cut_and_the_accuracy(client, tmp_path, monkeypatch):
    """R28 allows 0.25 m beside the line: with 10 % overlap that left 1.5 % of the lawn uncut."""

    def defaults():
        rows = client.get("/api/v2/coverage/patterns").json()["patterns"][0]["parameters"]
        return {p["name"]: p["default"] for p in rows}

    assert defaults()["spacing_m"] == pytest.approx(1.268, abs=0.002)
    assert defaults()["overlap"] == pytest.approx(1 - 1.268 / 1.524, abs=0.002)
    (tmp_path / "limits.yaml").write_text(
        "mower_cutting_width_m: 1.5\ncoverage_cross_track_m: 0.1\n"
    )
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    spacing = defaults()["spacing_m"]
    assert 1.4 < spacing < 1.5  # a mower twice as accurate as R28 asks needs less overlap
    _save(tmp_path, [_zone("lawn", "boundary", _rect(20, 10))])
    plan = _preview(client).json()["plan"]
    assert plan["parameters"]["spacing_m"] == pytest.approx(spacing, abs=0.001)
    assert plan["matches_mission_path"] is True


# --- preview: happy paths ---------------------------------------------------------------


def test_square_zone_path_rows_length_and_area(client, tmp_path):
    _save(tmp_path, [_zone("lawn", "boundary", _rect(20, 10))])
    resp = _preview(client)
    assert resp.status_code == 200
    body = resp.json()
    plan = body["plan"]
    assert body["ok"] is True and body["statement"] == "This is a plan, not a recording."
    assert plan["zone_ids"] == ["lawn"] and plan["pattern"] == "serpentine"
    assert plan["parameters"]["spacing_m"] == pytest.approx(1.268, abs=0.001)
    assert plan["parameters"]["spacing_source"] == "swath_m x (1 - overlap)"
    # Passes stay 1.1 m (FenceLimits.coverage_inset_m) inside the boundary: 17.8 m x 7.8 m.
    assert plan["rows"] == 8  # both edges and six between them, at most 1.27 m apart
    # The blade stays on for the short steps from one pass to the next.
    assert plan["length_m"] == pytest.approx(plan["rows"] * 17.8 + 7.8, rel=0.01)
    assert plan["area_m2"] == pytest.approx(200, rel=0.01)
    assert plan["estimated_time_s"] == pytest.approx(plan["length_m"] / 0.8, rel=0.01)
    assert plan["travel_length_m"] == pytest.approx(plan["length_m"], rel=0.01)
    assert plan["truncated"] is False and len(plan["path"]) == plan["path_points_total"]
    assert all(len(p) == 2 for p in plan["path"])
    assert any("whole polygon" in n for n in plan["notes"])
    # Mowable is 19 x 9 m; the passes cut 17.8 m of the length, and each step between two of
    # them half a cut more at that end.
    assert plan["mowable_m2"] == pytest.approx(171, rel=0.01)
    assert 17.8 * 9 < plan["cut_m2"] < 17.8 * 9 + 9 * 0.6
    assert plan["share_percent"] == pytest.approx(
        100 * plan["cut_m2"] / plan["mowable_m2"], abs=0.1
    )
    assert plan["left_out"] == [] and "of the mowable area" in plan["summary"]


def test_exclusion_reduces_length_and_area_and_is_subtracted_whole(client, tmp_path):
    lawn = _zone("lawn", "boundary", _rect(20, 12))
    _save(tmp_path, [lawn])
    plain = _preview(client).json()["plan"]
    hole = _zone("tree", "exclusion", _rect(4, 4, east_m=8, north_m=4))
    _save(tmp_path, [lawn, hole])
    holed = _preview(client).json()["plan"]
    assert holed["length_m"] < plain["length_m"]
    assert holed["area_m2"] == pytest.approx(240 - 16, rel=0.01)


def test_angle_rotates_the_passes(client, tmp_path):
    _save(tmp_path, [_zone("lawn", "boundary", _rect(30, 10))])
    flat = _preview(client, angle_deg=0).json()["plan"]
    turned = _preview(client, angle_deg=90).json()["plan"]
    assert flat["path"] != turned["path"]
    # At angle 0 each pass is east-west: consecutive points of a pass share a latitude.
    assert flat["path"][0][0] == pytest.approx(flat["path"][1][0], abs=1e-9)
    # At 90 degrees each pass is north-south: they share a longitude instead.
    assert turned["path"][0][1] == pytest.approx(turned["path"][1][1], abs=1e-7)
    assert turned["rows"] > flat["rows"]
    assert flat["matches_mission_path"] is True and turned["matches_mission_path"] is False


def test_explicit_spacing_and_overlap(client, tmp_path):
    _save(tmp_path, [_zone("lawn", "boundary", _rect(20, 10))])
    plan = _preview(client, spacing_m=1.0, overlap=0.3).json()["plan"]
    assert plan["parameters"]["spacing_m"] == 1.0
    assert plan["parameters"]["spacing_source"] == "explicit"
    assert any("overlap was ignored" in n for n in plan["notes"])
    plan = _preview(client, overlap=0.5, swath_m=1.0).json()["plan"]
    assert plan["parameters"]["spacing_m"] == pytest.approx(0.5)
    assert plan["matches_mission_path"] is False


def test_matches_mission_path_for_defaults_and_really_is_that_path(client, tmp_path):
    _save(
        tmp_path, [_zone("a", "boundary", _rect(20, 10)), _zone("b", "boundary", _rect(8, 8, 40))]
    )
    plan = _preview(client, zone_id="a").json()["plan"]
    assert plan["matches_mission_path"] is True
    mission = zc.mission_plan(["a"])[0]
    assert [[w.lat, w.lon] for w in mission] == plan["path"]
    assert [w.blade_on for w in mission[:3]] == [False, True, True]  # the way there: blade off
    # Two lawns that do not touch cannot be one mission: the larger is mowed, the other named.
    assert _preview(client, zone_id="b").json()["plan"]["zone_ids"] == ["b"]
    both = _preview(client).json()["plan"]
    assert both["left_out"] == ["b"] and both["path"] == plan["path"]
    assert both["share_percent"] < 80 and "Mow it as a separate job" in both["summary"]
    other = _preview(client, zone_id="a", spacing_m=0.7).json()["plan"]
    assert other["matches_mission_path"] is False


def test_a_long_plan_says_a_mission_of_it_is_refused_and_draws_the_first_points(client, tmp_path):
    beds = [
        _zone(f"bed{i}", "exclusion", _rect(1, 190, east_m=9 + 10 * i, north_m=5)) for i in range(3)
    ]
    _save(tmp_path, [_zone("a", "boundary", _rect(40, 200)), *beds])
    plan = _preview(client, spacing_m=0.2).json()["plan"]
    assert plan["path_points_total"] > coverage_router.MAX_PREVIEW_POINTS
    assert plan["truncated"] is True
    assert len(plan["path"]) == coverage_router.MAX_PREVIEW_POINTS
    assert plan["matches_mission_path"] is False
    assert any("would be refused" in n for n in plan["notes"])
    assert any("first 5000" in n for n in plan["notes"])
    # More rows than the planner scans: refused, where the far side used to be left out.
    _save(tmp_path, [_zone("a", "boundary", _rect(40, 260))])
    refused = _preview(client, spacing_m=0.1)
    assert _codes(refused) == ["no_path"] and "2000 passes" in refused.json()["detail"]


# --- preview: refusals ------------------------------------------------------------------


def test_every_validation_code(client, tmp_path):
    # no_boundary: no map saved, then a map with only an exclusion.
    r = _preview(client)
    assert r.status_code == 422 and _codes(r) == ["no_boundary"] and r.json()["ok"] is False
    assert r.json()["detail"] == r.json()["errors"][0]["message"]
    _save(tmp_path, [_zone("tree", "exclusion", _rect(4, 4))])
    assert _codes(_preview(client)) == ["no_boundary"]

    lawn = _zone("lawn", "boundary", _rect(20, 10))
    _save(tmp_path, [lawn])
    r = _preview(client, zone_id="nope")
    assert _codes(r) == ["zone_not_found"] and r.json()["errors"][0]["field"] == "zone_id"
    assert _codes(_preview(client, zone_id="tree")) == ["zone_not_found"]

    r = _preview(client, pattern="spiral")
    assert _codes(r) == ["unknown_pattern"] and r.json()["errors"][0]["field"] == "pattern"
    assert _codes(_preview(client, pattern="boustrophedon_shapely")) == ["unknown_pattern"]

    for bad in (
        {"overlap": 0.8},
        {"angle_deg": 200},
        {"ground_speed_ms": 0},
        {"swath_m": 9},
        {"spacing_m": "wide"},
        {"spacing_m": True},
        {"zone_id": 5},
        {"headland_passes": 1},
    ):
        r = _preview(client, **bad)
        assert r.status_code == 422 and _codes(r) == ["parameter_out_of_range"], bad
        assert r.json()["errors"][0]["field"] == next(iter(bad))
    assert "as the turns of the rows need" in _preview(client, headland_passes=1).json()["detail"]
    assert _codes(client.post("/api/v2/coverage/preview", content=b"[1]")) == [
        "parameter_out_of_range"
    ]
    assert _codes(client.post("/api/v2/coverage/preview", content=b"{oops")) == [
        "parameter_out_of_range"
    ]

    _save(tmp_path, [_zone("dot", "boundary", _rect(0.5, 0.5))])
    r = _preview(client)
    assert _codes(r) == ["zone_too_small"]

    # An exclusion that swallows the zone leaves nothing to mow.
    _save(tmp_path, [lawn, _zone("all", "exclusion", _rect(40, 30, east_m=-10, north_m=-10))])
    assert _codes(_preview(client)) == ["no_path"]

    _save(tmp_path, [lawn], boundaries=[{"id": "old"}])
    assert _codes(_preview(client)) == ["legacy_map_sections"]
    _save(tmp_path, [lawn], exclusion_zones=[{"id": "old"}])
    assert _codes(_preview(client)) == ["legacy_map_sections"]

    (tmp_path / "map_configuration_v2.json").write_text("{not json")
    assert _codes(_preview(client)) == ["unreadable_map"]
    _save(tmp_path, [_zone("flat", "boundary", [[[LNG0, LAT0], [LNG0 + 1e-4, LAT0]]])])
    assert _codes(_preview(client)) == ["unreadable_map"]


def test_a_failed_preview_never_returns_an_empty_path(client, tmp_path):
    _save(tmp_path, [_zone("dot", "boundary", _rect(0.5, 0.5))])
    body = _preview(client).json()
    assert body["ok"] is False and "plan" not in body


def test_what_a_mission_refuses_the_preview_refuses_with_the_same_words(client, tmp_path):
    dot = _zone("dot", "boundary", _rect(1.5, 1.5, 50))
    _save(tmp_path, [_zone("lawn", "boundary", _rect(20, 10)), dot])
    with pytest.raises(zc.CoverageError) as refused:
        zc.mission_plan(["dot"])
    answer = _preview(client, zone_id="dot")
    assert answer.status_code == 422 and answer.json()["detail"] == str(refused.value)
    assert _preview(client, zone_id="lawn").json()["plan"]["zone_ids"] == ["lawn"]


def test_a_mowing_zone_is_previewed_as_it_would_be_mowed(client, tmp_path):
    west = _zone("west", "mow", _rect(9, 8, 1, 1))
    _save(tmp_path, [_zone("lawn", "boundary", _rect(20, 10)), west])
    plan = _preview(client, zone_id="west").json()["plan"]
    assert plan["zone_ids"] == ["west"] and plan["matches_mission_path"] is True
    assert plan["area_m2"] == pytest.approx(72, rel=0.01)
    assert [[w.lat, w.lon] for w in zc.mission_plan(["west"])[0]] == plan["path"]
    whole = _preview(client).json()["plan"]
    assert whole["zone_ids"] == ["lawn"] and whole["length_m"] > 2 * plan["length_m"]
