"""The margin of the link's geofence comes from the mower's size; the file can only widen it."""

import logging
import math

import pytest

from backend.src.models import LatLng
from backend.src.nav.fence_limits import FenceLimits
from backend.src.nav.geofence_validator import contains
from backend.src.services.thor_link_wiring import FenceSettings, build_fence

M_PER_DEG = 111_000.0  # the fence's own
LAT0, LON0 = 45.0, -93.0


def _at(east: float, north: float) -> tuple[float, float]:
    return (
        LAT0 + north / M_PER_DEG,
        LON0 + east / (M_PER_DEG * math.cos(math.radians(LAT0))),
    )


SQUARE = [_at(0, 0), _at(40, 0), _at(40, 40), _at(0, 40)]


def _inside(shape, from_west_edge: float) -> bool:
    lat, lon = _at(from_west_edge, 20.0)
    return contains(shape, LatLng(latitude=lat, longitude=lon))


@pytest.fixture(params=["null", "0.0"], ids=["antenna unmeasured", "antenna measured"])
def own_margin(request, tmp_path, monkeypatch) -> float:
    antenna = f"antenna_ahead_m: {request.param}\nantenna_right_m: {request.param}\n"
    (tmp_path / "limits.yaml").write_text(antenna + "geofence_margin_m: 0.5\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    margin = FenceLimits.load().margin_m
    assert margin > 2.0, "the machine reaches farther than the half metre of before"
    return margin


@pytest.mark.parametrize("written", [None, 0.0, 0.5, "wider"])
def test_the_fence_keeps_the_mowers_reach_and_the_file_only_widens_it(own_margin, written, caplog):
    value = own_margin + 1.5 if written == "wider" else written
    wanted = value if written == "wider" else own_margin
    with caplog.at_level(logging.WARNING):
        shape = build_fence(FenceSettings(boundary=SQUARE, margin_m=value))
    assert not _inside(shape, wanted - 0.05) and _inside(shape, wanted + 0.05)
    raised = [r for r in caplog.records if "margin_m" in r.getMessage()]
    assert len(raised) == (1 if isinstance(value, float) and value < own_margin else 0)
