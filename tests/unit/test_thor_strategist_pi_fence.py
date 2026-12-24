"""Every leg the Thor plans passes the Pi's own fence checks, antenna measured or not.

The checks are the Pi's: the link's geofence (``build_fence``), the start check of a leg
(``transit_blocker`` at the leg's speed) and the per-tick fence of a drive (``Containment``).
The Pi may start a leg short of the point it last reached, by its arrival radius.
"""

import math
from concurrent.futures import Executor, Future

import pytest

from backend.src.models import LatLng
from backend.src.models.thor_link import Detection, Uplink
from backend.src.nav.fence_limits import COVERAGE_SPEED_MPS, FenceLimits
from backend.src.nav.geofence_validator import Containment, path_within, transit_blocker
from backend.src.nav.mower_outline import MowerOutline
from backend.src.nav.thor_strategist import ThorStrategist
from backend.src.services.thor_link_wiring import FenceSettings, build_fence

LAT0, LON0 = 45.0, -93.0
K = 111_320.0 * math.cos(math.radians(LAT0))


def ll(x: float, y: float) -> tuple[float, float]:
    return (LAT0 + y / 111_320.0, LON0 + x / K)


# A notched lawn with a bed below the notch: corners to route round, both ways.
YARD = [
    ll(*p) for p in [(0, 0), (60, 0), (60, 40), (35, 40), (35, 28), (25, 28), (25, 40), (0, 40)]
]
BED = [ll(28, 10), ll(32, 10), ll(32, 14), ll(28, 14)]


class Inline(Executor):
    def submit(self, fn, /, *args, **kwargs):
        done: Future = Future()
        done.set_result(fn(*args, **kwargs))
        return done


def _rings(*rings):
    return [[LatLng(latitude=a, longitude=b) for a, b in ring] for ring in rings]


def _step(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _short_of(point: tuple[float, float], metres: float):
    """``point`` and eight places ``metres`` around it: where the Pi may really start from."""
    yield point
    for turn in range(8):
        a = math.radians(45 * turn)
        yield (point[0] + metres * math.cos(a) / 111_000.0, point[1] + metres * math.sin(a) / K)


def _refused(s: ThorStrategist, here: tuple[float, float] | None) -> list[str]:
    limits = FenceLimits.load()
    yard, beds = _rings(YARD), _rings(BED)
    margin = limits.margin_at(COVERAGE_SPEED_MPS)
    tick = Containment(yard, beds, limits.margin_m, limits.reaction_s)
    sent = [(round(w.lat, 7), round(w.lon, 7)) for w in s.waypoints()]  # as on the wire
    legs = list(zip(sent, sent[1:], strict=False))
    if here is not None:
        legs.insert(0, (here, sent[s.state.next_index]))
    refused = []
    for i, (a, b) in enumerate(legs):
        for start in _short_of(a, 0.9 * limits.arrival_radius_m):
            why = transit_blocker(
                yard,
                beds,
                LatLng(latitude=start[0], longitude=start[1]),
                LatLng(latitude=b[0], longitude=b[1]),
                margin,
            )
            if why is not None:
                refused.append(f"leg {i}: {why}")
                break
        length = math.dist((a[0] * 111_000.0, a[1] * K), (b[0] * 111_000.0, b[1] * K))
        for n in range(int(length / 0.25) + 1):
            p = _step(a, b, min(1.0, n * 0.25 / length) if length else 0.0)
            why = tick.breach(p[0], p[1], COVERAGE_SPEED_MPS)
            if why is not None:
                refused.append(f"leg {i} under way: {why}")
                break
    link = build_fence(FenceSettings(boundary=YARD, no_go=[BED]))
    if not path_within(link, [LatLng(latitude=a, longitude=b) for a, b in sent]):
        refused.append("the link's geofence")
    return refused


UNMEASURED = "antenna_ahead_m: null\nantenna_right_m: null"
# The antenna behind and right of the point the mower turns about.
MEASURED = "antenna_ahead_m: -0.3\nantenna_right_m: 0.2\nmower_front_m: 1.5"


def _use_limits(text: str, tmp_path, monkeypatch) -> None:
    (tmp_path / "limits.yaml").write_text(text + "\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))


@pytest.fixture(params=[UNMEASURED, MEASURED], ids=["antenna unmeasured", "antenna measured"])
def limits(request, tmp_path, monkeypatch) -> None:
    _use_limits(request.param, tmp_path, monkeypatch)


def test_the_pi_takes_every_leg_of_the_plan_and_of_the_plans_made_round_things(limits):
    s = ThorStrategist(YARD, [BED], executor=Inline())
    assert len(s.legs) > 20 and s.coverage_fraction() > 0.97
    assert _refused(s, None) == []
    # Then from halfway along a row, with a rock and a person ahead.
    rows = [i for i, leg in enumerate(s.legs) if leg.blade]
    i = rows[2]
    a, b = s.legs[i - 1], s.legs[i]
    here = s.frame.ll((a.x + b.x) / 2, (a.y + b.y) / 2)
    heading = math.degrees(math.atan2(b.x - a.x, b.y - a.y)) % 360
    report = Uplink(
        sid=1,
        seq=1,
        t_ms=100,
        lat=here[0],
        lon=here[1],
        fix="rtk_fixed",
        heading_deg=heading,
        waypoint_index=i,
        detections=[
            Detection(cls="rock", bearing_deg=-10.0, range_m=9.0, conf=0.9),
            Detection(cls="person", bearing_deg=20.0, range_m=11.0, conf=0.9),
        ],
    )
    assert s.on_uplink(report).pause, "planned again"
    down = s.on_uplink(report.model_copy(update={"seq": 2}))
    assert not down.pause and len(s.state.keep_outs) == 2
    # The Pi takes the antenna to the turning point before it checks a leg.
    assert _refused(s, MowerOutline.load().turning_point(*here, heading)) == []


def test_distances_are_from_the_turning_point_and_boxes_from_the_antenna(tmp_path, monkeypatch):
    _use_limits(
        "antenna_ahead_m: 1.0\nantenna_right_m: 0.0\nmower_front_m: 1.5", tmp_path, monkeypatch
    )
    s = ThorStrategist(YARD, [BED], executor=Inline())
    # Facing the near edge: the antenna is 2 m from it, nearer than any leg may start, and the
    # point the mower turns about is 3 m from it, which the Pi takes.
    lat, lon = ll(10.0, 2.0)
    report = Uplink(sid=1, seq=1, t_ms=100, lat=lat, lon=lon, fix="rtk_fixed", heading_deg=180.0)
    assert not s.on_uplink(report).pause
    s.on_uplink(
        report.model_copy(
            update={
                "seq": 2,
                "detections": [Detection(cls="rock", range_m=8.0, bearing_deg=180.0, conf=0.9)],
            }
        )
    )
    rock = s.state.keep_outs[0]
    assert (rock.x, rock.y) == pytest.approx(s.frame.xy(ll(10.0, 10.0)), abs=0.05)


def test_a_mower_too_near_the_edge_for_the_pi_is_to_be_driven_in(limits):
    s = ThorStrategist(YARD, [BED], executor=Inline())
    edge = ll(1.0, 1.0)
    report = Uplink(sid=1, seq=1, t_ms=100, lat=edge[0], lon=edge[1], fix="rtk_fixed")
    s.on_uplink(report)
    down = s.on_uplink(report.model_copy(update={"seq": 2}))
    assert down.pause and down.plan_id.startswith("help: drive"), down.plan_id
