"""Teach-and-repeat geometry and review rules (pure functions, no I/O)."""

from __future__ import annotations

import math

import pytest

from backend.src.services import teach_geometry as geo
from backend.src.services.teach_review import ReviewLimits, TrackPoint, review_track

LAT0, LON0 = 52.0, 5.0
FRAME = geo.LocalFrame(LAT0, LON0)


def ll(x: float, y: float) -> tuple[float, float]:
    """(lat, lon) of a point x metres east and y metres north of the test origin."""
    return FRAME.to_latlon(x, y)


def track(points, quality="fixed", speed_mps=1.0):
    """Track points timed as if driven at ``speed_mps`` (so nothing looks like a spike)."""
    out, t, prev = [], 0.0, None
    for x, y in points:
        if prev is not None:
            t += math.hypot(x - prev[0], y - prev[1]) / speed_mps
        out.append(TrackPoint(*ll(x, y), quality, t))
        prev = (x, y)
    return out


def rect(w: float, h: float, x0: float = 0.0, y0: float = 0.0):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]


def ring(points):
    return [ll(x, y) for x, y in points]


def review(kind, points, **kwargs):
    kwargs.setdefault("simplify_tolerance_m", 0.0)
    kwargs.setdefault("start_margin_m", 0.9)  # a mower that is a point, at 0.4 m/s
    return review_track(recording_id="r", kind=kind, state="stopped", track=points, **kwargs)


def codes(result):
    return [p["code"] for p in result["problems"]]


# --- frame and measures -------------------------------------------------------------


def test_local_frame_round_trips_and_matches_haversine():
    from backend.src.nav.geoutils import haversine_m

    lat, lon = ll(30.0, -40.0)
    assert FRAME.to_xy(lat, lon) == pytest.approx((30.0, -40.0), abs=1e-6)
    assert haversine_m(LAT0, LON0, lat, lon) == pytest.approx(50.0, abs=0.01)
    centre = geo.frame_for([ll(0, 0), ll(10, 20)])
    assert (centre.lat0, centre.lon0) == pytest.approx(ll(5, 10))


def test_length_area_and_perimeter():
    square = rect(4, 3)
    assert geo.polyline_length(square) == pytest.approx(11.0)
    assert geo.polyline_length(square, closed=True) == pytest.approx(14.0)
    assert geo.polygon_area(square) == pytest.approx(12.0)
    assert geo.polygon_area(square[::-1]) == pytest.approx(12.0)  # winding does not matter
    assert geo.polygon_area(square[:2]) == 0.0
    assert geo.polyline_length([]) == 0.0 and geo.polyline_length([(1, 1)]) == 0.0


# --- outliers -----------------------------------------------------------------------


def test_a_spike_that_is_physically_impossible_is_removed():
    xy = [(0, 0), (0.3, 0), (0.6, 30.0), (0.9, 0), (1.2, 0)]
    times = [0.0, 0.2, 0.4, 0.6, 0.8]
    assert geo.reject_outliers(xy, times) == [0, 1, 3, 4]


def test_a_long_jump_after_a_long_wait_is_kept():
    # 30 m away, but 60 s later on both sides: the mower can have driven there.
    xy = [(0, 0), (0.3, 0), (0.6, 30.0), (0.9, 0), (1.2, 0)]
    times = [0.0, 0.2, 60.0, 120.0, 120.2]
    assert geo.reject_outliers(xy, times) == [0, 1, 2, 3, 4]


def test_a_fast_but_tiny_jump_is_noise_not_an_outlier():
    xy = [(0, 0), (0.3, 0), (0.6, 0.9), (0.9, 0), (1.2, 0)]  # under min_jump_m
    assert geo.reject_outliers(xy, [0.0, 0.01, 0.02, 0.03, 0.04]) == [0, 1, 2, 3, 4]


def test_only_one_impossible_side_is_a_gap_not_a_spike():
    xy = [(0, 0), (0.3, 0), (30.0, 0), (30.3, 0)]  # the track really continues over there
    assert geo.reject_outliers(xy, [0.0, 0.2, 0.4, 0.6]) == [0, 1, 2, 3]


def test_without_timestamps_only_a_far_off_line_point_is_removed():
    spike = [(0, 0), (1, 0), (2, 40.0), (3, 0), (4, 0)]
    assert geo.reject_outliers(spike) == [0, 1, 3, 4]
    assert geo.reject_outliers(spike, [None] * 5) == [0, 1, 3, 4]
    sparse_line = [(0, 0), (20, 0), (40, 0), (60, 0)]  # far apart, but on the line
    assert geo.reject_outliers(sparse_line) == [0, 1, 2, 3]


def test_endpoints_and_short_tracks_are_never_removed():
    assert geo.reject_outliers([(0, 0), (100, 100)], [0.0, 0.1]) == [0, 1]
    assert geo.reject_outliers([(100, 100), (0, 0), (0.3, 0)], [0.0, 0.1, 0.2]) == [0, 1, 2]
    assert geo.reject_outliers([]) == []


# --- Douglas-Peucker ------------------------------------------------------------------


def test_tolerance_zero_returns_the_input():
    xy = [(0, 0), (1, 0.001), (2, 0), (3, 0.5)]
    assert geo.douglas_peucker(xy, 0.0) == [0, 1, 2, 3]
    assert geo.douglas_peucker(xy, -1.0) == [0, 1, 2, 3]


def test_simplification_drops_points_within_the_tolerance_and_keeps_corners():
    xy = [(0, 0), (1, 0.02), (2, -0.03), (3, 0), (3.02, 1), (3, 2)]
    assert geo.douglas_peucker(xy, 0.10) == [0, 3, 5]
    assert geo.douglas_peucker(xy, 0.01) == [0, 1, 2, 3, 4, 5]
    assert geo.douglas_peucker([(0, 0), (1, 1)], 5.0) == [0, 1]


def test_simplification_copes_with_a_long_track():
    xy = [(i * 0.25, math.sin(i / 50.0)) for i in range(20000)]
    kept = geo.douglas_peucker(xy, 0.05)
    assert kept[0] == 0 and kept[-1] == len(xy) - 1 and len(kept) < len(xy) / 10


# --- intersections ------------------------------------------------------------------


def test_segment_intersection_cases():
    assert geo.segment_intersection((0, 0), (2, 2), (0, 2), (2, 0)) == pytest.approx((1, 1))
    assert geo.segment_intersection((0, 0), (1, 0), (0, 1), (1, 1)) is None  # parallel
    assert geo.segment_intersection((0, 0), (1, 0), (2, 0), (3, 0)) is None  # collinear, apart
    assert geo.segment_intersection((0, 0), (2, 0), (1, 0), (3, 0)) == pytest.approx((1, 0))
    assert geo.segment_intersection((0, 0), (2, 0), (1, 0), (1, 5)) == pytest.approx((1, 0))  # T
    assert geo.segment_intersection((0, 0), (1, 1), (2, 0), (3, 5)) is None


def test_a_simple_ring_does_not_intersect_itself():
    assert geo.first_self_intersection(rect(5, 5)) is None
    assert geo.first_self_intersection([(0, 0), (4, 0), (2, 3)]) is None


def test_a_figure_eight_reports_where_it_crosses():
    eight = [(0, 0), (4, 4), (4, 0), (0, 4)]
    assert geo.first_self_intersection(eight) == pytest.approx((2, 2))


# --- containment --------------------------------------------------------------------


def test_leaves_ring_and_enters_ring():
    lawn = ring(rect(20, 10))
    inside = ring(rect(2, 2, 5, 5))
    assert geo.leaves_ring(inside, True, lawn) is None
    assert geo.enters_ring(inside, True, lawn) == pytest.approx(inside[0])
    poking = ring([(5, 5), (25, 5), (25, 6)])
    assert geo.leaves_ring(poking, False, lawn) == pytest.approx(poking[1])
    # Both ends inside, but the leg between them cuts a notch out of an L-shaped lawn.
    l_shape = ring([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    leg = ring([(8, 2), (2, 8)])
    where = geo.leaves_ring(leg, False, l_shape)
    assert where is not None and FRAME.to_xy(*where) == pytest.approx((6, 4), abs=0.01)
    far = ring(rect(2, 2, 40, 40))
    assert geo.enters_ring(far, True, lawn) is None
    through = ring([(-5, 5), (30, 5)])  # no vertex inside, but it crosses the lawn
    assert geo.enters_ring(through, False, lawn) is not None


def test_a_point_just_outside_an_edge_is_outside():
    # In degrees the repo's point-in-polygon would call this inside; in metres it is not.
    lawn = ring(rect(20, 10))
    assert geo.leaves_ring([ll(10, -0.2)], False, lawn) is not None
    assert geo.leaves_ring([ll(10, 0.2)], False, lawn) is None


def test_rings_overlap():
    lawn = ring(rect(20, 10))
    assert geo.rings_overlap(ring(rect(5, 5, 18, 8)), lawn) is not None  # partial
    assert geo.rings_overlap(ring(rect(2, 2, 5, 5)), lawn) is not None  # inside
    assert geo.rings_overlap(lawn, ring(rect(2, 2, 5, 5))) is not None  # around
    assert geo.rings_overlap(ring(rect(5, 5, 30, 30)), lawn) is None


# --- review: rings ------------------------------------------------------------------


def test_review_of_a_good_boundary():
    result = review("boundary", track(rect(10, 5)))
    assert result["problems"] == [] and result["can_save"] is True
    assert result["raw_points"] == result["points"] == 4 and result["outliers_removed"] == 0
    assert result["area_m2"] == pytest.approx(50.0, abs=0.01)
    assert result["perimeter_m"] == pytest.approx(30.0, abs=0.01)
    assert result["closing_gap_m"] == pytest.approx(5.0, abs=0.01)
    assert result["length_m"] is None
    first, last = result["geometry"][0], result["geometry"][-1]
    assert first != last, "a ring is not repeated at the end"
    assert result["closing_segment"] == [last, first]


def test_review_simplifies_and_reports_outliers():
    pts = [(i * 0.25, 0.0) for i in range(41)] + [(10, 5), (0, 5)]
    spiky = track(pts)
    spiky.insert(10, TrackPoint(*ll(2.5, 80.0), "fixed", spiky[9].t + 0.1))
    result = review("boundary", spiky, simplify_tolerance_m=0.10)
    assert result["raw_points"] == 44 and result["outliers_removed"] == 1
    assert result["points"] == 4 and result["can_save"] is True
    assert result["area_m2"] == pytest.approx(50.0, abs=0.01)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_fewer_than_three_points_is_too_few_for_a_ring(count):
    result = review("boundary", track(rect(10, 5)[:count]))
    assert codes(result) == ["too_few_points"] and result["can_save"] is False
    assert result["problems"][0]["blocking"] is True and result["area_m2"] is None


def test_a_ring_simplified_below_three_points_is_too_few():
    line = track([(0, 0), (5, 0.01), (10, 0)])
    assert codes(review("boundary", line, simplify_tolerance_m=0.5)) == ["too_few_points"]


def test_collinear_points_enclose_no_area():
    result = review("boundary", track([(0, 0), (5, 0), (10, 0)]))
    assert "area_too_small" in codes(result) and result["can_save"] is False
    assert result["area_m2"] == pytest.approx(0.0, abs=1e-6)


def test_minimum_area():
    assert codes(review("boundary", track(rect(1.9, 2)))) == ["area_too_small"]
    assert codes(review("boundary", track(rect(2.1, 2)))) == []
    loose = ReviewLimits(min_area_m2=1.0)
    assert codes(review("boundary", track(rect(1.9, 2)), limits=loose)) == []


def test_closing_gap_limit():
    u_shape = [(0, 0), (10, 0), (10, 8), (0, 8), (0, 6)]  # ends 6 m from the start
    result = review("boundary", track(u_shape))
    assert codes(result) == ["gap_too_large"] and result["closing_segment"] is None
    assert result["closing_gap_m"] == pytest.approx(6.0, abs=0.01)
    assert result["problems"][0]["where"] == pytest.approx(list(ll(0, 6)))
    closer = [*u_shape[:-1], (0, 4.9)]
    assert codes(review("boundary", track(closer))) == []
    wide = ReviewLimits(max_closing_gap_m=7.0)
    assert codes(review("boundary", track(u_shape), limits=wide)) == []


def test_close_false_needs_the_ends_to_meet():
    open_ring = [(0, 0), (10, 0), (10, 8), (0, 8), (0, 2)]
    result = review("boundary", track(open_ring), close=False)
    assert codes(result) == ["gap_too_large"] and result["closing_segment"] is None
    met = [*open_ring[:-1], (0, 0.3)]
    result = review("boundary", track(met), close=False)
    assert codes(result) == [] and result["closing_segment"] is None


def test_a_figure_eight_boundary_is_refused_with_the_crossing_location():
    result = review("boundary", track([(0, 0), (4, 4), (4, 0), (0, 4)]))
    assert "self_intersection" in codes(result) and result["can_save"] is False
    where = next(p["where"] for p in result["problems"] if p["code"] == "self_intersection")
    assert FRAME.to_xy(*where) == pytest.approx((2, 2), abs=0.01)


def test_float_points_are_a_warning_not_a_refusal():
    pts = track(rect(10, 5))
    pts[1] = TrackPoint(pts[1].lat, pts[1].lon, "float", pts[1].t)
    result = review("boundary", pts)
    assert codes(result) == ["float_points"] and result["float_points"] == 1
    assert result["problems"][0]["blocking"] is False and result["can_save"] is True


def test_review_of_a_recording_that_is_not_stopped_is_a_preview():
    for state in ("recording", "paused"):
        result = review_track(
            recording_id="r", kind="boundary", state=state, track=track(rect(10, 5))
        )
        assert codes(result) == ["still_recording"] and result["can_save"] is False
        assert result["area_m2"] == pytest.approx(50.0, abs=0.01)


def test_a_new_boundary_may_not_overlap_an_existing_one():
    lawn = ring(rect(20, 10))
    assert codes(review("boundary", track(rect(10, 5, 15, 5)), boundaries=[lawn])) == [
        "overlaps_zone"
    ]
    assert codes(review("boundary", track(rect(10, 5, 40, 40)), boundaries=[lawn])) == []
    # A boundary is never checked against "no boundary".
    assert codes(review("boundary", track(rect(10, 5)))) == []


# --- review: exclusion --------------------------------------------------------------


def test_exclusion_must_lie_inside_the_boundary():
    lawn = ring(rect(20, 10))
    assert codes(review("exclusion", track(rect(3, 3, 5, 5)), boundaries=[lawn])) == []
    result = review("exclusion", track(rect(3, 3, 18, 5)), boundaries=[lawn])
    assert codes(result) == ["outside_boundary"] and result["can_save"] is False
    assert result["problems"][0]["where"] is not None


def test_exclusion_without_a_boundary_is_refused():
    result = review("exclusion", track(rect(3, 3)))
    assert codes(result) == ["no_boundary"] and result["problems"][0]["blocking"] is True
    result = review("exclusion", track(rect(3, 3)), map_error="unreadable")
    assert codes(result) == ["no_boundary"] and "unreadable" in result["problems"][0]["message"]


def test_exclusion_inside_either_of_two_boundaries_is_accepted():
    front, back = ring(rect(20, 10)), ring(rect(20, 10, 0, 50))
    assert codes(review("exclusion", track(rect(3, 3, 5, 55)), boundaries=[front, back])) == []


def test_exclusion_may_not_overlap_another_exclusion():
    lawn, tree = ring(rect(20, 10)), ring(rect(3, 3, 5, 5))
    result = review("exclusion", track(rect(3, 3, 6, 6)), boundaries=[lawn], exclusions=[tree])
    assert codes(result) == ["overlaps_zone"]


# --- review: path -------------------------------------------------------------------


def test_review_of_a_good_path():
    lawn = ring(rect(20, 10))
    result = review("path", track([(2, 2), (10, 2), (10, 8)]), boundaries=[lawn])
    assert result["problems"] == [] and result["can_save"] is True
    assert result["length_m"] == pytest.approx(14.0, abs=0.01)
    for field in ("closing_gap_m", "closing_segment", "area_m2", "perimeter_m"):
        assert result[field] is None


def test_a_path_may_cross_itself_and_need_not_close():
    lawn = ring(rect(20, 10))
    eight = track([(2, 2), (8, 8), (8, 2), (2, 8)])
    assert codes(review("path", eight, boundaries=[lawn])) == []


def test_path_needs_two_points_and_a_boundary():
    assert codes(review("path", track([(2, 2)]))) == ["too_few_points"]
    assert codes(review("path", track([(2, 2), (5, 5)]))) == ["no_boundary"]


def test_path_outside_the_boundary_or_through_an_exclusion_is_refused():
    lawn, tree = ring(rect(20, 10)), ring(rect(2, 2, 9, 4))
    out = review("path", track([(2, 2), (25, 2)]), boundaries=[lawn])
    assert codes(out) == ["outside_boundary"]
    through = review("path", track([(2, 5), (18, 5)]), boundaries=[lawn], exclusions=[tree])
    assert codes(through) == ["inside_exclusion"] and through["can_save"] is False
    assert FRAME.to_xy(*through["problems"][0]["where"]) == pytest.approx((9, 5), abs=0.01)
    around = review(
        "path",
        track([(2, 5), (8, 5), (8, 8), (12, 8), (12, 5)]),
        boundaries=[lawn],
        exclusions=[tree],
    )
    assert codes(around) == []


# --- review: a path inside the start margin -------------------------------------------


def test_a_path_inside_the_start_margin_is_saved_with_a_warning():
    """Review 4, found not fixed: a path taught 0.3 m from the edge passed the review (it
    is inside the boundary as drawn) and was then refused at every start (``geofence``)."""
    lawn, tree = ring(rect(20, 10)), ring(rect(2, 2, 9, 4))
    near_edge = review("path", track([(2, 2), (10, 2), (19.7, 2)]), boundaries=[lawn])
    assert codes(near_edge) == ["near_boundary"] and near_edge["can_save"] is True
    problem = near_edge["problems"][0]
    assert problem["blocking"] is False
    assert FRAME.to_xy(*problem["where"]) == pytest.approx((19.7, 2), abs=0.01)
    assert "0.30 m" in problem["message"] and "0.9 m" in problem["message"]
    assert "will be refused" in problem["message"]
    near_tree = review("path", track([(2, 6.5), (18, 6.5)]), boundaries=[lawn], exclusions=[tree])
    assert codes(near_tree) == ["near_exclusion"] and near_tree["can_save"] is True
    assert "0.50 m" in near_tree["problems"][0]["message"]


def test_the_start_margin_is_the_one_the_mission_start_check_uses():
    from backend.src.nav.fence_limits import FenceLimits
    from backend.src.services.teach_review import path_start_margin_m
    from backend.src.services.teach_store import PATH_WAYPOINT_SPEED

    assert path_start_margin_m() == pytest.approx(
        FenceLimits.load().margin_at(PATH_WAYPOINT_SPEED / 100 * 0.8)
    )
    lawn = ring(rect(20, 10))
    path = track([(2, 2), (19.2, 2)])  # 0.8 m from the edge
    assert codes(review("path", path, boundaries=[lawn], start_margin_m=0.5)) == []
    assert codes(review("path", path, boundaries=[lawn], start_margin_m=0.9)) == ["near_boundary"]
