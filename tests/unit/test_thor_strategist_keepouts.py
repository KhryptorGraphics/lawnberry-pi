"""The planner's keep-outs and pauses, seen from the Pi: what it reports, what it is told.

The mower stands halfway along a mowing row and reports 10 times a second on its own clock.
Its camera sees what is within 33 degrees of its heading. The planner computes beside the
answer, so a test keeps reporting until the answer it waits for arrives.
"""

import json
import math
import time
from concurrent.futures import Future
from typing import Literal

import numpy as np
import pytest
from pydantic import BaseModel
from shapely.geometry import LineString, Point

from backend.src.drivers.ai.yolo26 import Letterbox, join_looks, letterbox_params
from backend.src.models.thor_link import Detection, Downlink, Uplink
from backend.src.nav.fence_limits import COVERAGE_SPEED_MPS, FenceLimits
from backend.src.nav.thor_strategist import ThorStrategist
from backend.src.services.hailo_detections import CameraGeometry, DetectionFeed

# How far the Pi keeps its own plans from a fence; a keep-out is a thing's size on top.
ROOM = FenceLimits.load().coverage_inset_m()
LAT0, LON0 = 40.0, -75.0
K = 111_320.0 * math.cos(math.radians(LAT0))


def ll(x: float, y: float) -> tuple[float, float]:
    return (LAT0 + y / 111_320.0, LON0 + x / K)


YARD = [ll(0, 0), ll(40, 0), ll(40, 30), ll(0, 30)]

if "detector" in Uplink.model_fields:
    Report = Uplink
else:  # the link's model has no detector state yet: a stand-in with the same fields

    class _Detector(BaseModel):
        state: Literal["live", "stale", "down", "off"]
        age_s: float | None = None

    class Report(Uplink):
        detector: _Detector | None = None


class Mower:
    """The Pi as the planner sees it: position, heading, progress and what the camera sees."""

    def __init__(
        self, planner: ThorStrategist, x: float, y: float, heading: float, index: int
    ) -> None:
        self.planner, self.heading, self.index = planner, heading, index
        self.pos = planner.frame.xy(ll(x, y))
        self.t_ms = 0
        self.seq = 0

    @classmethod
    def mid_row(cls, planner: ThorStrategist) -> "Mower":
        rows = [i for i, leg in enumerate(planner.legs) if leg.blade]
        i = rows[len(rows) // 2]
        a, b = planner.legs[i - 1], planner.legs[i]
        mower = cls(planner, 0, 0, math.degrees(math.atan2(b.x - a.x, b.y - a.y)), i)
        mower.pos = ((a.x + b.x) / 2, (a.y + b.y) / 2)
        return mower

    def place(self, ahead: float, right: float = 0.0) -> tuple[float, float]:
        """A point ``ahead`` of the mower and ``right`` of it, in the planner's metres."""
        h = math.radians(self.heading)
        x, y = self.pos
        return (
            x + ahead * math.sin(h) + right * math.cos(h),
            y + ahead * math.cos(h) - right * math.sin(h),
        )

    def place_to_come(self, ahead: float, aside: float) -> tuple[float, float]:
        """A point ``ahead`` of the mower and ``aside`` of it, towards the rows still to mow."""
        row = next(leg for leg in self.planner.legs[self.index + 1 :] if leg.blade)
        h = math.radians(self.heading)
        right = (row.x - self.pos[0]) * math.cos(h) - (row.y - self.pos[1]) * math.sin(h)
        return self.place(ahead, math.copysign(aside, right))

    def _box(
        self, cls: str, xy: tuple[float, float], conf: float = 0.9, cut: list | None = None
    ) -> Detection | None:
        dx, dy = xy[0] - self.pos[0], xy[1] - self.pos[1]
        bearing = (math.degrees(math.atan2(dx, dy)) - self.heading + 180) % 360 - 180
        away = math.hypot(dx, dy)
        if abs(bearing) > 33 or away > 12:
            return None
        return Detection(cls=cls, bearing_deg=bearing, range_m=away, conf=conf, cut_m=cut)

    def tick(self, *things: tuple, state: str | None = "live", **kw) -> Downlink:
        """Report once. ``things`` are (class, point[, confidence[, where the side of the picture
        cuts it off]]); ``state`` None: an older Pi."""
        self.t_ms += 100
        self.seq += 1
        lat, lon = self.planner.frame.ll(*self.pos)
        boxes = [box for thing in things if (box := self._box(*thing)) is not None]
        return self.planner.on_uplink(
            Report(
                sid=7,
                seq=self.seq,
                t_ms=self.t_ms,
                lat=lat,
                lon=lon,
                fix="rtk_fixed",
                heading_deg=self.heading % 360,
                waypoint_index=self.index,
                detections=boxes,
                detector=None if state is None else {"state": state, "age_s": 0.05},
                **kw,
            )
        )

    def resumes(self, *things: tuple, ticks: int = 600, **kw) -> Downlink:
        """Report until the planner lets the mower move; returns that answer."""
        down = None
        for _ in range(ticks):
            down = self.tick(*things, **kw)
            if not down.pause:
                return down
            time.sleep(0.01)
        raise AssertionError(f"still paused after {ticks} reports: {down.plan_id!r}")

    def stays_paused(self, *things: tuple, ticks: int, **kw) -> Downlink:
        for _ in range(ticks):
            down = self.tick(*things, **kw)
            assert down.pause and not down.waypoints, "the planner let the mower move"
            time.sleep(0.005)
        return down

    def clearance(self, xy: tuple[float, float]) -> float:
        """How near the rest of the plan, from where the mower stands, comes to ``xy``."""
        path = [self.pos] + [(leg.x, leg.y) for leg in self.planner.legs[self.index :]]
        return min(
            LineString([a, b]).distance(Point(xy)) for a, b in zip(path, path[1:], strict=False)
        )


def _xy(s: ThorStrategist, down: Downlink, n: int = 0) -> tuple[float, float]:
    return s.frame.xy((down.waypoints[n].lat, down.waypoints[n].lon))


def _whole(s: ThorStrategist) -> None:
    assert s.coverage_fraction() > 0.97, "the yard is not planned to be mowed"
    assert s.violations() == []


# ------------------------------------ people -------------------------------------


@pytest.mark.parametrize("ahead", [1.0, 1.5])
def test_a_person_close_ahead_who_leaves_does_not_end_the_plan(ahead):
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    assert not mower.tick().pause
    mower.stays_paused(("person", mower.place(ahead)), ticks=50)
    down = mower.resumes()  # they walked away
    assert down.start_index == mower.index and down.waypoints
    _whole(s)


def test_a_person_walking_across_ahead_never_holds_up_an_answer():
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    assert not mower.tick().pause
    times = []
    for i in range(600):  # a minute on the Pi's clock: 6 m ahead, to and fro at 1.2 m/s
        right = 3.0 - abs((i * 0.12) % 12.0 - 6.0)
        person = ("person", mower.place(6.0, right))
        started = time.perf_counter()
        mower.tick(person)
        times.append(time.perf_counter() - started)
        # The Pi drops the link, and with it the authorisation, after 0.5 s of silence.
        assert times[-1] < 0.5, f"answer {i} took {times[-1]:.2f} s"
        time.sleep(0.002)
    times.sort()
    assert times[int(0.99 * len(times))] < 0.1
    mower.resumes()  # gone: the mow goes on
    _whole(s)


def test_people_are_given_more_room_than_things():
    room = {}
    for cls in ("person", "rock"):
        s = ThorStrategist(YARD)
        mower = Mower.mid_row(s)
        thing = (cls, mower.place(9.0))  # farther than a person's radius: a way round exists
        assert mower.tick(thing).pause, "it stands on the row ahead"
        mower.resumes(thing)
        room[cls] = mower.clearance(thing[1])
    assert room["rock"] >= 1.0 + ROOM - 0.05, "a metre for the thing, then as from a fence"
    assert room["person"] >= room["rock"] + 0.5


# ------------------------------------ classes ------------------------------------


@pytest.mark.parametrize("cls", ["path", "driveway", "mulch", "gravel", "stepping_stone"])
def test_a_surface_is_not_an_obstacle(cls):
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    before = s.waypoints()
    assert not mower.tick((cls, mower.place(3.0))).pause
    assert not mower.tick((cls, mower.place(3.0))).pause
    assert s.waypoints() == before


@pytest.mark.parametrize("cls", ["water", "hole", "ditch", "dropoff", "gizmo", "unknown_obstacle"])
def test_a_hazard_and_anything_unknown_is_an_obstacle(cls):
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    thing = (cls, mower.place(6.0))
    assert mower.tick(thing).pause
    mower.resumes(thing)
    assert mower.clearance(thing[1]) >= 1.0 + ROOM - 0.05


# ------------------------------ what the map knows -------------------------------


def _beside_the_fence(s: ThorStrategist) -> tuple[Mower, float]:
    """The mower at the start of the outermost row, and which side the boundary is on (1: right)."""
    first = next(i for i, leg in enumerate(s.legs) if leg.blade)
    a, b = s.legs[first - 1], s.legs[first]
    mower = Mower(s, 0, 0, math.degrees(math.atan2(b.x - a.x, b.y - a.y)), first)
    mower.pos = (a.x, a.y)
    fence_is_right = s.boundary.contains(Point(mower.place(0, -ROOM - 1)))
    return mower, 1.0 if fence_is_right else -1.0


@pytest.mark.parametrize("cls", ["fence", "hedge", "house", "bed"])
def test_the_fence_along_the_row_takes_none_of_it_away(cls):
    """In a picture 90 degrees wide it is one box from the side of the picture to its middle. The
    lower edge of that box lies on the lawn, as far ahead as the fence is to the side."""
    s = ThorStrategist(YARD)
    mower, side = _beside_the_fence(s)
    box = mower.place(ROOM, side * ROOM / 2)
    for _ in range(20):
        down = mower.tick((cls, box, 0.9, [side * ROOM / 2]))
        assert not down.pause and down.waypoints
    assert s.state.keep_outs == []
    # An older Pi does not say that it is cut off: something seems to stand there.
    mower.tick((cls, box))
    assert [k.cls for k in s.state.keep_outs] == [cls]


async def test_a_piece_of_the_fence_that_only_the_second_look_saw_is_the_fence_too():
    """The second look is at the middle of the picture, columns 320 to 960 (``join_looks``). The
    mower is turned 30 degrees towards the fence, and what that look shows of it ends there."""
    s = ThorStrategist(YARD)
    mower, side = _beside_the_fence(s)
    mower.heading += 30.0 * side
    camera = CameraGeometry(hfov_deg=90.0, vfov_deg=73.74, height_m=1.5, pitch_down_deg=25.0)
    end = 640 + 320 * side

    def towards_the_fence(row: int) -> float:
        bearing, away = camera.project([end, 0, end, row], 1280, 960)
        return away * math.sin(math.radians(bearing * side + 30.0))

    foot = next(row for row in range(800, 300, -1) if towards_the_fence(row) >= ROOM)
    far = 640 - 130 * side
    box = [min(far, end), 190, max(far, end), foot]
    piece = {"class": "fence", "class_id": 0, "confidence": 0.9, "bbox": box}
    looks = [letterbox_params(1280, 960, 640), Letterbox(1.0, 0.0, 0.0, 640, 640, 320, 160)]

    async def fetch():
        objects = join_looks([[], [piece]], looks, 100)
        return {
            "frame_id": "f",
            "width": 1280,
            "height": 960,
            "captured_mono_ms": time.monotonic_ns() // 1_000_000,
            "annotations": [{"type": "object_detection", "objects": objects}],
        }

    feed = DetectionFeed(camera, min_conf=0.4, max_age_s=5.0, period_s=0.2, fetch=fetch)
    await feed.poll_once()
    (fence,), _ = feed.uplink_detections()
    bearing = math.radians(fence.bearing_deg)
    place = mower.place(fence.range_m * math.cos(bearing), fence.range_m * math.sin(bearing))
    mower.tick(("fence", place, 0.9, fence.cut_m))
    assert s.state.keep_outs == []
    # Without the word that it goes on, it is something on the lawn.
    mower.tick(("fence", place))
    assert [k.cls for k in s.state.keep_outs] == ["fence"]


def test_a_house_inside_a_no_go_zone_takes_nothing_from_the_rows_beside_it():
    zone = [ll(15, 12), ll(25, 12), ll(25, 18), ll(15, 18)]
    s = ThorStrategist(YARD, no_go=[zone])
    south_wall = s.frame.xy(ll(20, 12))
    mower = Mower(s, 20, 5, 0.0, 1)
    before = list(s.legs)
    # The camera nods: the wall is seen a metre nearer, then a metre farther than it is.
    for off in (-1.0, 0.0, 1.0):
        mower.tick(("house", (south_wall[0], south_wall[1] + off)))
    assert s.state.keep_outs == [] and s.legs == before


def test_a_hedge_the_map_does_not_have_is_planned_round():
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    hedge = ("hedge", mower.place(7.0))
    mower.tick(hedge)
    mower.resumes(hedge)
    assert mower.clearance(hedge[1]) >= 1.0 + ROOM - 0.05


def test_the_crown_of_a_tree_does_not_reach_for_the_fence():
    """A tree nobody mapped, 3 m inside the fence: its leaves hang over the fence, where the side
    of the picture cuts them off; its trunk stands beside the outermost row."""
    s = ThorStrategist(YARD)
    mower, side = _beside_the_fence(s)
    trunk = mower.place(5.0, side * (ROOM - 3.0))
    mower.tick(("tree", trunk, 0.9, [side * 3.5]))
    assert [k.cls for k in s.state.keep_outs] == ["tree"]


def test_a_post_near_the_fence_is_a_post_in_time():
    """From 10 m away it may be the fence's own: the camera nods. From 5 m it is not."""
    s = ThorStrategist(YARD)
    mower, side = _beside_the_fence(s)
    post = ("post", mower.place(10.0, side * (ROOM - 2.5)))
    mower.tick(post)
    assert s.state.keep_outs == []
    mower.pos = mower.place(5.0)
    mower.tick(post)
    assert [k.cls for k in s.state.keep_outs] == ["post"]


def test_a_new_shed_by_the_fence_is_not_taken_for_the_fence():
    """It ends 0.7 m from the fence and is in the picture as a whole until the mower is close. When
    the side of the picture then cuts it off there, it has its keep-out and keeps it."""
    s = ThorStrategist(YARD)
    mower, side = _beside_the_fence(s)
    shed = mower.place(7.0, side * 1.2)
    mower.tick(("shed", shed))
    assert [k.cls for k in s.state.keep_outs] == ["shed"]
    a_little_off = mower.place(7.3, side * 1.2)
    mower.pos = mower.place(3.5)  # from here an empty spot would be believed
    for _ in range(100):  # ten seconds
        mower.tick(("shed", a_little_off, 0.9, [side * (ROOM - 1.2 - 0.7)]))
    assert [k.cls for k in s.state.keep_outs] == ["shed"]


@pytest.mark.parametrize("cls", ["wire", "toy", "person", "unknown_obstacle"])
def test_what_can_lie_anywhere_counts_beside_the_fence_too(cls):
    s = ThorStrategist(YARD)
    mower, side = _beside_the_fence(s)
    mower.tick((cls, mower.place(8.0, side * (ROOM - 0.3)), 0.9, [side * 1.5]))
    assert [k.cls for k in s.state.keep_outs] == [cls]


def test_a_box_the_pi_let_through_counts_whatever_its_confidence():
    """With a detector state on board, the Pi has applied the class's own limit already."""
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    assert mower.tick(("child", mower.place(6.0), 0.3)).pause


def test_an_older_pi_keeps_the_old_limit_and_nothing_of_its_expires():
    """No detector state: an empty list may be a dead detector, so it clears nothing."""
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    assert not mower.tick(("rock", mower.place(6.0), 0.45), state=None).pause
    thing = ("person", mower.place(9.0), 0.6)
    assert mower.tick(thing, state=None).pause
    mower.resumes(thing, state=None)
    for _ in range(600):
        mower.tick(state=None)
    assert mower.clearance(thing[1]) >= 2.0 + ROOM - 0.1


# ------------------------------------ detector -----------------------------------


@pytest.mark.parametrize("state", ["down", "stale", "off"])
def test_a_detector_that_stops_pauses_the_plan_and_clears_nothing(state):
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place(6.0))
    assert mower.tick(rock).pause
    mower.resumes(rock)
    for _ in range(300):  # half a minute of the empty lists a dead detector sends
        down = mower.tick(state=state)
        assert down.pause and state in down.plan_id
    assert mower.clearance(rock[1]) >= 1.0 + ROOM - 0.05, "forgotten without being looked at"
    mower.resumes(rock)


# ------------------------------------ how long -----------------------------------


def test_a_fixed_thing_stays_until_its_spot_has_been_seen_free():
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place(6.0))
    assert mower.tick(rock).pause
    mower.resumes(rock)
    mower.heading += 180  # looks the other way for a minute
    for _ in range(600):
        mower.tick()
    mower.heading -= 180
    assert mower.tick(rock).pause is False and mower.clearance(rock[1]) >= 1.0 + ROOM - 0.05
    for _ in range(100):  # ten seconds of looking at an empty spot
        mower.tick()
        time.sleep(0.005)
    mower.resumes()
    mower.heading += 180
    assert mower.tick(state="down").pause
    mower.resumes()  # a pause is when the freed spot is planned again
    assert mower.clearance(rock[1]) < 1.0


def test_a_person_who_left_the_picture_is_forgotten_after_a_while():
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    person = ("person", mower.place(9.0))
    assert mower.tick(person).pause
    mower.resumes(person)
    mower.heading += 180
    for _ in range(200):  # twenty seconds without them in the picture
        mower.tick()
    mower.tick(state="down")
    mower.resumes()
    assert mower.clearance(person[1]) < 1.0


# -------------------------------- standing inside --------------------------------


def test_a_spot_seen_empty_from_farther_than_the_thing_was_found_proves_nothing():
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place(6.0))
    assert mower.tick(rock).pause
    mower.resumes(rock)
    mower.pos = mower.place(-1.5)  # 7.5 m off: in the picture, but never found from so far
    for _ in range(100):
        mower.tick()
    mower.tick(state="down")
    mower.resumes()
    assert mower.clearance(rock[1]) >= 1.0 + ROOM - 0.05


def test_inside_a_new_keep_out_the_mower_waits_and_then_backs_out_the_shortest_way():
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    assert not mower.tick().pause
    rock = ("rock", mower.place(1.0))
    mower.stays_paused(rock, ticks=30)  # three seconds: it waits first
    down = mower.resumes(rock)
    first = _xy(s, down)
    assert down.waypoints[0].blade is False
    assert math.dist(first, rock[1]) >= 1.0 + ROOM - 0.1, "out of the keep-out"
    assert math.dist(first, mower.pos) <= ROOM + 0.3, "not farther than the shortest way out"
    nearest = LineString([mower.pos, first]).distance(Point(rock[1]))
    assert nearest >= 1.0 - 0.02, "never nearer to the thing than the mower is now"
    # The Pi counts the point reached from 0.2 m short of it: that is out for good.
    back = 0.2 / math.dist(mower.pos, first)
    mower.pos = tuple(f + (p - f) * back for f, p in zip(first, mower.pos, strict=True))
    mower.index = down.start_index + 1
    for _ in range(100):
        assert not mower.tick(rock).pause, "waiting again for the same thing"


def test_no_legal_way_out_asks_for_a_person():
    s = ThorStrategist(YARD)
    # In a corner of what the mower may use, with the thing between it and the rest.
    mower = Mower(s, ROOM + 0.07, ROOM + 0.07, 45.0, 0)
    rock = ("rock", mower.place(1.4))
    down = mower.stays_paused(rock, ticks=150)
    assert down.plan_id == "help: no way out", down.plan_id


# ------------------------- doubtful data, late plans ------------------------------


def _rock_planned_round(s: ThorStrategist) -> tuple[Mower, tuple]:
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place(7.0))
    mower.tick(rock)
    mower.resumes(rock)
    return mower, rock


def test_a_nearer_thing_hides_the_spot_behind_it():
    s = ThorStrategist(YARD)
    mower, rock = _rock_planned_round(s)
    bush = ("hedge", mower.place(5.6))
    mower.tick(bush)
    mower.resumes(bush)
    for _ in range(100):  # ten seconds: the bush in view, the rock not
        mower.tick(bush)
    assert [k.cls for k in s.state.keep_outs] == ["rock", "hedge"]
    mower.tick(state="down")
    mower.resumes(bush)
    assert mower.clearance(rock[1]) >= 1.0 + ROOM - 0.05, "a hidden rock was taken for gone"


def test_a_list_the_pi_had_to_cut_clears_nothing():
    s = ThorStrategist(YARD)
    mower, rock = _rock_planned_round(s)
    for _ in range(100):  # the rock is not in the list, but the list is not complete
        mower.tick(detections_dropped=2)
    mower.tick(state="down")
    mower.resumes()
    assert mower.clearance(rock[1]) >= 1.0 + ROOM - 0.05


class Held:
    """A planner that finishes only when the test says so."""

    def __init__(self) -> None:
        self.jobs: list = []

    def submit(self, fn, *args):
        done: Future = Future()
        self.jobs.append((done, fn, args))
        return done

    def finish(self) -> None:
        for done, fn, args in self.jobs:
            if not done.done():
                done.set_result(fn(*args))


# ------------------------------- driving on to the cut ------------------------------

# How near the antenna of a mower under way may come to a thing's middle, and to a person's.
NEAR_THING = 1.0 + FenceLimits.load().margin_at(COVERAGE_SPEED_MPS)
NEAR_PERSON = 2.0 + ROOM


class Prompt(Held):
    """A planner that has finished by the next report."""

    def submit(self, fn, *args):
        done = super().submit(fn, *args)
        self.finish()
        return done


def _drive(mower: Mower, thing: tuple, near: float, *, ticks: int, **kw) -> list[Downlink]:
    """Drive what is sent, as the Pi does, until a pause; no answer may send a leg within
    ``near`` of ``thing``."""
    s, answers = mower.planner, []
    for _ in range(ticks):
        down = mower.tick(thing, **kw)
        answers.append(down)
        if down.pause:
            break
        path = [mower.pos] + [_xy(s, down, n) for n in range(len(down.waypoints))]
        for a, b in zip(path, path[1:], strict=False):
            gap = LineString([a, b]).distance(Point(thing[1]))
            assert gap >= near - 0.05, f"sent a leg {gap:.2f} m from the {thing[0]}"
        goal = path[1]
        away = math.dist(mower.pos, goal)
        if away <= 0.4:
            mower.pos, mower.index = goal, mower.index + 1
        else:
            mower.heading = math.degrees(math.atan2(*np.subtract(goal, mower.pos)))
            mower.pos = tuple(
                p + (g - p) * 0.4 / away for p, g in zip(mower.pos, goal, strict=True)
            )
    return answers


def test_the_mower_drives_on_to_a_thing_farther_on_and_round_it():
    planning = Prompt()
    s = ThorStrategist(YARD, executor=planning)
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place_to_come(10.0, 6.0))  # in view, ahead and aside: on a later row
    start = mower.index
    answers = _drive(mower, rock, NEAR_THING, ticks=400)
    assert [d.plan_id for d in answers if d.pause] == []
    assert planning.jobs, "a way round it was planned from where the cut was"
    assert mower.index > start + 4, "it went on past the row the rock is at"


def test_it_holds_where_the_rock_begins_while_the_way_round_is_late():
    planning = Held()
    s = ThorStrategist(YARD, executor=planning)
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place_to_come(10.0, 6.0))
    answers = _drive(mower, rock, NEAR_THING, ticks=400)
    assert answers[0].waypoints and not answers[0].pause, "it may go on up to the rock"
    assert answers[-1].pause and answers[-1].plan_id == "planning: rock ahead"
    stands = mower.index
    for _ in range(20):  # still no plan: nothing is sent, however long it takes
        down = mower.tick(rock)
        assert down.pause and not down.waypoints and down.start_index == stands
    planning.finish()
    assert mower.resumes(rock).start_index == stands


def test_every_answer_looks_again_at_the_newest_keep_outs():
    s = ThorStrategist(YARD, executor=Held())  # no plan comes: only the cut protects
    mower = Mower.mid_row(s)
    far = ("rock", mower.place_to_come(10.0, 6.0))
    first = mower.tick(far)
    assert not first.pause and first.waypoints
    near = ("toy", mower.place(6.0))  # on the row it is driving
    down = mower.tick(far, near)
    assert down.pause and not down.waypoints, "the answer used the keep-outs of a moment ago"


@pytest.mark.parametrize("state", ["stale", "down", "off", None])
def test_only_a_live_detector_lets_it_drive_up_to_something(state):
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place_to_come(10.0, 6.0))
    assert not mower.tick().pause
    down = mower.tick(rock, state="live" if state else None)
    if state:
        assert not down.pause
        down = mower.tick(rock, state=state)
    assert down.pause and not down.waypoints


def test_a_persons_radius_on_the_next_leg_holds_the_mower():
    s = ThorStrategist(YARD)
    mower = Mower.mid_row(s)
    assert not mower.tick().pause
    # 6 m beside the row: a thing there would be passed, a person there is not
    beside = mower.place_to_come(10.0, 6.0)
    assert NEAR_THING < 6.0 < NEAR_PERSON
    assert not mower.tick(("rock", beside)).pause and s.state.keep_outs
    assert mower.tick(("person", beside)).pause


def test_a_person_farther_on_does_not_stop_it_nor_change_the_plan():
    planning = Held()
    s = ThorStrategist(YARD, executor=planning)
    mower = Mower.mid_row(s)
    plan = s.waypoints()
    person = ("person", mower.place_to_come(10.0, 6.45))  # just clear of the row it drives
    assert 6.45 > NEAR_PERSON
    down = mower.tick(person)
    assert [k.cls for k in s.state.keep_outs] == ["person"]
    assert not down.pause and 0 < len(down.waypoints) < 4, "only up to where their radius begins"
    assert planning.jobs == [] and s.waypoints() == plan, "gone before the mower gets there"


def test_a_plan_for_a_place_the_mower_has_left_is_thrown_away():
    planning = Held()
    s = ThorStrategist(YARD, executor=planning)
    mower = Mower.mid_row(s)
    rock = ("rock", mower.place(6.0))
    assert mower.tick(rock).pause and len(planning.jobs) == 1
    mower.pos = mower.place(1.5)  # moved on while it was being planned
    planning.finish()
    assert mower.tick(rock).pause, "a plan from 1.5 m back was used"
    assert len(planning.jobs) == 2, "and a new one asked for"
    planning.finish()
    assert not mower.tick(rock).pause


# ------------------------------------ restart ------------------------------------


def _state_left_behind(tmp_path, mower: Mower, *ghosts) -> ThorStrategist:
    """The file the earlier planner saved after someone walked up: the rest of the plan was
    dropped and the keep-out kept, with nothing but its position."""
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "plan_id": "old",
                "next_index": mower.index,
                "obstacles_xy": [list(g) for g in ghosts],
                "legs": [[leg.x, leg.y, leg.blade] for leg in mower.planner.legs[: mower.index]],
            }
        )
    )
    restarted = ThorStrategist(YARD)
    restarted.load(path)
    mower.planner = restarted
    return restarted


def test_a_restart_with_old_keep_outs_finishes_the_yard(tmp_path):
    mower = Mower.mid_row(ThorStrategist(YARD))
    s = _state_left_behind(tmp_path, mower, mower.place(1.0), mower.place(4.0, 1.0))
    down = mower.resumes()
    assert down.waypoints and down.plan_id == "old" and down.start_index == mower.index
    for _ in range(100):  # the spot ahead is looked at and is empty
        mower.tick()
        time.sleep(0.005)
    mower.tick(state="down")
    mower.resumes()
    _whole(s)


def test_an_operator_can_clear_the_keep_outs(tmp_path):
    mower = Mower.mid_row(ThorStrategist(YARD))
    behind = mower.place(-6.0)
    s = _state_left_behind(tmp_path, mower, behind)  # never in the picture from here
    mower.resumes()
    assert mower.clearance(behind) >= 1.0 + ROOM - 0.05
    s.clear_keep_outs()
    mower.tick(state="down")
    mower.resumes()
    assert mower.clearance(behind) < 1.0
    _whole(s)
