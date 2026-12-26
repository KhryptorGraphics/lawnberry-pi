"""The navigation-level vision guard: caps, holds, fail-open, and the composite's strictness.

The guard is the third layer's only authority and it is deliberately weak: it may slow or hold
an autonomous run and nothing else. These tests pin the two ends that matter -- a close obstacle
holds, a mid-range one caps -- and the fail-open cases that keep a switched-off Thor from
freezing the mower. The distance that decides is past the mower's front edge, and only while
the Thor and the Pi hold the same mount numbers.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.src.models.safety_limits import ObstacleStopLimits
from backend.src.models.thor_stereo import ThorMount
from backend.src.safety.stopping_distance import StoppingDistanceModel
from backend.src.services.thor_stereo_wiring import (
    StereoGuardConfig,
    StereoMountConfig,
    load_stereo_config,
)
from backend.src.services.vision_obstacle_guard import (
    CompositeObstacleGuard,
    VisionAssessment,
    VisionObstacleGuard,
)

#: The lens 0.25 m ahead of the GNSS antenna, the front edge 2.1 m ahead of the lens.
MOUNT = {
    "height_m": 1.5,
    "pitch_down_deg": 25.0,
    "yaw_deg": 0.0,
    "forward_offset_m": 0.25,
    "right_offset_m": 0.0,
    "front_edge_m": 2.1,
}


class FakeStereo:
    """The ThorStereoService surface the guard reads."""

    def __init__(
        self,
        *,
        online: bool = True,
        age_ms: int | None = 100,
        depth_valid: bool = True,
        obstacles: list[dict[str, Any]] | None = None,
        raises: bool = False,
        thor_mount: dict[str, Any] | None = MOUNT,
    ) -> None:
        self.online = online
        self.age_ms = age_ms
        self.depth_valid = depth_valid
        self.obstacles = obstacles if obstacles is not None else []
        self.raises = raises
        self.thor_mount = thor_mount

    def status(self) -> dict[str, Any]:
        if self.raises:
            raise RuntimeError("status exploded")
        return {
            "id": "thor_stereo",
            "online": self.online,
            "age_ms": self.age_ms,
            "depth_valid": self.depth_valid,
            "obstacles": self.obstacles,
        }

    def latest(self) -> Any:
        if self.age_ms is None:
            return None
        mount = None if self.thor_mount is None else ThorMount(**self.thor_mount)
        return SimpleNamespace(mount=mount)


def _raw(distance_m: float, score: float = 0.9) -> dict[str, Any]:
    """An obstacle as the Thor reports it: ``distance_m`` from the GNSS antenna."""
    return {
        "kind": "obstacle",
        "label": None,
        "score": score,
        "distance_m": distance_m,
        "bearing_deg": 0.0,
        "width_m": 0.3,
        "height_m": 0.5,
    }


def _obstacle(ahead_m: float, score: float = 0.9) -> dict[str, Any]:
    """An obstacle ``ahead_m`` past the mower's front edge."""
    return _raw(ahead_m + MOUNT["front_edge_m"] + MOUNT["forward_offset_m"], score)


def _guard(service: FakeStereo, *, mount: dict[str, Any] = MOUNT, **cfg: Any):
    config = StereoGuardConfig(mount=StereoMountConfig(**mount), **cfg)
    return VisionObstacleGuard(service, ObstacleStopLimits(), config)


def test_an_object_at_the_front_edge_holds():
    """Camera-to-front 2.10 m, an object the camera puts at 2.1 m: it touches the mower."""
    at_front = {**MOUNT, "forward_offset_m": 0.0}
    service = FakeStereo(obstacles=[_raw(2.1)], thor_mount=at_front)
    verdict = _guard(service, mount=at_front).assess()
    assert verdict.hold is True and verdict.lever_cap == 0.0
    assert "0.00 m" in verdict.reasons[0] and "front edge" in verdict.reasons[0]


def test_the_cap_is_for_the_free_distance_past_the_front_edge():
    """The lens behind the antenna: the offset comes out before the front edge does."""
    mount = {**MOUNT, "forward_offset_m": -0.4}
    service = FakeStereo(obstacles=[_raw(2.1 - 0.4 + 1.5)], thor_mount=mount)
    verdict = _guard(service, mount=mount).assess()
    model = StoppingDistanceModel(ObstacleStopLimits())
    assert verdict.speed_cap_mps == pytest.approx(
        model.max_speed_for_range(1.5, extra_latency_s=0.1)
    )


def test_an_obstacle_behind_the_front_edge_holds():
    """Whatever is left behind the front edge after the Thor masked the mower is at the mower."""
    assert _guard(FakeStereo(obstacles=[_obstacle(-0.6)])).assess().hold is True


def test_without_a_front_edge_there_is_no_verdict_and_it_says_why():
    unmeasured = {**MOUNT, "front_edge_m": None}
    service = FakeStereo(obstacles=[_raw(0.5)], thor_mount=unmeasured)
    guard = _guard(service, mount=unmeasured)
    verdict = guard.assess()
    assert (verdict.hold, verdict.speed_cap_mps, verdict.lever_cap) == (False, None, None)
    assert "front edge is not measured" in verdict.reasons[0]
    assert "config/stereo.local.yaml" in verdict.reasons[0]
    assert guard.status()["reasons"] == list(verdict.reasons)


@pytest.mark.parametrize(
    ("thor", "needles"),
    [
        (
            {**MOUNT, "height_m": 0.55, "front_edge_m": 1.9},
            ("height_m: Thor 0.55, Pi 1.5", "front_edge_m: Thor 1.9, Pi 2.1"),
        ),
        ({**MOUNT, "pitch_down_deg": 12.0}, ("pitch_down_deg: Thor 12.0, Pi 25.0",)),
        ({**MOUNT, "yaw_deg": 3.0}, ("yaw_deg: Thor 3.0, Pi 0.0",)),
        ({**MOUNT, "forward_offset_m": 0.0}, ("forward_offset_m: Thor 0.0, Pi 0.25",)),
        ({**MOUNT, "right_offset_m": 0.2}, ("right_offset_m: Thor 0.2, Pi 0.0",)),
        ({**MOUNT, "front_edge_m": None}, ("front_edge_m: Thor not set, Pi 2.1",)),
        (None, ("does not say which mount numbers",)),
    ],
)
def test_a_thor_with_other_mount_numbers_gets_no_verdict(thor, needles):
    """Two different mounts put the same obstacle in two places: neither is believed."""
    service = FakeStereo(obstacles=[_obstacle(0.3)], thor_mount=thor)
    verdict = _guard(service).assess()
    assert (verdict.hold, verdict.speed_cap_mps, verdict.lever_cap) == (False, None, None)
    for needle in needles:
        assert needle in verdict.reasons[0]


def test_the_reasons_name_the_propertys_gpu_machine(tmp_path, monkeypatch):
    (tmp_path / "site.env").write_text('GPU_HOST_NAME="V100 server"\n')
    monkeypatch.setenv("LAWNBERRY_SITE_FILE", str(tmp_path / "site.env"))
    service = FakeStereo(obstacles=[_obstacle(0.3)], thor_mount={**MOUNT, "yaw_deg": 3.0})

    reason = _guard(service).assess().reasons[0]

    assert reason.startswith("V100 server stereo: no verdict: the V100 server and the Pi")
    assert "yaw_deg: V100 server 3.0, Pi 0.0" in reason and "Thor" not in reason


def test_a_number_the_pi_lacks_gets_no_verdict():
    mount = {key: value for key, value in MOUNT.items() if key != "height_m"}
    verdict = _guard(FakeStereo(obstacles=[_obstacle(0.3)]), mount=mount).assess()
    assert verdict.hold is False and verdict.lever_cap is None
    assert "height_m: Thor 1.5, Pi not set" in verdict.reasons[0]


def test_status_shows_the_numbers_each_side_uses():
    status = _guard(FakeStereo(thor_mount={**MOUNT, "height_m": 0.55})).status()
    assert status["mount"] == MOUNT
    assert status["thor_mount"]["height_m"] == 0.55


def test_the_guard_reads_its_mount_from_the_mount_block(tmp_path: Path):
    path = tmp_path / "stereo.yaml"
    path.write_text(
        "mount:\n"
        + "".join(f"  {key}: {value}\n" for key, value in MOUNT.items())
        + "guard:\n  max_age_s: 0.4\n",
        encoding="utf-8",
    )
    config = load_stereo_config(path)
    assert config.guard.mount == StereoMountConfig(**MOUNT)
    assert config.guard.max_age_s == 0.4


def test_an_unusable_mount_block_leaves_the_guard_without_a_verdict(tmp_path: Path):
    """A typo must not silently become a default; the result and guard blocks stay as written."""
    path = tmp_path / "stereo.yaml"
    path.write_text("mount:\n  front_edge: 2.1\nresult:\n  peer: 10.0.0.2\n", encoding="utf-8")
    config = load_stereo_config(path)
    assert config.guard.mount == StereoMountConfig()
    assert config.result.peer == "10.0.0.2"
    verdict = _guard(FakeStereo(obstacles=[_obstacle(0.3)]), mount={}).assess()
    assert verdict.lever_cap is None and "front edge is not measured" in verdict.reasons[0]


def test_the_shipped_config_waits_for_the_front_edge_and_hears_the_alta_on_the_cable():
    config = load_stereo_config(Path(__file__).resolve().parents[2] / "config" / "stereo.yaml")
    assert config.guard.mount.front_edge_m is None
    assert config.result.peer == "10.73.56.2"


def test_an_obstacle_at_half_a_metre_holds():
    guard = _guard(FakeStereo(obstacles=[_obstacle(0.5)]))
    verdict = guard.assess()
    assert verdict.hold is True
    assert verdict.speed_cap_mps == 0.0 and verdict.lever_cap == 0.0
    assert "0.50 m" in verdict.reasons[0]


def test_an_obstacle_at_two_metres_caps_but_does_not_hold():
    guard = _guard(FakeStereo(obstacles=[_obstacle(2.0)]))
    verdict = guard.assess()
    assert verdict.hold is False
    assert verdict.speed_cap_mps is not None and 0.0 < verdict.speed_cap_mps <= 0.8
    assert verdict.lever_cap == pytest.approx(verdict.speed_cap_mps / 0.8)
    assert "cap" in verdict.reasons[0]


def test_the_nearest_obstacle_decides():
    guard = _guard(FakeStereo(obstacles=[_obstacle(4.0), _obstacle(1.2), _obstacle(3.0)]))
    verdict = guard.assess()
    assert verdict.hold is False and "1.20 m" in verdict.reasons[0]


def test_a_sparse_cluster_still_caps_by_default():
    """``score`` is the cluster's cell fill, not a confidence: two cells at 0.22 is an obstacle.

    The Thor already admitted the cluster through ``obstacles.min_cells``, so the guard's
    default (``min_score: 0.0``) must not throw it away for looking sparse.
    """
    guard = _guard(FakeStereo(obstacles=[_obstacle(2.0, score=0.22)]))
    verdict = guard.assess()
    assert verdict.hold is False
    assert verdict.speed_cap_mps is not None and verdict.speed_cap_mps > 0.0
    assert "2.00 m" in verdict.reasons[0]


def test_a_low_score_obstacle_is_ignored_when_the_operator_sets_a_floor():
    guard = _guard(FakeStereo(obstacles=[_obstacle(0.4, score=0.1)]), min_score=0.4)
    assert guard.assess() == VisionAssessment(False, None, None, ())


def test_an_older_result_is_worth_less_speed():
    fresh = _guard(FakeStereo(age_ms=50, obstacles=[_obstacle(2.0)]))
    old = _guard(FakeStereo(age_ms=450, obstacles=[_obstacle(2.0)]))
    assert old.assess().speed_cap_mps < fresh.assess().speed_cap_mps


@pytest.mark.parametrize(
    "service",
    [
        FakeStereo(online=False),
        FakeStereo(age_ms=None),
        FakeStereo(age_ms=900),  # over guard.max_age_s (0.5)
        FakeStereo(depth_valid=False),
        FakeStereo(obstacles=[]),
        FakeStereo(raises=True),
    ],
)
def test_no_usable_result_is_no_verdict(service):
    assert _guard(service).assess() == VisionAssessment(False, None, None, ())


def test_a_disabled_guard_never_speaks():
    guard = _guard(FakeStereo(obstacles=[_obstacle(0.3)]), enabled=False)
    assert guard.assess() == VisionAssessment(False, None, None, ())
    assert guard.status()["enabled"] is False


def test_a_person_is_not_limited_unless_the_config_says_so():
    assert _guard(FakeStereo()).applies_to("mission") is True
    assert _guard(FakeStereo()).applies_to("operator") is False
    assert _guard(FakeStereo(), apply_to_manual=True).applies_to("operator") is True


def test_status_reports_the_last_verdict():
    guard = _guard(FakeStereo(obstacles=[_obstacle(0.5)]))
    guard.assess()
    status = guard.status()
    assert status["hold"] is True and status["enabled"] is True
    assert status["reasons"] and status["lever_cap"] == 0.0


class FakeToF:
    """The ToF guard's surface, with a verdict the test chooses."""

    def __init__(self, assessment: VisionAssessment, *, claims: tuple[str, ...] = ("mission",)):
        self.assessment = assessment
        self.claims = claims

    def applies_to(self, source: str) -> bool:
        return source in self.claims

    def assess(self) -> VisionAssessment:
        return self.assessment


def test_the_composite_takes_the_stricter_hold():
    tof = FakeToF(VisionAssessment(True, 0.0, 0.0, ("tof: blocked",)))
    vision = _guard(FakeStereo(obstacles=[]))  # no verdict
    verdict = CompositeObstacleGuard(tof, vision).assess()
    assert verdict.hold is True and verdict.lever_cap == 0.0
    assert verdict.reasons == ("tof: blocked",)


def test_a_vision_hold_survives_a_clear_tof():
    tof = FakeToF(VisionAssessment(False, 0.8, 1.0, ()))
    vision = _guard(FakeStereo(obstacles=[_obstacle(0.5)]))
    verdict = CompositeObstacleGuard(tof, vision).assess()
    assert verdict.hold is True and verdict.lever_cap == 0.0
    assert any("thor stereo" in reason for reason in verdict.reasons)


def test_the_composite_takes_the_lower_cap():
    tof = FakeToF(VisionAssessment(False, 0.5, 0.625, ("tof: 1.0 m",)))
    vision = _guard(FakeStereo(obstacles=[_obstacle(1.5)]))
    verdict = CompositeObstacleGuard(tof, vision).assess()
    assert verdict.hold is False
    assert verdict.lever_cap == pytest.approx(0.625)  # the ToF cap, which is the lower one
    assert verdict.speed_cap_mps is not None and verdict.speed_cap_mps <= 0.5
    assert "tof: 1.0 m" in verdict.reasons


def test_the_composite_says_which_sensor_is_silent_and_how_far_the_obstacle_is():
    silent = VisionAssessment(True, 0.0, 0.0, ("tof_left: no data",), faults=("tof_left",))
    vision = _guard(FakeStereo(obstacles=[_obstacle(0.2)]))
    verdict = CompositeObstacleGuard(FakeToF(silent), vision).assess()
    assert verdict.faults == ("tof_left",)
    assert verdict.obstacle_m == pytest.approx(0.2)


def test_a_vision_clear_never_raises_a_tof_cap():
    tof = FakeToF(VisionAssessment(False, 0.2, 0.25, ()))
    vision = _guard(FakeStereo(obstacles=[_obstacle(8.0)]))
    verdict = CompositeObstacleGuard(tof, vision).assess()
    assert verdict.lever_cap == pytest.approx(0.25)


def test_the_composite_claims_a_source_either_guard_claims():
    tof = FakeToF(VisionAssessment(False, None, None, ()), claims=("mission",))
    vision = _guard(FakeStereo())
    composite = CompositeObstacleGuard(tof, vision)
    assert composite.applies_to("mission") is True
    assert composite.applies_to("ai") is True  # the vision guard claims every autonomous source
    assert composite.applies_to("operator") is False
