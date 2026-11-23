"""Teach service: quality bar, down-sampling, state machine, persistence. No sleeping."""

from __future__ import annotations

import asyncio
import itertools
import json
import math

import pytest

from backend.src.models.teach import PositionSample
from backend.src.services import teach_quality as quality
from backend.src.services.teach_geometry import LocalFrame
from backend.src.services.teach_service import TeachConflict, TeachNotFound, TeachService

FRAME = LocalFrame(52.0, 5.0)
CLOCK = itertools.count(1_800_000_000, 30)  # one fix every 30 s


def fix(x: float = 0.0, y: float = 0.0, **over) -> PositionSample:
    """A good RTK-fixed sample x m east / y m north of the origin, unless overridden."""
    lat, lon = FRAME.to_latlon(x, y)
    fields = {
        "lat": lat,
        "lon": lon,
        "rtk_status": "RTK_FIXED",
        "accuracy_m": 0.02,
        "fix_state": "fresh",
        "age_s": 0.1,
        "t": next(CLOCK),
    }
    return PositionSample(**{**fields, **over})


@pytest.fixture
async def svc(tmp_path):
    service = TeachService(data_dir=tmp_path / "teach")
    yield service
    await service.shutdown()


async def recording(svc, kind="boundary", **settings):
    return await svc.start_recording(kind, "test", **settings)


async def drive(svc, points, **over):
    return [await svc.ingest(fix(x, y, **over)) for x, y in points]


# --- quality bar --------------------------------------------------------------------

REJECTIONS = [
    ("no_position", None),
    ("no_position", fix(lat=None)),
    ("no_position", fix(lon=None)),
    ("no_position", fix(lat=float("nan"))),
    ("no_position", fix(lat=91.0)),
    ("no_position", fix(fix_state="unavailable")),
    ("stale", fix(stale=True)),
    ("stale", fix(fix_state="stale")),
    ("stale", fix(age_s=2.5)),
    ("no_fix", fix(rtk_status=None)),
    ("no_fix", fix(rtk_status="DGPS")),
    ("no_fix", fix(rtk_status="GPS")),
    ("no_fix", fix(rtk_status="NO_FIX")),
    ("no_fix", fix(rtk_status="something new")),
    ("rtk_float", fix(rtk_status="RTK_FLOAT", accuracy_m=0.02)),
    ("accuracy", fix(accuracy_m=0.06)),
    ("accuracy_unknown", fix(accuracy_m=None)),
    ("accuracy_unknown", fix(accuracy_m=float("inf"))),
    ("accuracy_unknown", fix(accuracy_m=-1.0)),
]


@pytest.mark.parametrize(("reason", "sample"), REJECTIONS)
async def test_each_rejection_reason_is_counted_and_nothing_is_stored(svc, reason, sample):
    await recording(svc)
    assert await svc.ingest(sample) == reason
    status = await svc.status()
    assert status["points"] == 0 and status["track"] == []
    assert status["rejected"]["total"] == 1 and status["rejected"]["reasons"][reason] == 1
    assert sum(status["rejected"]["reasons"].values()) == 1
    assert status["last_rejection"]["reason"] == reason
    assert status["last_rejection"]["detail"] and status["last_rejection"]["at"]
    assert not (svc.store.root / status["recording_id"] / "points.jsonl").exists()


def test_every_contract_reason_has_a_counter():
    assert {reason for reason, _ in REJECTIONS} == set(quality.REJECTION_REASONS) == {
        "no_position", "stale", "no_fix", "rtk_float", "accuracy", "accuracy_unknown"
    }  # fmt: skip


async def test_good_fixed_samples_are_stored_with_their_flag(svc):
    await recording(svc)
    assert await drive(svc, [(0, 0), (1, 0)]) == ["stored", "stored"]
    status = await svc.status()
    assert status["points"] == 2 and status["float_points"] == 0
    assert [p[2] for p in status["track"]] == ["fixed", "fixed"]
    assert status["track"][1][:2] == pytest.approx(list(FRAME.to_latlon(1, 0)))
    assert status["distance_m"] == pytest.approx(1.0, abs=0.001)
    assert status["rejected"]["total"] == 0 and status["last_rejection"] is None
    assert status["fix"]["quality"] == "ok" and status["warning"] is None


@pytest.mark.parametrize("status_word", ["RTK_FIXED", "rtk_fixed", "RTK Fixed", "FIXED"])
async def test_rtk_fixed_is_recognised_however_it_is_spelled(svc, status_word):
    await recording(svc)
    assert await svc.ingest(fix(rtk_status=status_word)) == "stored"


async def test_float_is_rejected_by_default_with_a_plain_warning(svc):
    await recording(svc)
    assert await svc.ingest(fix(rtk_status="RTK_FLOAT", accuracy_m=0.10)) == "rtk_float"
    status = await svc.status()
    assert status["points"] == 0 and status["fix"]["quality"] == "rejected"
    assert status["fix"]["detail"] == "RTK float: points are not being recorded."
    assert status["warning"] == (
        "RTK float: points are not being recorded. Wait for RTK fixed or stop."
    )


async def test_float_allowed_is_stored_flagged_and_warned(svc):
    await recording(svc, allow_float=True)
    assert await svc.ingest(fix(0, 0, rtk_status="RTK_FLOAT", accuracy_m=0.15)) == "stored"
    assert await svc.ingest(fix(1, 0)) == "stored"
    status = await svc.status()
    assert status["points"] == 2 and status["float_points"] == 1
    assert [p[2] for p in status["track"]] == ["float", "fixed"]
    assert status["settings"]["allow_float"] is True
    assert "RTK float" in status["warning"] and "1 point" in status["warning"]


async def test_float_allowed_still_has_its_own_accuracy_limit(svc):
    await recording(svc, allow_float=True)
    assert await svc.ingest(fix(rtk_status="RTK_FLOAT", accuracy_m=0.21)) == "accuracy"
    assert await svc.ingest(fix(rtk_status="RTK_FLOAT", accuracy_m=None)) == "accuracy_unknown"
    assert await svc.ingest(fix(rtk_status="RTK_FLOAT", accuracy_m=0.20)) == "stored"
    assert (await svc.status())["settings"]["float_max_accuracy_m"] == 0.20


async def test_the_float_limit_is_configurable(tmp_path):
    service = TeachService(data_dir=tmp_path, float_max_accuracy_m=0.5)
    await service.start_recording("path", "p", allow_float=True)
    assert await service.ingest(fix(rtk_status="RTK_FLOAT", accuracy_m=0.4)) == "stored"


async def test_stale_or_missing_is_never_recorded_whatever_the_settings(svc):
    await recording(svc, allow_float=True, max_accuracy_m=1.0)
    for sample in (None, fix(lat=None), fix(lon=None), fix(stale=True), fix(age_s=99.0)):
        assert await svc.ingest(sample) in ("no_position", "stale")
    assert (await svc.status())["points"] == 0


async def test_the_accuracy_limit_follows_the_start_settings(svc):
    await recording(svc, max_accuracy_m=0.5)
    assert await svc.ingest(fix(0, 0, accuracy_m=0.4)) == "stored"
    assert await svc.ingest(fix(5, 0, accuracy_m=0.6)) == "accuracy"


async def test_a_missing_value_is_never_replaced_by_a_number(svc):
    """No 0.0 anywhere a value was missing: not in the status, not on disk."""
    await recording(svc)
    await svc.ingest(PositionSample())
    status = await svc.status()
    assert status["fix"]["accuracy_m"] is None and status["fix"]["age_s"] is None
    assert status["fix"]["rtk_status"] is None and status["fix"]["fix_state"] is None
    assert status["fix"]["quality"] == "none" and status["track"] == []
    # A fix at exactly 0, 0 with good RTK is a position, not "missing".
    assert await svc.ingest(fix(lat=0.0, lon=0.0)) == "stored"
    assert quality.finite(None) is None and quality.finite("1.0") is None
    assert quality.finite(True) is None and quality.finite(0) == 0.0


# --- down-sampling ------------------------------------------------------------------


async def test_samples_closer_than_the_spacing_are_skipped_not_rejected(svc):
    await recording(svc)  # 0.25 m
    results = await drive(svc, [(0, 0), (0.1, 0), (0.2, 0), (0.26, 0), (0.4, 0), (0.52, 0)])
    assert results == ["stored", "skipped_close", "skipped_close", "stored", "skipped_close",
                       "stored"]  # fmt: skip
    status = await svc.status()
    assert status["points"] == 3 and status["skipped_close"] == 3
    assert status["rejected"]["total"] == 0
    assert status["distance_m"] == pytest.approx(0.52, abs=0.001)


async def test_spacing_is_configurable(svc):
    await recording(svc, min_spacing_m=1.0)
    assert await drive(svc, [(0, 0), (0.5, 0), (1.01, 0)]) == ["stored", "skipped_close", "stored"]


# --- state machine ------------------------------------------------------------------


async def test_idle_status_reports_the_live_fix(tmp_path):
    samples = [fix(rtk_status="RTK_FLOAT", accuracy_m=0.1, simulated=True)]

    async def provider():
        return samples[0]

    service = TeachService(data_dir=tmp_path, provider=provider)
    status = await service.status()
    assert status["state"] == "idle" and status["recording_id"] is None
    assert status["points"] == 0 and status["track"] == [] and status["track_from"] == 0
    assert status["fix"]["rtk_status"] == "RTK_FLOAT" and status["fix"]["quality"] == "rejected"
    assert status["fix"]["accuracy_m"] == 0.1 and status["simulated"] is True
    assert status["fix"]["detail"] == "RTK float: a recording would not store points now."
    assert status["warning"] is None
    samples[0] = fix()
    assert (await service.status())["fix"]["quality"] == "ok"
    samples[0] = None
    none = (await service.status())["fix"]
    assert none["quality"] == "none" and none["accuracy_m"] is None and none["stale"] is False


async def test_nothing_is_stored_unless_recording(svc):
    assert await svc.ingest(fix()) == "not_recording"
    await recording(svc)
    await svc.pause()
    assert await svc.ingest(fix()) == "not_recording"
    await svc.stop()
    assert await svc.ingest(fix()) == "not_recording"
    assert (await svc.status())["points"] == 0


async def test_pause_and_resume_continue_the_same_track(svc):
    started = await recording(svc)
    await drive(svc, [(0, 0), (1, 0)])
    paused = await svc.pause()
    assert paused["state"] == "paused" and paused["recording_id"] == started["recording_id"]
    await drive(svc, [(2, 0), (3, 0)])  # ignored while paused
    resumed = await svc.resume()
    assert resumed["state"] == "recording" and resumed["points"] == 2
    await drive(svc, [(4, 0)])
    stopped = await svc.stop()
    assert stopped["state"] == "stopped" and stopped["points"] == 3
    assert [round(FRAME.to_xy(p[0], p[1])[0]) for p in stopped["track"]] == [0, 1, 4]


async def test_transitions_that_the_state_does_not_allow_are_conflicts(svc):
    for action in (svc.pause, svc.resume, svc.stop, svc.discard):
        with pytest.raises(TeachConflict, match="there is no recording"):
            await action()
    await recording(svc)
    with pytest.raises(TeachConflict, match="the recording is recording"):
        await svc.resume()
    with pytest.raises(TeachConflict, match="Save or discard it"):
        await recording(svc)
    await svc.pause()
    with pytest.raises(TeachConflict, match="the recording is paused"):
        await svc.pause()
    with pytest.raises(TeachConflict):
        await recording(svc)
    await svc.stop()
    for action in (svc.pause, svc.resume, svc.stop):
        with pytest.raises(TeachConflict, match="the recording is stopped"):
            await action()
    with pytest.raises(TeachConflict):  # stopped and not yet saved still blocks a new one
        await recording(svc)


@pytest.mark.parametrize("before", ["recording", "paused", "stopped"])
async def test_discard_deletes_the_files_and_returns_to_idle(svc, before):
    started = await recording(svc)
    await drive(svc, [(0, 0), (1, 0)])
    if before != "recording":
        await svc.pause()
    if before == "stopped":
        await svc.stop()
    directory = svc.store.root / started["recording_id"]
    assert directory.is_dir()
    status = await svc.discard()
    assert status["state"] == "idle" and status["recording_id"] is None and status["points"] == 0
    assert not directory.exists() and await svc.list_recordings() == []
    assert (await recording(svc))["state"] == "recording"  # a new one may start


async def test_status_since_returns_only_newer_points(svc):
    await recording(svc)
    await drive(svc, [(0, 0), (1, 0), (2, 0), (3, 0)])
    status = await svc.status(since=3)
    assert status["points"] == 4 and status["track_from"] == 3 and len(status["track"]) == 1
    assert (await svc.status(since=10))["track"] == []
    assert len((await svc.status())["track"]) == 4


async def test_recordings_are_listed_read_and_deleted(svc):
    started = await recording(svc, kind="path")
    rid = started["recording_id"]
    await drive(svc, [(0, 0), (1, 0)])
    with pytest.raises(TeachConflict, match="Use discard"):
        await svc.delete(rid)
    await svc.pause()
    with pytest.raises(TeachConflict, match="Use discard"):
        await svc.delete(rid)
    await svc.stop()
    (row,) = await svc.list_recordings()
    assert row["id"] == rid and row["kind"] == "path" and row["name"] == "test"
    assert row["state"] == "stopped" and row["points"] == 2 and row["float_points"] == 0
    assert row["distance_m"] == pytest.approx(1.0, abs=0.001)
    assert row["started_at"] and row["stopped_at"] and row["saved"] is None
    detail = await svc.get_recording(rid)
    assert len(detail["track"]) == 2 and detail["track"][0][2] == "fixed"
    assert await svc.delete(rid) == rid
    assert await svc.list_recordings() == [] and (await svc.status())["state"] == "idle"
    for call in (svc.get_recording, svc.delete, svc.review, svc.save):
        with pytest.raises(TeachNotFound):
            await call(rid)
    with pytest.raises(TeachNotFound):
        await svc.get_recording("../../etc")


# --- background sampling ------------------------------------------------------------


async def test_the_sampling_task_reads_the_provider_only_while_recording(tmp_path):
    calls = 0

    async def provider():
        nonlocal calls
        calls += 1
        return fix(calls * 1.0, 0)

    service = TeachService(data_dir=tmp_path, provider=provider, sample_period_s=0.001)

    async def until(points: int):
        for _ in range(2000):
            if service._rec["points"] >= points:
                return
            await asyncio.sleep(0.001)
        raise AssertionError("the sampling task stored nothing")

    await service.start_recording("path", "loop")
    await until(3)
    await service.pause()
    assert service._task is None
    frozen = calls
    await asyncio.sleep(0.02)
    assert calls == frozen, "a paused recording must not read the position"
    await service.resume()
    await until(service._rec["points"] + 2)
    stopped = await service.stop()
    assert service._task is None and stopped["points"] >= 5


async def test_a_failing_provider_is_a_missing_position_not_a_crash(tmp_path):
    async def provider():
        raise RuntimeError("serial port gone")

    service = TeachService(data_dir=tmp_path, provider=provider)
    assert (await service.status())["fix"]["quality"] == "none"
    await service.start_recording("path", "p")
    assert await service.ingest(await service._read_provider()) == "no_position"
    await service.shutdown()


async def test_sensor_manager_provider_keeps_missing_values_missing():
    from types import SimpleNamespace

    from backend.src.models.sensor_data import GpsReading

    class Gps:
        reading = None
        state = {"state": "unavailable", "age_s": None}

        async def read_gps(self):
            return self.reading

        def fix_status(self):
            return self.state

    gps = Gps()
    manager = [None]
    read = quality.sensor_manager_provider(lambda: manager[0])
    assert await read() is None  # no sensor manager yet
    manager[0] = SimpleNamespace(gps=gps)
    assert await read() == PositionSample(fix_state="unavailable")
    gps.state = {"state": "stale", "age_s": 7.5}
    assert await read() == PositionSample(fix_state="stale", age_s=7.5, stale=True)
    gps.state = {"state": "fresh", "age_s": 0.3}
    gps.reading = GpsReading(latitude=52.0, longitude=5.0, rtk_status="RTK_FIXED", age_s=0.2)
    sample = await read()
    assert (sample.lat, sample.lon, sample.rtk_status) == (52.0, 5.0, "RTK_FIXED")
    assert sample.accuracy_m is None and sample.age_s == 0.2 and sample.simulated is False
    assert quality.judge(sample).reason == "accuracy_unknown"
    gps.state = {"state": "simulated", "age_s": 0.0}
    assert (await read()).simulated is True


# --- persistence --------------------------------------------------------------------


async def test_every_point_and_state_change_is_on_disk_at_once(svc):
    started = await recording(svc, allow_float=True)
    directory = svc.store.root / started["recording_id"]
    header = json.loads((directory / "header.json").read_text())
    assert header["state"] == "recording" and header["settings"]["allow_float"] is True
    await drive(svc, [(0, 0), (1, 0)])
    lines = [json.loads(x) for x in (directory / "points.jsonl").read_text().splitlines()]
    assert [p["i"] for p in lines] == [0, 1] and lines[0]["q"] == "fixed"
    assert lines[1]["acc"] == 0.02 and lines[1]["t"].startswith("2027-01-15T")
    await svc.pause()
    assert json.loads((directory / "header.json").read_text())["state"] == "paused"
    await svc.stop()
    header = json.loads((directory / "header.json").read_text())
    assert header["state"] == "stopped" and header["points"] == 2 and header["stopped_at"]


@pytest.mark.parametrize("left_in", ["recording", "paused"])
async def test_a_restart_resumes_as_paused_and_loses_no_point(tmp_path, left_in):
    first = TeachService(data_dir=tmp_path)
    started = await first.start_recording("boundary", "garden", min_spacing_m=0.5)
    await drive(first, [(0, 0), (1, 0), (2, 0)])
    if left_in == "paused":
        await first.pause()
    # The process dies here: no stop, no shutdown.

    calls = 0

    async def provider():
        nonlocal calls
        calls += 1
        return fix(50, 50)

    second = TeachService(data_dir=tmp_path, provider=provider, sample_period_s=0.001)
    status = await second.status()
    assert status["state"] == "paused" and status["resumed_after_restart"] is True
    assert status["recording_id"] == started["recording_id"] and status["name"] == "garden"
    assert status["points"] == 3 and len(status["track"]) == 3
    assert status["distance_m"] == pytest.approx(2.0, abs=0.001)
    assert status["settings"]["min_spacing_m"] == 0.5
    assert "restarted" in status["warning"]
    # Nothing samples until the operator resumes.
    assert second._task is None
    reads = calls
    await asyncio.sleep(0.02)
    assert calls == reads + 0 and await second.ingest(fix(9, 9)) == "not_recording"
    with pytest.raises(TeachConflict):
        await second.start_recording("path", "other")

    second.set_provider(None)
    resumed = await second.resume()
    assert resumed["state"] == "recording" and resumed["resumed_after_restart"] is False
    assert await second.ingest(fix(3, 0)) == "stored"
    assert (await second.stop())["points"] == 4
    third = TeachService(data_dir=tmp_path)  # a stopped recording stays stopped, and active
    status = await third.status()
    assert status["state"] == "stopped" and status["resumed_after_restart"] is False
    assert status["points"] == 4


async def test_a_crash_loses_at_most_the_point_being_written(tmp_path):
    first = TeachService(data_dir=tmp_path)
    started = await first.start_recording("path", "p")
    await drive(first, [(0, 0), (1, 0), (2, 0)])
    points_file = tmp_path / started["recording_id"] / "points.jsonl"
    with points_file.open("a") as handle:
        handle.write('{"i":3,"lat":52.0,"lo')  # torn mid-write, no newline

    second = TeachService(data_dir=tmp_path)
    assert (await second.status())["points"] == 3
    await second.resume()
    assert await second.ingest(fix(3, 0)) == "stored"
    await second.stop()
    lines = points_file.read_text().splitlines()
    assert len(lines) == 4 and [json.loads(x)["i"] for x in lines] == [0, 1, 2, 3]
    assert (await TeachService(data_dir=tmp_path).get_recording(started["recording_id"]))[
        "points"
    ] == 4


async def test_a_point_that_cannot_be_written_is_not_counted(svc, monkeypatch):
    await recording(svc)
    await svc.ingest(fix(0, 0))

    def broken(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(svc.store, "append_point", broken)
    assert await svc.ingest(fix(1, 0)) == "storage"
    status = await svc.status()
    assert status["points"] == 1 and "disk full" in status["last_rejection"]["detail"]


async def test_the_data_directory_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    service = TeachService()
    started = await service.start_recording("path", "p")
    assert (tmp_path / "teach" / started["recording_id"] / "header.json").is_file()


def test_defaults():
    service = TeachService()
    assert service.sample_period_s == 0.2 and math.isclose(1 / service.sample_period_s, 5.0)
    assert service.float_max_accuracy_m == 0.20 and service.max_age_s == 2.0
    assert service._settings() == {
        "allow_float": False,
        "min_spacing_m": 0.25,
        "max_accuracy_m": 0.05,
        "float_max_accuracy_m": 0.20,
    }
    assert (service.limits.max_closing_gap_m, service.limits.min_area_m2) == (5.0, 4.0)
