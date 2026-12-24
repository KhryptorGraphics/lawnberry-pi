"""workshop/cutline_autolabel.py on a drawn lawn: the labels against what the pictures show.

A mower with known errors drives back and forth over a lawn, and every picture is drawn through its
true lens from its true place at the true time, tall grass standing up. The recording says something
else: the heading is noisy and 1 degree off, the picture's time is 100 ms late, the antenna is 10 cm
beside where the settings have it, and the mount was read off a tape. A label is wrong when less
than ``PURITY`` of the cell's pixels show it. The drawings stay in the test's folder: a recording
made in simulation, as these really are, is refused by the tool."""

from __future__ import annotations

import json
import math
import shutil
from argparse import Namespace
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from drawn_board import Eye, cv2, lens
from nav_rig5 import EPOCH, ll
from PIL import Image

from backend.src.nav.camera_ground import CameraConfig, ground_points
from scripts import field_trial_results as ft
from workshop import cutline_autolabel as tool
from workshop.cutline_data import CUT, IGNORE, NOT_GRASS, UNCUT, cell_targets
from workshop.train_cutline import Source

FRAME = (480, 270)
EYE = Eye(lens(400, 402, 245, 131), np.array([0.12, -0.25, 0.001, -0.001, 0.05]), FRAME)
AHEAD = 1.10  # of the camera, truly
WIDTH, BLADE_AT = 1.524, 0.55  # the cut, and how far ahead of the turning point it is, truly
SPEED, DT = 0.5, 0.02
LAWN = (24.0, 14.0)
RASTER = 0.01
LIMITS = """\
geofence_margin_m: 0.5
mower_front_m: 1.2
antenna_ahead_m: -0.2
antenna_right_m: 0.1
"""  # truly 0 to the right
CAMERA = {
    "frame": list(FRAME),
    "intrinsics": {"fx": 400, "fy": 402, "cx": 245, "cy": 131},
    "mount": {"height_m": 1.20, "pitch_down_deg": 30.0, "forward_m": 1.08},
    "hidden": [[[0.0, 0.9], [1.0, 0.9], [1.0, 1.0], [0.0, 1.0]]],
}
CAMERA["intrinsics"]["distortion"] = [0.12, -0.25, 0.001, -0.001, 0.05]


@dataclass
class Truth:
    """What the settings and the recording do not know."""

    height: float = 1.22
    pitch: float = 30.5
    heading_off: float = 1.0  # recorded less true, degrees; it is noisy on top of that
    late: float = 0.10  # of the picture's recorded time, seconds
    tall: float = 0.10  # uncut grass


# Everything ``Errors`` allows at once, in the direction that puts tall grass on cut cells.
WORST = Truth(height=1.17, pitch=29.3, heading_off=-2.0, tall=0.15)


def drive() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time, place and heading of the turning point: six rows, each joined by a half circle."""
    points, step, gap = [], SPEED * DT, 1.35
    for row in range(6):
        x = np.arange(4.0, 20.0, step)
        y = 3.2 + row * gap + 0.03 * np.sin(x)
        points.append(np.column_stack([x, y])[:: 1 if row % 2 == 0 else -1])
        if row < 5:
            side = 1 if row % 2 == 0 else -1
            a = np.arange(0, math.pi, step / (gap / 2))
            start = points[-1][-1]
            around = np.column_stack([side * np.sin(a), 1 - np.cos(a)]) * gap / 2
            points.append(start + around)
    way = np.concatenate(points)
    ahead = np.gradient(way, axis=0)
    return np.arange(len(way)) * DT, way, np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 1]))


def mown_at(t: np.ndarray, way: np.ndarray, heading: np.ndarray, on: np.ndarray) -> np.ndarray:
    """When each square of the lawn was truly cut; inf: never."""
    raster = np.full((round(LAWN[1] / RASTER), round(LAWN[0] / RASTER)), np.inf)
    ahead = np.stack([np.sin(heading), np.cos(heading)], axis=-1)
    left = np.stack([-ahead[:, 1], ahead[:, 0]], axis=-1)
    off = np.arange(-WIDTH / 2, WIDTH / 2, 0.007)[:, None]
    for i in np.flatnonzero(on)[::-1]:  # the latest first: the earliest time stays
        x, y = np.floor((way[i] + BLADE_AT * ahead[i] + off * left[i]) / RASTER).astype(int).T
        raster[y, x] = t[i]
    return cv2.erode(raster, np.ones((3, 3)))  # no pin holes


def picture(raster: np.ndarray, t: float, at: np.ndarray, heading: float, true: Truth):
    """What each pixel shows: cut or uncut lawn, or something else."""
    ahead = np.array([math.sin(heading), math.cos(heading), 0.0])
    right = np.array([ahead[1], -ahead[0], 0.0])
    down, pitch = np.array([0.0, 0.0, -1.0]), math.radians(true.pitch)
    sin, cos = math.sin(pitch), math.cos(pitch)
    axes = np.column_stack([right, cos * down - sin * ahead, cos * ahead + sin * down])
    ways = EYE.rays @ axes.T
    shown = np.full(len(ways), NOT_GRASS, np.uint8)
    falls = ways[:, 2] < -0.02
    for top in (0.0, 0.5 * true.tall, true.tall):  # a tall blade in the way is what is seen
        reach = (true.height - top) / -ways[falls, 2]
        xy = at + AHEAD * ahead[:2] + reach[:, None] * ways[falls, :2]
        x, y = np.floor(xy / RASTER).astype(int).T
        lawn = (x >= 0) & (x < raster.shape[1]) & (y >= 0) & (y < raster.shape[0])
        cut = np.zeros(len(x), bool)
        cut[lawn] = raster[y[lawn], x[lawn]] < t
        here = shown[falls]
        if top == 0.0:
            here[lawn] = np.where(cut[lawn], CUT, UNCUT)
        else:
            here[lawn & ~cut] = UNCUT
        shown[falls] = here
    return shown.reshape(FRAME[1], 2, FRAME[0], 2)[:, 0, :, 0]


COLOURS = np.array([[150, 190, 110], [60, 110, 40], [130, 130, 140]], np.uint8)


def draw(data, true: Truth) -> SimpleNamespace:
    (data / "cutline.yaml").write_text(yaml.safe_dump({"camera": CAMERA}))
    rng = np.random.default_rng(1)
    t, way, heading = drive()
    on = t > 1.0
    raster = mown_at(t, way, heading, on)
    folder = data / "captures" / "mon-1"
    (folder / "frames").mkdir(parents=True)
    zero, boot = 5000.0, EPOCH.timestamp() - 5000.0

    def stamp(seconds: float) -> int:
        return round((zero + seconds) * 1e9)

    gps, commands, state, camera, shown = [], [], [], [], {}
    ahead = np.stack([np.sin(heading), np.cos(heading)], axis=-1)
    antenna = way - 0.2 * ahead + rng.normal(0, 0.01, way.shape)
    said = np.degrees(heading) + true.heading_off + rng.normal(0, 1.0, len(t))
    for i in range(0, len(t), 5):  # 10 rows a second
        k = i - i % 10  # 5 readings a second
        lat, lon = ll(*antenna[k])
        read_at = ft.datetime.fromtimestamp(boot + zero + t[k], EPOCH.tzinfo).isoformat()
        fix = {"fix": "rtk_fixed", "fix_utc": read_at, "corr_age_s": 1.0}
        gps.append({"t_ns": stamp(t[i] + 0.03), "lat": lat, "lon": lon, **fix})
        command = {"left": 0.5, "right": 0.5, "blade": bool(on[i]), "source": "mission"}
        commands.append({"t_ns": stamp(t[i]), **command})
        row = {"heading": said[i] % 360, "engine": "running", "driver": "m"}
        state.append({"t_ns": stamp(t[i]), **row})
    for n, i in enumerate(range(100, len(t), 170)):
        name = f"frames/{n:06d}.jpg"
        shown[name] = picture(raster, t[i], way[i], heading[i], true)
        Image.fromarray(COLOURS[shown[name]]).save(folder / name, quality=85)
        late = {"cap_ms": round((zero + t[i] + true.late) * 1000), "w": FRAME[0], "h": FRAME[1]}
        camera.append({"t_ns": stamp(t[i] + 0.15), "path": name, **late})
    for name, rows in (("gps", gps), ("commands", commands), ("state", state), ("camera", camera)):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {
        "started_utc": EPOCH.isoformat(),
        "running": False,
        "clock_epoch_offset_ns": round(boot * 1e9),
        "simulated": False,
        "sources": {"camera": "lawnberry-camera IPC"},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    corners = [(0, 0), (LAWN[0], 0), LAWN, (0, LAWN[1])]
    yard = {"zone_id": "y", "name": "yard", "kind": "boundary", "ring": [ll(*c) for c in corners]}
    kept = {"zones": [yard], "settings": ft.settings()}
    (folder / "trial.json").write_text(json.dumps(kept))
    return SimpleNamespace(data=data, folder=folder, shown=shown)


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    config = tmp_path_factory.mktemp("config")
    (config / "limits.yaml").write_text(LIMITS)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LAWNBERRY_CONFIG_DIR", str(config))
        yield draw(tmp_path_factory.mktemp("lawn"), Truth())


@pytest.fixture
def lawn(drawn, tmp_path):
    """A copy the test may change."""
    shutil.copytree(drawn.data, tmp_path, dirs_exist_ok=True)
    folder = tmp_path / "captures" / "mon-1"

    def rewrite(name: str, change) -> None:
        rows = [json.loads(line) for line in (folder / name).read_text().splitlines()]
        rows = [change(r, r["t_ns"] / 1e9 - 5000) for r in rows]
        text = "".join(json.dumps(r) + "\n" for r in rows if r is not None)
        (folder / name).write_text(text)

    return SimpleNamespace(data=tmp_path, folder=folder, shown=drawn.shown, rewrite=rewrite)


def label(lawn, *words) -> SimpleNamespace:
    out = lawn.data / "cache" / "mower"
    config = ["--config", str(lawn.data / "cutline.yaml")]
    code = tool.main([*(words or ["mon-1"]), "--data", str(lawn.data), "--out", str(out), *config])
    found = SimpleNamespace(code=code, out=out, rows=[], y=np.empty((0, 40, 40)), report=None)
    if (out / "report.json").exists():
        found.report = json.loads((out / "report.json").read_text())
    if code == 0:
        found.source = Source(out.parent, out.name)  # as the trainer reads it
        found.rows, found.y = found.source.rows, np.array(found.source.y)
    return found


def file_of(row: dict) -> str:
    return "frames/" + row["image"].rsplit("/", 1)[1]


def wrong(lawn, found) -> float:
    """The share of the labelled cells that show something else."""
    truth = [cell_targets(lawn.shown[file_of(row)], (40, 40)) for row in found.rows]
    labelled = found.y != IGNORE
    return float((np.stack(truth) != found.y)[labelled].mean())


# --------------------------------------------------------------------- what is labelled


def test_the_labels_are_what_the_pictures_show_in_spite_of_every_error(lawn):
    found = label(lawn)
    cells = found.report["cells"]["train"]
    assert found.code == 0 and wrong(lawn, found) < 0.01
    assert cells["cut"] > 3000 and cells["uncut"] > 15000 and cells["pictures"] > 40
    assert set(np.unique(found.y)) == {CUT, UNCUT, IGNORE}
    assert found.source.x.shape == (cells["pictures"], 320, 320, 3)
    assert (found.out / "sheet.jpg").exists()


def test_the_ignore_band_is_as_wide_as_errors_at_their_limits_need(drawn, tmp_path, monkeypatch):
    lawn = draw(tmp_path, WORST)
    found = label(lawn)
    assert wrong(lawn, found) < 0.01 and found.report["cells"]["train"]["uncut"] > 5000

    a = Namespace(growths=["mon-1"], data=tmp_path, config=tmp_path / "cutline.yaml", skip=[])
    a.blade_by_hand, a.out = [], tmp_path / "cache" / "bare"
    tool.run(a, band=0.0)
    y = np.load(a.out / "y.npy")
    rows = [json.loads(line) for line in (a.out / "rows.jsonl").read_text().splitlines()]
    assert wrong(lawn, SimpleNamespace(rows=rows, y=y)) > 0.05


def test_lawn_that_no_recording_shows_being_mown_is_not_called_uncut(lawn):
    for name in ("gps", "commands", "state", "camera"):  # it ends with the first row of six
        lawn.rewrite(f"{name}.jsonl", lambda row, t: row if t < 32 else None)
    found = label(lawn)
    middles = (np.indices((40, 40))[::-1].transpose(1, 2, 0) + 0.5) / 40
    beside = np.abs(ground_points(middles, CameraConfig(**CAMERA))[..., 1])
    uncut = (found.y == UNCUT).any(axis=0)
    assert uncut.any() and beside[uncut].max() < WIDTH / 2  # only the row it is on
    assert max(found.report["ignored_why_percent"].items(), key=lambda i: i[1])[0] == tool.NEVER


def test_a_hole_in_the_positions_costs_labels_and_makes_none_wrong(lawn):
    def lost(row, t):
        return {**row, "fix": "rtk_float"} if 60 < t < 75 else row

    whole = label(lawn)
    shutil.rmtree(whole.out)
    lawn.rewrite("gps.jsonl", lost)
    found = label(lawn)
    assert found.report["pictures"]["no fresh RTK position or heading"] >= 4
    assert wrong(lawn, found) < 0.01
    assert (found.y != IGNORE).sum() < 0.9 * (whole.y != IGNORE).sum()


def test_nothing_is_labelled_behind_a_bed(lawn):
    camera = [json.loads(line) for line in (lawn.folder / "camera.jsonl").read_text().splitlines()]
    t, way, _ = drive()

    def far_ahead(found) -> np.ndarray:
        """The middle of the far quarter, in the pictures of row 3 (y = 5.9) short of x = 11."""
        cells = []
        for row, y in zip(found.rows, found.y, strict=True):
            at = next(r["cap_ms"] for r in camera if r["path"] == file_of(row)) / 1000 - 5000.1
            place = way[np.searchsorted(t, at)]
            if abs(place[1] - 5.9) < 0.1 and 6.6 < place[0] < 9.6:
                cells.append(y[:10, 19:21])
        return np.stack(cells)

    free = label(lawn)
    assert (far_ahead(free) != IGNORE).any()
    shutil.rmtree(free.out)
    path = lawn.folder / "trial.json"
    kept = json.loads(path.read_text())
    ring = [ll(*c) for c in ((11, 5), (13, 5), (13, 7), (11, 7))]
    kept["zones"].append({"zone_id": "b", "name": "bed", "kind": "exclusion", "ring": ring})
    path.write_text(json.dumps(kept))
    assert (far_ahead(label(lawn)) == IGNORE).all()


# --------------------------------------------------------------------- the blade


def test_a_blade_that_is_not_known_to_turn_cuts_nothing(lawn, capsys):
    lawn.rewrite("state.jsonl", lambda row, t: {**row, "engine": "off"})
    found = label(lawn)
    assert found.code == 1 and not (found.out / "done").exists()
    lawn.rewrite("commands.jsonl", lambda row, t: {**row, "blade": False})
    assert label(lawn).code == 2
    assert "--blade-by-hand" in capsys.readouterr().err
    found = label(lawn, "mon-1", "--blade-by-hand", "mon-1")  # switched on at the mower
    assert found.code == 0 and wrong(lawn, found) < 0.01


# --------------------------------------------------------------------- growths and the split


def again(lawn, name: str) -> None:
    shutil.copytree(lawn.folder, lawn.folder.with_name(name))


def test_what_the_first_recording_of_a_growth_cut_is_cut_in_the_second(lawn):
    again(lawn, "mon-2")
    found = label(lawn, "mon-1+mon-2")
    second = np.array([row["group"] == "mon-2" for row in found.rows])
    assert second.sum() > 40
    assert not (found.y[second] == UNCUT).any() and (found.y[second] == CUT).sum() > 15000
    assert (found.y[~second] == UNCUT).sum() > 15000


def test_training_and_validation_share_no_growth_and_no_ground(lawn):
    again(lawn, "thu-1")
    found = label(lawn, "mon-1", "thu-1")
    train, val = found.source.train, found.source.val
    assert {found.rows[i]["group"] for i in train} == {"mon-1"}
    assert {found.rows[i]["group"] for i in val} == {"thu-1"}
    assert len(train) > 10 and len(val) > 2 and found.report["pictures_across_the_split"] > 0
    names = [file_of(row) for row in found.rows]
    assert not {names[i] for i in train} & {names[i] for i in val}  # the same drive, twice


# --------------------------------------------------------------------- refusals


def test_nothing_is_labelled_while_the_geometry_is_not_measured(lawn, capsys, monkeypatch):
    bare = {"frame": list(FRAME), "intrinsics": None, "mount": None, "hidden": None}
    (lawn.data / "cutline.yaml").write_text(yaml.safe_dump({"camera": bare}))
    (lawn.data / "limits.yaml").write_text("geofence_margin_m: 0.5\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(lawn.data))
    found = label(lawn)
    said = capsys.readouterr().err
    assert found.code == 2 and not (found.out / "y.npy").exists()
    for what in (
        "camera_calibrate.py lens",
        "camera_calibrate.py mount",
        "hidden",
        "antenna_ahead",
    ):
        assert what in said
    assert (found.out / "look.jpg").exists()  # to read the mower's outline off


def test_a_drawn_recording_and_another_picture_size_are_refused(lawn, capsys):
    manifest = json.loads((lawn.folder / "manifest.json").read_text())
    for change in ({"simulated": True}, {"simulated": None}, {"sources": {"camera": "injected"}}):
        (lawn.folder / "manifest.json").write_text(json.dumps({**manifest, **change}))
        assert label(lawn).code == 2
        assert "not in simulation" in capsys.readouterr().err
    (lawn.folder / "manifest.json").write_text(json.dumps(manifest))
    lawn.rewrite("camera.jsonl", lambda row, t: {**row, "w": 640, "h": 360})
    assert label(lawn).code == 2
    assert "another size is another lens" in capsys.readouterr().err


def test_a_picture_taken_out_by_hand_stays_out(lawn):
    names = {file_of(row) for row in label(lawn).rows}
    shutil.rmtree(lawn.data / "cache")
    gone = sorted(names)[3]
    found = label(lawn, "mon-1", "--skip", f"mon-1:{gone[7:13]}")
    assert {file_of(row) for row in found.rows} == names - {gone}
