"""/etc/lawnberry/npu.json: the shipped file loads, and a bad one is refused whole."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from alta_npu.config import Config, ConfigError, load, parse

SHIPPED = Path(__file__).resolve().parents[2] / "systemd" / "alta-npu" / "npu.json"


def test_the_shipped_file_is_the_defaults():
    assert load(str(SHIPPED)) == Config()


def test_a_new_board_is_told_to_run_what_its_installer_brings():
    """A model that no step installs ends the program at every start."""
    build = SHIPPED.with_name("build-rootfs.sh").read_text(encoding="utf-8")
    brought = dict(re.findall(r"^(MODEL|LABELS)=(\S+)$", build, re.MULTILINE))
    cfg = load(str(SHIPPED))
    assert Path(cfg.model).name == brought["MODEL"]
    assert Path(cfg.labels).name == brought["LABELS"]
    assert cfg.cutline_model == ""


def test_the_defaults_are_the_link_and_the_plan():
    cfg = Config()
    assert (cfg.local, cfg.peer, cfg.port) == ("10.73.56.2", "10.73.56.1", 47802)
    assert cfg.feed_url == "http://10.73.56.1:8081/api/v2/camera/npu-frame?size=320"
    assert (cfg.delegate, cfg.fps, cfg.min_score) == ("teflon", 5.0, 0.4)


@pytest.mark.parametrize(
    "data, words",
    [
        ({"delgate": "cpu"}, "delgate is not a known setting"),
        ({"delegate": "rknn"}, "delegate must be one of teflon, cpu"),
        ({"model": "models/x.tflite"}, "model must be an absolute path"),
        ({"feed_url": "https://10.73.56.1/x"}, "feed_url must be an http:// URL"),
        ({"peer": "pi5.local"}, "peer must be an IP address"),
        ({"port": 0}, "port must be a whole number"),
        ({"port": True}, "port must be a whole number"),
        ({"fps": 0}, "fps must be a number from above 0 to 10"),
        ({"fps": math.inf}, "fps must be a number"),
        ({"min_score": 1.5}, "min_score must be a number"),
        ({"cpu_threads": 7}, "cpu_threads must be a whole number from 1 to 6"),
    ],
)
def test_a_bad_value_is_refused_with_its_reason(data, words):
    with pytest.raises(ConfigError, match=words):
        parse(data)


def test_every_problem_is_reported_at_once():
    with pytest.raises(ConfigError) as err:
        parse({"fps": -1, "port": "47802", "extra": 1})
    assert str(err.value).count(";") == 2


def test_a_file_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "npu.json"
    path.write_text("{delegate: teflon}")
    with pytest.raises(ConfigError, match="cannot be read"):
        load(str(path))


def test_a_missing_file_says_so(tmp_path):
    with pytest.raises(ConfigError, match="does not exist"):
        load(str(tmp_path / "npu.json"))


def test_a_partial_file_keeps_the_defaults_for_the_rest(tmp_path):
    path = tmp_path / "npu.json"
    path.write_text(json.dumps({"delegate": "cpu", "fps": 3}))
    cfg = load(str(path))
    assert cfg.delegate == "cpu" and cfg.fps == 3.0 and cfg.port == 47802
