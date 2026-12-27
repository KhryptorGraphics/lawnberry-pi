"""workshop.build_assets_json: converted models under the names that find them in Isaac Sim."""

import json
import sys
from pathlib import Path

import pytest

from gpu_host.tracks import in_data
from workshop import build_assets_json


@pytest.mark.parametrize(("variable", "folder"), [("LB", "data"), ("LB_DATA", "")])
def test_the_models_in_this_machines_data_folder_are_taken(tmp_path, monkeypatch, variable, folder):
    """Without --data-root, as documented: the folder is the launcher's on either GPU machine."""
    for name in ("LB", "LB_DATA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(variable, str(tmp_path))
    models = tmp_path / folder / "assets" / "objaverse"
    (models / "usd").mkdir(parents=True)
    (models / "usd" / "a1.usd").write_text("")
    entries = [{"uid": uid, "class": "pet", "usd": f"usd/{uid}.usd"} for uid in ("a1", "b2")]
    (models / "manifest.json").write_text(json.dumps(entries))  # b2 is not converted yet
    base, out = tmp_path / "base.json", tmp_path / "out.json"
    base.write_text('{"pet": ["/Isaac/dog.usd"]}')
    args = ["--manifest", models / "manifest.json", "--base", base, "--out", out]
    monkeypatch.setattr(sys, "argv", ["build_assets_json", *map(str, args)])

    build_assets_json.main()

    pets = json.loads(out.read_text())["pet"]
    assert pets == ["/Isaac/dog.usd", "/data/assets/objaverse/usd/a1.usd"]
    monkeypatch.delenv("LB_DATA", raising=False)
    assert in_data(pets[1]) == pets[1]  # the container has the folder there
    monkeypatch.setenv("LB_DATA", str(tmp_path / folder))  # the launcher's, on the Thor
    assert Path(in_data(pets[1])).is_file()
