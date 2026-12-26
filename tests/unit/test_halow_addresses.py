"""Every copy of the HaLow access points' addresses and names says what docs/halow-topology.md says.

A copy that is left behind is not cosmetic: the Pi 5 probes the address it is given over its radio,
and the other access point does not answer there, so a healthy link would read "degraded". The
table in docs/halow-topology.md is the one place; this test compares the copies with it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
TOPOLOGY = "docs/halow-topology.md"

#: The names of the two access points in the table and in spec/hardware.yaml.
ORANGE_PI, PI_ZERO = "Orange Pi 4 Pro", "Pi Zero 2 W"


def _read(path: str) -> str:
    return (REPO / path).read_text(encoding="utf-8")


def _access_points(document: str) -> dict[str, tuple[str, str]]:
    """Board -> (address, SSID) from the rows of the topology table."""
    rows = re.findall(
        r"^\| ([^|(]+) \(`([\d.]+)`\) \| Access point, SSID `([^`]+)`", document, re.MULTILINE
    )
    return {board: (address, ssid) for board, address, ssid in rows}


def _assigned(key: str):
    """The value of ``KEY=value`` in a shell or environment file."""

    def value(text: str) -> str:
        return re.search(rf"^{key}=(\S+)$", text, re.MULTILINE).group(1)

    return value


def _quoted_ssid(text: str) -> str:
    return re.search(r'^\s*ssid="([^"]+)"', text, re.MULTILINE).group(1)


def _spec(board: str, key: str):
    def value(text: str) -> str:
        points = yaml.safe_load(text)["controllers"]["halow_access_points"]
        return next(point[key] for point in points if point["name"] == board)

    return value


def _panel_lan(text: str) -> str:
    return re.search(r'^ALTA_ACCESS_POINT = \("[^"]+", "([\d.]+)"\)', text, re.MULTILINE).group(1)


#: (file, what it holds, how to read it, the access point it means, 0 = address or 1 = SSID)
COPIES = [
    ("systemd/halow-pi5/halow-routing.pi5", _assigned("HALOW_PEER_ADDR"), ORANGE_PI, 0),
    (".env.example", _assigned("HALOW_PEER_ADDR"), ORANGE_PI, 0),
    (".env.example", _assigned("HALOW_EXPECTED_SSID"), ORANGE_PI, 1),
    ("systemd/halow-pi5/wpa_supplicant-halow0.conf.example", _quoted_ssid, ORANGE_PI, 1),
    (
        "hardware/halow/orange-pi/ap/ap-halow0.json.example",
        lambda text: json.loads(text)["ssid"],
        ORANGE_PI,
        1,
    ),
    (
        "hardware/halow/orange-pi/ap/relay.json.example",
        lambda text: json.loads(text)["address"].split("/")[0],
        ORANGE_PI,
        0,
    ),
    ("spec/hardware.yaml", _spec(ORANGE_PI, "address"), ORANGE_PI, 0),
    ("spec/hardware.yaml", _spec(ORANGE_PI, "ssid"), ORANGE_PI, 1),
    ("spec/hardware.yaml", _spec(PI_ZERO, "address"), PI_ZERO, 0),
    ("spec/hardware.yaml", _spec(PI_ZERO, "ssid"), PI_ZERO, 1),
    ("hardware/halow/alta-pi/halow-routing.alta", _assigned("HALOW_PEER_ADDR"), PI_ZERO, 0),
    (
        "hardware/halow/alta-pi/halow-client/settings.example.json",
        lambda text: json.loads(text)["ssid"],
        PI_ZERO,
        1,
    ),
    (
        "hardware/halow/alta-pi/halow-client/wpa_supplicant_s1g.conf.example",
        _quoted_ssid,
        PI_ZERO,
        1,
    ),
    ("panels/altapanel/altapanel/devices.py", _panel_lan, PI_ZERO, 0),
]


def _wrong(path: str, text: str, points: dict[str, tuple[str, str]]) -> list[str]:
    """What the copies in ``text`` say that the table does not."""
    return [
        f"{path} says {value(text)}, {TOPOLOGY} says {points[board][field]} for the {board}"
        for file, value, board, field in COPIES
        if file == path and value(text) != points[board][field]
    ]


@pytest.mark.parametrize("path", sorted({copy[0] for copy in COPIES}))
def test_a_copy_says_what_the_topology_says_and_a_changed_one_is_noticed(path):
    points = _access_points(_read(TOPOLOGY))
    assert set(points) == {ORANGE_PI, PI_ZERO}
    text = _read(path)
    assert _wrong(path, text, points) == []

    for file, value, _board, _field in COPIES:
        if file == path:
            changed = text.replace(value(text), "192.0.2.1")
            assert _wrong(path, changed, points), (
                f"a changed {value(text)} in {path} went unnoticed"
            )


def _watchdog_probes(monkeypatch, site: Path) -> list[str]:
    """What halow-watchdog probes besides the gateway, with `site` as the site file."""
    monkeypatch.delenv("HALOW_PROBE_HOSTS", raising=False)
    monkeypatch.setenv("LAWNBERRY_SITE_FILE", str(site))
    module: dict = {}
    path = REPO / "hardware" / "halow" / "alta-pi" / "halow-watchdog"
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module)
    return module["EXTRA_PROBES"]


def test_the_altas_watchdog_probes_both_access_points(monkeypatch, tmp_path):
    points = _access_points(_read(TOPOLOGY))
    probes = _watchdog_probes(monkeypatch, tmp_path / "no-site.env")
    assert set(probes) == {address for address, _ in points.values()}


def test_the_altas_watchdog_probes_the_site_files_access_points(monkeypatch, tmp_path, capsys):
    site = tmp_path / "site.env"
    site.write_text(
        'PI_ACCESS_POINT="Porch AP,192.168.0.36,porch-halow"   # serves the Pi\n'
        "ALTA_ACCESS_POINT=Shed AP,192.168.0.16\n"
    )
    assert _watchdog_probes(monkeypatch, site) == ["192.168.1.16", "192.168.0.36"]
    assert "ALTA_ACCESS_POINT is not name,address,SSID: ignored" in capsys.readouterr().out


#: What boards run and pages show. Records of measurements (Markdown) keep the addresses of their
#: day, and so do the scripts of the Pi Zero's first network, which are installed nowhere.
IN_USE = (
    "config",
    "spec",
    "systemd",
    "scripts",
    "stereo_relay",
    "frontend/src",
    "panels",
    "hardware/halow",
)
RECORDS = re.compile(
    r"/(tests|node_modules|__pycache__|sweep-evidence)/|\.md$|/halow-(link|distance-sweep)\.sh$"
)

#: The Orange Pi's address until 2026-12-10, a network name that never went on the air, and the
#: leases the Pi 5's radio has had: a lease is read when it is needed, not written down.
RETIRED = re.compile(r"192\.168\.1\.(61|184|197|245)\b|pizero-halow0")


def test_nothing_in_use_names_a_retired_address_or_a_lease_of_the_pi():
    found = []
    for top in IN_USE:
        for path in sorted((REPO / top).rglob("*")):
            name = f"/{path.relative_to(REPO).as_posix()}"
            if RECORDS.search(name) or not path.is_file():
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            found += [
                f"{name[1:]}:{n}: {line.strip()}"
                for n, line in enumerate(lines, 1)
                if RETIRED.search(line)
            ]
    assert found == []
