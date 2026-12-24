"""The Alta's HaLow client: a fallback access point, and the way back to the main one.

``halow-client-apply`` and ``halow-watchdog`` are the scripts installed on the Alta (no ``.py``), so
they are executed from their source here; nothing touches a radio.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

ALTA = Path(__file__).resolve().parents[2] / "hardware" / "halow" / "alta-pi"
MAIN = {"ssid": "pizero-halow", "passphrase": "placeholder_main"}
SPARE = {"ssid": "orangepi4pro-halow0", "passphrase": "placeholder_spare"}
SETTINGS = {**MAIN, "country": "US", "dhcp": True, "route_metric": 700}


def load(name: str) -> types.ModuleType:
    module = types.ModuleType(name.replace("-", "_"))
    path = ALTA / name
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


@pytest.fixture
def apply():
    return load("halow-client-apply")


def networks_of(config: str) -> list[dict[str, str]]:
    """The network blocks of a supplicant configuration, in order."""
    blocks = [part.split("\n}", 1)[0] for part in config.split("network={")[1:]]
    return [dict(line.strip().split("=", 1) for line in b.strip().splitlines()) for b in blocks]


def test_the_main_network_outranks_the_fallback(apply):
    networks, country, _, _ = apply.validate({**SETTINGS, "fallback": SPARE})

    main, spare = networks_of(apply.wpa_config(networks, country))

    assert (main["ssid"], main["sae_password"]) == ('"pizero-halow"', '"placeholder_main"')
    assert (spare["ssid"], spare["sae_password"]) == (
        '"orangepi4pro-halow0"',
        '"placeholder_spare"',
    )
    assert int(main["priority"]) > int(spare["priority"])
    assert {main["key_mgmt"], spare["key_mgmt"]} == {"SAE"} and spare["ieee80211w"] == "2"


@pytest.mark.parametrize("fallback", [None, MAIN, {**MAIN, "passphrase": "another_one"}])
def test_without_another_network_there_is_one_block_and_no_ranking(apply, fallback):
    """The panel can make the fallback the main network: that must apply, not fail."""
    networks, country, _, _ = apply.validate({**SETTINGS, "fallback": fallback})

    (only,) = networks_of(apply.wpa_config(networks, country))

    assert only["ssid"] == '"pizero-halow"' and only["sae_password"] == '"placeholder_main"'
    assert "priority" not in only


@pytest.mark.parametrize(
    ("fallback", "problem"),
    [
        ("orangepi4pro-halow0", "fallback: an object"),
        ({"ssid": "orangepi4pro-halow0"}, "fallback passphrase"),
        ({"ssid": "", "passphrase": "placeholder_spare"}, "fallback ssid"),
    ],
)
def test_an_unusable_fallback_is_refused_by_name(apply, fallback, problem):
    with pytest.raises(apply.ApplyError, match=problem):
        apply.validate({**SETTINGS, "fallback": fallback})


@pytest.fixture
def watchdog(tmp_path):
    module = load("halow-watchdog")
    module.SETTINGS = str(tmp_path / "settings.json")
    module.STATE_PATH = str(tmp_path / "state.json")
    Path(module.SETTINGS).write_text(json.dumps({**SETTINGS, "fallback": SPARE}))
    dog = object.__new__(module.Watchdog)  # __init__ opens the kernel log
    dog.ssid = SPARE["ssid"]
    dog.last_main_scan = dog.state_since_mono = 1000.0
    dog.asked = []
    dog.wpa = lambda *args, **_: dog.asked.append(args) or (0, "OK\n", "")
    return module, dog


def test_on_the_fallback_it_scans_every_five_minutes(watchdog):
    _, dog = watchdog

    for now in range(1000, 1000 + 15 * 60, 3):
        dog.look_for_main(float(now))

    assert dog.asked == [("scan",)] * 2


def test_on_the_main_network_it_never_scans(watchdog):
    _, dog = watchdog
    dog.ssid = MAIN["ssid"]

    for now in range(1000, 1000 + 30 * 60, 3):
        dog.look_for_main(float(now))

    assert dog.asked == []


def test_unreadable_settings_do_not_stop_the_watchdog(watchdog):
    module, dog = watchdog
    Path(module.SETTINGS).write_text("{")

    dog.look_for_main(5000.0)

    assert dog.asked == []


def test_a_move_between_two_cycles_is_recorded(watchdog, monkeypatch, capsys):
    """The supplicant can leave the fallback and join the main network within one 3 s cycle."""
    module, dog = watchdog
    dog.__dict__.update(
        associated=True, since=1, reconnects=4, driver_reloads=0, ever_associated=True,
        last_event=None, last_probe=0.0, last_probe_ok=None, reachable=True, level=0,
        healthy_since=None, reload_streak=0, ipv4_since=None, grace_until=float("inf"),
    )  # fmt: skip
    on = {"wpa_state": "COMPLETED", "ssid": MAIN["ssid"], "bssid": "02:00:00:00:00:16"}
    dog.wpa_status = lambda: on
    dog.ipv4 = lambda: "192.168.1.93/24"
    dog.gateway = lambda: "192.168.1.1"
    dog.sync_policy = lambda ip, gw: None
    dog.probe = lambda gw: True
    dog.signal_dbm = lambda: -40
    dog.freq_mhz = lambda bssid: 904.5
    with monkeypatch.context() as patch:
        patch.setattr(module.os.path, "isdir", lambda path: True)
        dog.cycle()

    state = json.loads(Path(module.STATE_PATH).read_text())
    assert state["ssid"] == "pizero-halow" and state["gateway_reachable"] is True
    assert "associated to pizero-halow" in state["last_event"]
    assert state["since"] > 1 and state["reconnects"] == 4  # it never lost the link
