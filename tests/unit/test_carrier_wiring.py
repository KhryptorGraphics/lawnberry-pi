"""The carrier's wiring drawings lead the Pi's wires where the configuration says.

A person wires the computer box from these drawings. When the Pi's I2C devices moved to a software
bus on GPIO22 and GPIO23 (owner ruling R22), the drawings went on leading the servo board to header
pins 3 and 5, where GPIO3 is the HaLow card's WAKE line.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
CARRIER = REPO / "hardware" / "mounts" / "carrier_77603"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = _load(REPO / "scripts" / "check_hardware_pin_conflicts.py")
WIRING = _load(CARRIER / "wiring_3d.py")
TRACTOR = yaml.safe_load((REPO / "config" / "tractor.yaml").read_text())
REGISTRY = yaml.safe_load((REPO / "spec" / "hardware.yaml").read_text())
# The header's power and ground pins the drawings use: they have no GPIO number.
POWER_PINS = {"3.3 V": {1, 17}, "GND": {6, 9, 14, 20, 25, 30, 34, 39}}


def _bus_pins() -> dict[str, tuple[int, int]]:
    """{"SDA": (GPIO, header pin), "SCL": ...} of the bus config/tractor.yaml names."""
    overlay = REGISTRY["pins"]["i2c_buses"][TRACTOR["pca9685"]["bus"]]["overlay"]
    params = CHECKER.parse_i2c_gpio_overlay(overlay)
    gpios = {line: params[f"i2c_gpio_{line.lower()}"] for line in ("SDA", "SCL")}
    return {line: (gpio, CHECKER.GPIO_TO_HEADER_PIN[gpio]) for line, gpio in gpios.items()}


def _relay_pin(name: str) -> tuple[int, int]:
    gpio = TRACTOR["relays"][name]["gpio"]
    return gpio, CHECKER.GPIO_TO_HEADER_PIN[gpio]


def _pi_header_wires() -> dict[str, tuple[int, str, str]]:
    """{wire: (header pin it is drawn from, "from" text, "to" text)} on the Pi's header."""
    wires = {}
    for wid, src, dst, path, _, _ in WIRING.WIRES:
        for pin in re.findall(r"hdr\((\d+), z_pi\)", path):
            wires[wid] = (int(pin), src, dst)
    return wires


def _pi_channel_into(dst: str) -> int:
    """The Pi PCA9685 channel of the one wire into `dst`: the channel drawn and written."""
    ((src, path),) = [(s, p) for _, s, d, p, _, _ in WIRING.WIRES if d.startswith(dst)]
    named = re.fullmatch(r"PCA9685 \(Pi\) channel (\d+), PWM pin", src)
    assert named, f"the wire into {dst!r} is not from the Pi's servo board: {src!r}"
    channel = int(named[1])
    assert f"pca_ch(pcaP, {channel})" in path, f"{dst!r} is drawn from another channel: {path}"
    return channel


def test_the_servo_board_is_wired_to_the_configured_i2c_bus():
    wires = _pi_header_wires()
    for line, (_, pin) in _bus_pins().items():
        (found,) = [w for w in wires.values() if w[2] == f"PCA9685 (Pi) {line}"]
        assert found[0] == pin, f"{line} is drawn from header pin {found[0]}, not {pin}"


def test_every_pi_wire_is_drawn_from_the_pin_its_text_names():
    wires = _pi_header_wires()
    assert {w for w, src, *_ in WIRING.WIRES if src.startswith("Pi header pin")} == set(wires)
    for wid, (pin, src, _) in wires.items():
        named = re.match(r"Pi header pin (\d+) \((.+)\)", src)
        assert named and int(named[1]) == pin, f"{wid}: drawn from pin {pin}, says {src!r}"
        gpio = re.search(r"GPIO(\d+)", named[2])
        if gpio:
            assert CHECKER.HEADER_PIN_TO_GPIO[pin] == int(gpio[1]), f"{wid}: {src!r}"
        else:
            assert pin in POWER_PINS[named[2]], f"{wid}: {src!r}"


def test_no_pi_wire_ends_on_a_pin_of_the_halow_card():
    rows = REGISTRY["pins"]["gpio_used"]
    halow = {row["pin"] for row in rows if row["role"].startswith("HaLow card")}
    assert halow
    assert {w: p for w, (p, *_) in _pi_header_wires().items() if p in halow} == {}


def test_the_lever_and_throttle_signals_leave_the_configured_channels():
    actuators = TRACTOR["actuators"]
    assert _pi_channel_into("throttle servo signal") == actuators["throttle"]["channel"]
    for side in ("left", "right"):
        # The multiplexer's OUTn drives that side's servo, so its input Mn takes that lever.
        servo = f"{side.upper()} steering servo signal"
        (out,) = [s for _, s, d, *_ in WIRING.WIRES if d.startswith(servo)]
        channel = _pi_channel_into(f"mux M{out.removeprefix('mux OUT')}")
        assert channel == actuators[f"{side}_lever"]["channel"]


def test_the_relay_wire_leaves_the_pin_of_the_relay_gpio():
    (found,) = [w for w in _pi_header_wires().values() if w[2] == "relay K-PI IN"]
    assert found[0] == _relay_pin("blade_pto")[1]


def test_the_legend_names_the_engine_kill_pin_of_the_config():
    gpio, pin = _relay_pin("engine_kill")
    (note,) = [n for n in WIRING.NOT_DRAWN if "engine-kill" in n]
    assert re.findall(r"GPIO(\d+), header pin (\d+)", note) == [(str(gpio), str(pin))]


def test_wires_generated_scad_is_what_the_list_writes():
    assert (CARRIER / "wires_generated.scad").read_text() == WIRING.scad_text(), "run wiring_3d.py"


@pytest.fixture(scope="module")
def overlay():
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    return _load(CARRIER / "wiring_overlay.py")


def _row(overlay, rid: str) -> str:
    (row,) = [r for r in overlay.ROWS if r[0] == rid]
    return row[1]


def test_the_overlay_names_the_same_i2c_and_relay_pins(overlay):
    bus = _bus_pins()
    for text in (overlay.SHORT["I1"][0], " ".join(overlay.HOWTO)):
        named = {line: int(pin) for pin, line in re.findall(r"(\d+) \((SDA|SCL)\)", text)}
        assert named == {line: pin for line, (_, pin) in bus.items()}, text
    both = [(line, str(pin), str(gpio)) for line, (gpio, pin) in bus.items()]
    assert re.findall(r"(SDA|SCL) (\d+) \(GPIO(\d+)\)", _row(overlay, "I1")) == both
    gpio, pin = _relay_pin("blade_pto")
    for text in (overlay.SHORT["R1"][0], _row(overlay, "R1")):
        assert re.findall(r"pin (\d+) \(GPIO(\d+)\)", text) == [(str(pin), str(gpio))], text
    gpio, pin = _relay_pin("engine_kill")
    (note,) = [n for n in overlay.NOTES if "engine-kill" in n]
    assert re.findall(r"GPIO(\d+), header pin (\d+)", note) == [(str(gpio), str(pin))]


def test_the_overlay_names_the_configured_servo_channels(overlay):
    actuators = TRACTOR["actuators"]
    for rid, name in (("S1", "left_lever"), ("S2", "right_lever"), ("S8", "throttle")):
        channel = str(actuators[name]["channel"])
        for text in (overlay.SHORT[rid][0], _row(overlay, rid)):
            assert re.findall(r"CH(\d+)", text) == [channel], f"{rid}: {text}"
