#!/usr/bin/env python3
"""
Hardware pin/address conflict checker (Constitution Principle V).

Parses the mower's pin/address registry in spec/hardware.yaml (`pins.gpio_used`,
`pins.i2c_addresses`) and the tractor's relay/PCA9685 assignments in
config/tractor.yaml (`relays.*.gpio`, `pca9685.address`), then fails if any GPIO
number, 40-pin header pin or I2C address is claimed by more than one role across
the merged set. The HaLow card's pins are rows of `pins.gpio_used` like any other,
so a tractor relay on one of them (GPIO 5 is its RESET line) is a conflict. A relay
whose `gpio` is null is unassigned: it claims nothing and is listed as such.

This is the enforcement half of spec/hardware.yaml's `tractor:` section: that
section documents the constraint ("must not collide"), this script is what
actually checks it. Wired into .github/workflows/hardware-guard.yml.

A header pin with two roles that the owner has not decided yet is listed in
`pins.known_conflicts` (`{pin, roles, decision}`): the check prints it as KNOWN and
stays green, so CI is not permanently red on an open decision. The waiver is exact:
a different or extra role on that pin, any other pin, or an entry with no `decision`
text still fails, and so does an entry that no longer matches a conflict (remove it).
Two registry rows on a waived pin also share its GPIO; that GPIO conflict is waived with
the pin, but a tractor relay on the same GPIO is not.

Values are validated before anything is compared (a wrong value would make a conflict
invisible): a header pin is 1..40 and a `gpio` row's pin and GPIO describe the same header pin,
a relay GPIO is null or a usable header GPIO (2..27; 0/1 are the HAT ID EEPROM), the PCA9685
channels are unique and 0..15, and its address is a 7-bit address (a missing `address` is the
board's power-on default 0x40, which is what the driver uses). I2C addresses conflict only on
the same bus: the registry's devices are on the header bus (REGISTRY_I2C_BUS) and the PCA9685 on
`pca9685.bus`. config/hardware.yaml `sensors.tof_config` (bus, addresses, XSHUT GPIOs) must
agree with the registry rows it names, so the registry cannot drift from what the backend
initialises, and may not name an XSHUT GPIO on a pin with an open known conflict (the backend
would drive a line another part also uses).

Exit codes: 0 = no new conflicts, 1 = conflict(s) or an invalid value found, or a file failed
to parse.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
HARDWARE_YAML = ROOT / "spec" / "hardware.yaml"
TRACTOR_YAML = ROOT / "config" / "tractor.yaml"
HARDWARE_CONFIG_YAML = ROOT / "config" / "hardware.yaml"

# The bus the registry's I2C devices (pins.i2c_addresses) sit on: the 40-pin header's I2C1.
REGISTRY_I2C_BUS = 1
# What the PCA9685 driver uses when config/tractor.yaml leaves the key out.
PCA9685_DEFAULT_ADDRESS = 0x40
PCA9685_DEFAULT_BUS = 1

# Raspberry Pi 40-pin header: physical pin -> BCM GPIO (identical on the Pi 4B and the Pi 5).
HEADER_PIN_TO_GPIO: dict[int, int | None] = {
    **dict.fromkeys((1, 2, 4, 6, 9, 14, 17, 20, 25, 30, 34, 39)),  # power and ground
    3: 2, 5: 3, 7: 4, 8: 14, 10: 15, 11: 17, 12: 18, 13: 27, 15: 22, 16: 23, 18: 24,
    19: 10, 21: 9, 22: 25, 23: 11, 24: 8, 26: 7, 27: 0, 28: 1, 29: 5, 31: 6, 32: 12,
    33: 13, 35: 19, 36: 16, 37: 26, 38: 20, 40: 21,
}  # fmt: skip
HEADER_GPIOS = frozenset(g for g in HEADER_PIN_TO_GPIO.values() if g is not None)
GPIO_TO_HEADER_PIN = {g: pin for pin, g in HEADER_PIN_TO_GPIO.items() if g is not None}
# GPIO0/1 are ID_SD/ID_SC, the HAT ID EEPROM bus: not for a relay or a signal.
USABLE_GPIOS = HEADER_GPIOS - {0, 1}


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _normalize_i2c_addr(value: Any) -> str | None:
    """Normalize an I2C address to a canonical "0xNN" lowercase string.

    spec/hardware.yaml stores addresses as quoted strings (e.g. "0x40"); a
    tractor pca9685.address may be written as a YAML int (0x40 -> 64) or a
    string. Compare on a normalized form so int vs. string never masks a
    real collision.
    """
    if value is None:
        return None
    if isinstance(value, int):
        return hex(value)
    text = str(value).strip().lower()
    if text.startswith("0x"):
        return hex(int(text, 16))
    return hex(int(text))  # plain decimal string, if ever used


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def i2c_key(bus: int, address: str) -> str:
    """Claim key of an I2C address: addresses only conflict on the same bus."""
    return f"bus{bus}:{address}"


def effective_pca9685(tractor: dict[str, Any]) -> tuple[str, int]:
    """(address "0xNN", bus) the PCA9685 driver will use."""
    cfg = tractor.get("pca9685") or {}
    raw = cfg.get("address")
    address = _normalize_i2c_addr(PCA9685_DEFAULT_ADDRESS if raw is None else raw)
    bus = cfg.get("bus")
    return address, PCA9685_DEFAULT_BUS if bus is None else bus


def validate(hardware: dict[str, Any], tractor: dict[str, Any]) -> list[str]:
    """Every value that cannot be right; an empty list means the files can be compared."""
    problems: list[str] = []
    pins = hardware.get("pins")
    if not isinstance(pins, dict) or not pins.get("gpio_used") or not pins.get("i2c_addresses"):
        return ["spec/hardware.yaml: pins.gpio_used or pins.i2c_addresses is missing or empty"]

    for entry in pins["gpio_used"]:
        role = (entry or {}).get("role", "?") if isinstance(entry, dict) else "?"
        where = f"spec/hardware.yaml pins.gpio_used role={role}"
        if not isinstance(entry, dict):
            problems.append(f"spec/hardware.yaml pins.gpio_used: {entry!r} is not a mapping")
            continue
        pin, gpio = entry.get("pin"), entry.get("gpio")
        if not _is_int(pin) or pin not in HEADER_PIN_TO_GPIO:
            problems.append(f"{where}: pin {pin!r} is not a header pin (1..40)")
            continue
        if "gpio" in entry and (not _is_int(gpio) or HEADER_PIN_TO_GPIO[pin] != gpio):
            problems.append(
                f"{where}: header pin {pin} is GPIO{HEADER_PIN_TO_GPIO[pin]}, "
                f"the row says GPIO {gpio!r}"
            )

    for addr in pins["i2c_addresses"]:
        try:
            norm = _normalize_i2c_addr(addr)
        except ValueError:
            norm = None
        if norm is None or not 0x03 <= int(norm, 16) <= 0x77:
            problems.append(f"spec/hardware.yaml pins.i2c_addresses: {addr!r} is no 7-bit address")

    for name, relay in (tractor.get("relays") or {}).items():
        gpio = (relay or {}).get("gpio")
        if gpio is not None and (not _is_int(gpio) or gpio not in USABLE_GPIOS):
            problems.append(
                f"config/tractor.yaml relays.{name}.gpio={gpio!r}: must be null or a header "
                "GPIO 2..27 (0/1 are the HAT ID EEPROM)"
            )

    seen: dict[int, str] = {}
    for name, actuator in (tractor.get("actuators") or {}).items():
        channel = (actuator or {}).get("channel")
        if not _is_int(channel) or not 0 <= channel <= 15:
            problems.append(f"config/tractor.yaml actuators.{name}.channel={channel!r}: not 0..15")
        elif channel in seen:
            problems.append(
                f"config/tractor.yaml actuators.{name}.channel={channel} is also "
                f"actuators.{seen[channel]}.channel"
            )
        else:
            seen[channel] = name

    cfg = tractor.get("pca9685") or {}
    try:
        address = _normalize_i2c_addr(cfg.get("address", PCA9685_DEFAULT_ADDRESS))
    except ValueError:
        address = None
    if address is None or not 0x03 <= int(address, 16) <= 0x77:
        problems.append(f"config/tractor.yaml pca9685.address={cfg.get('address')!r}: not 7-bit")
    bus = cfg.get("bus", PCA9685_DEFAULT_BUS)
    if not _is_int(bus) or bus < 0:
        problems.append(f"config/tractor.yaml pca9685.bus={bus!r}: must be a bus number >= 0")
    return problems


def cross_check_hardware_config(hardware: dict[str, Any], hwcfg: dict[str, Any]) -> list[str]:
    """Where config/hardware.yaml `sensors.tof_config` disagrees with the registry rows it names.

    The same block core/config_loader.py hands the backend (``sensors.tof_config``).
    """
    tof = (hwcfg.get("sensors") or {}).get("tof_config")
    if not isinstance(tof, dict):
        return []
    pins = hardware.get("pins") or {}
    addresses = {
        str(device): _normalize_i2c_addr(addr)
        for addr, device in (pins.get("i2c_addresses") or {}).items()
    }
    gpios = {row.get("role"): row.get("gpio") for row in pins.get("gpio_used") or []}
    known_pins = {entry.get("pin") for entry in pins.get("known_conflicts") or []}
    problems: list[str] = []
    bus = tof.get("bus", REGISTRY_I2C_BUS)
    if bus != REGISTRY_I2C_BUS:
        problems.append(
            f"config/hardware.yaml sensors.tof_config.bus={bus!r}, but the registry's I2C "
            f"devices are on bus {REGISTRY_I2C_BUS} (REGISTRY_I2C_BUS)"
        )
    for side in ("left", "right"):
        label = side.capitalize()
        raw = tof.get(f"{side}_address")
        if raw is not None and _normalize_i2c_addr(raw) != addresses.get(f"VL53L0X {label}"):
            problems.append(
                f"config/hardware.yaml sensors.tof_config.{side}_address={raw!r}, but "
                f"spec/hardware.yaml pins.i2c_addresses has VL53L0X {label} at "
                f"{addresses.get(f'VL53L0X {label}')}"
            )
        xshut = tof.get(f"{side}_shutdown_gpio")
        if xshut is not None and xshut != gpios.get(f"ToF {label} Shutdown"):
            problems.append(
                f"config/hardware.yaml sensors.tof_config.{side}_shutdown_gpio={xshut!r}, but "
                f"spec/hardware.yaml pins.gpio_used has ToF {label} Shutdown on GPIO "
                f"{gpios.get(f'ToF {label} Shutdown')}"
            )
        if xshut is not None and GPIO_TO_HEADER_PIN.get(xshut) in known_pins:
            problems.append(
                f"config/hardware.yaml sensors.tof_config.{side}_shutdown_gpio={xshut!r} is on "
                f"header pin {GPIO_TO_HEADER_PIN[xshut]}, which spec/hardware.yaml "
                "pins.known_conflicts lists as an open conflict: nothing may drive it until "
                "that decision is made"
            )
    return problems


def collect_gpio_claims(hardware: dict[str, Any], tractor: dict[str, Any]) -> dict[int, list[str]]:
    """Map GPIO number -> list of "source: role" claims on it."""
    claims: dict[int, list[str]] = {}

    for entry in hardware.get("pins", {}).get("gpio_used", []) or []:
        gpio = entry.get("gpio")  # deliberately .get(): rxd/txd rows have no "gpio" key
        if gpio is None:  # not `if not gpio`: GPIO 0 is a pin
            continue
        claims.setdefault(gpio, []).append(f"spec/hardware.yaml: {entry.get('role', '?')}")

    for relay_name, relay in (tractor.get("relays", {}) or {}).items():
        gpio = (relay or {}).get("gpio")
        if gpio is None:  # unassigned: claims nothing (see unassigned_relays)
            continue
        claims.setdefault(gpio, []).append(f"config/tractor.yaml relays.{relay_name}")

    return claims


def collect_header_pin_claims(hardware: dict[str, Any]) -> dict[int, list[str]]:
    """Map 40-pin header pin -> roles. Catches rows the GPIO map cannot see: a UART
    row (`rxd`/`txd`, no `gpio` key) on the same physical pin as a GPIO row."""
    claims: dict[int, list[str]] = {}
    for entry in hardware.get("pins", {}).get("gpio_used", []) or []:
        pin = entry.get("pin")
        if pin is None:
            continue
        claims.setdefault(pin, []).append(f"spec/hardware.yaml: {entry.get('role', '?')}")
    return claims


def unassigned_relays(tractor: dict[str, Any]) -> list[str]:
    """Relay names in config/tractor.yaml whose gpio is null or missing."""
    relays = tractor.get("relays", {}) or {}
    return [name for name, relay in relays.items() if (relay or {}).get("gpio") is None]


def collect_i2c_claims(hardware: dict[str, Any], tractor: dict[str, Any]) -> dict[str, list[str]]:
    """Map "bus<N>:0xNN" -> list of "source: role" claims on that address of that bus."""
    claims: dict[str, list[str]] = {}

    for addr, device in (hardware.get("pins", {}).get("i2c_addresses", {}) or {}).items():
        norm = _normalize_i2c_addr(addr)
        if norm is None:
            continue
        key = i2c_key(REGISTRY_I2C_BUS, norm)
        claims.setdefault(key, []).append(f"spec/hardware.yaml: {device}")

    address, bus = effective_pca9685(tractor)
    claims.setdefault(i2c_key(bus, address), []).append("config/tractor.yaml pca9685.address")

    return claims


def find_conflicts(claims: dict[Any, list[str]]) -> dict[Any, list[str]]:
    return {key: sources for key, sources in claims.items() if len(sources) > 1}


def split_known_pin_conflicts(
    hardware: dict[str, Any], pin_conflicts: dict[int, list[str]]
) -> tuple[dict[int, str], dict[int, list[str]], list[str]]:
    """(known pin -> decision text, conflicts that still fail, bad allow-list entries).

    An entry of `pins.known_conflicts` waives a header-pin conflict only when its `roles`
    are exactly the roles found on that pin and it names the open `decision`.
    """
    known: dict[int, str] = {}
    remaining = dict(pin_conflicts)
    bad: list[str] = []
    for entry in hardware.get("pins", {}).get("known_conflicts", []) or []:
        pin, decision = entry.get("pin"), str(entry.get("decision") or "").strip()
        roles = sorted(f"spec/hardware.yaml: {role}" for role in entry.get("roles") or [])
        if not decision:
            bad.append(f"pins.known_conflicts pin {pin}: no `decision` named")
        elif sorted(pin_conflicts.get(pin, [])) != roles:
            bad.append(
                f"pins.known_conflicts pin {pin}: roles {entry.get('roles')} do not match the "
                "conflict found on that pin (a new role, or the conflict is gone: update or "
                "remove the entry)"
            )
        else:
            known[pin] = decision
            remaining.pop(pin, None)
    return known, remaining, bad


def unwaived_gpio_conflicts(
    gpio_conflicts: dict[int, list[str]],
    known: dict[int, str],
    all_pin_conflicts: dict[int, list[str]],
) -> dict[int, list[str]]:
    """GPIO conflicts that still fail once the known header-pin conflicts are waived.

    A GPIO conflict is waived only when every claim on it is a registry row of a waived
    pin: two rows on one pin collide on its GPIO too. A tractor relay on that GPIO is not
    covered by the waiver and still fails.
    """
    return {
        gpio: sources
        for gpio, sources in gpio_conflicts.items()
        if not (
            GPIO_TO_HEADER_PIN.get(gpio) in known
            and set(sources) <= set(all_pin_conflicts[GPIO_TO_HEADER_PIN[gpio]])
        )
    }


def remaining_gpio_conflicts(hardware: dict[str, Any], tractor: dict[str, Any]) -> dict:
    """The GPIO conflicts the check fails on, for the given registry and tractor config."""
    all_pin_conflicts = find_conflicts(collect_header_pin_claims(hardware))
    known, _, _ = split_known_pin_conflicts(hardware, all_pin_conflicts)
    gpio_conflicts = find_conflicts(collect_gpio_claims(hardware, tractor))
    return unwaived_gpio_conflicts(gpio_conflicts, known, all_pin_conflicts)


def main() -> int:
    hardware = _load_yaml(HARDWARE_YAML)
    tractor = _load_yaml(TRACTOR_YAML)
    hwcfg = _load_yaml(HARDWARE_CONFIG_YAML) if HARDWARE_CONFIG_YAML.exists() else {}

    invalid = validate(hardware, tractor) + cross_check_hardware_config(hardware, hwcfg)
    if invalid:
        print("check_hardware_pin_conflicts: INVALID VALUES (nothing compared)", file=sys.stderr)
        for text in invalid:
            print(f"  {text}", file=sys.stderr)
        return 1

    all_pin_conflicts = find_conflicts(collect_header_pin_claims(hardware))
    known, pin_conflicts, bad_entries = split_known_pin_conflicts(hardware, all_pin_conflicts)
    gpio_conflicts = unwaived_gpio_conflicts(
        find_conflicts(collect_gpio_claims(hardware, tractor)), known, all_pin_conflicts
    )
    i2c_conflicts = find_conflicts(collect_i2c_claims(hardware, tractor))

    for pin, decision in sorted(known.items()):
        print(
            f"check_hardware_pin_conflicts: KNOWN conflict, not failing: header pin {pin} is "
            f"claimed by {', '.join(all_pin_conflicts[pin])}. Open decision: {decision}"
        )

    for name in unassigned_relays(tractor):
        print(
            f"check_hardware_pin_conflicts: note: config/tractor.yaml relays.{name}.gpio is "
            "unassigned (the backend will not enable the platform)."
        )

    if not (gpio_conflicts or pin_conflicts or i2c_conflicts or bad_entries):
        print(
            "check_hardware_pin_conflicts: OK — no new GPIO, header-pin or I2C address "
            f"conflicts ({len(known)} known, listed above)."
        )
        return 0

    print("check_hardware_pin_conflicts: CONFLICTS FOUND", file=sys.stderr)
    for text in bad_entries:
        print(f"  {text}", file=sys.stderr)
    for gpio, sources in sorted(gpio_conflicts.items()):
        print(f"  GPIO {gpio} claimed by multiple roles:", file=sys.stderr)
        for source in sources:
            print(f"    - {source}", file=sys.stderr)
    for pin, sources in sorted(pin_conflicts.items()):
        print(f"  Header pin {pin} claimed by multiple roles:", file=sys.stderr)
        for source in sources:
            print(f"    - {source}", file=sys.stderr)
    for addr, sources in sorted(i2c_conflicts.items()):
        print(f"  I2C address {addr} claimed by multiple roles:", file=sys.stderr)
        for source in sources:
            print(f"    - {source}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        # ponytail: smallest runnable check for this script's own logic, not a test
        # framework — run with `python3 scripts/check_hardware_pin_conflicts.py --self-test`.
        gpio_claims = collect_gpio_claims(
            {"pins": {"gpio_used": [{"gpio": 6, "role": "A"}]}},
            {"relays": {"x": {"gpio": 6}}},
        )
        assert find_conflicts(gpio_claims) == {
            6: ["spec/hardware.yaml: A", "config/tractor.yaml relays.x"]
        }

        # rxd/txd rows (no "gpio" key) must not be treated as GPIO claims or crash.
        gpio_claims_bno = collect_gpio_claims(
            {
                "pins": {
                    "gpio_used": [
                        {"pin": 33, "rxd": 4, "role": "RX"},
                        {"pin": 32, "txd": 4, "role": "TX"},
                    ]
                }
            },
            {},
        )
        assert find_conflicts(gpio_claims_bno) == {}, "rxd/txd rows falsely collided"

        # One header pin with two roles (a gpio row and a uart row) is a conflict.
        two_roles = {
            "pins": {
                "gpio_used": [
                    {"pin": 32, "gpio": 12, "role": "ToF Right Interrupt"},
                    {"pin": 32, "txd": 4, "role": "BNO085 TX"},
                ]
            }
        }
        found = find_conflicts(collect_header_pin_claims(two_roles))
        assert list(found) == [32]

        # known_conflicts waives exactly that pair with a named decision, nothing else.
        def _split(entry: dict[str, Any], conflicts: dict[int, list[str]] = found) -> tuple:
            return split_known_pin_conflicts({"pins": {"known_conflicts": [entry]}}, conflicts)

        pair = ["ToF Right Interrupt", "BNO085 TX"]
        assert _split({"pin": 32, "roles": pair, "decision": "doc #16"})[1:] == ({}, [])
        assert _split({"pin": 32, "roles": pair})[1] == found  # no decision named
        assert _split({"pin": 32, "roles": pair[:1], "decision": "d"})[1] == found  # third role
        assert _split({"pin": 32, "roles": pair, "decision": "d"}, {})[2]  # stale entry fails
        other = {7: ["spec/hardware.yaml: A", "spec/hardware.yaml: B"]}
        assert _split({"pin": 32, "roles": pair, "decision": "d"}, {**found, **other})[1] == other

        # Two rows on a waived pin share its GPIO: waived. A relay on that GPIO is not.
        shared = {
            "pins": {
                "gpio_used": [
                    {"pin": 5, "gpio": 3, "role": "A"},
                    {"pin": 5, "gpio": 3, "role": "B"},
                ],
                "known_conflicts": [{"pin": 5, "roles": ["A", "B"], "decision": "d"}],
            }
        }
        assert remaining_gpio_conflicts(shared, {}) == {}
        assert list(remaining_gpio_conflicts(shared, {"relays": {"x": {"gpio": 3}}})) == [3]
        xshut = {"sensors": {"tof_config": {"left_shutdown_gpio": 3}}}
        shared["pins"]["gpio_used"].append({"pin": 5, "gpio": 3, "role": "ToF Left Shutdown"})
        assert any("open conflict" in p for p in cross_check_hardware_config(shared, xshut))

        # A relay on the HaLow card's RESET line collides; GPIO 0 counts; null claims nothing.
        halow = {"pins": {"gpio_used": [{"pin": 29, "gpio": 5, "role": "HaLow card RESET"}]}}
        assert 5 in find_conflicts(collect_gpio_claims(halow, {"relays": {"starter": {"gpio": 5}}}))
        zero = {"pins": {"gpio_used": [{"pin": 27, "gpio": 0, "role": "ID_SD"}]}}
        assert 0 in find_conflicts(collect_gpio_claims(zero, {"relays": {"x": {"gpio": 0}}}))
        assert collect_gpio_claims({}, {"relays": {"starter": {"gpio": None}}}) == {}
        assert unassigned_relays({"relays": {"starter": {"gpio": None}, "b": {"gpio": 7}}}) == [
            "starter"
        ]

        # string "0x40" (spec/hardware.yaml style) vs. int 0x40 (YAML tractor style) must collide.
        i2c_claims = collect_i2c_claims(
            {"pins": {"i2c_addresses": {"0x40": "INA3221"}}},
            {"pca9685": {"address": 0x40}},
        )
        assert find_conflicts(i2c_claims) == {
            "bus1:0x40": ["spec/hardware.yaml: INA3221", "config/tractor.yaml pca9685.address"]
        }
        # A missing address is the power-on default 0x40; another bus is another address space.
        ina = {"pins": {"i2c_addresses": {"0x40": "INA3221"}}}
        assert find_conflicts(collect_i2c_claims(ina, {"pca9685": {"bus": 1}}))
        assert not find_conflicts(collect_i2c_claims(ina, {"pca9685": {"address": 0x40, "bus": 3}}))

        # Values that cannot be right are reported before anything is compared.
        good = {
            "pins": {
                "gpio_used": [{"pin": 29, "gpio": 5, "role": "R"}, {"pin": 33, "rxd": 4}],
                "i2c_addresses": {"0x40": "INA3221"},
            }
        }
        assert validate(good, {"relays": {"s": {"gpio": None}}, "pca9685": {"address": 0x41}}) == []
        wrong_pin = {"pins": {**good["pins"], "gpio_used": [{"pin": 29, "gpio": 6, "role": "R"}]}}
        assert validate(wrong_pin, {})
        assert validate(good, {"relays": {"s": {"gpio": 1}}})  # HAT ID EEPROM
        assert validate(good, {"relays": {"s": {"gpio": True}}})
        both = {"a": {"channel": 1}, "b": {"channel": 1}}
        assert validate(good, {"actuators": both})
        assert validate(good, {"actuators": {"a": {"channel": 16}}})
        assert validate(good, {"pca9685": {"address": 0x80}})
        assert validate({"pins": {}}, {})  # an empty registry never passes
        tof_rows = {"pins": {"i2c_addresses": {"0x29": "VL53L0X Left"}, "gpio_used": []}}
        left = {"sensors": {"tof_config": {"left_address": 0x29}}}
        assert cross_check_hardware_config(tof_rows, left) == []
        left["sensors"]["tof_config"]["left_address"] = 0x2A
        assert cross_check_hardware_config(tof_rows, left)
        print("self-test OK")
        sys.exit(0)

    sys.exit(main())
