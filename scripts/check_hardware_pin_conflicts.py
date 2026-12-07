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
board's power-on default 0x40, which is what the driver uses).

I2C is checked per bus. `pins.i2c_buses` declares each Linux bus (/dev/i2c-<bus>) by the
/boot/firmware/config.txt line that makes it, an i2c-gpio overlay line naming the bus and its
SDA and SCL GPIOs; each of the two must be the bus's own `pins.gpio_used` row
("I2C bus <n> SDA (i2c-gpio)", "I2C bus <n> SCL (i2c-gpio)"), so the GPIO and header-pin checks
see the bus's pins. `pins.i2c_addresses` lists the devices on each declared bus, and an address
conflicts only on its own bus; the PCA9685 sits on `pca9685.bus`, which must be declared too.
config/hardware.yaml must put each registry device the backend sets up where the registry has
it (`sensors.tof_config` for the VL53L0X pair, `ina3221`, `bme280`; a key it leaves out is the
driver's default, bus 1), so the registry cannot drift from what the backend initialises; its
ToF XSHUT GPIOs must be the registry's rows, and none may be on a pin with an open known
conflict (the backend would drive a line another part also uses).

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

# What the PCA9685 driver uses when config/tractor.yaml leaves the key out.
PCA9685_DEFAULT_ADDRESS = 0x40
PCA9685_DEFAULT_BUS = 1
# Where each backend driver looks for its device when config/hardware.yaml does not say: the
# (bus, address) defaults of vl53l0x_driver.py, ina3221_driver.py and bme280_driver.py.
DRIVER_DEFAULTS: dict[str, tuple[int, int]] = {
    "VL53L0X Left": (1, 0x29),
    "VL53L0X Right": (1, 0x30),
    "INA3221": (1, 0x40),
    "BME280": (1, 0x76),
}
# The parameters of a config.txt i2c-gpio overlay line, and the ones the registry must set: the
# overlay's own defaults (SDA GPIO23, SCL GPIO24, a dynamically numbered bus) would be guesses.
I2C_GPIO_PARAMS = frozenset({"bus", "i2c_gpio_sda", "i2c_gpio_scl", "i2c_gpio_delay_us"})
I2C_GPIO_REQUIRED = ("bus", "i2c_gpio_sda", "i2c_gpio_scl")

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


def i2c_gpio_role(bus: int, line: str) -> str:
    """The `pins.gpio_used` role of an i2c-gpio bus's SDA or SCL pin."""
    return f"I2C bus {bus} {line.upper()} (i2c-gpio)"


def parse_i2c_gpio_overlay(line: Any) -> dict[str, int] | str:
    """The parameters of a config.txt `dtoverlay=i2c-gpio,...` line, or why it is not one."""
    if not isinstance(line, str) or not line.startswith("dtoverlay=i2c-gpio,"):
        return f"{line!r} is not a 'dtoverlay=i2c-gpio,...' line"
    params: dict[str, int] = {}
    for item in line.split(",")[1:]:
        key, sep, value = item.partition("=")
        if not sep or key not in I2C_GPIO_PARAMS or key in params or not value.isdigit():
            return f"{line!r}: {item!r} is not one of {sorted(I2C_GPIO_PARAMS)}=<number>, once"
        params[key] = int(value)
    missing = [key for key in I2C_GPIO_REQUIRED if key not in params]
    if missing:
        return f"{line!r} does not set {', '.join(missing)}"
    return params


def _validate_i2c_buses(pins: dict[str, Any]) -> list[str]:
    """Each declared bus is an i2c-gpio overlay line whose SDA and SCL are its own rows."""
    buses = pins["i2c_buses"]
    if not isinstance(buses, dict):
        return ["spec/hardware.yaml pins.i2c_buses: not a mapping of bus number -> {overlay}"]
    rows = {
        (row.get("gpio"), row.get("role")) for row in pins["gpio_used"] if isinstance(row, dict)
    }
    bus_rows: set[tuple[int, str]] = set()
    problems: list[str] = []
    for bus, entry in buses.items():
        where = f"spec/hardware.yaml pins.i2c_buses.{bus}"
        if not _is_int(bus) or bus < 0:
            problems.append(f"{where}: {bus!r} is not a bus number >= 0")
            continue
        params = parse_i2c_gpio_overlay(entry.get("overlay") if isinstance(entry, dict) else None)
        if isinstance(params, str):
            problems.append(f"{where}.overlay: {params}")
            continue
        if params["bus"] != bus:
            problems.append(f"{where}.overlay makes /dev/i2c-{params['bus']}, not /dev/i2c-{bus}")
        if params["i2c_gpio_sda"] == params["i2c_gpio_scl"]:
            problems.append(f"{where}.overlay puts SDA and SCL on the same GPIO")
        for line in ("sda", "scl"):
            gpio, role = params[f"i2c_gpio_{line}"], i2c_gpio_role(bus, line)
            bus_rows.add((gpio, role))
            if gpio not in USABLE_GPIOS:
                problems.append(f"{where}.overlay: {line.upper()} GPIO {gpio} is no header GPIO")
            elif (gpio, role) not in rows:
                problems.append(
                    f"{where}.overlay puts {line.upper()} on GPIO {gpio}, but pins.gpio_used has "
                    f'no {{gpio: {gpio}, role: "{role}"}} row, so no conflict check sees that pin'
                )
    for gpio, role in sorted(rows - bus_rows, key=str):
        if isinstance(role, str) and role.endswith("(i2c-gpio)"):
            problems.append(
                f"spec/hardware.yaml pins.gpio_used: {role!r} on GPIO {gpio} is not a pin of a "
                "pins.i2c_buses overlay line"
            )
    return problems


def _validate_i2c_addresses(pins: dict[str, Any]) -> list[str]:
    """Each bus of `pins.i2c_addresses` is declared, and each address 7-bit and one device."""
    tables = pins["i2c_addresses"]
    if not isinstance(tables, dict):
        return ["spec/hardware.yaml pins.i2c_addresses: not a mapping of bus -> {address: device}"]
    buses = pins["i2c_buses"] if isinstance(pins["i2c_buses"], dict) else {}
    seen: dict[str, Any] = {}
    problems: list[str] = []
    for bus, table in tables.items():
        where = f"spec/hardware.yaml pins.i2c_addresses.{bus}"
        if not _is_int(bus) or bus not in buses:
            problems.append(f"{where}: bus {bus!r} is not declared in pins.i2c_buses")
        if not isinstance(table, dict) or not table:
            problems.append(f"{where}: not a mapping of address -> device")
            continue
        for addr, device in table.items():
            try:
                norm = _normalize_i2c_addr(addr)
            except ValueError:
                norm = None
            if norm is None or not 0x03 <= int(norm, 16) <= 0x77:
                problems.append(f"{where}: {addr!r} is no 7-bit address")
            if not isinstance(device, str) or not device.strip():
                problems.append(f"{where}: {addr!r} names no device")
            elif device in seen:
                problems.append(f"{where}: {device!r} is also on bus {seen[device]}")
            else:
                seen[device] = bus
    return problems


def registry_i2c_devices(hardware: dict[str, Any]) -> dict[str, tuple[Any, str | None]]:
    """Device name -> (bus, "0xNN") from `pins.i2c_addresses` (names are unique: validate)."""
    devices: dict[str, tuple[Any, str | None]] = {}
    for bus, table in ((hardware.get("pins") or {}).get("i2c_addresses") or {}).items():
        for addr, device in (table if isinstance(table, dict) else {}).items():
            try:
                devices[str(device)] = (bus, _normalize_i2c_addr(addr))
            except ValueError:
                devices[str(device)] = (bus, None)
    return devices


def validate(hardware: dict[str, Any], tractor: dict[str, Any]) -> list[str]:
    """Every value that cannot be right; an empty list means the files can be compared."""
    problems: list[str] = []
    pins = hardware.get("pins")
    if not isinstance(pins, dict) or not all(
        pins.get(key) for key in ("gpio_used", "i2c_buses", "i2c_addresses")
    ):
        return [
            "spec/hardware.yaml: pins.gpio_used, pins.i2c_buses or pins.i2c_addresses is "
            "missing or empty"
        ]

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

    for name, relay in (tractor.get("relays") or {}).items():
        gpio = (relay or {}).get("gpio")
        if gpio is not None and (not _is_int(gpio) or gpio not in USABLE_GPIOS):
            problems.append(
                f"config/tractor.yaml relays.{name}.gpio={gpio!r}: must be null or a header "
                "GPIO 2..27 (0/1 are the HAT ID EEPROM)"
            )

    problems += _validate_i2c_buses(pins) + _validate_i2c_addresses(pins)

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
    elif not isinstance(pins["i2c_buses"], dict) or bus not in pins["i2c_buses"]:
        problems.append(
            f"config/tractor.yaml pca9685.bus={bus}: spec/hardware.yaml pins.i2c_buses does not "
            "declare that bus"
        )
    return problems


def _value(block: dict[str, Any], key: str, default: Any) -> Any:
    """A config/hardware.yaml value as the backend reads it: missing or null is the default."""
    value = block.get(key)
    return default if value is None else value


def configured_i2c_devices(hwcfg: dict[str, Any]) -> list[tuple[str, str, Any, Any]]:
    """(device, config/hardware.yaml block, bus, address) for each device the backend sets up.

    The ToF pair and the BME280 are always set up; the INA3221 only when there is an `ina3221`
    block (top level, or under `power_monitor`). The blocks are the ones core/config_loader.py
    hands the backend.
    """
    sensors = hwcfg.get("sensors") if isinstance(hwcfg.get("sensors"), dict) else {}
    tof = sensors.get("tof_config") if isinstance(sensors.get("tof_config"), dict) else {}
    placed = []
    for side in ("left", "right"):
        device = f"VL53L0X {side.capitalize()}"
        bus, address = DRIVER_DEFAULTS[device]
        placed.append(
            (
                device,
                "sensors.tof_config",
                _value(tof, "bus", bus),
                _value(tof, f"{side}_address", address),
            )
        )
    power = hwcfg.get("power_monitor")
    ina = hwcfg.get("ina3221") or (power.get("ina3221") if isinstance(power, dict) else None)
    blocks = [("INA3221", "ina3221", ina), ("BME280", "bme280", hwcfg.get("bme280") or {})]
    for device, key, block in blocks:
        if isinstance(block, dict):
            bus, address = DRIVER_DEFAULTS[device]
            placed.append(
                (device, key, _value(block, "bus", bus), _value(block, "address", address))
            )
    return placed


def cross_check_hardware_config(hardware: dict[str, Any], hwcfg: dict[str, Any]) -> list[str]:
    """Where config/hardware.yaml disagrees with the registry about the devices it sets up."""
    pins = hardware.get("pins") or {}
    devices = registry_i2c_devices(hardware)
    problems: list[str] = []
    for device, key, bus, raw in configured_i2c_devices(hwcfg):
        if device not in devices:
            continue  # the registry does not list it: nothing to agree with
        try:
            address = _normalize_i2c_addr(raw)
        except (TypeError, ValueError):
            address = None
        if (bus, address) != devices[device]:
            reg_bus, reg_address = devices[device]
            problems.append(
                f"config/hardware.yaml {key} puts the {device} at {address or raw!r} on bus "
                f"{bus!r}, but spec/hardware.yaml pins.i2c_addresses has {device} at "
                f"{reg_address} on bus {reg_bus}"
            )
    sensors = hwcfg.get("sensors") if isinstance(hwcfg.get("sensors"), dict) else {}
    tof = sensors.get("tof_config")
    if not isinstance(tof, dict):
        return problems
    gpios = {row.get("role"): row.get("gpio") for row in pins.get("gpio_used") or []}
    known_pins = {entry.get("pin") for entry in pins.get("known_conflicts") or []}
    for side in ("left", "right"):
        label = side.capitalize()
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

    for bus, table in (hardware.get("pins", {}).get("i2c_addresses", {}) or {}).items():
        for addr, device in (table or {}).items():
            norm = _normalize_i2c_addr(addr)
            if norm is None:
                continue
            claims.setdefault(i2c_key(bus, norm), []).append(f"spec/hardware.yaml: {device}")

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

        # Addresses are per bus: string "0x40" (spec/hardware.yaml style) and int 0x40 (YAML
        # tractor style) collide on the same bus; a missing address is the power-on default 0x40;
        # another bus is another address space.
        ina = {"pins": {"i2c_addresses": {3: {"0x40": "INA3221"}}}}
        assert find_conflicts(
            collect_i2c_claims(ina, {"pca9685": {"address": 0x40, "bus": 3}})
        ) == {"bus3:0x40": ["spec/hardware.yaml: INA3221", "config/tractor.yaml pca9685.address"]}
        assert find_conflicts(collect_i2c_claims(ina, {"pca9685": {"bus": 3}}))
        assert not find_conflicts(collect_i2c_claims(ina, {"pca9685": {"address": 0x40, "bus": 1}}))

        # A bus is declared by its i2c-gpio overlay line, whose SDA and SCL are its own rows.
        overlay = "dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23"
        assert parse_i2c_gpio_overlay(overlay) == {"bus": 3, "i2c_gpio_sda": 22, "i2c_gpio_scl": 23}
        for line in ("dtoverlay=i2c-gpio,bus=3", "dtparam=i2c_arm=on", overlay + ",bus=4"):
            assert isinstance(parse_i2c_gpio_overlay(line), str), line
        bus_rows = [
            {"pin": 15, "gpio": 22, "role": "I2C bus 3 SDA (i2c-gpio)"},
            {"pin": 16, "gpio": 23, "role": "I2C bus 3 SCL (i2c-gpio)"},
        ]
        good = {
            "pins": {
                "gpio_used": [
                    {"pin": 29, "gpio": 5, "role": "R"},
                    {"pin": 33, "rxd": 4},
                    *bus_rows,
                ],
                "i2c_buses": {3: {"overlay": overlay}},
                "i2c_addresses": {3: {"0x40": "INA3221"}},
            }
        }

        def _pins(**changes: Any) -> dict[str, Any]:
            return {"pins": {**good["pins"], **changes}}

        # Values that cannot be right are reported before anything is compared.
        ok = {"relays": {"s": {"gpio": None}}, "pca9685": {"address": 0x41, "bus": 3}}
        assert validate(good, ok) == []
        assert validate(_pins(gpio_used=[{"pin": 29, "gpio": 6, "role": "R"}, *bus_rows]), ok)
        assert validate(_pins(gpio_used=[{"pin": 29, "gpio": 5, "role": "R"}, bus_rows[0]]), ok)
        assert validate(_pins(i2c_buses={3: {"overlay": overlay.replace("bus=3", "bus=4")}}), ok)
        assert validate(_pins(i2c_buses={3: {"overlay": "dtparam=i2c_arm=on"}}), ok)
        assert validate(_pins(i2c_addresses={1: {"0x40": "INA3221"}}), ok)  # bus 1 undeclared
        assert validate(_pins(i2c_addresses={3: {"0x40": "INA3221", "0x41": "INA3221"}}), ok)
        assert validate(good, {**ok, "pca9685": {"address": 0x41, "bus": 1}})  # undeclared bus
        assert validate(good, {**ok, "pca9685": {"address": 0x41}})  # no bus: the driver's 1
        assert validate(good, {**ok, "relays": {"s": {"gpio": 1}}})  # HAT ID EEPROM
        assert validate(good, {**ok, "relays": {"s": {"gpio": True}}})
        both = {"a": {"channel": 1}, "b": {"channel": 1}}
        assert validate(good, {**ok, "actuators": both})
        assert validate(good, {**ok, "actuators": {"a": {"channel": 16}}})
        assert validate(good, {**ok, "pca9685": {"address": 0x80, "bus": 3}})
        assert validate({"pins": {}}, ok)  # an empty registry never passes

        # config/hardware.yaml puts each device the backend sets up where the registry has it;
        # a key it leaves out is the driver's default (bus 1).
        tof_rows = {"pins": {"i2c_addresses": {3: {"0x29": "VL53L0X Left"}}, "gpio_used": []}}
        left = {"sensors": {"tof_config": {"bus": 3, "left_address": 0x29}}}
        assert cross_check_hardware_config(tof_rows, left) == []
        left["sensors"]["tof_config"]["left_address"] = 0x2A
        assert cross_check_hardware_config(tof_rows, left)
        assert cross_check_hardware_config(tof_rows, {"sensors": {"tof_config": {}}})
        bme_rows = {"pins": {"i2c_addresses": {3: {"0x76": "BME280"}}}}
        assert cross_check_hardware_config(bme_rows, {"bme280": {"bus": 3}}) == []
        assert cross_check_hardware_config(bme_rows, {})  # no block: the driver's bus 1
        print("self-test OK")
        sys.exit(0)

    sys.exit(main())
