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

Exit codes: 0 = no new conflicts, 1 = conflict(s) found or a file failed to parse.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
HARDWARE_YAML = ROOT / "spec" / "hardware.yaml"
TRACTOR_YAML = ROOT / "config" / "tractor.yaml"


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
    """Map normalized I2C address -> list of "source: role" claims on it."""
    claims: dict[str, list[str]] = {}

    for addr, device in (hardware.get("pins", {}).get("i2c_addresses", {}) or {}).items():
        norm = _normalize_i2c_addr(addr)
        if norm is None:
            continue
        claims.setdefault(norm, []).append(f"spec/hardware.yaml: {device}")

    pca9685_addr = (tractor.get("pca9685", {}) or {}).get("address")
    norm = _normalize_i2c_addr(pca9685_addr)
    if norm is not None:
        claims.setdefault(norm, []).append("config/tractor.yaml pca9685.address")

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


def main() -> int:
    hardware = _load_yaml(HARDWARE_YAML)
    tractor = _load_yaml(TRACTOR_YAML)

    gpio_conflicts = find_conflicts(collect_gpio_claims(hardware, tractor))
    all_pin_conflicts = find_conflicts(collect_header_pin_claims(hardware))
    known, pin_conflicts, bad_entries = split_known_pin_conflicts(hardware, all_pin_conflicts)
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
            "0x40": ["spec/hardware.yaml: INA3221", "config/tractor.yaml pca9685.address"]
        }
        print("self-test OK")
        sys.exit(0)

    sys.exit(main())
