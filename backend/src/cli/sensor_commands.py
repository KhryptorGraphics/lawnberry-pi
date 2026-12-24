"""Sensor checks from a shell.

- ``SIM_MODE=0 python -m backend.src.cli.sensor_commands tof``: commission the VL53L0X pair
- ``python -m backend.src.cli.sensor_commands test``: every sensor as the running backend sees it
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Any

import httpx

from .safety_commands import DEFAULT_URL, TIMEOUT


def _show_health(client: httpx.Client) -> int:
    """Print each sensor's state in the running backend, which holds the buses."""
    response = client.get("/api/v2/sensors/health")
    response.raise_for_status()
    for name, part in response.json()["components"].items():
        print(f"{name:<14} {part['status']}")
    return 0


def _tof_config() -> dict[str, Any]:
    """The ToF block as ``config/hardware.yaml`` has it, through the backend's own loader."""
    from ..core.config_loader import ConfigLoader

    hardware, _ = ConfigLoader().load()
    tof = getattr(hardware, "tof_config", None)
    return tof.model_dump() if tof is not None else {}


async def _tof_check() -> int:
    """Probe the VL53L0X pair the way the backend will; return an exit code (0 ready, 2 not).

    Before the pair is fitted this is a checklist, not a probe: nothing touches the bus, so the
    command is safe to run on a mower that has no sensors yet.
    """
    cfg = _tof_config()
    if not cfg:
        print("No ToF pair declared: config/hardware.yaml has no sensors.tof_config block.")
        return 2
    bus = int(cfg.get("bus") or 1)
    left_addr = int(cfg.get("left_address") or 0x29)
    right_addr = int(cfg.get("right_address") or 0x30)
    fitted = cfg.get("fitted", True) is not False
    print(
        f"bus /dev/i2c-{bus}  left 0x{left_addr:02x}  right 0x{right_addr:02x}  "
        f"fitted={'true' if fitted else 'false'}"
    )
    if not fitted:
        print("Not fitted: nothing is opened on the bus.")
        print("When the pair is wired: uncomment the XSHUT pins, set fitted: true in")
        print("config/hardware.yaml, then run this again. docs/tof-commissioning.md has the steps.")
        return 0

    left_gpio = cfg.get("left_shutdown_gpio")
    right_gpio = cfg.get("right_shutdown_gpio")
    if left_gpio is None or right_gpio is None:
        print(
            "XSHUT pins are not set (left_shutdown_gpio / right_shutdown_gpio): both sensors "
            "answer 0x29 and the pair cannot be told apart."
        )
        return 2

    from ..drivers.sensors.vl53l0x_driver import VL53L0XDriver, ensure_pair_addressing

    addressed = await ensure_pair_addressing(left_gpio, right_gpio, right_addr, bus=bus)
    print(f"XSHUT addressing: {'done' if addressed else 'NOT done (adafruit_vl53l0x missing?)'}")

    failed = 0
    for side, address, gpio in (("left", left_addr, left_gpio), ("right", right_addr, right_gpio)):
        driver = VL53L0XDriver(
            side,
            {
                "bus": bus,
                "address": address,
                "shutdown_gpio": gpio,
                "ranging_mode": cfg.get("ranging_mode"),
            },
        )
        await driver.initialize()
        await driver.start()
        ranges = [await driver.read_distance_mm() for _ in range(3)]
        await driver.stop()
        read = [r for r in ranges if r is not None]
        if read:
            print(f"{side:<5} 0x{address:02x}: {', '.join(f'{r} mm' for r in read)}")
        else:
            failed += 1
            print(
                f"{side:<5} 0x{address:02x}: no reading "
                f"(check VIN/GND/SCL/SDA and XSHUT GPIO{gpio})"
            )
    if failed:
        print(f"{failed} sensor(s) did not answer: the pair is not ready.")
        return 2
    print("Both sensors answer with a range: the pair is ready.")
    return 0


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    """Run one command; ``client`` replaces the connection to ``--base-url`` in tests."""
    parser = argparse.ArgumentParser(description="Sensor checks")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tof", help="commission the VL53L0X pair: addresses, XSHUT, a range each")
    test = commands.add_parser("test", help="every sensor as the running backend sees it")
    test.add_argument("--base-url", default=os.getenv("LAWNBERRY_API_URL", DEFAULT_URL))
    args = parser.parse_args(argv)
    if args.command == "tof":
        return asyncio.run(_tof_check())

    client = client or httpx.Client(base_url=args.base_url, timeout=TIMEOUT, trust_env=False)
    try:
        with client:
            return _show_health(client)
    except httpx.HTTPError as exc:
        print(f"UNKNOWN: no answer from {args.base_url} ({exc})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
