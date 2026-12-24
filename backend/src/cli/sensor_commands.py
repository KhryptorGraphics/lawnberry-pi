from __future__ import annotations

import asyncio
import os
from typing import Any

try:
    import typer  # type: ignore

    _HAS_TYPER = True
except Exception:  # keep CLI optional in tests
    typer = None  # type: ignore
    _HAS_TYPER = False


async def _collect_snapshot() -> dict[str, Any]:
    # For now, pull from debug overrides and health endpoint patterns
    # In future, integrate with SensorManager.
    from ..core.globals import _debug_overrides

    snapshot = {
        "tof_left": {
            "value": _debug_overrides.get("tof_left_distance_m"),
            "unit": "m",
            "status": "ok",
        },
        "tof_right": {
            "value": _debug_overrides.get("tof_right_distance_m"),
            "unit": "m",
            "status": "ok",
        },
        "imu_roll": {
            "value": _debug_overrides.get("imu_roll_deg"),
            "unit": "deg",
            "status": "ok",
        },
        "imu_pitch": {
            "value": _debug_overrides.get("imu_pitch_deg"),
            "unit": "deg",
            "status": "ok",
        },
    }
    return snapshot


def _format_table(snapshot: dict[str, Any]) -> str:
    lines = ["SENSOR            VALUE     UNIT   STATUS"]
    for name, entry in snapshot.items():
        val = entry.get("value")
        unit = entry.get("unit", "")
        status = entry.get("status", "unknown")
        lines.append(f"{name:<16} {str(val):<8} {unit:<5} {status}")
    return "\n".join(lines)


async def sensors_live_loop(interval_s: float = 1.0) -> None:
    try:
        while True:
            snap = await _collect_snapshot()
            table = _format_table(snap)
            os.system("clear")
            print(table)
            await asyncio.sleep(interval_s)
    except KeyboardInterrupt:
        return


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


if _HAS_TYPER:
    sensor_app = typer.Typer()

    @sensor_app.command()
    def tof() -> None:
        """Commission the VL53L0X pair: addresses, XSHUT sequence, a range from each."""
        raise typer.Exit(asyncio.run(_tof_check()))

    @sensor_app.command()
    def test(live: bool = True):
        """Run sensor diagnostics live table (1 Hz)."""
        if live:
            asyncio.run(sensors_live_loop())
        else:
            snap = asyncio.run(_collect_snapshot())
            print(_format_table(snap))


if __name__ == "__main__":  # python -m backend.src.cli.sensor_commands tof
    if _HAS_TYPER:
        sensor_app()
    else:
        raise SystemExit(asyncio.run(_tof_check()))
