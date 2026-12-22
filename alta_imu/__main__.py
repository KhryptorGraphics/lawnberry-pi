"""`python3 -m alta_imu --config /etc/lawnberry/imu.json`: sample, stream, answer the panel.

The chip has exactly one owner. Before this service, that owner was the panel
itself; now the panel asks this process over a socket, and the 50 Hz stream to
the Pi leaves from here too.

Config keys (`/etc/lawnberry/imu.json`):

| Key | Default | Meaning |
|---|---|---|
| `bus` | `/dev/i2c-1` | the header I2C bus the HAT is on |
| `settings` | `<state_dir>/imu.json` | the sampler's own settings and calibration |
| `state_dir` | `/var/lib/lawnberry-imu` | where settings and calibration are written |
| `local` | `10.73.56.2` | this board's Ethernet address, the stream's source |
| `peer` | `10.73.56.1` | the Pi's Ethernet address |
| `port` | `47801` | the Pi's IMU port |
| `socket` | `/run/lawnberry-imu/api.sock` | where the panel connects |
| `key_env` | `LAWNBERRY_CONTROLLER_LINK_KEY` | environment variable holding the 64 hex characters |

A missing key means no stream, and `/status` says so; sampling and the panel keep
working. An unreadable config is a startup error, not a silent default.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

from . import api, stream
from .errors import ImuError
from .sampler import SenseHat

DEFAULT_CONFIG = "/etc/lawnberry/imu.json"
DEFAULT_STATE_DIR = "/var/lib/lawnberry-imu"


def load_config(path: str) -> dict:
    try:
        with open(path) as handle:
            config = json.load(handle)
    except FileNotFoundError:
        raise ImuError(f"{path} not found") from None
    except (OSError, ValueError) as exc:
        raise ImuError(f"cannot read {path}: {exc}") from None
    if not isinstance(config, dict):
        raise ImuError(f"{path} must hold a JSON object")
    return config


def link_key(env_name: str) -> bytes | None:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    try:
        key = bytes.fromhex(raw)
    except ValueError:
        raise ImuError(f"{env_name} is not hexadecimal") from None
    if len(key) != 32:
        raise ImuError(f"{env_name} must be 64 hex characters (32 bytes)")
    return key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="alta_imu", description="Alta IMU sampler, stream and API"
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    parser.add_argument("--bus")
    parser.add_argument("--peer")
    parser.add_argument("--port", type=int)
    parser.add_argument("--socket")
    parser.add_argument("--no-stream", action="store_true", help="sample without sending to the Pi")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        os.makedirs(args.state_dir, mode=0o750, exist_ok=True)
        settings_path = config.get("settings") or os.path.join(args.state_dir, "imu.json")
        bus = args.bus or config.get("bus", "/dev/i2c-1")
        from .sampler import I2cBus

        sampler = SenseHat(
            open_bus=lambda: I2cBus(bus), settings_path=settings_path, wall=time.time
        )
    except ImuError as exc:
        print(f"lawnberry-imu: {exc}", file=sys.stderr)
        return 1

    sender = None
    key = (
        None if args.no_stream else link_key(config.get("key_env", "LAWNBERRY_CONTROLLER_LINK_KEY"))
    )
    if key is None:
        print("lawnberry-imu: no link key; sampling without the stream", file=sys.stderr)
    else:
        sender = stream.Sender(
            sampler,
            local=config.get("local", "10.73.56.2"),
            peer=args.peer or config.get("peer", "10.73.56.1"),
            port=args.port or int(config.get("port", 47801)),
            key=key,
        )

    sampler.start()
    if sender is not None:
        sender.start()
    path = args.socket or config.get("socket", api.SOCKET_PATH)

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        api.run(sampler, sender, path)
    finally:
        if sender is not None:
            sender.stop()
        sampler.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
