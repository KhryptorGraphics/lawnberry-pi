"""``python -m dataset_receiver --config /home/kp/mower/dataset_receiver/config.yaml``.

Runs until killed (the systemd unit restarts it). A signal stops the server cleanly so a
half-written part is the only thing an interrupted run can leave behind - finalize writes the
session with an atomic replace, so a ``.msgpack`` in the destination is always complete.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, ConfigError, ReceiverConfig
from .server import build_server

logger = logging.getLogger("dataset_receiver")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dataset_receiver",
        description="Receive the Pi's recorded sessions over this machine's LAN address.",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"the YAML file (default {DEFAULT_CONFIG_PATH}; absent means the defaults)",
    )
    parser.add_argument(
        "--dest-dir", default=None, help="override the destination directory from the file"
    )
    parser.add_argument("--port", type=int, default=None, help="override the listening port")
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING (default INFO)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = ReceiverConfig.load(Path(args.config))
    except ConfigError as exc:
        print(f"REFUSING: {exc}", file=sys.stderr)
        return 2
    if args.dest_dir:
        config = ReceiverConfig(
            listen_host=config.listen_host,
            listen_port=config.listen_port,
            dest_dir=args.dest_dir,
            max_bytes=config.max_bytes,
            api_key=config.api_key,
        )
    if args.port is not None:
        config = ReceiverConfig(
            listen_host=config.listen_host,
            listen_port=args.port,
            dest_dir=config.dest_dir,
            max_bytes=config.max_bytes,
            api_key=config.api_key,
        )
    config.destination.mkdir(parents=True, exist_ok=True)

    server = build_server(config)

    def stop(_signum: int, _frame: object) -> None:
        # shutdown() waits for serve_forever() to return, so calling it here - on the thread
        # that is running serve_forever - would deadlock.
        logger.info("Stopping")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
