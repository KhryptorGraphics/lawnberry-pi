"""``python3 -m stereo_relay --config /etc/lawnberry/stereo-relay.json``

Started by ``stereo-relay.service`` on the Alta. It refuses to run without the link key: a relay
that cannot sign a result would only ever produce 503s at the Pi, and silently passing unsigned
bytes through is exactly what the link key exists to prevent.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import DEFAULT_CONFIG_PATH, ConfigError, RelayConfig
from .forward import LinkKeyError, load_key
from .proxy import RelayHTTPServer

logger = logging.getLogger("stereo_relay")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stereo relay: Pi 5 MJPEG -> Thor; results back")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="the JSON config")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = RelayConfig.load(args.config)
    except ConfigError as exc:
        logger.error("The relay cannot start: %s", exc)
        return 2
    try:
        key = load_key(config.key_file)
    except LinkKeyError as exc:
        logger.error("The relay cannot start: %s", exc)
        return 2
    try:
        server = RelayHTTPServer(config, key)
    except OSError as exc:
        logger.error(
            "The relay cannot listen on %s:%d: %s",
            config.listen_host,
            config.listen_port,
            exc,
        )
        return 2
    logger.info(
        "Stereo relay listening on %s:%d: %s (fallback quality %d, %.2f Mbit/s budget); "
        "results to %s from %s",
        config.listen_host,
        config.listen_port,
        config.upstream_url,
        config.fallback_quality,
        config.max_bitrate_mbps,
        config.pi_result_url,
        config.source_address,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stereo relay: stopping on KeyboardInterrupt")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
