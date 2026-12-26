"""``python -m stereo_sense --config /home/kp/mower/stereo_sense/config.yaml``

Started by ``thor-stereo-sense.service``. A missing calibration, an unusable grid or a model
that is not the expected detector stops it at startup with the reason: a service that silently
posted nothing would look exactly like a GPU machine that is switched off, and the Pi's guard
would fail open without anyone noticing why.

``--try-detector``, for the installer, runs the detector once where it will run, says where that
is and how long a picture takes, and ends.
"""

from __future__ import annotations

import argparse
import logging
import sys

from gpu_host.card import CardError

from .config import ConfigError, ServiceConfig
from .depth import CalibrationError
from .detector import ModelError, trial_run
from .service import StereoSense

DEFAULT_CONFIG = "/home/kp/mower/stereo_sense/config.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stereo depth and obstacle sensing")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--try-detector", action="store_true", help="run the detector once and say where and how"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("stereo_sense")
    try:
        config = ServiceConfig.load(args.config)
    except ConfigError as exc:
        logger.error("Cannot start: %s", exc)
        return 2
    if args.try_detector:
        try:
            print(trial_run(config.semantic))
        except (ModelError, CardError) as exc:
            print(f"The detector cannot run now: {exc}", file=sys.stderr)
            return 1
        return 0
    try:
        sense = StereoSense(config)
    except CalibrationError as exc:
        logger.error("Cannot start: %s", exc)
        return 2
    except ModelError as exc:
        logger.error("Cannot start: %s", exc)
        return 2
    sense.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
