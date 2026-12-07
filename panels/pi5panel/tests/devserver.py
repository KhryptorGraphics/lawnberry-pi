#!/usr/bin/env python3
"""Development launcher: the real panel on fakes, safe to run anywhere (nothing touches the
machine). The browser tests and anyone looking at the UI use it.

    python3 tests/devserver.py [--port N] [--password PW]

Signed-in state needs the password (default below, development only). The fake backend
answers like the Pi's captured JSON; `--dark-camera` makes the camera frame black, and
`--no-detectors` makes the detectors route a 404.
"""

import argparse
import os
import signal
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from harness import Fakes, start_server  # noqa: E402

from pi5panel.auth import PasswordStore  # noqa: E402

DEFAULT_PASSWORD = "-".join(("dev", "panel", "pass", "1"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=4173)
    parser.add_argument("--password", default=DEFAULT_PASSWORD)
    parser.add_argument("--no-password", action="store_true", help="leave first-run setup open")
    parser.add_argument("--no-detectors", action="store_true")
    parser.add_argument("--dark-camera", action="store_true")
    args = parser.parse_args(argv)
    base = tempfile.mkdtemp(prefix="pi5panel-dev-")
    fakes = Fakes(base)
    if args.no_detectors:
        fakes.backend.statuses["/api/v2/ai/detectors"] = 404
    if args.dark_camera:
        fakes.backend.dark = True
    if not args.no_password:
        PasswordStore(fakes.state_dir).set(args.password)
    server, url = start_server(fakes, args.port)
    print(f"pi5panel devserver on {url}", flush=True)
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(SystemExit(0)))
    try:
        threading_event = __import__("threading").Event()
        threading_event.wait()
    except (KeyboardInterrupt, SystemExit):
        pass
    server.shutdown()
    fakes.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
