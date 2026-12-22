"""Command line: `python3 -m altapanel serve|passwd`."""

from __future__ import annotations

import argparse
import getpass
import signal
import sys

from .auth import PasswordStore

DEFAULT_STATE_DIR = "/etc/altapanel"


def _passwd(args: argparse.Namespace) -> int:
    if sys.stdin.isatty():
        password = getpass.getpass("New admin password: ")
        if getpass.getpass("Repeat: ") != password:
            print("altapanel: the passwords do not match", file=sys.stderr)
            return 1
    else:
        password = sys.stdin.readline().rstrip("\r\n")
    store = PasswordStore(args.state_dir)
    try:
        store.set(password)
    except ValueError as exc:
        print(f"altapanel: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"altapanel: cannot write {store.path}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    print(f"Admin password saved to {store.path}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    store = PasswordStore(args.state_dir)
    try:
        store.load()
    except FileNotFoundError:
        print(f"altapanel: {store.path} not found; set the admin password first with\n"
              f"  python3 -m altapanel passwd --state-dir {args.state_dir}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"altapanel: cannot use {store.path}: {exc}", file=sys.stderr)
        return 1

    from .imu_client import ImuClient
    from .server import create_server

    # The chip belongs to lawnberry-imu; the panel reads it over its socket. A missing socket
    # is not a startup error: the IMU tab says the sampler is not running.
    imu = ImuClient(args.imu_socket)
    try:
        server = create_server(args.host, args.port, state_dir=args.state_dir, sensehat=imu)
    except OSError as exc:
        print(f"altapanel: cannot listen on {args.host}:{args.port}: {exc.strerror or exc}", file=sys.stderr)
        return 1

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    print(f"altapanel: listening on {args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="altapanel", description="Alta admin panel")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the web server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=1337)
    serve.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    serve.add_argument(
        "--imu-socket",
        default="/run/lawnberry-imu/api.sock",
        help="the lawnberry-imu service's Unix socket",
    )
    serve.set_defaults(run=_serve)

    passwd = commands.add_parser("passwd", help="set the admin password (read from stdin)")
    passwd.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    passwd.set_defaults(run=_passwd)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
