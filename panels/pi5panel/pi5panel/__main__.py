"""Command line: `python3 -m pi5panel serve|passwd`."""

from __future__ import annotations

import argparse
import getpass
import os
import signal
import sys

from .auth import PasswordStore, SetupCode
from .sitefile import access_point, read_site

DEFAULT_STATE_DIR = "/etc/pi5panel"


def _passwd(args: argparse.Namespace) -> int:
    if sys.stdin.isatty():
        password = getpass.getpass("New admin password: ")
        if getpass.getpass("Repeat: ") != password:
            print("pi5panel: the passwords do not match", file=sys.stderr)
            return 1
    else:
        password = sys.stdin.readline().rstrip("\r\n")
    store = PasswordStore(args.state_dir)
    try:
        store.set(password)
    except ValueError as exc:
        print(f"pi5panel: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"pi5panel: cannot write {store.path}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    SetupCode(args.state_dir).discard()
    print(f"Admin password saved to {store.path}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    store = PasswordStore(args.state_dir)
    if store.exists():
        try:
            store.load()
        except (OSError, ValueError) as exc:
            print(f"pi5panel: cannot use {store.path}: {exc}", file=sys.stderr)
            return 1
    else:
        setup = SetupCode(args.state_dir)
        try:
            setup.ensure()
        except OSError as exc:
            print(f"pi5panel: cannot write {setup.path}: {exc.strerror or exc}", file=sys.stderr)
            return 1
        print(
            "pi5panel: no admin password yet. Open the panel and enter the setup code from "
            f"{setup.path} (root only), or set it with `python3 -m pi5panel passwd`.",
            file=sys.stderr,
        )

    from .backend import Backend
    from .halow import Halow
    from .link import AltaLink
    from .network import Network
    from .rtk import Rtk, own_base_name
    from .runner import run_command
    from .server import create_server, expected_ap_from
    from .services import Services

    os.makedirs(args.client_dir, mode=0o700, exist_ok=True)
    backend = Backend(args.backend_url)
    services = Services(run_command)
    components = {
        "backend": backend,
        "services": services,
        "network": Network(run_command, client_dir=args.client_dir),
        "halow": Halow(
            run_command,
            services,
            state_dir=args.state_dir,
            morse_cli=args.morse_cli,
            client_dir=args.client_dir,
            expected_from_backend=expected_ap_from(backend),
            access_point=args.access_point,
        ),
        "link": AltaLink(run_command, backend, peer=args.alta_address),
        "rtk": Rtk(
            run_command,
            services,
            state_dir=args.state_dir,
            env_file=args.rtk_env,
            bridge=(args.nmea_host, args.nmea_port),
            own_base=(args.base_address, args.base_port),
            own_base_name=own_base_name(args.base_board),
        ),
    }
    try:
        server = create_server(args.host, args.port, state_dir=args.state_dir, **components)
    except OSError as exc:
        print(
            f"pi5panel: cannot listen on {args.host}:{args.port}: {exc.strerror or exc}",
            file=sys.stderr,
        )
        return 1

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    print(f"pi5panel: listening on {args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    from .rtk import ALTA_ACCESS_POINT

    # This property's access points; without a site file property A's base, and no AP name.
    site = read_site()
    base_board, base_address = access_point(site, "ALTA_ACCESS_POINT", ALTA_ACCESS_POINT)
    pi_access_point, _ = access_point(site, "PI_ACCESS_POINT", ("", ""))

    parser = argparse.ArgumentParser(prog="pi5panel", description="Raspberry Pi 5 admin panel")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the web server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=1337)
    serve.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    serve.add_argument("--backend-url", default="http://127.0.0.1:8081")
    serve.add_argument("--client-dir", default="/run/pi5panel", help="wpa_cli reply sockets")
    serve.add_argument("--morse-cli", default="/home/kp/halow/morse_cli/morse_cli")
    serve.add_argument("--alta-address", default="10.73.56.2")
    serve.add_argument("--rtk-env", default="/etc/default/rtk-ntrip")
    serve.add_argument("--nmea-host", default="127.0.0.1")
    serve.add_argument("--nmea-port", type=int, default=5015)
    serve.add_argument("--base-address", default=base_address, help="own RTK base station")
    serve.add_argument("--base-port", type=int, default=5017)
    serve.set_defaults(run=_serve, base_board=base_board, access_point=pi_access_point or None)

    passwd = commands.add_parser("passwd", help="set the admin password (read from stdin)")
    passwd.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    passwd.set_defaults(run=_passwd)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
