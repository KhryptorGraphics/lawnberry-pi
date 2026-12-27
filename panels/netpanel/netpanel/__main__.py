"""Command line: `python3 -m netpanel serve|passwd`."""

from __future__ import annotations

import argparse
import getpass
import signal
import sys

from .auth import PasswordStore

DEFAULT_STATE_DIR = "/etc/netpanel"


def _passwd(args: argparse.Namespace) -> int:
    if sys.stdin.isatty():
        password = getpass.getpass("New admin password: ")
        if getpass.getpass("Repeat: ") != password:
            print("netpanel: the passwords do not match", file=sys.stderr)
            return 1
    else:
        password = sys.stdin.readline().rstrip("\r\n")
    store = PasswordStore(args.state_dir)
    try:
        store.set(password)
    except ValueError as exc:
        print(f"netpanel: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"netpanel: cannot write {store.path}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    print(f"Admin password saved to {store.path}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    store = PasswordStore(args.state_dir)
    try:
        store.load()
    except FileNotFoundError:
        print(f"netpanel: {store.path} not found; set the admin password first with\n"
              f"  python3 -m netpanel passwd --state-dir {args.state_dir}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"netpanel: cannot use {store.path}: {exc}", file=sys.stderr)
        return 1

    from .server import create_server

    ap_backend, ap_unavailable = None, ""
    try:
        from netpanel import ap as ap_backend
    except Exception as exc:  # network settings must stay reachable without it
        ap_unavailable = f"The access-point backend could not be loaded ({type(exc).__name__}: {exc})."
        print(f"netpanel: warning: {ap_unavailable}", file=sys.stderr)

    rtk_backend, rtk_unavailable = None, ""
    if not args.network_only:
        try:
            from netpanel.rtkbase import RtkBase
            rtk_backend = RtkBase()
        except Exception as exc:  # the rest of the panel must stay reachable without it
            rtk_unavailable = f"The base-station backend could not be loaded ({type(exc).__name__}: {exc})."
            print(f"netpanel: warning: {rtk_unavailable}", file=sys.stderr)

    try:
        server = create_server(args.host, args.port, state_dir=args.state_dir,
                               ap_backend=ap_backend, ap_unavailable=ap_unavailable,
                               rtk_backend=rtk_backend, rtk_unavailable=rtk_unavailable,
                               network_only=args.network_only)
    except OSError as exc:
        print(f"netpanel: cannot listen on {args.host}:{args.port}: {exc.strerror or exc}", file=sys.stderr)
        return 1

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    print(f"netpanel: listening on {args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="netpanel", description="LAN network admin panel")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the web server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=1337)
    serve.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    serve.add_argument("--network-only", action="store_true",
                       help="this board has no RTK base: leave its tab, card and service out")
    serve.set_defaults(run=_serve)

    passwd = commands.add_parser("passwd", help="set the admin password (read from stdin)")
    passwd.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    passwd.set_defaults(run=_passwd)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
