"""Ask, stop or release the mower from a shell, through the running backend.

- ``python -m backend.src.cli.safety_commands status``
- ``python -m backend.src.cli.safety_commands stop``
- ``python -m backend.src.cli.safety_commands clear-estop --force``

The E-stop latch and the outputs belong to the backend's own process. A command that loaded the
app itself would stop, report and clear a second one that drives nothing, so without the running
backend's answer nothing here reports success. Exit status: 0 done, 1 not done, 2 wrong usage.
"""

from __future__ import annotations

import argparse
import os
import sys

import httpx

DEFAULT_URL = "http://127.0.0.1:8081"  # systemd/lawnberry-backend.service
TIMEOUT = httpx.Timeout(10.0, connect=3.0)
BY_HAND = (
    "To stop without the backend, on the Pi in its checkout: "
    ".venv/bin/python -m backend.src.cli.safe_outputs"
)


def _refused(what: str, response: httpx.Response) -> int:
    detail = response.text.strip()[:500]
    print(f"{what}: the backend answered {response.status_code} {detail}", file=sys.stderr)
    return 1


def show_status(client: httpx.Client) -> int:
    response = client.get("/api/v2/status")
    if response.status_code != 200:
        return _refused("UNKNOWN", response)
    safety = response.json()["safety_status"]
    print("E-stop:", "LATCHED" if safety["emergency_stop_active"] else "not latched")
    print("Active interlocks:", ", ".join(safety["safety_interlocks"]) or "none")
    unread = [name for name in ("tilt", "obstacle") if safety[f"{name}_detected"] is None]
    if unread:
        print("Not measured:", ", ".join(unread))
    return 0


def stop(client: httpx.Client) -> int:
    response = client.post("/api/v2/control/emergency-stop")
    if response.status_code != 200:
        code = _refused("STOP NOT CONFIRMED", response)
        print(BY_HAND, file=sys.stderr)
        return code
    print("Stopped, and the E-stop is latched. To release it: clear-estop --force")
    return 0


def clear_estop(client: httpx.Client) -> int:
    response = client.post("/api/v2/control/emergency_clear", json={"confirmation": True})
    if response.status_code != 200:
        return _refused("NOT CLEARED", response)
    print("E-stop cleared.")
    if held := response.json().get("blade_hold"):
        print("The blade stays held:", held)
    return 0


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    """Run one command; ``client`` replaces the connection to ``--base-url`` in tests."""
    url = argparse.ArgumentParser(add_help=False)
    url.add_argument("--base-url", default=os.getenv("LAWNBERRY_API_URL", DEFAULT_URL))
    parser = argparse.ArgumentParser(description="Safety commands for the running backend")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", parents=[url], help="the E-stop latch and the interlocks")
    commands.add_parser("stop", parents=[url], help="emergency stop")
    clear = commands.add_parser("clear-estop", parents=[url], help="release the E-stop latch")
    clear.add_argument("--force", action="store_true", required=True, help="the area is safe")
    args = parser.parse_args(argv)

    run, failed = {
        "status": (show_status, "UNKNOWN"),
        "stop": (stop, "NOT STOPPED"),
        "clear-estop": (clear_estop, "NOT CLEARED"),
    }[args.command]
    # A proxy from the environment must not stand between a stop and the backend.
    client = client or httpx.Client(base_url=args.base_url, timeout=TIMEOUT, trust_env=False)
    try:
        with client:
            return run(client)
    except httpx.HTTPError as exc:
        print(f"{failed}: no answer from {args.base_url} ({exc})", file=sys.stderr)
        if run is stop:
            print(BY_HAND, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
