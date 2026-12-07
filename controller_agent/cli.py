"""Command line of the backup-controller agent.

    python3 -m controller_agent --config FILE            run the daemon
    python3 -m controller_agent --config FILE --check    validate config and key, then exit
    python3 -m controller_agent --config FILE --status   print the running agent's status
    python3 -m controller_agent --config FILE --rearm    ask the running agent to clear a latch

Exit codes: 0 success, 1 the request failed or was refused, 2 the configuration
or the key is unusable (systemd does not restart on 2).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import sys
import threading
import time
from typing import Any

from .agent import (
    REARM_REQUEST_FILE,
    REARM_RESULT_FILE,
    STATUS_FILE,
    Agent,
    write_json_atomic,
)
from .config import DEFAULT_CONFIG, AgentConfig, ConfigError, load_config, load_key

STATUS_STALE_S = 5.0  # the running agent rewrites its status every second
REARM_ANSWER_TIMEOUT_S = 5.0


def _read_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _status(cfg: AgentConfig) -> int:
    path = os.path.join(cfg.status_dir, STATUS_FILE)
    data = _read_json(path)
    if data is None:
        print(f"No status at {path}: the agent is not running or has never run.", file=sys.stderr)
        return 1
    # ponytail: staleness uses the wall clock, so a clock step right after boot can
    # show a live agent as stale for a second; the agent itself never uses it.
    age = time.time() - float(data.get("written_unix") or 0)
    data["status_age_s"] = round(age, 1)
    data["stale"] = not data.get("running") or abs(age) > STATUS_STALE_S
    print(json.dumps(data, indent=2))
    if data["stale"]:
        print("The agent is not running (this status is stale).", file=sys.stderr)
        return 1
    return 0


def _rearm(cfg: AgentConfig) -> int:
    nonce = secrets.token_hex(8)
    try:
        write_json_atomic(
            os.path.join(cfg.status_dir, REARM_REQUEST_FILE),
            {"nonce": nonce, "operator_confirmed": True},
        )
    except OSError as exc:
        print(
            f"Cannot leave a re-arm request in {cfg.status_dir}: {exc.strerror or exc}. "
            "Run this as the agent's user or as root, with the agent running.",
            file=sys.stderr,
        )
        return 1
    deadline = time.monotonic() + REARM_ANSWER_TIMEOUT_S
    result_path = os.path.join(cfg.status_dir, REARM_RESULT_FILE)
    while time.monotonic() < deadline:
        result = _read_json(result_path)
        if result and result.get("nonce") == nonce:
            print(f"{result.get('outcome')}: {result.get('message')}")
            return 0 if result.get("outcome") in ("rearmed", "not_latched") else 1
        time.sleep(0.05)
    try:
        os.unlink(os.path.join(cfg.status_dir, REARM_REQUEST_FILE))
    except OSError:
        pass
    print("No answer from the agent: it is not running. Nothing was re-armed.", file=sys.stderr)
    return 1


def _run(cfg: AgentConfig, key: bytes) -> int:
    # Both directories exist before the agent starts: it reads the latch while it is built.
    for name, path in (("status_dir", cfg.status_dir), ("state_dir", cfg.state_dir)):
        try:
            os.makedirs(path, exist_ok=True)
            if not os.access(path, os.W_OK):
                raise PermissionError(13, "not writable")
        except OSError as exc:
            print(f"Cannot use {name} {path}: {exc.strerror or exc}", file=sys.stderr)
            return 2
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    Agent(cfg, key).run(stop)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m controller_agent",
        description="LawnBerry backup-controller heartbeat agent (observe-only).",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help=f"JSON file ({DEFAULT_CONFIG})")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate config and key, then exit")
    mode.add_argument("--status", action="store_true", help="print the running agent's status")
    mode.add_argument(
        "--rearm",
        action="store_true",
        help="deliberate human re-arm of a latched fault (refused while the peer is lost)",
    )
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.status:
            return _status(cfg)
        if args.rearm:
            return _rearm(cfg)
        key = load_key()
    except ConfigError as exc:
        print(f"controller_agent: {exc}", file=sys.stderr)
        return 2
    if args.check:
        print(
            f"OK: backup at {cfg.local_address}:{cfg.port}, peer {cfg.peer_address}, "
            f"{cfg.transport}, every {cfg.period_ms} ms, key present ({len(key)} bytes)."
        )
        return 0
    return _run(cfg, key)
