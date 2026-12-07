"""The single place where pi5panel starts external programs."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from typing import NamedTuple


class CommandResult(NamedTuple):
    returncode: int
    stdout: str
    stderr: str


# Command messages and number formats must not depend on the service locale.
_ENV = {**os.environ, "LC_ALL": "C"}


def run_command(
    argv: Sequence[str], input: str | None = None, timeout: float = 30.0
) -> CommandResult:
    """Run argv without a shell. `input` is fed to stdin, which is how secrets
    travel; they never go into argv, where any local user could read them."""
    try:
        proc = subprocess.run(
            list(argv),
            input=input,
            stdin=subprocess.DEVNULL if input is None else None,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=_ENV,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(124, "", f"{argv[0]} timed out after {timeout:g} s")
    except OSError as exc:
        return CommandResult(127, "", f"{argv[0]}: {exc.strerror or exc}")
    return CommandResult(proc.returncode, proc.stdout, proc.stderr)


def failure_text(result: CommandResult, what: str) -> str:
    """The last line a failed command printed, or a sentence naming it."""
    lines = (result.stderr.strip() or result.stdout.strip()).splitlines()
    return lines[-1] if lines else f"{what} failed (exit {result.returncode})."
