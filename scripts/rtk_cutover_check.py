#!/usr/bin/env python3
"""The rover's cutover rule for the project's own RTK base (plan WP7.7, owner ruling R30).

Reads the rover's NMEA from the receiver bridge (rtk-gps-bridge, TCP 5015 on the Pi 5) and passes
once GGA reports RTK fixed (quality 4) with a correction age under 5 s for 300 consecutive epochs
within 20 minutes. It prints counts, qualities and ages only, never a position.

An epoch is one GGA time of the receiver. It counts once however many talkers repeat it, a bad
checksum is ignored, and the run breaks on a float or single solution, on a correction age that
is missing or 5 s or more, and on a silence of more than 2.5 s in the receiver's own time.

Exit status: 0 the rule is met, 1 it was not met within the window, 2 the NMEA stream could not
be read (the rule is undecided).
"""

from __future__ import annotations

import argparse
import socket
import sys
import time

DAY_S = 86400.0
GAP_S = 2.5  # a silence longer than this in the receiver's own time breaks the run
MAX_LINE_BYTES = 8192  # NMEA lines are under 100 bytes; more than this without a newline is noise


def checksum_ok(sentence: str) -> bool:
    """True for ``$...*HH`` whose two hex digits are the XOR of the characters between."""
    if not sentence.startswith("$") or "*" not in sentence:
        return False
    body, _, given = sentence[1:].partition("*")
    if len(given) != 2:
        return False
    try:
        expected = int(given, 16)
    except ValueError:
        return False
    actual = 0
    for char in body:
        actual ^= ord(char)
    return actual == expected


def seconds_of_day(utc: str) -> float | None:
    """``hhmmss.ss`` as seconds since midnight, or None when it is not a time."""
    try:
        hours, minutes, seconds = int(utc[0:2]), int(utc[2:4]), float(utc[4:])
    except ValueError:
        return None
    if not (0 <= hours < 24 and 0 <= minutes < 60 and 0 <= seconds < 61):
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds


class Run:
    """The consecutive epochs that meet the rule, fed one NMEA line at a time."""

    def __init__(self, quality: int = 4, max_age_s: float = 5.0) -> None:
        self.quality = quality
        self.max_age_s = max_age_s
        self.epochs = 0
        self.streak = 0
        self.longest = 0
        self.last_quality: int | None = None
        self.last_age_s: float | None = None
        self._last_time: float | None = None

    def feed(self, line: str) -> None:
        line = line.strip()
        if not checksum_ok(line):
            return
        fields = line[1 : line.index("*")].split(",")
        if len(fields) < 14 or fields[0][-3:] != "GGA":
            return
        time_of_day = seconds_of_day(fields[1])
        if time_of_day is None:
            return
        gap = None if self._last_time is None else (time_of_day - self._last_time) % DAY_S
        if gap is not None and (gap == 0 or gap > DAY_S / 2):
            return  # another talker's sentence for the epoch already counted (or an old one)
        self._last_time = time_of_day
        self.epochs += 1
        try:
            quality = int(fields[6])
        except ValueError:
            quality = 0
        try:
            age_s: float | None = float(fields[13]) if fields[13] else None
        except ValueError:
            age_s = None
        self.last_quality, self.last_age_s = quality, age_s
        met = quality == self.quality and age_s is not None and age_s < self.max_age_s
        if not met:
            self.streak = 0
        elif gap is None or gap <= GAP_S:
            self.streak += 1
        else:
            self.streak = 1  # a silence broke the run; this epoch starts a new one
        self.longest = max(self.longest, self.streak)

    def summary(self) -> str:
        age = "none" if self.last_age_s is None else f"{self.last_age_s:.1f} s"
        return (
            f"epochs {self.epochs}, run {self.streak}, longest {self.longest}, "
            f"last quality {self.last_quality} age {age}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1", help="NMEA bridge (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5015, help="NMEA bridge port (default 5015)")
    parser.add_argument("--epochs", type=int, default=300, help="consecutive epochs (default 300)")
    parser.add_argument(
        "--window-s", type=float, default=1200.0, help="time allowed (default 1200)"
    )
    parser.add_argument("--max-age-s", type=float, default=5.0, help="correction age limit (5)")
    parser.add_argument(
        "--quality", type=int, default=4, help="GGA quality required (4, RTK fixed)"
    )
    parser.add_argument("--report-s", type=float, default=30.0, help="progress interval (30)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        link = socket.create_connection((args.host, args.port), timeout=5)
    except OSError as exc:
        print(f"cannot read NMEA from {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 2
    run = Run(args.quality, args.max_age_s)
    started = time.monotonic()
    next_report = started + args.report_s
    buffer = b""
    with link:
        link.settimeout(1.0)
        while time.monotonic() - started < args.window_s:
            try:
                chunk = link.recv(4096)
            except TimeoutError:
                chunk = None
            except OSError as exc:
                print(f"NMEA stream failed: {exc}", file=sys.stderr)
                return 2
            if chunk == b"":
                print("NMEA stream closed by the bridge", file=sys.stderr)
                return 2
            if chunk:
                *lines, buffer = (buffer + chunk).split(b"\n")
                buffer = buffer[-MAX_LINE_BYTES:]
                for raw in lines:
                    run.feed(raw.decode("ascii", "replace"))
                    if run.streak >= args.epochs:
                        elapsed = time.monotonic() - started
                        print(
                            f"PASS: {run.streak} consecutive epochs in {elapsed:.0f} s; "
                            f"{run.summary()}"
                        )
                        return 0
            if time.monotonic() >= next_report:
                print(f"{time.monotonic() - started:5.0f} s: {run.summary()}", flush=True)
                next_report += args.report_s
    print(
        f"FAIL: {args.epochs} consecutive epochs of quality {args.quality} with a correction age "
        f"under {args.max_age_s:g} s not reached in {args.window_s:.0f} s; {run.summary()}"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
