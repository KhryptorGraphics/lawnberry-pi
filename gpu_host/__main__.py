"""``python3 -m gpu_host``: see the package's docstring."""

from __future__ import annotations

import argparse
import os
import sys

from .card import CardError, lease, read_card
from .install import SETS, InstallError, install
from .parts import PARTS, part
from .tracks import TRACKS, NoTrack, Track, by_processor, data_dir, detect

#: Exit status when this machine or its card cannot do what was asked.
REFUSED = 3
#: And, as in a shell, when the command is not there.
NOT_STARTED = 127


def overview(track: Track) -> str:
    card = read_card()
    lines = [
        f"{track.title} (track {track.name}), driver {card.driver}",
        f"card: {card.free_mib} MiB free; on it: {card.who()}",
        f"environments: {track.envs_dir()}",
        f"data: {track.data_dir()}",
        "",
    ]
    for item in PARTS:
        how = item.on(track.name)
        room = {None: "not here", 0: "processor"}.get(how.needs_mib, f"{how.needs_mib} MiB")
        lines.append(f"{item.name:20} {room:>10}  {item.what}")
        if how.note:
            lines.append(f"{'':32}  {how.note}")
    return "\n".join(lines)


def run(track: Track, name: str, wait_min: float, command: list[str]) -> int:
    how = part(name).on(track.name)
    if how.needs_mib is None:
        print(f"REFUSED: {name} does not run on the {track.title}. {how.note}", file=sys.stderr)
        return REFUSED

    def say(text: str) -> None:
        print(f"[gpu_host] {text}", file=sys.stderr, flush=True)

    def start(**env: str) -> int:
        """Become the command. So a signal reaches it, and the lease, an open connection that it
        inherits, ends when it does and not before."""
        try:
            os.execvpe(command[0], command, os.environ | env)
        except OSError as exc:
            say(f"cannot start {command[0]}: {exc.strerror}")
            return NOT_STARTED

    if how.needs_mib == 0:
        return start(CUDA_VISIBLE_DEVICES="")  # nobody asked for the card, so it has none
    with lease(how.needs_mib, track.switcher(), wait_s=wait_min * 60.0, say=say) as card:
        say(f"{name}: {card.free_mib} MiB free, {how.needs_mib} asked for")
        return start(LB_GPU_PART=name)  # so the command can tell that the card was asked for


def _track(args: argparse.Namespace) -> Track:
    """This machine's. Its card is only looked at for what needs it."""
    if args.track:
        return TRACKS[args.track]
    here = by_processor()
    if here and args.what == "env":
        return here
    if here and args.what == "run" and not part(args.part).on(here.name).needs_mib:
        return here
    return detect()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # Cut off here: argparse would take the options in front of "--" for the command's own.
    cut = argv.index("--") if "--" in argv else len(argv)
    argv, given = argv[:cut], argv[cut + 1 :]
    parser = argparse.ArgumentParser(
        prog="python3 -m gpu_host",
        description="The GPU machine of a property (docs/gpu-machines.md).",
    )
    parser.add_argument("--track", choices=sorted(TRACKS), help="instead of looking at the machine")
    sub = parser.add_subparsers(dest="what")
    sub.add_parser("track", help="this machine's track")
    env = sub.add_parser("env", help="the folder of an environment")
    env.add_argument("name", choices=sorted(SETS))
    sub.add_parser("data", help="the folder of datasets and models")
    setup = sub.add_parser("install", help="install a set of programs and prove that it works")
    setup.add_argument("name", choices=sorted(SETS))
    runner = sub.add_parser("run", help="run a command once the card has room for it")
    runner.add_argument("part", choices=[p.name for p in PARTS])
    runner.add_argument("--wait", type=float, default=0.0, metavar="MIN", help="minutes to wait")
    runner.epilog = "then -- COMMAND [ARGUMENTS]"
    args = parser.parse_args(argv)
    if args.what == "data":  # by the processor alone: also asked for while the card is away
        print(TRACKS[args.track].data_dir() if args.track else data_dir())
        return 0
    try:
        track = _track(args)
        if args.what == "track":
            print(track.name)
        elif args.what == "env":
            print(track.envs_dir() / args.name)
        elif args.what == "install":
            return install(track, args.name)
        elif args.what == "run":
            if not given:
                runner.error("no command given: ... -- COMMAND [ARGUMENTS]")
            return run(track, args.part, args.wait, given)
        else:
            print(overview(track))
    except (CardError, InstallError, NoTrack) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return REFUSED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
