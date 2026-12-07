"""``python3 -m alta_npu``: the detector service, or one frame for a person to check.

- no flag: load the model (on the NPU this compiles the graph, about a minute), tell systemd it
  is ready, then fetch, infer and send at the configured rate until SIGTERM;
- ``--once``: one frame from the feed (or ``--frame FILE``, a JPEG on disk), its detections with
  their labels and the inference time printed as JSON; nothing is sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import threading

from . import config, feed, stream
from .detector import Detector, ModelError, read_labels
from .notify import notify
from .service import Service, describe


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alta_npu", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=config.DEFAULT_PATH)
    parser.add_argument("--once", action="store_true", help="one frame, printed; nothing sent")
    parser.add_argument("--frame", help="with --once: a JPEG file instead of the feed")
    args = parser.parse_args(argv)

    try:
        cfg = config.load(args.config)
        labels = read_labels(cfg.labels)
        model_sha256 = _sha256(cfg.model)
    except (config.ConfigError, OSError) as exc:
        print(f"alta_npu: {exc}", file=sys.stderr)
        return 2

    notify(f"STATUS=loading {os.path.basename(cfg.model)} with the {cfg.delegate} delegate")
    try:
        detector = Detector(
            cfg.model,
            delegate=cfg.delegate,
            teflon_library=cfg.teflon_library,
            cpu_threads=cfg.cpu_threads,
        )
    except (ModelError, OSError, ValueError, RuntimeError) as exc:
        print(f"alta_npu: cannot load {cfg.model} ({cfg.delegate}): {exc}", file=sys.stderr)
        return 1

    if args.once:
        try:
            if args.frame:
                with open(args.frame, "rb") as handle:
                    jpeg, mono_ms = handle.read(), None
            else:
                frame = feed.fetch(cfg.feed_url, cfg.feed_timeout_s)
                jpeg, mono_ms = frame.jpeg, frame.mono_ms
            found, infer_ms = detector.infer(jpeg, min_score=cfg.min_score)
        except (feed.FeedError, OSError, ValueError, RuntimeError) as exc:
            print(f"alta_npu: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "delegate": cfg.delegate,
                    "load_s": round(detector.load_s, 1),
                    "infer_ms": round(infer_ms, 1),
                    "frame_mono_ms": mono_ms,
                    "detections": describe(found, labels),
                },
                indent=2,
            )
        )
        return 0

    key, key_problem = stream.load_key(os.environ)
    if key is None:
        print(f"alta_npu: not sending: {key_problem}", file=sys.stderr)
    service = Service(
        cfg, detector, labels, key=key, key_problem=key_problem, model_sha256=model_sha256
    )
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    service.write_status()
    notify(
        f"READY=1\nSTATUS={cfg.delegate} delegate, model loaded in {detector.load_s:.1f} s,"
        f" {cfg.fps:g} frames/s to {cfg.peer}:{cfg.port}"
    )
    try:
        code = service.run(stop)
    finally:
        notify("STOPPING=1")
        service.write_status(state="stopped")
        service.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
