"""``python3 -m alta_npu``: the detector and cut-line service, or one frame for a person to check.

- no flag: load the models (on the NPU this compiles each graph, about a minute for the
  detector), tell systemd it is ready, then fetch, infer and send at the configured rate until
  SIGTERM;
- ``--once``: one frame from the feed (or ``--frame FILE``, a JPEG on disk), its detections with
  their labels, the cut-line grid (one letter per cell: c cut, u uncut, n not grass) and the
  inference times printed as JSON; nothing is sent. On the NPU the segmenter also runs on the
  CPU, and ``cpu_agreement`` is the share of cells both give the same class: the delegate can
  return wrong classes without an error, and nothing else shows it.

Either model may be missing or refused (its reason is printed and kept in the status file); the
service runs the other. With neither it exits 1, so systemd retries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import threading

from . import config, feed, frames, stream
from .cutline import CutlineError, CutlineModel
from .detector import Detector, ModelError
from .notify import notify
from .service import Service, describe


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_detector(cfg: config.Config) -> tuple[Detector | None, list[str], str | None, str | None]:
    """``(detector, labels, model sha256, problem)``; the detector is None when it did not load."""
    if not cfg.model:
        return None, [], None, "no detector is configured (model is empty)"
    notify(f"STATUS=loading {os.path.basename(cfg.model)} with the {cfg.delegate} delegate")
    try:
        sha256 = _sha256(cfg.model)
        detector = Detector(
            cfg.model,
            labels=cfg.labels,
            delegate=cfg.delegate,
            teflon_library=cfg.teflon_library,
            cpu_threads=cfg.cpu_threads,
        )
    except (ModelError, OSError, ValueError, RuntimeError) as exc:
        problem = f"cannot load {cfg.model} ({cfg.delegate}): {exc}"
        print(f"alta_npu: {problem}", file=sys.stderr)
        return None, [], None, problem
    if detector.names_problem:
        print(f"alta_npu: class ids only: {detector.names_problem}", file=sys.stderr)
    return detector, detector.names, sha256, None


def load_cutline(cfg: config.Config) -> tuple[CutlineModel | None, str | None, str | None]:
    """``(segmenter, model sha256, problem)``; the segmenter is None when it did not load."""
    if not cfg.cutline_model:
        return None, None, "no cut-line model is configured (cutline_model is empty)"
    notify(f"STATUS=loading {os.path.basename(cfg.cutline_model)} with the {cfg.delegate} delegate")
    try:
        sha256 = _sha256(cfg.cutline_model)
        model = CutlineModel(
            cfg.cutline_model,
            delegate=cfg.delegate,
            teflon_library=cfg.teflon_library,
            cpu_threads=cfg.cpu_threads,
        )
    except (CutlineError, OSError, ValueError, RuntimeError) as exc:
        problem = f"cannot load {cfg.cutline_model} ({cfg.delegate}): {exc}"
        print(f"alta_npu: {problem}", file=sys.stderr)
        return None, None, problem
    return model, sha256, None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alta_npu", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=config.DEFAULT_PATH)
    parser.add_argument("--once", action="store_true", help="one frame, printed; nothing sent")
    parser.add_argument("--frame", help="with --once: a JPEG file instead of the feed")
    args = parser.parse_args(argv)

    try:
        cfg = config.load(args.config)
    except config.ConfigError as exc:
        print(f"alta_npu: {exc}", file=sys.stderr)
        return 2

    detector, labels, model_sha256, detector_problem = load_detector(cfg)
    cutline, cutline_sha256, cutline_problem = load_cutline(cfg)
    if detector is None and cutline is None:
        print(f"alta_npu: nothing to run: {detector_problem}; {cutline_problem}", file=sys.stderr)
        return 1

    if args.once:
        try:
            if args.frame:
                with open(args.frame, "rb") as handle:
                    jpeg, mono_ms = handle.read(), None
            else:
                frame = feed.fetch(cfg.feed_url, cfg.feed_timeout_s)
                jpeg, mono_ms = frame.jpeg, frame.mono_ms
            image = frames.decode(jpeg)
            report: dict = {"delegate": cfg.delegate, "frame_mono_ms": mono_ms}
            if detector is not None:
                found, infer_ms = detector.infer_image(image, min_score=cfg.min_score)
                report.update(
                    {
                        "load_s": round(detector.load_s, 1),
                        "infer_ms": round(infer_ms, 1),
                        "names_problem": detector.names_problem,
                        "detections": describe(found, labels),
                    }
                )
            else:
                report.update({"detections": [], "detector_problem": detector_problem})
            if cutline is not None:
                segmentation, cut_ms = cutline.infer(image)
                report["cutline"] = {
                    "tag": cutline.meta.tag,
                    "trained": cutline.meta.trained,
                    "load_s": round(cutline.load_s, 1),
                    "infer_ms": round(cut_ms, 1),
                    "shares": segmentation.shares(),
                    "grid": segmentation.text_rows(),
                }
                if cutline.npu:
                    on_cpu = CutlineModel(
                        cfg.cutline_model,
                        delegate="cpu",
                        teflon_library=cfg.teflon_library,
                        cpu_threads=cfg.cpu_threads,
                    )
                    reference, _ = on_cpu.infer(image)
                    same = (segmentation.codes == reference.codes).mean()
                    report["cutline"]["cpu_agreement"] = round(float(same), 3)
            else:
                report["cutline"] = {"problem": cutline_problem}
        except (feed.FeedError, OSError, ValueError, RuntimeError) as exc:
            print(f"alta_npu: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(report, indent=2))
        return 0

    key, key_problem = stream.load_key(os.environ)
    if key is None:
        print(f"alta_npu: not sending: {key_problem}", file=sys.stderr)
    service = Service(
        cfg,
        detector,
        labels,
        key=key,
        key_problem=key_problem,
        model_sha256=model_sha256,
        detector_problem=detector_problem,
        cutline=cutline,
        cutline_sha256=cutline_sha256,
        cutline_problem=cutline_problem,
    )
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    service.write_status()
    running = ", ".join(
        f"{what} loaded in {model.load_s:.1f} s"
        for what, model in (("detector", detector), ("cut-line model", cutline))
        if model is not None
    )
    notify(
        f"READY=1\nSTATUS={cfg.delegate} delegate, {running}, {cfg.fps:g} frames/s to {cfg.peer}"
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
