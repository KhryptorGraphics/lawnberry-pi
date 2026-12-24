"""/etc/lawnberry/npu.json: every setting, its default and its check.

A file that names an unknown setting or a value out of range is refused as a whole, with every
problem in one message, so a typo cannot leave a default silently in force.
"""

from __future__ import annotations

import ipaddress
import json
import math
from dataclasses import dataclass, fields
from typing import Any

DEFAULT_PATH = "/etc/lawnberry/npu.json"
DELEGATES = ("teflon", "cpu")


class ConfigError(ValueError):
    """The configuration cannot be used; the message names every problem."""


@dataclass(frozen=True)
class Config:
    # "teflon": Mesa's TensorFlow Lite delegate on the etnaviv NPU; "cpu": the fallback.
    delegate: str = "teflon"
    teflon_library: str = "/usr/lib/teflon/libteflon.so"
    # The object detector; empty: none. By default the one build-rootfs.sh installs.
    model: str = "/opt/lawnberry-npu/models/ssdlite_mobiledet_coco_qat_postprocess.tflite"
    # One name per line, for a model that carries no names of its own (an Ultralytics export
    # does, and then this file is not read).
    labels: str = "/opt/lawnberry-npu/models/coco_labels.txt"
    # The cut-line segmenter (its sidecar is the same path with .json); empty: none.
    cutline_model: str = ""
    # The Pi 5's camera, resized there to the model's input, over the direct link.
    feed_url: str = "http://10.73.56.1:8081/api/v2/camera/npu-frame?size=320"
    feed_timeout_s: float = 1.0
    local: str = "10.73.56.2"
    peer: str = "10.73.56.1"
    port: int = 47802
    # The cut-line stream (LBCL v1), to the same peer.
    cutline_port: int = 47803
    fps: float = 5.0
    # Detections under this score are not sent (plan WP4.3: 40 %).
    min_score: float = 0.4
    cpu_threads: int = 2
    status_path: str = "/run/lawnberry-npu/status.json"


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse(data: Any) -> Config:
    if not isinstance(data, dict):
        raise ConfigError("the configuration must be a JSON object")
    names = [f.name for f in fields(Config)]
    problems = [f"{key} is not a known setting" for key in sorted(set(data) - set(names))]
    values = {name: data.get(name, getattr(Config, name)) for name in names}

    if values["delegate"] not in DELEGATES:
        problems.append(f"delegate must be one of {', '.join(DELEGATES)}")
    for name in ("teflon_library", "labels", "status_path"):
        value = values[name]
        if not isinstance(value, str) or not value.startswith("/"):
            problems.append(f"{name} must be an absolute path")
    for name in ("model", "cutline_model"):
        value = values[name]
        if not isinstance(value, str) or (value and not value.startswith("/")):
            problems.append(f"{name} must be an absolute path, or empty for none")
    if values["model"] == "" and values["cutline_model"] == "":
        problems.append("model and cutline_model are both empty: there is nothing to run")
    url = values["feed_url"]
    if not isinstance(url, str) or not url.startswith("http://"):
        problems.append("feed_url must be an http:// URL")
    for name in ("local", "peer"):
        try:
            ipaddress.ip_address(values[name])
        except ValueError:
            problems.append(f"{name} must be an IP address")
    for name in ("port", "cutline_port"):
        port = values[name]
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            problems.append(f"{name} must be a whole number from 1 to 65535")
    if values["port"] == values["cutline_port"]:
        problems.append("cutline_port must differ from port")
    limits = {
        "fps": (0.0, 10.0, "from above 0 to 10"),
        "feed_timeout_s": (0.0, 5.0, "from above 0 to 5"),
        "min_score": (0.0, 1.0, "from above 0 to 1"),
    }
    for name, (low, high, words) in limits.items():
        value = values[name]
        if not _number(value) or not low < value <= high:
            problems.append(f"{name} must be a number {words}")
    threads = values["cpu_threads"]
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 6:
        problems.append("cpu_threads must be a whole number from 1 to 6")

    if problems:
        raise ConfigError("; ".join(problems))
    values["fps"] = float(values["fps"])
    values["feed_timeout_s"] = float(values["feed_timeout_s"])
    values["min_score"] = float(values["min_score"])
    return Config(**values)


def load(path: str = DEFAULT_PATH) -> Config:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise ConfigError(f"{path} does not exist") from None
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path} cannot be read: {exc}") from None
    return parse(data)
