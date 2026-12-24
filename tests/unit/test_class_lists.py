"""Every copy of a detector's class list is that list, so a box keeps the name of what it is.

The source is ``workshop/classes.py``; ``yard_perception/classes.py`` is the copy the Alta, the
Thor and the Pi name boxes from. The Pi 5 panel keeps no list: it shows the names the Pi sends.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from workshop.classes import HARD_STOP, NAMES
from yard_perception import classes as hosts

ROOT = Path(__file__).resolve().parents[2]
# The 61 names, in order, the 61-class detector is trained with (``limbs`` is id 60). Ids are
# append-only: a new class goes after these, and this value stays.
TRAINED_SHA256 = "53d335168e7e60353f3baca02f235c5d11105bfc3530ef6ad77b3f5589e31115"


def test_every_copy_of_a_class_list_is_the_list_itself():
    assert hashlib.sha256("\n".join(NAMES[:61]).encode()).hexdigest() == TRAINED_SHA256
    assert list(hosts.NAMES) == NAMES
    assert list(hosts.HARD_STOP) == HARD_STOP
    # The COCO model's labels file, byte for byte as the Alta's installer pins it.
    pinned = re.search(
        r"^LABELS_SHA256=(\w{64})$", (ROOT / "systemd/alta-npu/build-rootfs.sh").read_text(), re.M
    )
    coco = "".join(f"{name}\n" for name in hosts.COCO_NAMES)
    assert hashlib.sha256(coco.encode()).hexdigest() == pinned.group(1)

    # The panel: a box the Pi has no name for shows its id, whatever the id.
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: the panel's script was not checked")
    script = (ROOT / "panels/pi5panel/pi5panel/static/labels.js").read_text()
    boxes = [{"class_id": i, "class": None} for i in range(len(hosts.COCO_NAMES) + 1)]
    shown = subprocess.run(
        [node, "--input-type=module"],
        input=f"{script}\nconsole.log(JSON.stringify({json.dumps(boxes)}.map(npuLabel)));",
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    assert json.loads(shown) == [f"class {box['class_id']}" for box in boxes]
