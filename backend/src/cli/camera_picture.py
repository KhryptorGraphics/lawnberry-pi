"""Apply one picture-control patch to the running camera service over its IPC socket.

The Pi 5 panel is an authenticated administrator on this host but holds no operator bearer for
the backend's HTTP API, so this fixed bridge is how its sliders reach the camera. It reads a
bounded JSON object on stdin and prints the camera service's own JSON acknowledgement; it cannot
run arbitrary IPC commands and never opens the camera itself.
"""

from __future__ import annotations

import asyncio
import json
import sys

from pydantic import ValidationError

from ..models.camera_stream import PictureControls
from ..services import camera_ipc_client

#: A patch is a handful of floats; anything larger is not a slider request.
MAX_PATCH_BYTES = 4096


def _fail(message: str) -> int:
    print(json.dumps({"status": "error", "error": message}))
    return 1


async def _run() -> int:
    raw = sys.stdin.buffer.read(MAX_PATCH_BYTES + 1)
    if len(raw) > MAX_PATCH_BYTES:
        return _fail("the picture patch is too large")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _fail("the picture patch is not JSON")
    if not isinstance(payload, dict):
        return _fail("the picture patch is not a JSON object")
    try:
        patch = PictureControls.model_validate(payload)
    except ValidationError as exc:
        return _fail(f"invalid picture controls: {exc}")
    supplied = patch.model_dump(exclude_unset=True)
    if not supplied:
        return _fail("no picture control was named")
    result = await camera_ipc_client.send_command(
        "configure",
        configuration=supplied,
        timeout=camera_ipc_client.PICTURE_CONFIGURE_TIMEOUT,
    )
    print(json.dumps(result))
    return 0 if result.get("status") == "success" else 1


def main() -> int:
    return asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(main())
