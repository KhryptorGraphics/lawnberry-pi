"""The running backend touches no file, database or program on the event loop's own thread.

The tilt check, the deadman and the stops run on that loop, and an SD card can answer seconds late.
Timing such a wait needs a slow disk; an audit hook sees every ``open``, ``sqlite3.connect`` and
process start whatever the disk does, and on which thread. This file starts the real app in a
process of its own, lets it run, calls every GET route and the common writes, and names what it saw.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from tests.integration.own_process import REPO, run_with_the_backend

SOURCE = str(REPO / "backend" / "src") + os.sep
EVENTS = {"open", "os.listdir", "os.scandir", "sqlite3.connect", "subprocess.Popen"}


def test_the_running_backend_touches_no_disk_on_the_event_loop(tmp_path):
    report = run_with_the_backend(__file__, tmp_path)
    assert report["proof"] == ["open", "sqlite3.connect", "subprocess.Popen"], "the hook is blind"
    assert report["routes"] > 60 and set(report["writes"].values()) <= {200, 201, 202, 204}, report
    assert report["described"], "the first request for /docs would build the API description"
    assert report["touched"] == {}, "on the event loop's thread: see core/off_loop.py"
    # Python's own clean-up stops every thread: up to 226 ms on the Pi 5 if it looks at everything.
    assert report["clean_up_s"] < report["clean_up_of_everything_s"] / 3, report


# ---- in the process of its own ------------------------------------------------------------------


class _Watch:
    def __init__(self) -> None:
        self.loop_thread = threading.get_ident()
        self.doing: str | None = None
        self.touched: dict[str, str] = {}
        self.proof: list[str] | None = None
        sys.addaudithook(self.hook)

    def hook(self, event: str, args: tuple) -> None:
        if self.doing is None or event not in EVENTS or threading.get_ident() != self.loop_thread:
            return
        path = str(args[0]) if args else ""
        if self.proof is not None:
            self.proof.append(event)
            return
        frame, where = sys._getframe(1), None
        while frame is not None:
            name = frame.f_code.co_filename
            if name.startswith("<frozen importlib"):
                return  # a module's first import
            if where is None and name.startswith(SOURCE):
                where = f"{name[len(SOURCE) :]} {frame.f_code.co_name}"
            frame = frame.f_back
        # The kernel's own files are no disk; a source file is FastAPI's, once for each route.
        if where is not None and not path.startswith(("/proc/", "/sys/")) and path[-3:] != ".py":
            self.touched.setdefault(where, f"{self.doing}: {event} {path}")


def _clean_up_s() -> float:
    started = time.perf_counter()
    gc.collect()
    return time.perf_counter() - started


async def _main() -> None:
    import httpx

    from backend.src.main import app

    watch = _Watch()
    # What the hook must see, or an empty list proves nothing.
    watch.doing, watch.proof = "proof", []
    with open("proof", "w"):
        pass
    import sqlite3

    sqlite3.connect(":memory:").close()
    subprocess.run(["true"], check=True)
    seen, watch.proof, watch.doing = sorted(set(watch.proof)), None, None

    writes: dict[str, int] = {}
    routes = 0
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test", timeout=60) as client,
    ):

        async def write(method: str, path: str, body: dict | None = None) -> dict:
            watch.doing = f"{method} {path}"
            answer = await client.request(method, f"/api/v2{path}", json=body or {})
            writes[watch.doing] = answer.status_code
            return answer.json() if answer.content else {}

        described = app.openapi_schema is not None
        await client.get("/api/v2/sensors/health")  # builds the sensors: the end of the start-up
        await write("POST", "/capture/start", {"name": "run"})
        await write("POST", "/teach/start", {"kind": "path", "name": "t"})
        await write("POST", "/recording/start", {"name": "run"})
        watch.doing = "by itself"
        ends = time.monotonic() + 3
        while time.monotonic() < ends:
            await asyncio.sleep(0.05)
        for route in app.routes:
            path = getattr(route, "path", "")
            if "GET" not in (getattr(route, "methods", None) or ()):
                continue
            if "{" in path or "stream" in path or "mjpeg" in path:
                continue
            watch.doing = f"GET {path}"
            await client.get(path)
            routes += 1
        for path in ("/docs/halow-topology.md", "/recording/sessions/none", "/history/jobs/none"):
            watch.doing = f"GET {path}"
            await client.get(f"/api/v2{path}")
        await write("POST", "/capture/stop")
        await write("POST", "/recording/stop")
        await write("POST", "/teach/stop")
        await write("POST", "/teach/discard")
        await write("PUT", "/settings/system", {"ui": {"units": "metric"}})
        await write("PUT", "/settings/gps-policy", {"max_accuracy_m": 0.5})
        job = await write("POST", "/planning/jobs", {"name": "j"})
        await write("DELETE", f"/planning/jobs/{job['id']}")
        ring = [[-75.0, 40.0], [-74.9996, 40.0], [-74.9996, 40.0003], [-75.0, 40.0003]]
        lawn = {"type": "Polygon", "coordinates": [[*ring, ring[0]]]}
        zone = {"zone_id": "lawn", "zone_type": "boundary", "name": "Lawn", "geometry": lawn}
        await write("PUT", "/map/configuration", {"zones": [zone]})
        await write("POST", "/coverage/preview")
        await write("PUT", "/schedules/settings", {"due_window_minutes": 60})
        await write("POST", "/halow/link/check")
        await write("POST", "/control/emergency")
        await write("POST", "/control/emergency-stop")
        await write("POST", "/tractor/emergency-stop")
        watch.doing = None
        clean_up_s = min(_clean_up_s() for _ in range(3))
        gc.unfreeze()
        clean_up_of_everything_s = min(_clean_up_s() for _ in range(3))
    report = {
        "touched": watch.touched,
        "writes": writes,
        "routes": routes,
        "proof": seen,
        "described": described,
        "clean_up_s": clean_up_s,
        "clean_up_of_everything_s": clean_up_of_everything_s,
    }
    Path("report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    import uvloop

    uvloop.run(_main())
    os._exit(0)  # the sample camera's threads need not be waited for
