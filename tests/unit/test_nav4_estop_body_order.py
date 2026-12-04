"""``POST /control/emergency`` starts the stop before it reads the request body (NAV-04, SEC3-06).

The stop does not use the body (it only picks the reply shape and the audit principal) but the
route declared ``body: Optional[dict]``, so FastAPI read the whole body before the handler ran.
A client whose body trails its headers (a lossy HaLow/Wi-Fi link that splits the segments, a
streaming client, ``Expect: 100-continue``) held the PTO relay and the levers for as long as the
body took, and a client that gave up during that wait never got a stop at all.

The tractor is the real service over the stallable PCA9685; the body is an async generator that
stalls for as long as the test says. The orderings are asserted against that stall, not against
absolute times. The route is mounted on a bare app (see ``test_estop_route_bodies``).
"""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest
from _tractor_fakes import NEUTRAL, is_stopped, mowing_tractor, start_mowing, wait_until
from fastapi import FastAPI

from backend.src.api import rest as rest_module
from backend.src.services import tractor_service as tractor_module

STALL_S = 2.0


@pytest.fixture(autouse=True)
def _quiet_audit(monkeypatch):
    monkeypatch.setattr(rest_module.persistence, "add_audit_log", lambda *a, **k: None)
    # The read must be able to wait out the whole stall: any early stop is the route's doing.
    monkeypatch.setattr(rest_module, "ESTOP_BODY_READ_TIMEOUT_S", 30.0)


@pytest.fixture
async def mowing(monkeypatch):
    tractor, chip = mowing_tractor()
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    await start_mowing(tractor)
    yield tractor, chip


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(rest_module.router, prefix="/api/v2")
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=30.0
    )


async def test_a_body_that_trails_its_headers_does_not_delay_the_stop(mowing):
    tractor, chip = mowing
    marks: dict[str, float] = {}

    async def slow_body():
        yield b'{"reason": '
        await asyncio.sleep(STALL_S)
        marks["body_resumed"] = time.monotonic()
        yield b'"operator"}'

    async def watch():
        while not is_stopped(tractor):
            await asyncio.sleep(0.002)
        marks["stopped"] = time.monotonic()

    watcher = asyncio.create_task(watch())
    try:
        async with _client() as client:
            response = await client.post(
                "/api/v2/control/emergency",
                content=slow_body(),
                headers={"content-type": "application/json"},
            )
        await asyncio.wait_for(watcher, 5)
    finally:
        watcher.cancel()

    assert response.status_code == 202, response.text
    assert "stopped" in marks and "body_resumed" in marks
    assert marks["stopped"] < marks["body_resumed"], (
        "the PTO relay and the levers waited for the request body"
    )
    assert chip.regs == NEUTRAL


async def test_a_client_that_gives_up_while_its_body_is_stalled_still_gets_its_stop(mowing):
    tractor, chip = mowing

    async def never_finishing_body():
        yield b'{"reason": '
        await asyncio.sleep(60)
        yield b'"x"}'

    async with _client() as client:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                client.post(
                    "/api/v2/control/emergency",
                    content=never_finishing_body(),
                    headers={"content-type": "application/json"},
                ),
                timeout=0.5,
            )

    # the request is gone (cancelled); a stop that had not started would never start now
    await wait_until(lambda: is_stopped(tractor), timeout=5.0)
    assert chip.regs == NEUTRAL
    assert tractor.state.authorized is False


async def test_the_body_still_picks_the_legacy_reply_shape(mowing):
    tractor, _chip = mowing

    async def two_chunks():
        yield b'{"command": "emergency_'
        await asyncio.sleep(0.2)
        yield b'stop", "reason": "operator_request"}'

    async with _client() as client:
        response = await client.post(
            "/api/v2/control/emergency",
            content=two_chunks(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "EMERGENCY_STOP_ACTIVE" and body["emergency_stop_active"] is True
    assert is_stopped(tractor)
