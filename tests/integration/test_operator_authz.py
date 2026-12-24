"""Operator authorization on config-changing write endpoints.

Writes are gated by ``require_operator_auth`` (enabled via OPERATOR_AUTH_REQUIRED,
on by default in production). The suite disables it globally; here we re-enable it
to verify enforcement, and confirm reads stay open.
"""

import asyncio
import re
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect

from backend.src.api.routers import auth as auth_router
from backend.src.api.routers.tractor import require_tractor_enabled
from backend.src.main import app
from backend.src.services.auth_service import AuthService, primary_auth_service
from backend.src.services.websocket_hub import websocket_hub

BASE_URL = "http://test"


@pytest.fixture(autouse=True)
def _enforce_auth(monkeypatch):
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "1")
    yield


async def _login(client: httpx.AsyncClient) -> str:
    resp = await client.post("/api/v2/auth/login", json={"credential": "operator"})
    assert resp.status_code == 200, resp.text
    token = resp.json().get("access_token") or resp.json().get("token")
    assert token
    return token


@pytest.mark.asyncio
async def test_writes_rejected_without_auth():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
        # A representative set of the protected write endpoints.
        r1 = await client.put("/api/v2/settings/maps", json={"provider": "osm"})
        assert r1.status_code == 401, r1.text

        r2 = await client.put("/api/v2/map/configuration", json={"zones": []})
        assert r2.status_code == 401, r2.text

        r3 = await client.post(
            "/api/v2/planning/jobs",
            json={"name": "x", "schedule": "08:00", "zones": [], "enabled": True},
        )
        assert r3.status_code == 401, r3.text


@pytest.mark.asyncio
async def test_writes_accepted_with_bearer_token():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
        token = await _login(client)
        headers = {"Authorization": f"Bearer {token}"}

        r1 = await client.put("/api/v2/settings/maps", json={"provider": "osm"}, headers=headers)
        assert r1.status_code == 200, r1.text
        assert r1.json()["provider"] == "osm"

        r2 = await client.post(
            "/api/v2/planning/jobs",
            json={"name": "auth-mow", "schedule": "08:00", "zones": [], "enabled": True},
            headers=headers,
        )
        assert r2.status_code == 201, r2.text


@pytest.mark.asyncio
async def test_reads_remain_open():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
        # GET endpoints are not gated even with enforcement on.
        assert (await client.get("/api/v2/settings/maps")).status_code == 200
        assert (await client.get("/api/v2/map/configuration")).status_code == 200
        assert (await client.get("/api/v2/planning/jobs")).status_code == 200


# ---- with auth on, nothing writes without the credential --------------------------------------

CREDENTIAL = "s3cret-passphrase-for-tests"  # hashed in-process, never a real secret
UI_SERVER = "127.0.0.2"  # the address the UI server connects from (BACKEND_SOURCE_ADDRESS)
LAN_CLIENT = "203.0.113.9"
TELEMETRY = "/api/v2/ws/telemetry"
STATUS = "/api/v2/ws/status"
UNLOCK = "/api/v2/control/manual-unlock"
LOGIN_ROUTES = ("/api/v2/auth/login", "/api/v1/auth/login")

# The write routes that answer without a login while auth is on, each on purpose. Anything else
# must answer 401 (not 403: an opt-in switch is not a login): a new route lands here only by a
# deliberate edit of this list.
# The E-stop is also POST /nav/mode EMERGENCY_STOP, which asks for a login for every other mode.
OPEN_WRITES = {
    # every E-stop path: a stop is never held up by a password
    ("POST", "/api/v2/control/emergency"),
    ("POST", "/api/v2/control/emergency-stop"),
    ("POST", "/api/v2/tractor/emergency-stop"),
    # routes that only stop the mower: never harder to reach than starting it
    ("POST", "/api/v2/tractor/stop-engine"),
    ("POST", "/api/v2/tractor/revoke"),
    ("POST", "/api/v2/missions/{mission_id}/pause"),
    ("POST", "/api/v2/missions/{mission_id}/abort"),
    # signed by the Thor with the link key
    ("POST", "/api/v2/ai/thor/stereo"),
}
# These check a credential themselves; the tests below cover them.
CREDENTIAL_ROUTES = {("POST", path) for path in (*LOGIN_ROUTES, UNLOCK)}


def _service_with(monkeypatch, credential: str | None) -> None:
    """The routes' auth service as a real mower builds it: SIM's any-credential shortcut off."""
    monkeypatch.setenv("SIM_MODE", "0")
    if credential is None:
        monkeypatch.delenv("LAWN_BERRY_OPERATOR_CREDENTIAL", raising=False)
    else:
        monkeypatch.setenv("LAWN_BERRY_OPERATOR_CREDENTIAL", credential)
    for name, value in vars(AuthService()).items():
        monkeypatch.setattr(primary_auth_service, name, value)
    monkeypatch.setenv("SIM_MODE", "1")


@pytest.fixture
def real_login(monkeypatch):
    monkeypatch.delenv("MANUAL_CONTROL_PASSWORD", raising=False)
    monkeypatch.delenv("LAWN_BERRY_TRUSTED_PROXIES", raising=False)
    monkeypatch.setenv("AUTH_LOCKOUT_FAILURES", "5")
    monkeypatch.setenv("AUTH_LOCKOUT_SECONDS", "30")
    _service_with(monkeypatch, CREDENTIAL)


@pytest.fixture
def fresh_hub(monkeypatch):
    """The telemetry hub, not started. The test client runs every socket in an event loop of its
    own, and the hub's lock serves one loop, as on the mower: never open two sockets at once."""
    monkeypatch.setattr(websocket_hub, "_telemetry_task", None)
    monkeypatch.setattr(websocket_hub, "_telemetry_lock", asyncio.Lock())


def _http(peer: str = LAN_CLIENT) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(peer, 40000)), base_url=BASE_URL
    )


async def _unlock(client: httpx.AsyncClient, password: str, **extra) -> httpx.Response:
    return await client.post(UNLOCK, json={"method": "password", "password": password}, **extra)


def _refused(client: TestClient, url: str, **extra) -> int:
    with pytest.raises(WebSocketDenialResponse) as refused:
        with client.websocket_connect(url, **extra):
            pass
    return refused.value.status_code


@pytest.mark.asyncio
async def test_every_write_route_asks_for_a_login_except_the_listed_ones(monkeypatch):
    # A disabled platform answers 503 before the login is asked for: take that gate away.
    monkeypatch.setitem(app.dependency_overrides, require_tractor_enabled, lambda: None)
    answered = set()
    async with _http() as client:
        for route in app.routes:
            if not isinstance(route, APIRoute):
                continue
            for method in route.methods & {"POST", "PUT", "PATCH", "DELETE"}:
                if (method, route.path) in CREDENTIAL_ROUTES:
                    continue
                url = re.sub(r"\{[^}]+\}", "x", route.path)
                body = {"mode": "MANUAL"} if route.path == "/api/v2/nav/mode" else {}
                response = await client.request(method, url, json=body)
                if response.status_code != 401:
                    answered.add((method, route.path))
    assert answered == OPEN_WRITES


@pytest.mark.asyncio
async def test_the_emergency_stop_mode_needs_no_login():
    async with _http() as client:
        response = await client.post("/api/v2/nav/mode", json={"mode": "EMERGENCY_STOP"})
    assert response.status_code == 200, response.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_login")
async def test_clearing_the_latch_needs_a_login():
    clear = "/api/v2/control/emergency_clear"
    async with _http() as client:
        assert (await client.post("/api/v2/control/emergency-stop")).status_code == 200
        refused = await client.post(clear, json={"confirmation": True})
        assert refused.status_code == 401, refused.text
        login = await client.post(LOGIN_ROUTES[0], json={"credential": CREDENTIAL})
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        cleared = await client.post(clear, json={"confirmation": True}, headers=headers)
    assert cleared.status_code == 200, cleared.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_login")
async def test_manual_unlock_takes_the_operator_credential_and_nothing_else():
    async with _http() as client:
        assert (await _unlock(client, "anything")).status_code == 401
        assert (await _unlock(client, "")).status_code == 400
        unlocked = await _unlock(client, CREDENTIAL)
    assert unlocked.status_code == 200, unlocked.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_login")
async def test_manual_unlock_prefers_manual_control_password(monkeypatch):
    monkeypatch.setenv("MANUAL_CONTROL_PASSWORD", "separate-unlock-phrase")
    async with _http() as client:
        assert (await _unlock(client, CREDENTIAL)).status_code == 401
        assert (await _unlock(client, "separate-unlock-phrase")).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", [None, "operator123", "", "Kx7#q9Lm2"])
async def test_an_unset_weak_or_published_credential_logs_nobody_in(monkeypatch, credential):
    monkeypatch.delenv("MANUAL_CONTROL_PASSWORD", raising=False)
    _service_with(monkeypatch, credential)  # "Kx7#q9Lm2": random, but under 12 characters
    attempt = "operator123" if credential is None else credential or "x"
    async with _http() as client:
        for path in LOGIN_ROUTES:
            response = await client.post(path, json={"credential": attempt})
            assert response.status_code == 401, response.text
            assert "LAWN_BERRY_OPERATOR_CREDENTIAL" in response.json()["detail"]
        assert (await _unlock(client, attempt)).status_code == 401


@pytest.mark.asyncio
async def test_auth_off_keeps_the_default_login(monkeypatch):
    _service_with(monkeypatch, None)
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    async with _http() as client:
        for path in LOGIN_ROUTES:
            response = await client.post(path, json={"credential": "operator123"})
            assert response.status_code == 200, response.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_login")
@pytest.mark.parametrize("path", [*LOGIN_ROUTES, UNLOCK])
async def test_the_lockout_counts_the_client_address_not_a_header(path):
    wrong = {"method": "password", "password": "wrong"}
    body = wrong if path == UNLOCK else {"credential": "wrong"}
    async with _http() as client:
        codes = [
            (await client.post(path, json=body, headers={"X-Client-Id": f"c{n}"})).status_code
            for n in range(6)
        ]
    assert codes == [401] * 5 + [429]
    # another address is not locked out with it
    right = {"method": "password", "password": CREDENTIAL, "credential": CREDENTIAL}
    async with _http("203.0.113.10") as other:
        assert (await other.post(path, json=right)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_login")
async def test_a_made_up_cloudflare_header_opens_nothing():
    headers = {"CF-Access-Jwt-Assertion": "x", "CF-Access-Authenticated-User-Email": "a@b.example"}
    async with _http() as client:
        unlock = await client.post(UNLOCK, json={"method": "cloudflare"}, headers=headers)
        status = await client.get(f"{UNLOCK}/status", headers=headers)
        saved = await client.put("/api/v2/settings/maps", json={"provider": "osm"}, headers=headers)
    assert unlock.status_code == 501, unlock.text
    assert status.json()["authorized"] is False and status.json()["session_id"] is None
    assert saved.status_code == 401


@pytest.mark.parametrize("auth_flag", ["1", "0"])
def test_a_made_up_cloudflare_header_opens_no_socket(monkeypatch, auth_flag):
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", auth_flag)
    monkeypatch.setenv("SIM_MODE", "0")
    client = TestClient(app, client=(LAN_CLIENT, 50000))
    assert _refused(client, TELEMETRY, headers={"CF-Access-Jwt-Assertion": "x"}) == 401


@pytest.mark.usefixtures("real_login", "fresh_hub")
def test_sockets_need_a_token_while_auth_is_on():
    # The UI server connects from a loopback address: that admits nobody.
    client = TestClient(app, client=(UI_SERVER, 50000))
    for url in (TELEMETRY, "/ws/telemetry", STATUS):
        assert _refused(client, url) == 401, url
    token = client.post(LOGIN_ROUTES[0], json={"credential": CREDENTIAL}).json()["access_token"]
    for url in (TELEMETRY, STATUS):
        with client.websocket_connect(f"{url}?access_token={token}") as socket:
            assert socket.receive_json()


def test_sockets_stay_open_to_the_ui_server_while_auth_is_off(monkeypatch):
    async def no_telemetry():  # outside SIM_MODE it opens the real GPS port and I2C bus
        pass

    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", "0")
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setattr(websocket_hub, "start_telemetry_loop", no_telemetry)
    client = TestClient(app, client=(UI_SERVER, 50000))
    with client.websocket_connect(TELEMETRY) as socket:
        assert socket.receive_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["true", "yes", "on", " 1", "", "disabled"])
async def test_only_an_explicit_off_turns_the_login_off(monkeypatch, value):
    monkeypatch.setenv("OPERATOR_AUTH_REQUIRED", value)
    async with _http() as client:
        saved = await client.put("/api/v2/settings/maps", json={"provider": "osm"})
        unlock = await client.get(f"{UNLOCK}/status")
    assert saved.status_code == 401, saved.text
    assert unlock.json()["authorized"] is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_login")
async def test_logout_without_a_body_ends_the_token_and_locks_nobody_out():
    async with _http() as client:
        login = await client.post(LOGIN_ROUTES[0], json={"credential": CREDENTIAL})
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        # The dashboard sends both without a body.
        assert (await client.post("/api/v2/auth/refresh", headers=headers)).status_code == 200
        assert (await client.post("/api/v2/auth/logout", headers=headers)).status_code == 200
        # An ended session answers 401: not a guess, so the login stays open.
        for _ in range(6):
            stale = await client.post("/api/v2/auth/refresh", headers=headers)
            assert stale.status_code == 401
        again = await client.post(LOGIN_ROUTES[0], json={"credential": CREDENTIAL})
    assert again.status_code == 200, again.text


def _closed_with(socket) -> int:
    """The close code of a socket the server ends within a few seconds."""
    for _ in range(40):
        socket.send_json({"type": "ping"})
        try:
            socket.receive_text()
        except WebSocketDisconnect as closed:
            return closed.code
        time.sleep(0.1)
    pytest.fail("the socket stayed open")


@pytest.mark.usefixtures("real_login", "fresh_hub")
@pytest.mark.parametrize("ending", ["logout", "expiry"])
@pytest.mark.parametrize("url", [TELEMETRY, STATUS])
def test_a_socket_ends_with_its_login(url, ending):
    client = TestClient(app, client=(UI_SERVER, 50000))
    token = client.post(LOGIN_ROUTES[0], json={"credential": CREDENTIAL}).json()["access_token"]
    with client.websocket_connect(f"{url}?access_token={token}") as socket:
        socket.receive_text()
        if ending == "logout":
            client.post("/api/v2/auth/logout", headers={"Authorization": f"Bearer {token}"})
        else:
            sid = primary_auth_service.jwt_manager.verify_token(token)["sid"]
            session = primary_auth_service.active_sessions[sid]
            session.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        assert _closed_with(socket) == 1008


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_login")
async def test_the_unlock_session_id_is_not_derived_from_the_password(monkeypatch):
    ids = []
    async with _http() as client:
        for _ in range(2):
            monkeypatch.setattr(auth_router, "_manual_control_sessions", {})
            ids.append((await _unlock(client, CREDENTIAL)).json()["session_id"])
    assert ids[0] != ids[1]


@pytest.mark.asyncio
async def test_the_schema_says_signing_in_does_not_read_the_security_level():
    async with _http() as client:
        schema = (await client.get("/api/v2/settings/schema")).json()
    detail = schema["groups"]["security"]["fields"][0]["applies_detail"]
    assert "manual-control unlock" in detail and "Signing in does not use it" in detail
