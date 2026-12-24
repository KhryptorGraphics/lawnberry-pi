import httpx
import pytest
from fastapi import FastAPI, Request

from backend.src.core.context import MAX_CORRELATION_ID_LENGTH, sanitize_correlation_id
from backend.src.middleware.security import SecurityMiddleware, _default_allowed_origins


class FakeTime:
    def __init__(self, start: float = 1_000.0) -> None:
        self.value = start

    def advance(self, seconds: float) -> None:
        self.value += seconds

    def time(self) -> float:
        return self.value


@pytest.mark.asyncio
async def test_successful_requests_do_not_consume_attempt_quota(monkeypatch):
    app = FastAPI()
    middleware = SecurityMiddleware(
        app,
        rate_limit_window_seconds=60,
        rate_limit_max_attempts=3,
        lockout_failures=3,
        lockout_seconds=60,
    )
    fake_time = FakeTime()
    monkeypatch.setattr("backend.src.middleware.security.time.time", fake_time.time)

    client_key = "client-a"

    # First attempt succeeds
    assert await middleware._preprocess_rate_limit(client_key) is None
    await middleware._postprocess_rate_limit(client_key, 200)

    # Attempts deque should be cleared for successful logins
    assert client_key not in middleware._attempts

    # A subsequent request within the window should still be allowed
    fake_time.advance(10)
    assert await middleware._preprocess_rate_limit(client_key) is None


@pytest.mark.asyncio
async def test_failed_attempts_trigger_rate_limit(monkeypatch):
    app = FastAPI()
    middleware = SecurityMiddleware(
        app,
        rate_limit_window_seconds=30,
        rate_limit_max_attempts=3,
        lockout_failures=99,
        lockout_seconds=60,
    )
    fake_time = FakeTime()
    monkeypatch.setattr("backend.src.middleware.security.time.time", fake_time.time)

    client_key = "client-b"

    for _ in range(3):
        assert await middleware._preprocess_rate_limit(client_key) is None
        await middleware._postprocess_rate_limit(client_key, 401)
        fake_time.advance(1)

    response = await middleware._preprocess_rate_limit(client_key)
    assert response is not None
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0

    fake_time.advance(35)
    assert await middleware._preprocess_rate_limit(client_key) is None


@pytest.mark.asyncio
async def test_successful_auth_resets_failure_state(monkeypatch):
    app = FastAPI()
    middleware = SecurityMiddleware(
        app,
        rate_limit_window_seconds=45,
        rate_limit_max_attempts=3,
        lockout_failures=99,
        lockout_seconds=60,
    )
    fake_time = FakeTime()
    monkeypatch.setattr("backend.src.middleware.security.time.time", fake_time.time)

    client_key = "client-c"

    # Two failed attempts should be counted
    for _ in range(2):
        assert await middleware._preprocess_rate_limit(client_key) is None
        await middleware._postprocess_rate_limit(client_key, 401)
        fake_time.advance(1)

    # Successful attempt clears counters
    assert await middleware._preprocess_rate_limit(client_key) is None
    await middleware._postprocess_rate_limit(client_key, 200)

    assert client_key not in middleware._attempts
    assert client_key not in middleware._failures
    assert client_key not in middleware._lockout_until

    fake_time.advance(5)
    assert await middleware._preprocess_rate_limit(client_key) is None


# ---- SEC20-14: the caller cannot pick a hostile correlation id; CORS names only the UI ----


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("req-123_ABC.xyz:9", True),
        ("0123456789abcdef0123456789abcdef", True),
        ("A" * MAX_CORRELATION_ID_LENGTH, True),
        ("A" * (MAX_CORRELATION_ID_LENGTH + 1), False),
        ("A" * 5000, False),
        ("has space", False),
        ('quote"inside', False),
        ("<script>alert(1)</script>", False),
        ("new\nline", False),
        ("", False),
        ("   ", False),
        (None, False),
    ],
)
def test_a_correlation_id_is_kept_only_when_short_and_plain(value, kept):
    assert (sanitize_correlation_id(value) is not None) is kept


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["X-Correlation-ID", "X-Request-ID"])
async def test_the_caller_cannot_choose_a_long_or_hostile_correlation_id(header):
    from backend.src.main import app

    transport = httpx.ASGITransport(app=app, client=("203.0.113.9", 4321))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        long = await client.get("/healthz", headers={header: "A" * 5000})
        hostile = await client.get("/healthz", headers={header: '<b>"x"</b>'})
        fine = await client.get("/healthz", headers={header: "req-42"})
    for response in (long, hostile):
        echoed = response.headers["X-Correlation-ID"]
        assert len(echoed) <= MAX_CORRELATION_ID_LENGTH and echoed.isalnum(), echoed
    assert fine.headers["X-Correlation-ID"] == "req-42"


def test_the_default_cors_origins_are_the_uis_own(monkeypatch):
    monkeypatch.delenv("LAWN_BERRY_ALLOWED_ORIGINS", raising=False)
    assert _default_allowed_origins() == ["http://localhost:3000", "http://127.0.0.1:3000"]
    monkeypatch.setenv("LAWN_BERRY_ALLOWED_ORIGINS", "https://a.example, https://b.example ,")
    assert _default_allowed_origins() == ["https://a.example", "https://b.example"]


@pytest.mark.asyncio
async def test_the_real_app_grants_cors_to_its_own_origin_only():
    from backend.src.main import app

    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization",
    }
    login = "/api/v2/auth/login"
    transport = httpx.ASGITransport(app=app, client=("203.0.113.9", 4321))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ours = await client.options(login, headers={"Origin": "http://localhost:3000", **preflight})
        external = await client.options(
            login, headers={"Origin": "https://app.lawnberry.ai", **preflight}
        )
        evil = await client.options(login, headers={"Origin": "https://evil.example", **preflight})
    assert ours.headers.get("access-control-allow-origin") == "http://localhost:3000"
    for refused in (external, evil):
        assert refused.status_code == 400  # starlette's "Disallowed CORS origin"
        assert "access-control-allow-origin" not in refused.headers


def test_the_auth_limiter_counts_the_client_address_not_a_header(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.delenv("LAWN_BERRY_TRUSTED_PROXIES", raising=False)
    middleware = SecurityMiddleware(FastAPI())
    scope = {"type": "http", "headers": [(b"x-client-id", b"mine")], "client": ("203.0.113.9", 1)}
    assert middleware._client_identifier(Request(scope)) == "ip:203.0.113.9"
