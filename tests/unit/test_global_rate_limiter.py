from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.src.middleware.rate_limiting import register_global_rate_limiter


def create_app():
    app = FastAPI()
    register_global_rate_limiter(app)

    @app.get("/ping")
    def ping():
        return {"ok": True}

    return app


def test_rate_limiter_allows_burst_then_limits(monkeypatch):
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_RATE", "0.1")
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_BURST", "3")
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_EXEMPT", "/health")
    app = create_app()
    client = TestClient(app)

    # 3 allowed
    for _ in range(3):
        r = client.get("/ping")
        assert r.status_code == 200
    # 4th should be limited
    r = client.get("/ping")
    assert r.status_code == 429
    assert r.json()["detail"] == "Too many requests"


# --- Review finding 2: the E-stop must never be rate limited; driving has its own budget ---

SAFE_PATHS = [
    "/api/v2/tractor/emergency-stop",
    "/api/v2/control/emergency",
    "/api/v2/control/emergency-stop",
    "/api/v2/tractor/stop-engine",
    "/api/v2/tractor/revoke",
    "/api/v2/tractor/starter/stop",
]
DRIVE_PATHS = [
    "/api/v2/tractor/left-lever",
    "/api/v2/tractor/right-lever",
    "/api/v2/tractor/throttle",
]
KEEPALIVE = "/api/v2/tractor/starter/keepalive"


def _tractor_app(monkeypatch, clock, exempt=None):
    """The real middleware, production defaults, in front of stand-in routes."""
    from backend.src.middleware import rate_limiting

    monkeypatch.setenv("GLOBAL_RATE_LIMIT_RATE", "2")
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_BURST", "20")
    if exempt is None:
        monkeypatch.delenv("GLOBAL_RATE_LIMIT_EXEMPT", raising=False)
    else:
        monkeypatch.setenv("GLOBAL_RATE_LIMIT_EXEMPT", exempt)
    monkeypatch.delenv("GLOBAL_RATE_LIMIT_OVERRIDES", raising=False)
    monkeypatch.setattr(rate_limiting.time, "time", lambda: clock[0])
    app = create_app()
    for path in [*SAFE_PATHS, *DRIVE_PATHS, KEEPALIVE]:
        app.post(path)(lambda: {"ok": True})
    return TestClient(app)


def _exhaust(client):
    while client.get("/ping").status_code == 200:
        pass
    assert client.get("/ping").status_code == 429


def test_safe_direction_routes_are_never_rate_limited(monkeypatch):
    clock = [1000.0]
    client = _tractor_app(monkeypatch, clock)
    _exhaust(client)  # this client has no budget left at all
    for path in SAFE_PATHS:
        for _ in range(60):  # a panicking operator hammering the button
            assert client.post(path).status_code == 200, path


def test_the_exempt_env_override_cannot_unexempt_the_stop(monkeypatch):
    clock = [1000.0]
    client = _tractor_app(monkeypatch, clock, exempt="/health")
    _exhaust(client)
    for path in SAFE_PATHS:
        assert client.post(path).status_code == 200, path


def test_a_minute_of_driving_is_never_throttled(monkeypatch):
    """Starter keepalive every 250 ms plus the three lever/throttle channels at the
    dashboard's coalescing interval (one write per 650 ms), on an exhausted client."""
    clock = [1000.0]
    client = _tractor_app(monkeypatch, clock)
    _exhaust(client)
    refused = []
    next_lever, lever_i = clock[0], 0
    for _ in range(240):  # 60 s in 250 ms steps
        if client.post(KEEPALIVE).status_code != 200:
            refused.append((clock[0], KEEPALIVE))
        while next_lever <= clock[0]:
            path = DRIVE_PATHS[lever_i % 3]
            lever_i += 1
            next_lever += 0.65
            if client.post(path).status_code != 200:
                refused.append((clock[0], path))
        clock[0] += 0.25
    assert refused == []


def test_driving_does_not_spend_the_general_budget(monkeypatch):
    clock = [1000.0]
    client = _tractor_app(monkeypatch, clock)
    for _ in range(25):  # more than the general burst of 20
        assert client.post(KEEPALIVE).status_code == 200
        assert client.post(DRIVE_PATHS[0]).status_code == 200
    assert client.get("/ping").status_code == 200  # untouched


def test_driving_routes_are_still_limited(monkeypatch):
    clock = [1000.0]
    client = _tractor_app(monkeypatch, clock)
    codes = {client.post(DRIVE_PATHS[0]).status_code for _ in range(500)}
    assert 429 in codes  # an allowance, not an exemption


# --- /api/v2/nav/mode is a stop route only when it carries EMERGENCY_STOP ---

NAV_MODE = "/api/v2/nav/mode"


def _live_limiter(real_app):
    """The GlobalRateLimiter instance inside the real app's built middleware stack."""
    from backend.src.middleware.rate_limiting import GlobalRateLimiter

    layer = real_app.middleware_stack or real_app.build_middleware_stack()
    real_app.middleware_stack = layer
    while layer is not None and not isinstance(layer, GlobalRateLimiter):
        layer = getattr(layer, "app", None)
    assert layer is not None, "the real app has no global rate limiter"
    return layer


def test_nav_mode_emergency_stop_is_never_rate_limited_other_modes_are(monkeypatch):
    """Through the REAL app and its whole middleware stack, not a stand-in route."""
    from backend.src.main import app as real_app
    from backend.src.safety.estop_handler import estop_active, unlatch_estop

    limiter = _live_limiter(real_app)
    monkeypatch.setattr(limiter, "_rate", 0.1)  # the instance is built at import:
    monkeypatch.setattr(limiter, "_burst", 3)  # the environment is read only then
    monkeypatch.setattr(limiter, "_buckets", {})
    client = TestClient(real_app)  # no lifespan: only the routes and the middleware

    codes = [client.get("/api/v2/nav/status").status_code for _ in range(6)]
    assert codes[-1] == 429 and 200 in codes  # this client has no budget left

    for _ in range(20):
        unlatch_estop()
        stop = client.post(NAV_MODE, json={"mode": "EMERGENCY_STOP"})
        assert stop.status_code == 200 and stop.json()["status"] == "emergency_stop"
        assert estop_active()  # the real route ran: the shared latch is set
    assert client.post(NAV_MODE, json={"mode": "AUTO"}).status_code == 429
    assert client.post(NAV_MODE, json=["EMERGENCY_STOP"]).status_code == 429
    unlatch_estop()
    # Not JSON: refused (the real stack answers 415 before the limiter's 429) and no stop.
    assert client.post(NAV_MODE, content=b"not json").status_code in (415, 429)
    assert not estop_active()
