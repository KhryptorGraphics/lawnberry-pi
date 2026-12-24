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


def test_a_page_can_be_reloaded_every_second_and_a_flood_is_refused(monkeypatch):
    """The shipped limit. Opening a page of the web UI asks for about 15 things at once."""
    from backend.src.middleware import rate_limiting

    clock = [1000.0]
    for name in ("RATE", "BURST", "EXEMPT", "OVERRIDES"):
        monkeypatch.delenv(f"GLOBAL_RATE_LIMIT_{name}", raising=False)
    monkeypatch.setattr(rate_limiting.time, "monotonic", lambda: clock[0])
    client = TestClient(create_app())
    for _ in range(4):
        assert {client.get("/ping").status_code for _ in range(15)} == {200}
        clock[0] += 1.0
    assert 429 in {client.get("/ping").status_code for _ in range(100)}


# --- Review finding 2: the E-stop must never be rate limited; driving has its own budget ---

SAFE_PATHS = [
    "/api/v2/tractor/emergency-stop",
    "/api/v2/control/emergency",
    "/api/v2/control/emergency-stop",
    "/api/v2/tractor/stop-engine",
    "/api/v2/tractor/revoke",
    "/api/v2/tractor/revoke",
]
DRIVE_PATHS = [
    "/api/v2/tractor/left-lever",
    "/api/v2/tractor/right-lever",
    "/api/v2/tractor/throttle",
]
BLADE = "/api/v2/tractor/blade"


def _tractor_app(monkeypatch, clock, exempt=None):
    """The real middleware with a small general budget, in front of stand-in routes."""
    from backend.src.middleware import rate_limiting

    monkeypatch.setenv("GLOBAL_RATE_LIMIT_RATE", "2")
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_BURST", "20")
    if exempt is None:
        monkeypatch.delenv("GLOBAL_RATE_LIMIT_EXEMPT", raising=False)
    else:
        monkeypatch.setenv("GLOBAL_RATE_LIMIT_EXEMPT", exempt)
    monkeypatch.delenv("GLOBAL_RATE_LIMIT_OVERRIDES", raising=False)
    monkeypatch.setattr(rate_limiting.time, "monotonic", lambda: clock[0])
    app = create_app()
    for path in [*SAFE_PATHS, *DRIVE_PATHS, BLADE]:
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
        if client.post(BLADE).status_code != 200:
            refused.append((clock[0], BLADE))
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
        assert client.post(BLADE).status_code == 200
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


# ---- SEC-03 / SEC3-15 M15: the client cannot choose its bucket; the table is bounded ----


async def test_the_bucket_table_never_grows_past_its_shipped_cap_and_keeps_the_newest():
    """M15: distinct clients, each with a bucket that is not full again, were kept for ever."""
    from backend.src.middleware.rate_limiting import GlobalRateLimiter

    cap = GlobalRateLimiter.MAX_BUCKETS
    assert cap <= 10_000  # a bound that is small enough to mean something on a Pi
    limiter = GlobalRateLimiter(FastAPI(), refill_rate_per_sec=0.1, burst=20)
    peers = cap + cap // 2
    for i in range(peers):
        allowed, _ = await limiter._consume_token(f"peer-{i}|", 0.1, 20)
        assert allowed
    assert len(limiter._buckets) <= cap + 1
    assert f"peer-{peers - 1}|" in limiter._buckets and "peer-0|" not in limiter._buckets


def _peer_client(monkeypatch, peer: str, *, burst: str = "3") -> TestClient:
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_RATE", "0.1")
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_BURST", burst)
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_EXEMPT", "/health")
    monkeypatch.delenv("GLOBAL_RATE_LIMIT_OVERRIDES", raising=False)
    monkeypatch.delenv("LAWN_BERRY_TRUSTED_PROXIES", raising=False)
    return TestClient(create_app(), client=(peer, 40000))


def test_a_rotating_client_id_header_does_not_mint_fresh_buckets(monkeypatch):
    """SEC-03: the bucket was keyed on the client-chosen ``X-Client-Id``."""
    client = _peer_client(monkeypatch, "203.0.113.9")
    codes = [
        client.get("/ping", headers={"X-Client-Id": f"fresh-{n}"}).status_code for n in range(6)
    ]
    assert codes == [200, 200, 200, 429, 429, 429], codes


def test_an_undeclared_forwarded_for_header_does_not_mint_fresh_buckets(monkeypatch):
    client = _peer_client(monkeypatch, "127.0.0.1")
    codes = [
        client.get("/ping", headers={"X-Forwarded-For": f"198.51.100.{n}"}).status_code
        for n in range(6)
    ]
    assert codes.count(429) == 3, codes


def test_two_peers_do_not_share_a_bucket(monkeypatch):
    first = _peer_client(monkeypatch, "203.0.113.9", burst="2")
    second = TestClient(first.app, client=("203.0.113.10", 40000))
    a = [first.get("/ping").status_code for _ in range(4)]
    b = [second.get("/ping").status_code for _ in range(2)]
    assert a == [200, 200, 429, 429] and b == [200, 200], (a, b)


def test_a_global_ipv6_client_is_one_bucket_per_64(monkeypatch):
    first = _peer_client(monkeypatch, "2606:4700:4700:1::9", burst="2")
    rotated = TestClient(first.app, client=("2606:4700:4700:1::a", 40000))
    assert [first.get("/ping").status_code for _ in range(2)] == [200, 200]
    assert rotated.get("/ping").status_code == 429


def test_the_estop_exemption_holds_under_a_root_path(monkeypatch):
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_RATE", "0.1")
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_BURST", "1")
    app = FastAPI()
    register_global_rate_limiter(app)

    @app.post("/api/v2/tractor/emergency-stop")
    def stop():
        return {"stopped": True}

    client = TestClient(app, root_path="/lawnberry")
    codes = [client.post("/lawnberry/api/v2/tractor/emergency-stop").status_code for _ in range(5)]
    assert codes == [200] * 5


def test_the_deadman_resend_pace_is_never_throttled(monkeypatch):
    """F06: the tractor page sends one write per 150 ms per client, held channels re-sent inside
    the command-deadman hold; a 429 on a refresh lets the hold lapse. A minute of that pace, on
    a client whose general budget is spent, must never be refused."""
    clock = [1000.0]
    client = _tractor_app(monkeypatch, clock)
    _exhaust(client)
    refused = []
    for n in range(400):  # 60 s at one write per 150 ms
        path = DRIVE_PATHS[n % 3]
        if client.post(path).status_code != 200:
            refused.append((clock[0], path))
        clock[0] += 0.15
    assert refused == []


# ---- One tractor-command bucket per peer; GET polling stays in the default bucket ----
#
# The tractor page sends every lever and throttle write through one serial queue
# (frontend useCommandSender): at most one write per SEND_INTERVAL (150 ms), and a held
# channel is re-sent every RESEND (500 ms) inside the backend's command deadman. A 429 on a
# re-send lets the hold lapse and the mower returns to neutral: driving stalls.

SEND_INTERVAL_S = 0.15
RESEND_S = 0.5
TRACTOR_STATE = "/api/v2/tractor/state"
COMMAND_PATHS = [
    *DRIVE_PATHS,
    "/api/v2/tractor/command",
    "/api/v2/tractor/blade",
    "/api/v2/tractor/authorize",
    BLADE,
]


def _command_app(monkeypatch, clock):
    """Production defaults (2 req/s, burst 20) in front of stand-in tractor routes."""
    client = _tractor_app(monkeypatch, clock)
    app = client.app
    for path in COMMAND_PATHS:
        if path not in (*DRIVE_PATHS, BLADE):
            app.post(path)(lambda: {"ok": True})
    app.get(TRACTOR_STATE)(lambda: {"ok": True})
    return client


def _held_levers_and_throttle(client, clock, seconds, *, poll_every_s=None, also=None):
    """Both levers and the throttle held: each channel re-sent every RESEND_S, the queue
    sending at most one write per SEND_INTERVAL_S. Returns every refused request."""
    refused = []
    due = {path: clock[0] for path in DRIVE_PATHS}
    next_send = next_poll = clock[0]
    end = clock[0] + seconds
    step = 0.05
    while clock[0] < end:
        if clock[0] >= next_send:
            path = min(due, key=due.get)
            if due[path] <= clock[0]:
                if client.post(path).status_code != 200:
                    refused.append((round(clock[0], 2), path))
                due[path] = clock[0] + RESEND_S
                next_send = clock[0] + SEND_INTERVAL_S
        if poll_every_s is not None and clock[0] >= next_poll:
            for poll in (TRACTOR_STATE, "/ping"):
                if client.get(poll).status_code != 200:
                    refused.append((round(clock[0], 2), poll))
            next_poll = clock[0] + poll_every_s
        if also is not None:
            refused += also(clock[0])
        clock[0] += step
    return refused


def test_holding_both_levers_and_the_throttle_while_polling_is_never_refused(monkeypatch):
    """(1) Ten seconds of the page's real worst case: three held channels re-sent at RESEND,
    tractor state and a dashboard endpoint polled every second. No command may get a 429."""
    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    refused = _held_levers_and_throttle(client, clock, 10.0, poll_every_s=1.0)
    assert refused == []


def test_driving_at_the_queue_ceiling_is_never_refused(monkeypatch):
    """The ceiling of one page: a write every SEND_INTERVAL (the queue never goes faster) and a
    blade command every 250 ms on top, for a minute. Margin, not the typical case."""
    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    refused = []
    next_extra = clock[0]
    for n in range(int(60 / SEND_INTERVAL_S)):
        if client.post(DRIVE_PATHS[n % 3]).status_code != 200:
            refused.append((clock[0], "lever"))
        while next_extra <= clock[0]:
            if client.post(BLADE).status_code != 200:
                refused.append((clock[0], BLADE))
            next_extra += 0.25
        clock[0] += SEND_INTERVAL_S
    assert refused == []


def test_a_command_flood_is_still_refused_with_retry_after(monkeypatch):
    """(2) An allowance, not an exemption: far beyond the sized rate, commands get 429."""
    from backend.src.middleware.rate_limiting import TRACTOR_COMMAND_BURST, TRACTOR_COMMAND_RATE

    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    # All at one instant: the burst and not one more.
    codes = [client.post(DRIVE_PATHS[n % 3]).status_code for n in range(TRACTOR_COMMAND_BURST + 5)]
    assert codes.count(200) == TRACTOR_COMMAND_BURST and codes[-1] == 429
    refused = client.post("/api/v2/tractor/command")
    assert refused.status_code == 429  # every command route draws on the same bucket
    assert int(refused.headers["Retry-After"]) >= 1
    # Sustained at four times the sized rate: most of it is refused.
    sent = refused_n = 0
    for _ in range(int(TRACTOR_COMMAND_RATE * 4 * 10)):  # 10 s
        sent += 1
        refused_n += client.post(DRIVE_PATHS[0]).status_code == 429
        clock[0] += 1 / (TRACTOR_COMMAND_RATE * 4)
    assert refused_n >= sent // 2


def test_polling_cannot_starve_commands(monkeypatch):
    """(3a) A client that has used up its polling budget (tractor state included) can still
    drive: live-read polling draws on its own bucket, not on the default one."""
    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    while client.get(TRACTOR_STATE).status_code == 200:
        pass
    # The poll is what gets refused. Before /api/v2/tractor/state had its own allowance this
    # request drained the default bucket; now the default bucket - and a health probe with it -
    # is untouched, which is the property this test exists to protect.
    assert client.get(TRACTOR_STATE).status_code == 429
    assert client.get("/ping").status_code == 200
    for path in COMMAND_PATHS:
        assert client.post(path).status_code == 200, path


def test_live_read_allowance_is_sized(monkeypatch):
    """(3a') The live-read bucket is 20/s with a burst of 60, and that number is a contract.

    It is an allowance for the pipes that poll the mower at a few hertz, not an exemption: the
    61st read at one instant is refused, and the refusal stays inside this bucket. The sensor
    reads draw on it; ``/tractor/state`` has its own larger one (the 20 Hz safety monitor).
    """
    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    client.app.get("/api/v2/sensors")(lambda: {"ok": True})
    codes = [client.get("/api/v2/sensors").status_code for _ in range(62)]
    assert codes[:60] == [200] * 60, codes[:61]
    assert codes[60] == 429
    assert client.get("/ping").status_code == 200  # the default bucket is untouched


def test_commands_cannot_drain_polling(monkeypatch):
    """(3b) A client that has used up its command budget still reads the mower's state."""
    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    while client.post(DRIVE_PATHS[0]).status_code == 200:
        pass
    assert client.post(BLADE).status_code == 429  # one command bucket for every command
    assert client.get(TRACTOR_STATE).status_code == 200
    assert client.get("/ping").status_code == 200


def test_the_command_bucket_is_per_peer(monkeypatch):
    clock = [1000.0]
    first = _command_app(monkeypatch, clock)
    second = TestClient(first.app, client=("203.0.113.10", 40000))
    while first.post(DRIVE_PATHS[0]).status_code == 200:
        pass
    assert second.post(DRIVE_PATHS[0]).status_code == 200


def test_the_stop_exemptions_are_unchanged(monkeypatch):
    """(4) Exactly the same exempt stop routes, and they pass with the command bucket spent."""
    from backend.src.middleware.rate_limiting import SAFE_DIRECTION_PATHS

    assert set(SAFE_PATHS) == SAFE_DIRECTION_PATHS
    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    _exhaust(client)
    while client.post(DRIVE_PATHS[0]).status_code == 200:
        pass
    for path in SAFE_PATHS:
        for _ in range(60):
            assert client.post(path).status_code == 200, path


def test_an_env_override_still_replaces_a_command_route(monkeypatch):
    """GLOBAL_RATE_LIMIT_OVERRIDES keeps working: the operator's entry for a path wins and
    gives that path its own bucket."""
    clock = [1000.0]
    client = _command_app(monkeypatch, clock)
    from backend.src.middleware import rate_limiting

    monkeypatch.setenv("GLOBAL_RATE_LIMIT_OVERRIDES", "/api/v2/tractor/blade:0.1:2")
    monkeypatch.setattr(rate_limiting.time, "monotonic", lambda: clock[0])
    app = create_app()
    for path in COMMAND_PATHS:
        app.post(path)(lambda: {"ok": True})
    client = TestClient(app)
    codes = [client.post("/api/v2/tractor/blade").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.post(DRIVE_PATHS[0]).status_code == 200  # the group is untouched


def test_tractor_state_polling_has_its_own_20hz_bucket(monkeypatch):
    """The safety monitor polls GET /tractor/state at 20 Hz. It must not be
    limited by the general bucket nor share the command group's budget."""
    from backend.src.middleware import rate_limiting

    clock = [1000.0]
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_RATE", "2")
    monkeypatch.setenv("GLOBAL_RATE_LIMIT_BURST", "20")
    monkeypatch.delenv("GLOBAL_RATE_LIMIT_EXEMPT", raising=False)
    monkeypatch.delenv("GLOBAL_RATE_LIMIT_OVERRIDES", raising=False)
    monkeypatch.setattr(rate_limiting.time, "monotonic", lambda: clock[0])
    app = create_app()
    app.get("/api/v2/tractor/state")(lambda: {"ok": True})
    for path in DRIVE_PATHS:
        app.post(path)(lambda: {"ok": True})
    client = TestClient(app)

    _exhaust(client)  # the default bucket is spent
    while client.post(DRIVE_PATHS[0]).status_code == 200:
        pass  # the command group is spent too
    # The state has its own 30/s burst 90 allowance: 60 polls (3 s at 20 Hz) pass.
    for _ in range(60):
        assert client.get("/api/v2/tractor/state").status_code == 200
    assert client.post(DRIVE_PATHS[0]).status_code == 429  # still its own bucket
