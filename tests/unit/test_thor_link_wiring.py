"""Thor link wiring: the config flag, the fail-closed start-up rules, and the real ``lifespan``.

The link is OFF unless ``config/thor_link.yaml`` says so, and once asked for it starts only
if everything it relies on is present: the tractor platform with its safety monitor, a real
key (no public-key fallback outside SIM_MODE), and outside SIM_MODE a geofence. Every refusal
is a ``ThorLinkStartError`` that leaves the backend up, with no socket bound and no task left.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from _tractor_fakes import alta_heard

from backend.src.models.navigation_state import NavigationState
from backend.src.models.thor_link import MAX_UPLINK_HZ, SIM_LINK_KEY
from backend.src.models.tractor_control import EngineState
from backend.src.services.thor_link_wiring import (
    CONFIG_FILE,
    FenceSettings,
    ThorLinkConfigError,
    ThorLinkSettings,
    ThorLinkStartError,
    build_fence,
    load_thor_link_settings,
    start_thor_link,
    stop_thor_link,
)
from backend.src.services.thor_plan_follower import GnssSnapshot
from backend.src.services.tractor_service import TractorControlService

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"
# A real-looking key (the shape of `openssl rand -hex 40`): a repeated byte is refused as weak.
GOOD_KEY = "cd62c6945fb3dcd8326edb3191758be847b21af784c90a8aa6b789ec6a1bd25b8d6696770ddf6b0c"
SQUARE = [(45.0, -93.0), (45.0, -92.999), (45.0009, -92.999), (45.0009, -93.0)]


def _fence() -> FenceSettings:
    return FenceSettings(boundary=SQUARE)


def _settings(**kw) -> ThorLinkSettings:
    base = {
        "enabled": True,
        "thor_host": "127.0.0.1",
        "thor_port": 47999,
        "bind_host": "127.0.0.1",
        "bind_port": 0,
        "geofence": _fence(),
    }
    return ThorLinkSettings(**{**base, **kw})


def _gnss() -> GnssSnapshot:
    return GnssSnapshot(None, None, "none", None)


NAV = SimpleNamespace(navigation_state=NavigationState())  # start_thor_link only stores it


async def _start(tractor, settings, **kw):
    return await start_thor_link(
        tractor, safety_monitor_running=True, gnss=_gnss, nav=NAV, settings=settings, **kw
    )


@pytest.fixture
def tractor():
    t = alta_heard(TractorControlService(config={"enabled": True}))
    t.authorize()
    t.state.engine = EngineState.RUNNING
    return t


@pytest.fixture
def no_key(monkeypatch, tmp_path):
    """No key anywhere: not in the environment and not in a secrets file."""
    monkeypatch.delenv("THOR_LINK_KEY", raising=False)
    monkeypatch.setenv("LAWN_SECRETS_PATH", str(tmp_path / "no-secrets.json"))


@pytest.fixture
def real_key(monkeypatch, tmp_path):
    monkeypatch.setenv("THOR_LINK_KEY", GOOD_KEY)
    monkeypatch.setenv("LAWN_SECRETS_PATH", str(tmp_path / "no-secrets.json"))


# ------------------------------------ the flag ------------------------------------


def test_the_shipped_config_leaves_the_link_off():
    shipped = REPO_CONFIG / CONFIG_FILE
    assert yaml.safe_load(shipped.read_text())["enabled"] is False
    assert load_thor_link_settings(REPO_CONFIG).enabled is False


def test_every_default_is_the_closed_one(tmp_path):
    cfg = load_thor_link_settings(tmp_path)  # no file at all
    assert cfg == ThorLinkSettings()
    assert cfg.enabled is False and cfg.allow_blade is False
    assert cfg.bind_host == "127.0.0.1", "a forgotten bind_host must hear nobody, not everybody"
    assert cfg.require_fix == ["rtk_fixed"] and cfg.geofence is None
    assert cfg.sources() is None  # nothing to allow when there is no Thor configured


async def test_disabled_means_nothing_is_built_bound_or_started(tractor, no_key):
    before = set(asyncio.all_tasks())
    runtime = await _start(tractor, ThorLinkSettings())
    assert runtime is None
    assert set(asyncio.all_tasks()) == before


def test_a_full_config_file_round_trips(tmp_path):
    (tmp_path / CONFIG_FILE).write_text(
        textwrap.dedent(
            """
            enabled: true
            thor_host: 10.1.2.3
            thor_port: 5000
            bind_host: 10.1.2.9
            bind_port: 5001
            allowed_sources: [10.1.2.0/24, 10.9.9.9]
            timeout_s: 0.4
            plan_max_age_s: 0.8
            uplink_hz: 20
            neutral_timeout_s: 0.5
            allow_blade: true
            speed_percent: 30
            require_fix: [rtk_fixed, rtk_float]
            max_position_age_s: 0.7
            geofence:
              margin_m: 1.5
              boundary: [[45.0, -93.0], [45.0, -92.999], [45.0009, -92.999]]
              no_go:
                - [[45.0002, -92.9995], [45.0002, -92.9994], [45.0003, -92.9994]]
            """
        )
    )
    cfg = load_thor_link_settings(tmp_path)
    assert (cfg.thor_host, cfg.thor_port, cfg.bind_host, cfg.bind_port) == (
        "10.1.2.3",
        5000,
        "10.1.2.9",
        5001,
    )
    assert cfg.sources() == ["10.1.2.0/24", "10.9.9.9"]
    assert (cfg.timeout_s, cfg.plan_max_age_s, cfg.uplink_hz) == (0.4, 0.8, 20)
    assert cfg.allow_blade is True and cfg.speed_percent == 30
    assert cfg.require_fix == ["rtk_fixed", "rtk_float"]
    assert cfg.geofence.margin_m == 1.5 and len(cfg.geofence.no_go) == 1


def test_the_allowlist_defaults_to_the_thor_alone_and_any_switches_it_off():
    assert _settings().sources() == ["127.0.0.1"]
    assert _settings(allowed_sources="any").sources() is None
    assert _settings(allowed_sources=["10.0.0.0/24", "10.9.9.9"]).sources() == [
        "10.0.0.0/24",
        "10.9.9.9",
    ]


def test_a_wide_allowlist_entry_is_accepted_only_when_it_is_acknowledged():
    wide = _settings(allowed_sources=["10.0.0.0/8"], allow_wide_sources=True)
    assert wide.sources() == ["10.0.0.0/8"]


BAD_CONFIGS = {
    "unknown key": "enabled: false\nallow_blades: true\n",
    "enabled without a thor": "enabled: true\n",
    "hostname for thor": "enabled: true\nthor_host: thor.local\n",
    "ipv6 bind": "bind_host: '::1'\n",
    "port zero": "thor_port: 0\n",
    "uplink flood": f"uplink_hz: {MAX_UPLINK_HZ + 1}\n",
    "zero timeout": "timeout_s: 0\n",
    "infinite timeout": "timeout_s: .inf\n",
    "not a number timeout": "timeout_s: .nan\n",
    "infinite plan age": "plan_max_age_s: .inf\n",
    "infinite position age": "max_position_age_s: .inf\n",
    "infinite neutral timeout": "neutral_timeout_s: .inf\n",
    "infinite fence margin": (
        "geofence: {margin_m: .inf, boundary: [[45, -93], [45, -92.9], [45.1, -92.9]]}\n"
    ),
    "empty allowlist": "allowed_sources: []\n",
    "bad allowlist word": "allowed_sources: everyone\n",
    "bad allowlist entry": "allowed_sources: [not-an-ip]\n",
    "allowlist entry with host bits": "allowed_sources: [192.168.1.64/24]\n",
    "allowlist matches everyone": "allowed_sources: [0.0.0.0/0]\n",
    "allowlist matches everyone even when wide is allowed": (
        "allow_wide_sources: true\nallowed_sources: [0.0.0.0/0]\n"
    ),
    "allowlist /8 not acknowledged": "allowed_sources: [10.0.0.0/8]\n",
    "none is no fix": "require_fix: [none]\n",
    "no fix at all": "require_fix: []\n",
    "speed zero": "speed_percent: 0\n",
    "two-vertex fence": "geofence: {boundary: [[45.0, -93.0], [45.1, -93.0]]}\n",
    "two-vertex no-go": (
        "geofence:\n"
        "  boundary: [[45, -93], [45, -92.9], [45.1, -92.9]]\n"
        "  no_go: [[[45.01, -92.99], [45.02, -92.99]]]\n"
    ),
    "negative margin": "geofence: {margin_m: -1, boundary: [[45,-93],[45,-92.9],[45.1,-92.9]]}\n",
    "not yaml": "enabled: [unclosed\n",
    "not a mapping": "- enabled\n- true\n",
}


@pytest.mark.parametrize("name", sorted(BAD_CONFIGS))
def test_a_config_that_does_not_validate_is_an_error_never_a_silent_default(tmp_path, name):
    (tmp_path / CONFIG_FILE).write_text(BAD_CONFIGS[name])
    with pytest.raises(ThorLinkConfigError):
        load_thor_link_settings(tmp_path)


async def test_a_broken_config_file_keeps_the_link_off_with_the_reason(
    tractor, tmp_path, monkeypatch
):
    (tmp_path / CONFIG_FILE).write_text("enabled: true\nthor_hots: 1.2.3.4\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    with pytest.raises(ThorLinkStartError, match="thor_hots"):
        await start_thor_link(tractor, safety_monitor_running=True, gnss=_gnss)


def test_an_unusable_fence_is_refused_not_silently_widened():
    one_metre_square = [(45.0, -93.0), (45.0, -92.99998), (45.00001, -92.99998), (45.00001, -93.0)]
    with pytest.raises(ThorLinkStartError, match="geofence"):
        build_fence(FenceSettings(boundary=one_metre_square, margin_m=5.0))
    with pytest.raises(ThorLinkStartError, match="geofence"):
        build_fence(FenceSettings(boundary=[(45.0, -93.0), (45.0, -93.0), (95.0, -93.0)]))


# ------------------------------- refusals at start-up -------------------------------


async def _refused(tractor, match, *, monitor=True, **kw):
    before = set(asyncio.all_tasks())
    with pytest.raises(ThorLinkStartError, match=match):
        await start_thor_link(
            tractor, safety_monitor_running=monitor, gnss=_gnss, nav=NAV, settings=_settings(**kw)
        )
    assert set(asyncio.all_tasks()) == before, "a refused start leaves no task behind"


async def test_it_does_not_start_on_a_platform_without_the_tractor(real_key):
    await _refused(TractorControlService(config={"enabled": False}), "tractor.enabled")


async def test_it_does_not_start_without_the_tilt_and_watchdog_monitor(tractor, real_key):
    await _refused(tractor, "safety monitor", monitor=False)


async def test_outside_sim_there_is_no_link_without_a_key(tractor, monkeypatch, no_key):
    monkeypatch.setenv("SIM_MODE", "0")
    await _refused(tractor, "THOR_LINK_KEY")


async def test_outside_sim_the_public_sim_key_is_refused_even_when_configured(
    tractor, monkeypatch, no_key
):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setenv("THOR_LINK_KEY", SIM_LINK_KEY.hex())
    await _refused(tractor, "SIM_LINK_KEY|SIM_MODE")


@pytest.mark.parametrize("bad", ["not-hex", "ab" * 8, ""])
async def test_a_malformed_or_short_key_never_starts_a_link(tractor, monkeypatch, no_key, bad):
    monkeypatch.setenv("SIM_MODE", "0")
    monkeypatch.setenv("THOR_LINK_KEY", bad)
    await _refused(tractor, "THOR_LINK_KEY|hex|32 bytes")


async def test_outside_sim_a_plan_is_never_accepted_without_a_geofence(
    tractor, monkeypatch, real_key
):
    monkeypatch.setenv("SIM_MODE", "0")
    await _refused(tractor, "geofence", geofence=None)


async def test_a_port_that_is_already_taken_is_a_refusal_not_a_half_started_link(tractor, real_key):
    taken = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    taken.bind(("127.0.0.1", 0))
    try:
        await _refused(tractor, "cannot bind", bind_port=taken.getsockname()[1])
    finally:
        taken.close()


# --------------------------------- a successful start ---------------------------------


async def test_sim_mode_without_a_key_starts_on_the_public_key_and_says_so(
    tractor, monkeypatch, no_key, caplog
):
    monkeypatch.setenv("SIM_MODE", "1")
    runtime = await _start(tractor, _settings(geofence=None))
    try:
        assert runtime is not None and runtime.link._key == SIM_LINK_KEY
        assert "public SIM_LINK_KEY" in caplog.text
    finally:
        await stop_thor_link(runtime)


async def test_a_configured_key_is_the_one_the_link_uses(tractor, real_key):
    runtime = await _start(tractor, _settings())
    try:
        assert runtime.link._key == bytes.fromhex(GOOD_KEY)
        assert runtime.link.safe_hold, "a fresh link holds until the Thor sends a plan"
        st = runtime.status()
        assert st["safe_hold"] and st["hold_reason"] == "no_link" and st["rejected"] == 0
        assert st["follower"]["state"] == "idle" and st["session_id"] == runtime.link.session_id
    finally:
        await stop_thor_link(runtime)


async def test_the_policy_in_the_config_reaches_the_link_and_the_follower(tractor, real_key):
    runtime = await _start(
        tractor,
        _settings(
            allow_blade=True,
            speed_percent=25,
            require_fix=["rtk_fixed", "rtk_float"],
            timeout_s=0.7,
            plan_max_age_s=0.9,
            uplink_hz=20,
            allowed_sources=["10.0.0.0/8"],
            allow_wide_sources=True,
        ),
    )
    try:
        link, follower = runtime.link, runtime.follower
        assert (link._timeout_s, link._plan_max_age_s, link._period) == (0.7, 0.9, 0.05)
        assert [str(n) for n in link._allowed_sources] == ["10.0.0.0/8"]
        assert link._geofence is not None and link._geofence.no_go == ()
        assert follower._cfg.allow_blade is True and follower._cfg.speed_percent == 25
        assert follower._cfg.require_fix == ("rtk_fixed", "rtk_float")
        assert follower._fence is link._geofence
        built = link._build_uplink()
        assert built.model_copy(update={"detector": None, "t_ms": 0}) == (
            follower.build_uplink().model_copy(update={"t_ms": 0})
        )
        assert built.detector.state == "off"  # no camera geometry in this rig: nothing looks
        assert follower._link is link
    finally:
        await stop_thor_link(runtime)


async def test_stopping_is_safe_to_repeat_and_to_skip(tractor, real_key):
    await stop_thor_link(None)
    runtime = await _start(tractor, _settings())
    transport = runtime.link._transport
    await stop_thor_link(runtime)
    await stop_thor_link(runtime)
    assert transport.is_closing() and runtime.follower._task.done()


async def test_status_reports_the_uplink_and_flood_counters(tractor, real_key):
    runtime = await _start(tractor, _settings())
    try:
        st = runtime.status()
        for counter in (
            "uplink_errors",
            "builder_errors",
            "uplinks_degraded",
            "detections_dropped",
        ):
            assert st[counter] == 0, counter
    finally:
        await stop_thor_link(runtime)


# ------------------------- the lifespan hooks, flag off -------------------------


def _app(**state):
    return SimpleNamespace(state=SimpleNamespace(**state))


async def test_with_the_flag_off_the_lifespan_hook_changes_nothing(monkeypatch, tmp_path, tractor):
    """The proof that the port is inert by default: no key lookup, no link, no follower, no
    socket, no task, nothing attached to the tractor or to navigation, one INFO line."""
    import backend.src.services.thor_link_wiring as wiring
    from backend.src.services import tractor_service as tractor_module
    from backend.src.services.navigation_service import NavigationService

    def must_not_run(*_a, **_k):
        raise AssertionError("built or looked up with the flag off")

    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))  # no thor_link.yaml: off
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    monkeypatch.setattr(wiring, "resolve_link_key", must_not_run)
    monkeypatch.setattr(wiring, "ThorLinkService", must_not_run)
    monkeypatch.setattr(wiring, "ThorPlanFollower", must_not_run)
    monkeypatch.setattr(NavigationService, "get_instance", must_not_run)
    permits, limiter = list(tractor._blade_permits), tractor.motion_limiter
    authorized, levers = (
        tractor.state.authorized,
        (tractor.state.left_lever, tractor.state.right_lever),
    )
    before = set(asyncio.all_tasks())
    app = _app(tractor_safety=None)
    for body in (None, "enabled: false\n"):
        if body is not None:
            (tmp_path / CONFIG_FILE).write_text(body)
        await wiring.start_thor_link_for_app(app)
        assert app.state.thor_link is None and app.state.thor_link_error is None
        assert set(asyncio.all_tasks()) == before
        await wiring.stop_thor_link_for_app(app)
    assert tractor._blade_permits == permits and tractor.motion_limiter is limiter
    assert tractor.state.authorized == authorized
    assert (tractor.state.left_lever, tractor.state.right_lever) == levers


async def test_the_shipped_config_through_the_lifespan_hook_starts_nothing(monkeypatch, tractor):
    import backend.src.services.thor_link_wiring as wiring
    from backend.src.services import tractor_service as tractor_module

    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(REPO_CONFIG))
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    app = _app(tractor_safety=None)
    await wiring.start_thor_link_for_app(app)
    assert app.state.thor_link is None and app.state.thor_link_error is None


async def test_an_enabled_link_without_a_running_safety_monitor_is_refused_and_recorded(
    monkeypatch, tmp_path, tractor, real_key, caplog
):
    import backend.src.services.thor_link_wiring as wiring
    from backend.src.services import tractor_service as tractor_module

    (tmp_path / CONFIG_FILE).write_text("enabled: true\nthor_host: 127.0.0.1\nbind_port: 0\n")
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(tractor_module, "_tractor_service", tractor)
    # A TractorSafety whose objects exist but did not start is not a running monitor.
    safety = SimpleNamespace(
        watchdog=SimpleNamespace(running=False), monitor=SimpleNamespace(running=False)
    )
    app = _app(tractor_safety=safety)
    with caplog.at_level(logging.CRITICAL):
        await wiring.start_thor_link_for_app(app)
    assert app.state.thor_link is None and "safety monitor" in app.state.thor_link_error
    records = [r for r in caplog.records if "Thor link NOT started" in r.getMessage()]
    assert len(records) == 1 and not records[0].exc_info


@pytest.mark.parametrize(
    ("failure", "keeps_traceback"),
    [(RuntimeError("a bug, not a refusal"), True), (ThorLinkStartError("refused: no key"), False)],
)
async def test_the_hook_keeps_the_traceback_of_a_bug_but_not_of_a_plain_refusal(
    monkeypatch, caplog, failure, keeps_traceback
):
    import backend.src.services.thor_link_wiring as wiring

    async def failing_start(*_a, **_k):
        raise failure

    monkeypatch.setattr(wiring, "start_thor_link", failing_start)
    app = _app(tractor_safety=None)
    with caplog.at_level(logging.CRITICAL):
        await wiring.start_thor_link_for_app(app)
    assert app.state.thor_link is None and str(failure) in app.state.thor_link_error
    records = [r for r in caplog.records if "Thor link NOT started" in r.getMessage()]
    assert len(records) == 1
    assert bool(records[0].exc_info) is keeps_traceback


async def test_the_running_check_follows_the_tilt_monitors_lifecycle():
    """Started: running. Stopped: not. A task that crashed: not. The watchdog is needed too."""
    import contextlib

    from backend.src.safety.tractor_safety_monitor import TractorSafetyMonitor
    from backend.src.safety.watchdog import SAFETY_MONITOR_SOURCE
    from backend.src.services.thor_link_wiring import tractor_safety_running

    async def level():
        return 0.0, 0.0

    def monitor(watchdog=None):
        return TractorSafetyMonitor(
            TractorControlService(config={"enabled": False}),
            watchdog,
            tilt_threshold_degrees=30.0,
            trigger_manager=SimpleNamespace(trigger_tilt=lambda *_: False, clear_tilt=lambda: 0),
            imu_reader=level,
            poll_interval_s=0.005,
        )

    running_watchdog = SimpleNamespace(running=True)
    tilt = monitor()
    safety = SimpleNamespace(watchdog=running_watchdog, monitor=tilt)
    assert not tilt.running and not tractor_safety_running(safety)  # built, not started

    await tilt.start()
    assert tilt.running and tractor_safety_running(safety)
    assert not tractor_safety_running(SimpleNamespace(watchdog=None, monitor=tilt))
    assert not tractor_safety_running(
        SimpleNamespace(watchdog=SimpleNamespace(running=False), monitor=tilt)
    )

    await tilt.stop()
    assert not tilt.running and not tractor_safety_running(safety)

    def broken_heartbeat(_source):
        raise RuntimeError("the monitor loop died")

    crashing = monitor(
        SimpleNamespace(required_sources={SAFETY_MONITOR_SOURCE}, heartbeat=broken_heartbeat)
    )
    await crashing.start()
    for _ in range(200):
        if not crashing.running:
            break
        await asyncio.sleep(0.005)
    assert not crashing.running
    assert not tractor_safety_running(SimpleNamespace(watchdog=running_watchdog, monitor=crashing))
    with contextlib.suppress(RuntimeError):  # collect the crashed task
        await crashing.stop()
    assert not tractor_safety_running(None)
