"""Green / amber / red verdicts with their reason, for the Overview."""

from __future__ import annotations

OK, WARN, ERROR = "ok", "warn", "error"


def _item(name: str, level: str, reason: str, tab: str) -> dict:
    return {"name": name, "level": level, "reason": reason, "tab": tab}


def halow_verdict(summary: dict) -> dict:
    if not summary.get("setup"):
        return _item("HaLow link", ERROR, "not set up: no watchdog state", "halow")
    state = summary.get("state")
    if state is None:
        return _item("HaLow link", ERROR, summary.get("error") or "state unreadable", "halow")
    if state["stale"]:
        return _item("HaLow link", WARN, "the watchdog has stopped updating its state", "halow")
    if not state["associated"]:
        return _item("HaLow link", ERROR, state.get("last_event") or "not associated", "halow")
    if not state["ipv4"]:
        return _item("HaLow link", WARN, "associated but no IPv4 address", "halow")
    if state["gateway_reachable"] is False:
        return _item("HaLow link", WARN, "associated, but the gateway does not answer over halow0", "halow")
    signal = f", {state['signal_dbm']} dBm" if state.get("signal_dbm") is not None else ""
    return _item("HaLow link", OK, f"associated to {state['ssid']}{signal}, gateway reachable", "halow")


def imu_verdict(status: dict | None) -> dict:
    if status is None:
        return _item("IMU", ERROR, "the sampler is not loaded", "imu")
    if status["state"] != "running":
        return _item("IMU", ERROR, status["error"] or status["state"], "imu")
    rate = status["rate"]
    measured = rate["measured_hz"]
    if measured is None:
        return _item("IMU", WARN, "starting", "imu")
    text = f"{measured:.1f} Hz of {rate['nominal_hz']} Hz"
    if measured < 0.9 * rate["nominal_hz"]:
        return _item("IMU", WARN, f"sampling slower than configured: {text}", "imu")
    if rate["dropped"]:
        return _item("IMU", WARN, f"{text}; {rate['dropped']} samples dropped since start", "imu")
    heading = status.get("heading_state") or {}
    if heading.get("level") == WARN:
        return _item("IMU", WARN, f"{text}; heading: {heading['text']}", "imu")
    return _item("IMU", OK, f"{text}, no dropped samples", "imu")


def network_verdict(routes: list[dict]) -> dict:
    if not routes:
        return _item("Network", ERROR, "no default route", "network")
    first = routes[0]
    return _item("Network", OK, f"default route via {first['device']} (metric {first['metric']}); "
                                f"{len(routes)} default route(s)", "network")


def services_verdict(units: list[dict]) -> dict:
    failed = [u["unit"] for u in units if u["installed"] and u["state"] == "failed"]
    missing = [u["unit"] for u in units if not u["installed"]]
    # oneshot units (halow-overlay, alta-i2c-ao) report active (exited) when done.
    inactive = [u["unit"] for u in units if u["installed"] and u["state"] not in ("active", "failed")]
    if failed:
        return _item("Services", ERROR, "failed: " + ", ".join(failed), "services")
    if inactive or missing:
        parts = (["inactive: " + ", ".join(inactive)] if inactive else []) + \
                (["not installed: " + ", ".join(missing)] if missing else [])
        return _item("Services", WARN, "; ".join(parts), "services")
    return _item("Services", OK, f"all {len(units)} key units active", "services")


def health_verdict(overview: dict) -> dict:
    problems, worst = [], OK
    for zone in overview.get("temperatures", []):
        if zone["celsius"] >= 85:
            problems.append(f"{zone['name']} {zone['celsius']:.0f} °C")
            worst = ERROR
        elif zone["celsius"] >= 70:
            problems.append(f"{zone['name']} {zone['celsius']:.0f} °C")
            worst = WARN if worst == OK else worst
    for label, percent in (("memory", (overview.get("memory") or {}).get("used_percent")),
                           *(("disk " + d["mount"], d["used_percent"]) for d in overview.get("disks", []))):
        if percent is None:
            continue
        if percent >= 95:
            problems.append(f"{label} {percent:.0f} % used")
            worst = ERROR
        elif percent >= 85:
            problems.append(f"{label} {percent:.0f} % used")
            worst = WARN if worst == OK else worst
    if problems:
        return _item("System health", worst, ", ".join(problems), "overview")
    temps = overview.get("temperatures") or []
    hottest = max((z["celsius"] for z in temps), default=None)
    return _item("System health", OK, "temperatures, memory and disk normal" +
                 (f" (hottest {hottest:.0f} °C)" if hottest is not None else ""), "overview")
