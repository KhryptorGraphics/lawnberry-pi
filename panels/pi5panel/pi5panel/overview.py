"""The Overview tab: one status row per subsystem, and the alerts among them.

Each row has a level: ok, warn, fault, absent (hardware not fitted, or a feature not
configured: not an error) or unknown (the source of the data does not answer). The
functions are pure: they turn what the other modules read into rows.
"""

from __future__ import annotations

OK, WARN, FAULT, ABSENT, UNKNOWN = "ok", "warn", "fault", "absent", "unknown"
SOC_WARN_C = 80.0
DISK_WARN_PERCENT = 90.0
MEMORY_WARN_PERCENT = 90.0
IMU_STALE_S = 0.5
FIX_STALE_S = 5.0


def row(row_id: str, label: str, tab: str, level: str, summary: str, age_s=None) -> dict:
    return {
        "id": row_id,
        "label": label,
        "tab": tab,
        "level": level,
        "summary": summary,
        "age_s": age_s,
    }


def halow_row(halow: dict) -> dict:
    label, tab = "HaLow link", "halow"
    if not halow.get("present"):
        if not halow.get("driver_loaded"):
            return row("halow", label, tab, ABSENT, "Not fitted: no HaLow driver is loaded.")
        return row("halow", label, tab, FAULT, "The morse driver is loaded but halow0 is missing.")
    station = halow.get("station") or {}
    if not station.get("available"):
        return row(
            "halow", label, tab, FAULT, station.get("error") or "wpa_supplicant does not answer."
        )
    if station.get("state") != "COMPLETED":
        return row(
            "halow", label, tab, FAULT, f"Not associated ({station.get('state') or 'no state'})."
        )
    expected = halow.get("expected") or {}
    where = station.get("ssid") or station.get("bssid") or "?"
    if not halow.get("ipv4"):
        return row("halow", label, tab, WARN, f"Associated to {where}, but no IPv4 address.")
    if expected.get("match") is False:
        return row(
            "halow", label, tab, WARN, expected.get("detail") or "Not on the expected access point."
        )
    return row("halow", label, tab, OK, f"On {where}, {halow['ipv4'][0]}.")


def link_row(link: dict) -> dict:
    label, tab = "Alta link (Ethernet)", "link"
    if not link.get("present"):
        return row("link", label, tab, ABSENT, "Not fitted: eth0 is not present.")
    if link.get("carrier") is False:
        return row("link", label, tab, FAULT, "No carrier: the cable to the Alta is not connected.")
    ping = link.get("ping") or {}
    controllers = link.get("controllers") or {}
    peer = controllers.get("peer")
    if ping.get("measuring") and "ok" not in ping:
        return row("link", label, tab, UNKNOWN, "Measuring the round trip to the Alta.")
    if not ping.get("ok"):
        return row(
            "link",
            label,
            tab,
            FAULT,
            f"The Alta does not answer pings: {ping.get('error') or 'no reply'}.",
        )
    rtt = ping.get("rtt_ms")
    text = f"Alta answers in {rtt:.1f} ms" if isinstance(rtt, (int, float)) else "Alta answers"
    if ping.get("loss_pct"):
        text += f", {ping['loss_pct']} % lost"
    if controllers.get("ok") and peer and peer != "ok":
        return row("link", label, tab, WARN, f"{text}; controller heartbeat: {peer}.")
    if ping.get("loss_pct"):
        return row("link", label, tab, WARN, text + ".")
    return row("link", label, tab, OK, text + ".")


def wifi_row(wifi: dict) -> dict:
    label, tab = "Wi-Fi (wlan0)", "network"
    if not wifi.get("present"):
        return row("wifi", label, tab, ABSENT, "Not fitted: wlan0 is not present.")
    link = wifi.get("link") or {}
    if not link.get("connected"):
        return row("wifi", label, tab, FAULT, "Not associated to any network.")
    signal = link.get("signal_dbm")
    text = f"On {link.get('ssid') or link.get('bssid')}" + (
        f", {signal} dBm" if signal is not None else ""
    )
    if not wifi.get("ipv4"):
        return row("wifi", label, tab, WARN, f"{text}, but no IPv4 address.")
    level = WARN if isinstance(signal, int) and signal < -75 else OK
    return row("wifi", label, tab, level, f"{text}, {wifi['ipv4'][0]}.")


def gnss_row(rtk: dict) -> dict:
    label, tab = "GNSS / RTK", "rtk"
    if not rtk.get("connected"):
        return row(
            "gnss",
            label,
            tab,
            FAULT,
            f"The NMEA bridge does not answer: {rtk.get('error') or 'not connected'}.",
        )
    fix = rtk.get("fix")
    age = rtk.get("fix_age_s")
    if not fix or age is None:
        return row("gnss", label, tab, WARN, "Connected; no epoch received yet.")
    if age > FIX_STALE_S:
        return row("gnss", label, tab, FAULT, f"The receiver has been silent for {age:.0f} s.", age)
    quality = fix.get("quality")
    correction = fix.get("age")
    text = fix.get("quality_name") or f"Quality {quality}"
    if fix.get("sats_used") is not None:
        text += f", {fix['sats_used']} satellites"
    if correction is not None:
        text += f", corrections {correction:g} s old"
    cutover = rtk.get("cutover") or {}
    if cutover.get("state") == "watching":
        text += (
            f"; source switch on trial ({cutover.get('consecutive', 0)}/{cutover.get('needed')})"
        )
    if quality == 4:
        level = WARN if cutover.get("state") == "watching" else OK
    elif quality in (1, 2, 5):
        level = WARN
    else:
        level = FAULT
    return row("gnss", label, tab, level, text + ".", age)


def imu_row(imu: dict) -> dict:
    label, tab = "IMU feed (Alta Sense HAT)", "imu"
    if not imu.get("ok"):
        return row("imu", label, tab, UNKNOWN, imu.get("error") or "The backend does not answer.")
    data = imu.get("data") or {}
    reading = data.get("reading")
    age = data.get("last_read_age_s")
    if not reading or age is None:
        return row(
            "imu", label, tab, FAULT, data.get("detail") or "No reading from the Alta's IMU stream."
        )
    if age > IMU_STALE_S:
        return row("imu", label, tab, FAULT, f"The last reading is {age:.1f} s old.", age)
    roll, pitch = reading.get("roll"), reading.get("pitch")
    if isinstance(roll, (int, float)) and isinstance(pitch, (int, float)):
        text = f"Roll {roll:+.1f}°, pitch {pitch:+.1f}°"
    else:
        text = "Reading"
    return row("imu", label, tab, OK, f"{text}, {age * 1000:.0f} ms old.", age)


def camera_row(camera: dict) -> dict:
    label, tab = "Camera (Pi Camera, CSI)", "vision"
    if not camera.get("ok"):
        return row(
            "camera", label, tab, UNKNOWN, camera.get("error") or "The backend does not answer."
        )
    data = camera.get("data") or {}
    if data.get("error_message"):
        return row("camera", label, tab, FAULT, str(data["error_message"]))
    if not data.get("is_active"):
        return row(
            "camera", label, tab, FAULT, f"Not streaming (mode {data.get('mode') or 'unknown'})."
        )
    fps = (data.get("statistics") or {}).get("current_fps")
    text = f"Streaming, {fps:.0f} fps" if isinstance(fps, (int, float)) else "Streaming"
    return row("camera", label, tab, OK, text + ".")


def detectors_row(detectors: dict) -> dict:
    label, tab = "Detectors (Hailo, Alta NPU)", "vision"
    if detectors.get("available") is False and detectors.get("status") == 404:
        return row(
            "detectors", label, tab, ABSENT, "Not configured: " + str(detectors.get("error")) + "."
        )
    if not detectors.get("ok"):
        return row(
            "detectors",
            label,
            tab,
            UNKNOWN,
            detectors.get("error") or "The backend does not answer.",
        )
    entries = (detectors.get("data") or {}).get("detectors") or []
    online = [e.get("id") for e in entries if isinstance(e, dict) and e.get("online")]
    offline = [e.get("id") for e in entries if isinstance(e, dict) and not e.get("online")]
    if not entries:
        return row("detectors", label, tab, ABSENT, "The backend reports no detectors.")
    if not offline:
        return row("detectors", label, tab, OK, "Online: " + ", ".join(map(str, online)) + ".")
    level = WARN if online else FAULT
    text = ("Online: " + ", ".join(map(str, online)) + "; " if online else "") + "offline: "
    return row("detectors", label, tab, level, text + ", ".join(map(str, offline)) + ".")


def backend_row(health: dict) -> dict:
    label, tab = "Mower backend", "mower"
    if not health.get("ok"):
        return row(
            "backend", label, tab, FAULT, health.get("error") or "The backend does not answer."
        )
    data = health.get("data") or {}
    overall = data.get("overall_status")
    components = ((data.get("sensor_health") or {}).get("components")) or {}
    bad = sorted(
        name
        for name, value in components.items()
        if isinstance(value, dict) and value.get("status") not in ("online", "not_fitted", None)
    )
    if overall == "healthy":
        return row("backend", label, tab, OK, "Healthy.")
    text = f"Overall {overall or 'unknown'}"
    if bad:
        text += "; offline: " + ", ".join(bad)
    return row("backend", label, tab, FAULT if overall == "critical" else WARN, text + ".")


def system_alerts(system: dict) -> list[dict]:
    alerts = []
    soc = system.get("soc_celsius")
    if isinstance(soc, (int, float)) and soc >= SOC_WARN_C:
        alerts.append(row("soc", "SoC temperature", "system", WARN, f"The SoC is at {soc:.0f} °C."))
    throttled = system.get("throttled") or {}
    if throttled.get("under_voltage_now"):
        alerts.append(
            row("power", "Supply", "system", FAULT, "Under-voltage now: the supply is too weak.")
        )
    elif throttled.get("throttled_now"):
        alerts.append(row("power", "CPU", "system", WARN, "The CPU is throttled now."))
    for disk in system.get("disks") or []:
        used = disk.get("used_percent")
        if isinstance(used, (int, float)) and used >= DISK_WARN_PERCENT:
            alerts.append(
                row("disk", f"Disk {disk.get('mount')}", "system", WARN, f"{used:.0f} % used.")
            )
    memory = (system.get("memory") or {}).get("used_percent")
    if isinstance(memory, (int, float)) and memory >= MEMORY_WARN_PERCENT:
        alerts.append(row("memory", "Memory", "system", WARN, f"{memory:.0f} % used."))
    return alerts


def build(*, system, halow, link, wifi, rtk, imu, camera, detectors, health) -> dict:
    rows = [
        halow_row(halow),
        link_row(link),
        wifi_row(wifi),
        gnss_row(rtk),
        imu_row(imu),
        camera_row(camera),
        detectors_row(detectors),
        backend_row(health),
    ]
    alerts = [r for r in rows if r["level"] in (FAULT, WARN)] + system_alerts(system)
    alerts.sort(key=lambda r: 0 if r["level"] == FAULT else 1)
    return {"rows": rows, "alerts": alerts}
