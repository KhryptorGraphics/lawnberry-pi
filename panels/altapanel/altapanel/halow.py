"""The HaLow client tab: state published by halow-watchdog, the writable
settings, and the actions the panel may take.

Contract (shared with the HaLow client install):
* /run/halow-client/state.json, rewritten atomically every few seconds by
  halow-watchdog.service.
* /etc/halow-client/settings.json {ssid, passphrase, country, dhcp, route_metric} and
  optionally fallback {ssid, passphrase}, the access point used while the main one is off
  the air (shown here, not edited),
  root 0600. Applying = write it, then run /usr/local/sbin/halow-client-apply
  (no arguments; exit 0 on success, one line on stderr on failure).
* wpa_cli_s1g -p /run/wpa_supplicant_s1g -i halow0 reassociate.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time

from .files import write_private
from .errors import CommandError, ConflictError, PanelError, ValidationError

INTERFACE = "halow0"
STATE_PATH = "/run/halow-client/state.json"
SETTINGS_PATH = "/etc/halow-client/settings.json"
APPLY_COMMAND = "/usr/local/sbin/halow-client-apply"
WPA_CLI = "/usr/local/bin/wpa_cli_s1g"
MORSE_CLI = "/usr/local/bin/morse_cli"
RADIO_CACHE_S = 4
CONTROL_DIR = "/run/wpa_supplicant_s1g"
UNITS = ("halow-client.service", "halow-watchdog.service")
STALE_AFTER_S = 30
# eth0 has metric 100 and the Wi-Fi dongle 600: HaLow must stay behind both,
# or it would take over the routes the remote access depends on.
MIN_ROUTE_METRIC = 601
MAX_ROUTE_METRIC = 4294967295
# Countries with sub-1 GHz HaLow channel plans in the Morse driver.
COUNTRIES = ("US", "AU", "NZ", "EU", "IN", "JP", "KR", "SG")
LOG_LINES = 60

_BOOL_FIELDS = ("driver_loaded", "associated", "gateway_reachable")
_INT_FIELDS = ("signal_dbm", "since", "reconnects", "driver_reloads", "updated")
_TEXT_FIELDS = ("interface", "ssid", "bssid", "ipv4", "last_event")


# Watchdog journal lines worth listing: its escalation steps and link changes.
_ESCALATION = re.compile(r"reassociate|restart halow-client|driver reload|load morse driver|association lost|"
                         r"associated to|link healthy|not associated|backing off|unreachable|grace|started",
                         re.IGNORECASE)
_ESCALATION_KINDS = (("reassociate", "reassociate:"), ("client restart", "restart halow-client:"),
                     ("driver reload", "driver reload"))


def parse_key_values(text: str, separator: str) -> dict[str, str]:
    """`Key   : value` (morse_cli) or `KEY=value` (wpa_cli) lines; the first of duplicates wins."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(separator)
        key = key.strip()
        if sep and key and key not in values:
            values[key] = value.strip()
    return values


def _number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return int(value) if value.is_integer() else value


def parse_radio(stats_text: str, channel_text: str, signal_text: str) -> dict:
    """Real HaLow link figures. nl80211 (iw) reports placeholder 5 GHz values
    for the Morse driver, and so does wpa_cli's LINKSPEED/NOISE/FREQUENCY/
    WIDTH; only RSSI/AVG_RSSI from signal_poll and morse_cli's own counters
    are used."""
    stats = parse_key_values(stats_text, ":")
    channel = parse_key_values(channel_text, ":")
    signal = parse_key_values(signal_text, "=")

    def stat(name):
        return _number(stats.get(name))

    mcs = [int(v) for v in stats.get("TX MCS", "").split() if v.isdigit()]
    frequency = channel.get("Operating Frequency", "")
    noise = stat("Noise (dBm)")
    rssi, avg_rssi = _number(signal.get("RSSI")), _number(signal.get("AVG_RSSI"))
    if noise is not None and not -130 <= noise <= 0:
        noise = None
    rx_total, rx_fcs_fail = stat("RX total"), stat("RX MPDUs with FCS fail")
    ack_valid, ack_timeout = stat("TX ACK valid"), stat("TX ACK timeout")
    return {
        "rssi_dbm": rssi if rssi is not None and -130 <= rssi < 0 else None,
        "avg_rssi_dbm": avg_rssi if avg_rssi is not None and -130 <= avg_rssi < 0 else None,
        "noise_dbm": noise,
        "snr_db": (avg_rssi - noise) if avg_rssi is not None and noise is not None and avg_rssi < 0 else None,
        "rx_power_dbm": stat("Received power (dBm)"),
        "frequency_mhz": int(frequency.split()[0]) / 1000 if frequency.split() and frequency.split()[0].isdigit() else None,
        "bandwidth_mhz": _number(channel.get("Operating BW", "").split(" ")[0]),
        "primary_bandwidth_mhz": _number(channel.get("Primary BW", "").split(" ")[0]),
        "primary_channel_index": _number(channel.get("Primary Channel Index")),
        "tx_mcs": mcs,
        "tx_total": stat("TX Total"),
        "tx_ack_valid": ack_valid,
        "tx_ack_timeout": ack_timeout,
        "tx_success_pct": stat("TX round-trip success (%)"),
        "rx_total": rx_total,
        "rx_fcs_fail": rx_fcs_fail,
        "rx_fcs_fail_pct": round(100 * rx_fcs_fail / rx_total, 2) if rx_total and rx_fcs_fail is not None else None,
        "beacons_rx": stat("Beacons RX"),
        "beacon_loss": stat("Beacon loss"),
        "chip_temp_c": stat("Temperature (C)"),
        "interference_dbm": stat("Narrowband interference power (dBm)"),
    }


def mcs_delta(previous: list[int] | None, current: list[int]) -> list[int] | None:
    """Per-MCS frames sent between two readings; None after a counter reset."""
    if not previous or len(previous) != len(current):
        return None
    delta = [c - p for c, p in zip(current, previous)]
    return None if any(d < 0 for d in delta) else delta


def watchdog_events(lines: list[str]) -> dict:
    """Escalation and link-change lines of the watchdog's journal (newest
    first) and how often each escalation step ran."""
    events = [line for line in lines if _ESCALATION.search(line) and "kernel:" not in line]
    counts = {name: sum(1 for line in events if marker in line) for name, marker in _ESCALATION_KINDS}
    return {"lines": events[::-1][:40], "counts": counts}


class HalowUnavailable(PanelError):
    status = 503


def parse_state(text: str, now: float) -> dict:
    """Validate the watchdog's state.json. Wrongly typed fields become None
    (the tab then shows them as unknown); ValueError if it is not a JSON object."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("state.json is not a JSON object")
    state = {}
    for key in _BOOL_FIELDS:
        value = data.get(key)
        state[key] = value if isinstance(value, bool) else None
    for key in _INT_FIELDS:
        value = data.get(key)
        state[key] = int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    for key in _TEXT_FIELDS:
        value = data.get(key)
        state[key] = value if isinstance(value, str) and value else None
    freq = data.get("freq_mhz")
    state["freq_mhz"] = float(freq) if isinstance(freq, (int, float)) and not isinstance(freq, bool) else None
    state["age_s"] = max(0, int(now - state["updated"])) if state["updated"] is not None else None
    state["stale"] = state["age_s"] is None or state["age_s"] > STALE_AFTER_S
    state["duration_s"] = max(0, int(now - state["since"])) if state["since"] is not None else None
    return state


def public_settings(settings: dict) -> dict:
    """Settings as the browser may see them: never the passphrase itself."""
    metric = settings.get("route_metric")
    fallback = settings.get("fallback")
    spare = fallback.get("ssid") if isinstance(fallback, dict) else None
    return {
        "ssid": settings.get("ssid") if isinstance(settings.get("ssid"), str) else "",
        "fallback_ssid": spare if isinstance(spare, str) else "",
        "passphrase_set": isinstance(settings.get("passphrase"), str) and bool(settings.get("passphrase")),
        "country": settings.get("country") if isinstance(settings.get("country"), str) else "",
        "dhcp": settings.get("dhcp") if isinstance(settings.get("dhcp"), bool) else True,
        "route_metric": metric if isinstance(metric, int) and not isinstance(metric, bool) else None,
    }


def validate_settings(values, current: dict) -> dict:
    """New settings from the form. A null or empty passphrase keeps the stored one."""
    if not isinstance(values, dict):
        raise ValidationError("Invalid settings.")
    ssid = values.get("ssid")
    if not isinstance(ssid, str) or not 1 <= len(ssid.encode("utf-8", "surrogatepass")) <= 32:
        raise ValidationError("The network name must be 1 to 32 bytes long.")
    if any(ord(char) < 32 or ord(char) == 127 for char in ssid):
        raise ValidationError("The network name may not contain control characters.")
    passphrase = values.get("passphrase")
    if passphrase is None or passphrase == "":
        passphrase = current.get("passphrase")
        if not isinstance(passphrase, str) or not passphrase:
            raise ValidationError("Enter the passphrase of the access point.")
    elif not isinstance(passphrase, str):
        raise ValidationError("Invalid passphrase.")
    elif not 8 <= len(passphrase) <= 63:
        raise ValidationError("The passphrase must be 8 to 63 characters long.")
    elif any(not 32 <= ord(char) <= 126 for char in passphrase) or passphrase != passphrase.strip():
        raise ValidationError("The passphrase may only use printable ASCII characters and "
                              "may not start or end with a space.")
    country = values.get("country")
    if not isinstance(country, str) or not re.fullmatch(r"[A-Z]{2}", country):
        raise ValidationError("The country must be a two-letter code such as US.")
    if country not in COUNTRIES and country != current.get("country"):
        raise ValidationError(f"HaLow is not available for country {country}.")
    dhcp = values.get("dhcp")
    if not isinstance(dhcp, bool):
        raise ValidationError("Invalid DHCP setting.")
    metric = values.get("route_metric")
    if isinstance(metric, float) and metric.is_integer():
        metric = int(metric)
    if not isinstance(metric, int) or isinstance(metric, bool) or not MIN_ROUTE_METRIC <= metric <= MAX_ROUTE_METRIC:
        raise ValidationError(f"The route metric must be a whole number from {MIN_ROUTE_METRIC} to "
                              f"{MAX_ROUTE_METRIC}, so eth0 (100) and the Wi-Fi dongle (600) stay preferred.")
    # Keys this panel does not know about are kept as they are.
    return {**current, "ssid": ssid, "passphrase": passphrase, "country": country, "dhcp": dhcp,
            "route_metric": metric}


class Halow:
    def __init__(self, runner, services, *, state_path: str = STATE_PATH, settings_path: str = SETTINGS_PATH,
                 apply_command: str = APPLY_COMMAND, wpa_cli: str = WPA_CLI, morse_cli: str = MORSE_CLI,
                 sys_root: str = "/sys", clock=time.time, monotonic=time.monotonic):
        self._run = runner
        self._services = services
        self.state_path = state_path
        self.settings_path = settings_path
        self.apply_command = apply_command
        self.wpa_cli = wpa_cli
        self.morse_cli = morse_cli
        self._sys = sys_root
        self._clock = clock
        self._monotonic = monotonic
        self._lock = threading.Lock()   # one action at a time
        self._radio_lock = threading.Lock()
        self._radio: tuple[float, dict | None] = (-RADIO_CACHE_S, None)
        self._mcs_previous: tuple[float, list[int]] | None = None

    # ---- reading

    def _settings(self) -> dict:
        with open(self.settings_path, encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("settings.json is not a JSON object")
        return data

    def summary(self) -> dict:
        """The watchdog state alone (for the Overview tab)."""
        try:
            with open(self.state_path, encoding="utf-8") as handle:
                text = handle.read()
        except FileNotFoundError:
            return {"setup": False, "state": None, "error": ""}
        except OSError as exc:
            return {"setup": True, "state": None, "error": f"Cannot read {self.state_path}: {exc.strerror or exc}"}
        try:
            return {"setup": True, "state": parse_state(text, self._clock()), "error": ""}
        except ValueError as exc:
            return {"setup": True, "state": None, "error": f"{self.state_path} is malformed ({exc})."}

    def radio(self) -> dict | None:
        """morse_cli and signal_poll figures (cached a few seconds); None
        while halow0 is absent."""
        if not os.path.exists(os.path.join(self._sys, "class/net", INTERFACE)):
            return None
        with self._radio_lock:
            now = self._monotonic()
            cached_at, cached = self._radio
            if cached is not None and now - cached_at < RADIO_CACHE_S:
                return cached
            stats = self._run([self.morse_cli, "-i", INTERFACE, "stats"], timeout=10)
            channel = self._run([self.morse_cli, "-i", INTERFACE, "channel"], timeout=10)
            signal = self._run([self.wpa_cli, "-i", INTERFACE, "signal_poll"], timeout=10)
            radio = parse_radio(stats.stdout if stats.returncode == 0 else "",
                                channel.stdout if channel.returncode == 0 else "",
                                signal.stdout if signal.returncode == 0 else "")
            radio["errors"] = [r.stderr.strip() or f"{name} failed (exit {r.returncode})"
                               for name, r in (("morse_cli stats", stats), ("morse_cli channel", channel),
                                               ("wpa_cli_s1g signal_poll", signal)) if r.returncode != 0]
            previous = self._mcs_previous
            radio["tx_mcs_recent"] = mcs_delta(previous[1], radio["tx_mcs"]) if previous else None
            radio["tx_mcs_recent_s"] = round(now - previous[0]) if previous else None
            if radio["tx_mcs"]:
                self._mcs_previous = (now, radio["tx_mcs"])
            self._radio = (now, radio)
            return radio

    def state(self) -> dict:
        data = self.summary()
        data["interface"] = INTERFACE
        data["interface_present"] = os.path.exists(os.path.join(self._sys, "class/net", INTERFACE))
        data["radio"] = self.radio()
        data["watchdog"] = watchdog_events(self._services.log(["halow-watchdog.service"], 400))
        try:
            data["settings"] = public_settings(self._settings())
            data["settings_error"] = ""
        except FileNotFoundError:
            data["settings"] = None
            data["settings_error"] = ""
        except (OSError, ValueError) as exc:
            data["settings"] = None
            data["settings_error"] = f"Cannot read {self.settings_path}: {getattr(exc, 'strerror', None) or exc}"
        data["can_apply"] = os.access(self.apply_command, os.X_OK)
        data["can_reconnect"] = os.access(self.wpa_cli, os.X_OK)
        data["units"] = self._services.status(UNITS)
        data["log"] = self._services.log(UNITS, LOG_LINES)
        data["busy"] = self._lock.locked()
        data["countries"] = list(COUNTRIES)
        data["min_route_metric"] = MIN_ROUTE_METRIC
        return data

    # ---- actions

    @contextlib.contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise ConflictError("Another HaLow action is still running.")
        try:
            yield
        finally:
            self._lock.release()

    def reconnect(self) -> dict:
        if not os.access(self.wpa_cli, os.X_OK):
            raise HalowUnavailable(f"{self.wpa_cli} is not installed: the HaLow client is not set up.")
        with self._exclusive():
            result = self._run([self.wpa_cli, "-p", CONTROL_DIR, "-i", INTERFACE, "reassociate"], timeout=20)
        output = (result.stdout + result.stderr).strip()
        if result.returncode != 0 or output.splitlines()[-1:] != ["OK"]:
            raise CommandError(output or f"wpa_cli_s1g failed (exit {result.returncode}).")
        return {"ok": True, "message": "Reassociation requested."}

    def restart(self) -> dict:
        with self._exclusive():
            result = self._services.restart("halow-client.service")
        return {**result, "message": "HaLow client restarted."}

    def apply(self, values) -> dict:
        if not os.access(self.apply_command, os.X_OK):
            raise HalowUnavailable(f"{self.apply_command} is not installed: the HaLow client is not set up.")
        with self._exclusive():
            try:
                with open(self.settings_path, "rb") as handle:
                    previous = handle.read()
                current = self._settings()
            except FileNotFoundError:
                previous, current = None, {}
            except (OSError, ValueError) as exc:
                raise CommandError(f"Cannot read {self.settings_path}: {getattr(exc, 'strerror', None) or exc}") \
                    from None
            settings = validate_settings(values, current)
            try:
                write_private(self.settings_path, (json.dumps(settings, indent=2) + "\n").encode())
            except OSError as exc:
                raise CommandError(f"Cannot write {self.settings_path}: {exc.strerror or exc}") from None
            result = self._run([self.apply_command], timeout=120)
            if result.returncode != 0:
                # Keep the file in step with what is actually running.
                if previous is None:
                    os.unlink(self.settings_path)
                else:
                    write_private(self.settings_path, previous)
                raise CommandError(result.stderr.strip().splitlines()[-1] if result.stderr.strip()
                                   else f"halow-client-apply failed (exit {result.returncode}).")
        return {"ok": True, "message": result.stdout.strip() or "Settings applied.",
                "settings": public_settings(settings)}
