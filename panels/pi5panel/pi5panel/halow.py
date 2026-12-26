"""The HaLow tab: the Pi 5's station link (halow0) to its access point.

The Pi 5 is a station only. halow0 is a Morse Micro MM6108 behind the `morse` driver:
`halow-bringup.service` loads the driver, `wpa_supplicant@halow0.service` associates
using /etc/wpa_supplicant/wpa_supplicant-halow0.conf, systemd-networkd addresses it,
and `halow-txcap.service` applies the TX power from /etc/default/halow-txpower.

The driver reports placeholder 5 GHz figures through nl80211 (signal 0 dBm, VHT-MCS 7,
160 MHz) and wpa_supplicant's signal_poll repeats them (RSSI=0, NOISE=9999). Those are
never shown: the radio's own counters come from `morse_cli stats`, its channel from
`morse_cli channel`. Ported from altapanel's halow.py and gps-admin's halow.py.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import threading
import time

from . import s1g
from .cache import Cached
from .errors import CommandError, ConflictError, UnavailableError, ValidationError
from .files import read_optional, read_text, write_atomic
from .jobs import FAILED, ROLLED_BACK, SUCCEEDED, JobSlot
from .runner import failure_text

INTERFACE = "halow0"
SUPPLICANT_UNIT = "wpa_supplicant@halow0.service"
UNITS = (
    "halow-bringup.service",
    SUPPLICANT_UNIT,
    "halow-txcap.service",
    "halow-failover.service",
    "halow-lan-routes.timer",
    "halow-preferred-scan.timer",
)
WPA_PATH = "/etc/wpa_supplicant/wpa_supplicant-halow0.conf"
TXPOWER_ENV = "/etc/default/halow-txpower"
MORSE_CLI = "/home/kp/halow/morse_cli/morse_cli"
SETTINGS_FILE = "halow.json"
LEGACY_SETTINGS = "/etc/gps-admin/halow.json"  # gps-admin's TX power choice, adopted once
CLIENT_DIR = "/run/pi5panel"  # wpa_cli's reply socket; /tmp is private to the unit
RADIO_CACHE_S = 4.0
VERIFY_S = 45.0
POLL_S = 1.5
LOG_LINES = 40
FCC_CONDUCTED_DBM = 30
FCC_EIRP_DBM = 36
SECURITIES = ("sae", "psk")
RSSI_NOTE = (
    "Not reported: this driver gives wpa_supplicant and iw a placeholder signal "
    "(RSSI 0, noise 9999)."
)
DEFAULT_TX = {"max_legal": True, "reduced_dbm": 24, "antenna_gain_dbi": 10.0}
_MAC = re.compile(r"[0-9a-fA-F]{2}(:[0-9a-fA-F]{2}){5}")


# ---- parsing -------------------------------------------------------------------------


def parse_key_values(text: str, separator: str) -> dict[str, str]:
    """`Key   : value` (morse_cli) or `KEY=value` (wpa_cli) lines; the first of duplicates
    wins. Indented sub-table lines of morse_cli are skipped."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        if separator == ":" and line[:1] in (" ", "\t") and " : " not in line:
            continue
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


def parse_channel(text: str) -> dict:
    """`morse_cli channel` -> operating frequency and widths. Its lines are tab-indented
    ("\tOperating BW: 8 MHz"), unlike the aligned "Key : value" rows of `stats`."""
    values = parse_key_values("\n".join(line.strip() for line in text.splitlines()), ":")
    frequency = values.get("Operating Frequency", "").split()
    khz = int(frequency[0]) if frequency and frequency[0].isdigit() else None
    freq_mhz = khz / 1000 if khz is not None else None
    bw = _number(values.get("Operating BW", "").split(" ")[0])
    return {
        "freq_mhz": freq_mhz,
        "bw_mhz": bw,
        "primary_bw_mhz": _number(values.get("Primary BW", "").split(" ")[0]),
        "primary_index": _number(values.get("Primary Channel Index")),
        "s1g": s1g.from_operating(freq_mhz, bw),
    }


def parse_radio(stats_text: str) -> dict:
    """The radio's own counters from `morse_cli stats`."""
    stats = parse_key_values(stats_text, ":")

    def stat(name):
        return _number(stats.get(name))

    mcs = [int(v) for v in stats.get("TX MCS", "").split() if v.isdigit()]
    noise = stat("Noise (dBm)")
    if noise is not None and not -130 <= noise <= 0:
        noise = None
    snr, mcs_max = stat("SNR estimated (dB)"), stat("MCS max estimated")
    rx_pass, rx_fcs_fail = stat("RX pass FCS"), stat("RX MPDUs with FCS fail")
    rx_all = (rx_pass or 0) + (rx_fcs_fail or 0)
    uptime = stat("System uptime (usec)")
    interference = stat("Narrowband interference power (dBm)")
    return {
        "rssi_dbm": None,
        "noise_dbm": noise,
        # The firmware leaves both at 0 until it has an estimate: 0 dB is no estimate.
        "snr_db": snr if snr or mcs_max else None,
        "tx_mcs": mcs,
        "tx_total": stat("TX Total"),
        "tx_ack_valid": stat("TX ACK valid"),
        "tx_ack_timeout": stat("TX ACK timeout"),
        "tx_success_pct": stat("TX round-trip success (%)"),
        "rx_pass_fcs": rx_pass,
        "rx_fcs_fail": rx_fcs_fail,
        "rx_fcs_fail_pct": round(100 * rx_fcs_fail / rx_all, 2)
        if rx_all and rx_fcs_fail is not None
        else None,
        "beacons_rx": stat("Beacons RX"),
        "beacon_loss": stat("Beacon loss"),
        "chip_temp_c": stat("Temperature (C)"),
        "interference_dbm": interference
        if interference is not None and -130 <= interference <= 0
        else None,
        "radio_uptime_s": round(uptime / 1e6) if isinstance(uptime, (int, float)) else None,
    }


def mcs_delta(previous: list[int] | None, current: list[int]) -> list[int] | None:
    """Per-MCS frames sent between two readings; None after a counter reset."""
    if not previous or len(previous) != len(current):
        return None
    delta = [c - p for c, p in zip(current, previous, strict=True)]
    return None if any(d < 0 for d in delta) else delta


def parse_wpa(text: str) -> tuple[list[str], list[list[tuple[str, str]]]]:
    """Header lines (verbatim) and the key=value pairs of each network block, in order.

    Comments and blank lines inside or between blocks are dropped; a global setting
    found between blocks joins the header, where wpa_supplicant reads it the same way."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "network={"), len(lines))
    header = lines[:start]
    while header and not header[-1].strip():
        header.pop()
    blocks: list[list[tuple[str, str]]] = []
    block: list[tuple[str, str]] | None = None
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if block is None:
            if stripped == "network={":
                block = []
            else:
                header.append(stripped)
        elif stripped == "}":
            blocks.append(block)
            block = None
        elif "=" in stripped:
            key, value = stripped.split("=", 1)
            block.append((key.strip(), value.strip()))
    if block is not None:
        blocks.append(block)
    return header, blocks


def render_wpa(header: list[str], blocks: list[list[tuple[str, str]]]) -> str:
    parts = ["\n".join(header)] if header else []
    for block in blocks:
        parts.append("\n".join(["network={", *(f"    {k}={v}" for k, v in block), "}"]))
    return "\n\n".join(parts) + "\n"


def decode_ssid(value: str) -> str:
    if value.startswith('"'):
        end = value.rfind('"')
        return value[1:end] if end > 0 else value[1:]
    try:
        return bytes.fromhex(value).decode("utf-8", "replace")
    except ValueError:
        return value


def _printable(text: str) -> bool:
    return all(0x20 <= ord(c) <= 0x7E for c in text)


def encode_ssid(ssid) -> str:
    if (
        not isinstance(ssid, str)
        or not 1 <= len(ssid.encode("utf-8", "surrogatepass")) <= 32
        or any(ord(c) < 0x20 or ord(c) == 0x7F for c in ssid)
    ):
        raise ValidationError("The network name must be 1 to 32 bytes, without control characters.")
    if _printable(ssid) and '"' not in ssid and "\\" not in ssid:
        return f'"{ssid}"'
    return ssid.encode("utf-8").hex()


def encode_secret(secret, security: str) -> str:
    if not isinstance(secret, str) or not 8 <= len(secret) <= 63 or not _printable(secret):
        raise ValidationError("The passphrase must be 8 to 63 printable ASCII characters.")
    if '"' in secret and security == "psk":
        raise ValidationError("A WPA2 passphrase written by the panel may not contain a quote.")
    return f'"{secret}"'


def block_security(block: list[tuple[str, str]]) -> str:
    key_mgmt = dict(block).get("key_mgmt", "WPA-PSK")
    return "open" if key_mgmt == "NONE" else "sae" if "SAE" in key_mgmt else "psk"


def set_key(block: list[tuple[str, str]], key: str, value: str | None) -> None:
    """Replace a key in place (first occurrence), append it, or delete it when value is None."""
    found = [i for i, (k, _) in enumerate(block) if k == key]
    if value is None or not found:
        block[:] = [(k, v) for k, v in block if k != key]
        if value is not None:
            block.append((key, value))
        return
    block[found[0]] = (key, value)
    for i in reversed(found[1:]):
        del block[i]


def station_block(
    block: list[tuple[str, str]] | None, ssid: str, security: str, secret: str | None
) -> list[tuple[str, str]]:
    """The first network block with a new SSID and security; other keys are kept."""
    if block is None or block_security(block) != security:
        if secret is None:
            raise ValidationError("Enter the access point's passphrase.")
        block = [("ssid", ssid), ("proto", "RSN"), ("pairwise", "CCMP")]
        if security == "sae":
            block += [("key_mgmt", "SAE"), ("sae_password", secret), ("ieee80211w", "2")]
        else:
            block += [("key_mgmt", "WPA-PSK"), ("psk", secret), ("ieee80211w", "0")]
        return block
    block = list(block)
    set_key(block, "ssid", ssid)
    if secret is not None:
        set_key(block, "sae_password" if security == "sae" else "psk", secret)
    return block


def max_legal_dbm(gain: float) -> int:
    """FCC 15.247 for a digitally modulated 902-928 MHz transmitter: 30 dBm conducted, less
    1 dB per dBi of antenna gain above 6 (36 dBm EIRP)."""
    return max(1, math.floor(min(FCC_CONDUCTED_DBM, FCC_EIRP_DBM - gain)))


def parse_scan_results(text: str) -> list[list[str]]:
    return [
        fields
        for fields in (line.split("\t") for line in text.splitlines())
        if len(fields) >= 4 and _MAC.fullmatch(fields[0]) and fields[1].isdigit()
    ]


# ---- the tab -------------------------------------------------------------------------


class Halow:
    def __init__(
        self,
        runner,
        services,
        *,
        state_dir: str,
        sys_root: str = "/sys",
        wpa_path: str = WPA_PATH,
        txpower_env: str = TXPOWER_ENV,
        morse_cli: str = MORSE_CLI,
        legacy_settings: str = LEGACY_SETTINGS,
        client_dir: str = CLIENT_DIR,
        expected_from_backend=lambda: None,
        access_point: str | None = None,
        jobs: JobSlot | None = None,
        wall=time.time,
        monotonic=time.monotonic,
        sleep=time.sleep,
        verify_s: float = VERIFY_S,
    ):
        self._run = runner
        self._services = services
        self.settings_path = os.path.join(state_dir, SETTINGS_FILE)
        self._sys = sys_root
        self.wpa_path = wpa_path
        self.txpower_env = txpower_env
        self.morse_cli = morse_cli
        self._legacy = legacy_settings
        self._client_dir = client_dir
        self._expected_from_backend = expected_from_backend
        self._access_point = access_point  # the site file's name for the Pi's access point
        self.jobs = jobs or JobSlot(wall=wall)
        self._wall = wall
        self._monotonic = monotonic
        self._sleep = sleep
        self._verify_s = verify_s
        self._lock = threading.Lock()  # one radio action at a time
        self._radio_lock = threading.Lock()
        self._radio: tuple[float, dict | None] = (-RADIO_CACHE_S, None)
        self._mcs_previous: tuple[float, list[int]] | None = None
        self._scan: dict = {"results": [], "scanned_at": None, "error": ""}
        # systemctl and journalctl are the slow reads: the tab polls every few seconds.
        self._units = Cached(lambda: self._services.status(UNITS), 5.0, monotonic=monotonic)
        self._log = Cached(lambda: self._services.log(UNITS, LOG_LINES), 5.0, monotonic=monotonic)

    # ---- stored settings

    def _settings(self) -> dict:
        """The panel's HaLow settings; the first read adopts gps-admin's TX power choice."""
        raw = read_optional(self.settings_path)
        if raw is not None:
            try:
                data = json.loads(raw)
            except ValueError:
                data = {}
        else:
            data = {}
            try:
                legacy = json.loads(read_optional(self._legacy) or b"{}")
            except (OSError, ValueError):
                legacy = {}
            if isinstance(legacy, dict) and isinstance(legacy.get("tx"), dict):
                data["tx"] = {k: legacy["tx"][k] for k in DEFAULT_TX if k in legacy["tx"]}
        if not isinstance(data, dict):
            data = {}
        tx = dict(DEFAULT_TX)
        if isinstance(data.get("tx"), dict):
            tx.update({k: v for k, v in data["tx"].items() if k in DEFAULT_TX})
        return {
            "tx": tx,
            "expected_ssid": data.get("expected_ssid")
            if isinstance(data.get("expected_ssid"), str)
            else None,
            "expected_bssid": data.get("expected_bssid")
            if isinstance(data.get("expected_bssid"), str)
            else None,
        }

    def _save_settings(self, settings: dict) -> None:
        os.makedirs(os.path.dirname(self.settings_path), mode=0o700, exist_ok=True)
        write_atomic(self.settings_path, (json.dumps(settings, indent=1) + "\n").encode(), 0o600)

    # ---- reading

    def _present(self) -> bool:
        return os.path.exists(os.path.join(self._sys, "class/net", INTERFACE))

    def _country(self) -> str:
        return read_text(os.path.join(self._sys, "module/morse/parameters/country")).strip()

    def _phy(self) -> str:
        return read_text(os.path.join(self._sys, "class/net", INTERFACE, "phy80211/name")).strip()

    def _wpa(self, *args: str, timeout: float = 10):
        return self._run(
            ["wpa_cli", "-s", self._client_dir, "-i", INTERFACE, *args], timeout=timeout
        )

    def _station(self) -> dict:
        result = self._wpa("status")
        if result.returncode != 0:
            return {"available": False, "error": failure_text(result, "wpa_cli status")}
        values = parse_key_values(result.stdout, "=")
        return {
            "available": True,
            "error": "",
            "state": values.get("wpa_state", ""),
            "ssid": values.get("ssid", ""),
            "bssid": values.get("bssid", ""),
            "key_mgmt": values.get("key_mgmt", ""),
            "ip_address": values.get("ip_address", ""),
        }

    def _address(self) -> dict:
        result = self._run(["ip", "-j", "addr", "show", "dev", INTERFACE], timeout=10)
        try:
            entry = json.loads(result.stdout)[0] if result.returncode == 0 else {}
        except (ValueError, IndexError):
            entry = {}
        addr_info = entry.get("addr_info") or [] if isinstance(entry, dict) else []
        return {
            "up": "UP" in (entry.get("flags") or []) if entry else None,
            "mac": entry.get("address", "") if entry else "",
            "ipv4": [
                f"{a['local']}/{a.get('prefixlen', '')}"
                for a in addr_info
                if isinstance(a, dict) and a.get("family") == "inet" and "local" in a
            ],
        }

    def _wpa_file(self) -> tuple[list[str], list[list[tuple[str, str]]]] | None:
        raw = read_optional(self.wpa_path)
        return None if raw is None else parse_wpa(raw.decode("utf-8", "replace"))

    def _public_settings(self) -> dict:
        settings = self._settings()
        try:
            parsed = self._wpa_file()
            error = ""
        except OSError as exc:
            parsed, error = None, f"Cannot read {self.wpa_path}: {exc.strerror or exc}"
        header, blocks = parsed if parsed else ([], [])
        block = dict(blocks[0]) if blocks else {}
        country = next(
            (line.split("=", 1)[1] for line in header if line.startswith("country=")), ""
        )
        return {
            "file_present": parsed is not None,
            "file_error": error,
            "networks": len(blocks),
            "ssid": decode_ssid(block.get("ssid", "")) if block else "",
            "security": block_security(blocks[0]) if blocks else "",
            "passphrase_set": bool(block.get("sae_password") or block.get("psk")),
            "country": country,
            "expected_ssid": settings["expected_ssid"],
            "expected_bssid": settings["expected_bssid"],
        }

    def expected(self, station: dict) -> dict:
        """Is halow0 on the access point it is meant to be on? `match` None: unknown."""
        settings = self._settings()
        ssid, bssid, source = settings["expected_ssid"], settings["expected_bssid"], "panel"
        if not ssid:
            backend = self._expected_from_backend() or {}
            ssid, bssid, source = backend.get("ssid"), backend.get("bssid"), "backend"
        if not ssid:
            return {
                "ssid": None,
                "bssid": None,
                "source": "",
                "match": None,
                "detail": "No expected access point is configured.",
            }
        if station.get("state") != "COMPLETED":
            detail = f"Not associated (wpa_supplicant: {station.get('state') or 'no state'})."
            return {
                "ssid": ssid,
                "bssid": bssid,
                "source": source,
                "match": False,
                "detail": detail,
            }
        on_ssid = station.get("ssid") == ssid
        on_bssid = not bssid or station.get("bssid", "").lower() == bssid.lower()
        if on_ssid and on_bssid:
            detail = f"Associated to {ssid}" + (f" ({bssid})" if bssid else "") + "."
        elif not on_ssid:
            detail = f"Associated to {station.get('ssid') or '?'}, not {ssid}."
        else:
            detail = f"Associated to {ssid} through {station.get('bssid')}, not {bssid}."
        return {
            "ssid": ssid,
            "bssid": bssid,
            "source": source,
            "match": on_ssid and on_bssid,
            "detail": detail,
        }

    def summary(self) -> dict:
        """What the Overview needs: no morse_cli calls."""
        present = self._present()
        station = self._station() if present else {"available": False, "error": ""}
        address = self._address() if present else {"up": None, "mac": "", "ipv4": []}
        return {
            "present": present,
            "driver_loaded": os.path.isdir(os.path.join(self._sys, "module/morse")),
            "station": station,
            "ipv4": address["ipv4"],
            "up": address["up"],
            "expected": self.expected(station),
        }

    def radio(self) -> dict | None:
        """morse_cli figures (cached a few seconds); None while halow0 is absent."""
        if not self._present():
            return None
        with self._radio_lock:
            now = self._monotonic()
            cached_at, cached = self._radio
            if cached is not None and now - cached_at < RADIO_CACHE_S:
                return cached
            if not os.access(self.morse_cli, os.X_OK):
                radio = {"available": False, "error": f"{self.morse_cli} is not installed."}
                self._radio = (now, radio)
                return radio
            stats = self._run([self.morse_cli, "-i", INTERFACE, "stats"], timeout=10)
            channel = self._run([self.morse_cli, "-i", INTERFACE, "channel"], timeout=10)
            version = self._run([self.morse_cli, "-i", INTERFACE, "version"], timeout=10)
            radio = parse_radio(stats.stdout if stats.returncode == 0 else "")
            radio["available"] = stats.returncode == 0
            radio["channel"] = parse_channel(channel.stdout if channel.returncode == 0 else "")
            match = re.search(r"FW Version:\s*(\S+)", version.stdout or "")
            radio["firmware"] = match.group(1) if match else None
            radio["errors"] = [
                failure_text(r, name)
                for name, r in (("morse_cli stats", stats), ("morse_cli channel", channel))
                if r.returncode != 0
            ]
            previous = self._mcs_previous
            radio["tx_mcs_recent"] = mcs_delta(previous[1], radio["tx_mcs"]) if previous else None
            radio["tx_mcs_recent_s"] = round(now - previous[0]) if previous else None
            if radio["tx_mcs"]:
                self._mcs_previous = (now, radio["tx_mcs"])
            self._radio = (now, radio)
            return radio

    def _tx(self) -> dict:
        tx = self._settings()["tx"]
        legal = max_legal_dbm(float(tx["antenna_gain_dbi"]))
        target = legal if tx["max_legal"] else min(int(tx["reduced_dbm"]), legal)
        env = read_text(self.txpower_env)
        match = re.search(r"^HALOW_TX_DBM=(\d+)", env, re.MULTILINE)
        info = self._run(["iw", "dev", INTERFACE, "info"], timeout=10) if self._present() else None
        applied = re.search(r"txpower ([\d.]+) dBm", info.stdout) if info is not None else None
        return {
            **tx,
            "max_legal_dbm": legal,
            "target_dbm": target,
            "configured_dbm": int(match.group(1)) if match else None,
            "applied_dbm": float(applied.group(1)) if applied else None,
            "country": self._country(),
        }

    def state(self) -> dict:
        data = self.summary()
        data["interface"] = INTERFACE
        data["mac"] = self._address()["mac"] if data["present"] else ""
        data["radio"] = self.radio()
        data["rssi_note"] = RSSI_NOTE
        data["tx"] = self._tx()
        data["settings"] = self._public_settings()
        data["access_point"] = (
            self._access_point or data["station"].get("ssid") or data["settings"]["ssid"] or None
        )
        data["scan"] = dict(self._scan)
        data["units"] = self._units.get()
        data["log"] = self._log.get()
        data["job"] = self.jobs.current()
        data["busy"] = self._lock.locked() or self.jobs.busy
        data["read_at"] = self._wall()
        return data

    # ---- actions

    @contextlib.contextmanager
    def _exclusive(self):
        if self.jobs.busy:
            raise ConflictError("A HaLow settings change is still running.")
        if not self._lock.acquire(blocking=False):
            raise ConflictError("Another HaLow action is still running.")
        try:
            yield
        finally:
            self._lock.release()

    def _require_present(self) -> None:
        if not self._present():
            raise UnavailableError(f"{INTERFACE} is not present: the HaLow radio is not up.")

    def reconnect(self) -> dict:
        self._require_present()
        with self._exclusive():
            result = self._wpa("reassociate", timeout=20)
        output = (result.stdout + result.stderr).strip()
        if result.returncode != 0 or output.splitlines()[-1:] != ["OK"]:
            raise CommandError(output or f"wpa_cli failed (exit {result.returncode}).")
        return {"ok": True, "message": "Reassociation requested."}

    def restart(self) -> dict:
        with self._exclusive():
            self._services.restart(SUPPLICANT_UNIT)
        return {"ok": True, "message": f"{SUPPLICANT_UNIT} restarted."}

    def set_txpower(self, values) -> dict:
        if not isinstance(values, dict):
            raise ValidationError("Invalid request.")
        settings = self._settings()
        tx = dict(settings["tx"])
        if "max_legal" in values:
            if not isinstance(values["max_legal"], bool):
                raise ValidationError("Choose the legal maximum or a reduced power.")
            tx["max_legal"] = values["max_legal"]
        if "reduced_dbm" in values:
            reduced = values["reduced_dbm"]
            if isinstance(reduced, bool) or not isinstance(reduced, int) or not 1 <= reduced <= 30:
                raise ValidationError("The reduced power is a whole number of dBm from 1 to 30.")
            tx["reduced_dbm"] = reduced
        if "antenna_gain_dbi" in values:
            gain = values["antenna_gain_dbi"]
            if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not 0 <= gain <= 30:
                raise ValidationError("The antenna gain is a number of dBi from 0 to 30.")
            tx["antenna_gain_dbi"] = round(float(gain), 1)
        country = self._country()
        if country != "US":
            raise ValidationError(
                "The legal limit is worked out for the US only; the radio's country is "
                f"{country or 'unknown'}."
            )
        legal = max_legal_dbm(tx["antenna_gain_dbi"])
        dbm = legal if tx["max_legal"] else min(tx["reduced_dbm"], legal)
        with self._exclusive():
            settings["tx"] = tx
            self._save_settings(settings)
            write_atomic(
                self.txpower_env,
                (
                    "# Written by pi5panel (HaLow tab); read by halow-txcap.service when halow0 "
                    f"appears.\nHALOW_TX_DBM={dbm}\n"
                ).encode(),
                0o644,
            )
            message = f"TX power set to {dbm} dBm; halow-txcap applies it whenever halow0 appears."
            if self._present():
                phy = self._phy()
                result = self._run(
                    ["iw", "phy", phy, "set", "txpower", "fixed", str(dbm * 100)], timeout=10
                )
                if result.returncode != 0:
                    raise CommandError(failure_text(result, "iw set txpower"))
                message = f"TX power set to {dbm} dBm."
        return {"ok": True, "message": message, "dbm": dbm}

    def scan(self) -> dict:
        self._require_present()
        with self._exclusive():
            out = (self._wpa("scan").stdout or "").strip()
            if out not in ("OK", "FAIL-BUSY"):
                raise CommandError(f"wpa_supplicant refused the scan: {out or 'no answer'}")
            rows: list[list[str]] = []
            for _ in range(8):
                self._sleep(1.0)
                rows = parse_scan_results(self._wpa("scan_results").stdout)
                if rows:
                    break
            settings = self._public_settings()
            results = []
            for fields in rows:
                ssid = fields[4] if len(fields) > 4 else ""
                bss = self._wpa("bss", fields[0]).stdout
                ies = re.search(r"^ie=([0-9a-fA-F]*)$", bss, re.MULTILINE)
                try:
                    operating = s1g.operating_channel(bytes.fromhex(ies.group(1))) if ies else None
                except ValueError:
                    operating = None
                results.append(
                    {
                        "bssid": fields[0],
                        "ssid": ssid,
                        "signal_dbm": int(fields[2]) if fields[2].lstrip("-").isdigit() else None,
                        "flags": fields[3],
                        "primary": s1g.from_alias_mhz(int(fields[1])),
                        "operating": operating,
                        "configured": bool(ssid) and ssid == settings["ssid"],
                    }
                )
            results.sort(
                key=lambda r: r["signal_dbm"] if r["signal_dbm"] is not None else -999, reverse=True
            )
            self._scan = {"results": results, "scanned_at": self._wall(), "error": ""}
        return dict(self._scan)

    def apply_settings(self, values) -> dict:
        """Change the expected access point (immediately) and, when they differ from the
        file, the SSID, security or passphrase of the station (a verified job)."""
        if not isinstance(values, dict):
            raise ValidationError("Invalid request.")
        settings = self._settings()
        expected_ssid = values.get("expected_ssid", settings["expected_ssid"])
        expected_bssid = values.get("expected_bssid", settings["expected_bssid"])
        if expected_ssid in ("", None):
            expected_ssid = None
        elif not isinstance(expected_ssid, str) or not 1 <= len(expected_ssid.encode()) <= 32:
            raise ValidationError("The expected network name must be 1 to 32 bytes long.")
        if expected_bssid in ("", None):
            expected_bssid = None
        elif not isinstance(expected_bssid, str) or not _MAC.fullmatch(expected_bssid):
            raise ValidationError("The expected BSSID is six colon-separated hex bytes.")
        current = self._public_settings()
        ssid = values.get("ssid", current["ssid"])
        security = values.get("security", current["security"] or "sae")
        passphrase = values.get("passphrase") or None
        if security not in SECURITIES:
            raise ValidationError("Choose WPA3 (SAE) or WPA2 (PSK).")
        encoded_ssid = encode_ssid(ssid)
        secret = encode_secret(passphrase, security) if passphrase is not None else None
        station_changes = (
            ssid != current["ssid"] or security != current["security"] or secret is not None
        )
        with self._exclusive():
            settings["expected_ssid"] = expected_ssid
            settings["expected_bssid"] = expected_bssid.lower() if expected_bssid else None
            self._save_settings(settings)
        if not station_changes:
            return {"ok": True, "message": "Expected access point saved.", "job": None}
        if not current["file_present"]:
            raise UnavailableError(
                f"{self.wpa_path} does not exist: the HaLow station is not set up."
            )

        def work(job):
            return self._change_station(job, encoded_ssid, ssid, security, secret)

        return {
            "ok": True,
            "message": "Applying.",
            "job": self.jobs.start("halow", f"Joining {ssid} over HaLow", work),
        }

    def _wait_for(self, ssid: str | None) -> str:
        deadline = self._monotonic() + self._verify_s
        while True:
            station = self._station()
            if station.get("state") == "COMPLETED" and (
                ssid is None or station.get("ssid") == ssid
            ):
                return station.get("ssid") or "?"
            if self._monotonic() >= deadline:
                return ""
            self._sleep(POLL_S)

    def _reconfigure(self, job) -> str:
        job.step("wpa_cli reconfigure")
        result = self._wpa("reconfigure", timeout=20)
        output = (result.stdout + result.stderr).strip()
        if result.returncode != 0 or output.splitlines()[-1:] != ["OK"]:
            return output or f"wpa_cli reconfigure failed (exit {result.returncode})"
        return ""

    def _change_station(self, job, encoded_ssid, ssid, security, secret) -> tuple[str, str]:
        original = read_optional(self.wpa_path)
        if original is None:
            return FAILED, f"{self.wpa_path} disappeared."
        header, blocks = parse_wpa(original.decode("utf-8", "replace"))
        first = station_block(blocks[0] if blocks else None, encoded_ssid, security, secret)
        blocks = [first, *blocks[1:]]
        job.step(f"writing {os.path.basename(self.wpa_path)}")
        write_atomic(self.wpa_path, render_wpa(header, blocks).encode(), 0o600)
        error = self._reconfigure(job)
        reached = "" if error else self._wait_for(ssid)
        if reached:
            return SUCCEEDED, f"halow0 is on {reached}."
        reason = error or f"halow0 did not associate to {ssid} within {self._verify_s:g} s."
        job.step("restoring the previous station file")
        write_atomic(self.wpa_path, original, 0o600)
        error = self._reconfigure(job)
        if error:
            return FAILED, f"{reason} Reloading the previous file failed: {error}"
        back = self._wait_for(None)
        tail = f"halow0 is back on {back}." if back else "halow0 has not associated yet."
        return ROLLED_BACK, f"{reason} The previous settings are back; {tail}"
