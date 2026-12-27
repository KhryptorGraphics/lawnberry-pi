"""The systemd units this box depends on: status, recent log, and a restart
where one is safe.

Restart policies:
* "safe": restarts after a plain confirmation.
* "danger": cuts links other machines use; the request must carry the unit
  name typed by the user, and the page shows why first.
* None: not offered here (the reason says where it is managed instead).

Restarts are queued with `systemctl --no-block`, so no request waits for a
unit; the panel's own restart is delayed so its reply still gets out.
"""

from __future__ import annotations

import threading

from .errors import CommandError, ValidationError
from .runner import run_command

UNITS = (
    {"unit": "netpanel.service", "label": "This panel", "restart": "safe",
     "warning": "The panel restarts and is unreachable for a few seconds; sessions are kept in memory, so you "
                "sign in again afterwards. Nothing else is affected."},
    {"unit": "netpanel-relay.service", "label": "HaLow LAN relay (br-ap, proxy ARP, DHCP relay)", "restart": "danger",
     "warning": "netpanel-ap@halow0 requires the relay, so systemd restarts the HaLow access point too: the Pi 5, "
                "the Alta and the mower lose their HaLow link, their /32 routes and proxy ARP entries until both "
                "units are back and the stations re-associate (typically 10-30 s). RTK corrections to the rover "
                "over HaLow stop meanwhile."},
    {"unit": "netpanel-ap@halow0.service", "label": "HaLow access point (hostapd_s1g on halow0)", "restart": "danger",
     "warning": "Every HaLow station (Pi 5, Alta, mower) is disconnected and must re-associate; their HaLow "
                "traffic, including RTK corrections to the rover, stops for 10-30 s or longer if a station "
                "does not come back by itself."},
    {"unit": "morse-halow.service", "label": "HaLow driver loader (modprobe morse)", "restart": "safe",
     "warning": "Runs `modprobe morse` again. Nothing changes while the driver is loaded; nothing is unloaded."},
    {"unit": "intel5300-wifi.service", "label": "Intel 5300 driver loader (modprobe iwlwifi)", "restart": "safe",
     "warning": "Runs `modprobe iwlwifi` again. Nothing changes while the driver is loaded; nothing is unloaded."},
    {"unit": "rtk-base.service", "label": "RTK base station (str2str)", "restart": None,
     "warning": "Managed on the Base station tab: starting this unit opens the GNSS receiver's port to verify "
                "the base position, which must not happen while a survey runs."},
    {"unit": "NetworkManager.service", "label": "NetworkManager", "restart": "danger",
     "warning": "NetworkManager owns wlan0, the uplink to {wifi} that this panel and every LAN client of the relay "
                "use. A restart can drop the uplink for several seconds or longer, cutting off this page, and the "
                "HaLow relay re-detects its uplink afterwards. If wlan0 does not come back, the box is only "
                "reachable on site."},
)
_POLICY = {entry["unit"]: entry for entry in UNITS}
_PROPERTIES = ("Id,Description,LoadState,ActiveState,SubState,Result,NRestarts,StateChangeTimestamp,"
               "UnitFileState,MainPID,Type")
LOG_LINES = 12
SELF_UNIT = "netpanel.service"


def parse_show(text: str) -> dict[str, dict[str, str]]:
    """`systemctl show` of several units: blank-line separated blocks, keyed by Id."""
    units: dict[str, dict[str, str]] = {}
    for block in text.split("\n\n"):
        props = dict(line.partition("=")[::2] for line in block.splitlines() if "=" in line)
        if props.get("Id"):
            units[props["Id"]] = props
    return units


def assess(props: dict[str, str], note: dict | None = None) -> dict:
    """Badge for a unit; `note` ({kind, reason}) overrides it when the state is expected."""
    active, sub = props.get("ActiveState", "unknown"), props.get("SubState", "")
    result = props.get("Result", "")
    if props.get("LoadState") not in (None, "loaded"):
        badge = {"kind": "error", "label": props.get("LoadState", "missing"), "reason": "The unit is not installed."}
    elif active == "active":
        oneshot = props.get("Type") == "oneshot"
        badge = {"kind": "ok", "label": "done" if oneshot else sub or "active",
                 "reason": "Ran successfully and stays active." if oneshot else "Running."}
    elif active == "failed":
        badge = {"kind": "error", "label": "failed", "reason": f"Failed ({result or 'unknown result'})."}
    elif active in ("activating", "deactivating", "reloading"):
        badge = {"kind": "warn", "label": active, "reason": f"{active.capitalize()} ({sub})."}
    else:
        badge = {"kind": "warn", "label": active, "reason": "Not running."}
    if note and badge["kind"] != "ok":
        badge = {**badge, **note}
    return badge


class Services:
    def __init__(self, runner=run_command, *, notes=None, schedule=None, wifi: str = "", base: bool = True):
        # A board without an RTK base (`serve --network-only`) does not list its service.
        self._units = [entry for entry in UNITS if base or entry["unit"] != "rtk-base.service"]
        self._wifi = wifi or "the house Wi-Fi"       # the site file's LAN_SSID
        self._run = runner
        self._notes = notes or (lambda: {})       # -> {unit: {kind, reason}} for expected states
        self._schedule = schedule or (lambda delay, work: threading.Timer(delay, work).start())

    def status(self) -> dict:
        names = [entry["unit"] for entry in self._units]
        shown = self._run(["systemctl", "show", *names, "--timestamp=unix", f"--property={_PROPERTIES}"], timeout=10)
        units = parse_show(shown.stdout)
        notes = self._notes()
        result = []
        for entry in self._units:
            props = units.get(entry["unit"], {"LoadState": "not-found"})
            since = props.get("StateChangeTimestamp", "")
            restarts = props.get("NRestarts", "")
            pid = props.get("MainPID", "0")
            journal = self._run(["journalctl", "--unit", entry["unit"], "--lines", str(LOG_LINES), "--no-pager",
                                 "--quiet", "--output", "short-iso"], timeout=10)
            result.append({
                **entry,
                "warning": entry["warning"].replace("{wifi}", self._wifi),
                "description": props.get("Description", ""),
                "state": props.get("ActiveState", "unknown"),
                "sub_state": props.get("SubState", ""),
                "result": props.get("Result", ""),
                "enabled": props.get("UnitFileState", ""),
                "since": int(since[1:]) if since.startswith("@") and since[1:].isdigit() else None,
                "restarts": int(restarts) if restarts.isdigit() else None,
                "pid": int(pid) if pid.isdigit() and pid != "0" else None,
                "badge": assess(props, notes.get(entry["unit"])),
                "log": journal.stdout.splitlines()[-LOG_LINES:] if journal.returncode == 0 else [],
            })
        return {"services": result, "error": "" if shown.returncode == 0 else shown.stderr.strip()}

    def restart(self, unit, confirm) -> dict:
        entry = _POLICY.get(unit) if isinstance(unit, str) else None
        if entry is None:
            raise ValidationError("Unknown service.")
        if entry["restart"] is None:
            raise ValidationError(f"{unit} cannot be restarted here. {entry['warning']}")
        if entry["restart"] == "danger" and confirm != unit:
            raise ValidationError(f"Type {unit} to confirm this restart.")
        if entry["restart"] == "safe" and confirm is not True:
            raise ValidationError("The restart was not confirmed.")
        argv = ["systemctl", "--no-block", "restart", unit]
        if unit == SELF_UNIT:
            self._schedule(1.0, lambda: self._run(argv, timeout=10))
            return {"ok": True, "message": "The panel restarts in a moment; this page reconnects by itself."}
        result = self._run(argv, timeout=10)
        if result.returncode != 0:
            raise CommandError(f"systemctl refused: {result.stderr.strip() or 'exit ' + str(result.returncode)}")
