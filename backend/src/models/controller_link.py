"""Payload models for the dual-controller status layer (Pi 5 primary, Libre Alta backup).

Served by ``GET /api/v2/controllers`` and the ``telemetry.controllers`` topic.
Every value is a measurement, a value derived from measurements, an explicitly
simulated value (``simulated: true``, SIM_MODE only) or an explicit
``not_wired`` / ``not_configured`` / ``unknown`` state with a ``detail`` that
names what is missing. Nothing here is a placeholder number.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ControllerRole(StrEnum):
    PRIMARY = "primary"  # Raspberry Pi 5
    BACKUP = "backup"  # Libre Alta


class PeerStatus(StrEnum):
    OK = "ok"
    LATE = "late"
    LOST = "lost"
    NOT_CONFIGURED = "not_configured"


class HeartbeatState(StrEnum):
    NOT_CONFIGURED = "not_configured"
    RUNNING = "running"
    SIMULATED = "simulated"
    ERROR = "error"


class FailoverState(StrEnum):
    """State names of the failover design (section 5), plus ``not_configured``."""

    NOT_CONFIGURED = "not_configured"
    BOOT_DISARMED = "boot_disarmed"
    PEER_VALIDATED = "peer_validated"
    RUN_AUTHORIZED = "run_authorized"  # never produced by this backend
    FAULT_LATCHED = "fault_latched"


class MuxSource(StrEnum):
    PI = "pi"
    ALTA = "alta"
    UNKNOWN = "unknown"
    NOT_WIRED = "not_wired"


class LocalController(BaseModel):
    role: ControllerRole | None = Field(
        description="Role of this controller, from config only. null = not configured. "
        "Under SIM_MODE with no configured role it is the simulated value 'primary'."
    )
    name: str | None = Field(description="Configured display name. null = not configured.")
    detail: str | None = Field(description="What is missing when role is null.")
    hostname: str | None = Field(description="Kernel hostname (measured).")
    board_model: str | None = Field(
        description="Board model from the device tree (measured). null where there is none."
    )
    uptime_s: float = Field(description="Seconds since this backend process started (measured).")
    version: str | None = Field(description="Installed package version, null if not installed.")
    commit: str | None = Field(description="Short git commit of the checkout, null if unreadable.")
    boot_id: str | None = Field(
        description="Session id of this process (8 hex digits), new on every start. "
        "null while the heartbeat is not configured."
    )


class PeerController(BaseModel):
    role: ControllerRole | None = Field(description="The other role. null while local role unset.")
    name: str | None = Field(description="Configured display name of the peer.")
    status: PeerStatus = Field(
        description="ok: age < late_after_ms. late: late_after_ms <= age < lost_after_ms. "
        "lost: age >= lost_after_ms, or nothing received yet. not_configured: no heartbeat."
    )
    detail: str | None = Field(description="Human-readable reason for the status.")
    last_seen_age_ms: int | None = Field(
        description="Milliseconds since the last accepted heartbeat, by the local monotonic "
        "clock. null = none received."
    )
    missed_heartbeats: int | None = Field(
        description="Whole heartbeat periods elapsed since the last accepted heartbeat (derived)."
    )
    received: int = Field(description="Heartbeats accepted since start.")
    rejected: int = Field(
        description="Heartbeats rejected since start (bad MAC, wrong sender or version, "
        "stale, repeated or out of order)."
    )
    sequence: int | None = Field(description="Sequence number of the last accepted heartbeat.")
    boot_id: str | None = Field(description="Peer session id (8 hex digits) as it reported.")
    reported_state: FailoverState | None = Field(
        description="The peer's own failover state as carried in its last heartbeat."
    )
    reported_fault_bits: int | None = Field(description="Fault flags byte from the peer.")
    hears_us: bool | None = Field(
        description="true once the peer has echoed this process's boot_id, i.e. it receives "
        "our heartbeats. null = not known."
    )


class HeartbeatLink(BaseModel):
    state: HeartbeatState = Field(
        description="Whether the heartbeat runs. not_configured is the shipped default."
    )
    detail: str = Field(description="Why the heartbeat is in this state.")
    missing: list[str] = Field(
        description="Config keys / environment variables that must be set before the "
        "heartbeat runs. Empty when running or simulated."
    )
    transport: Literal["halow", "ethernet", "wifi-bench"] | None = Field(
        description="Configured inter-controller transport. null = not chosen (open decision). "
        "wifi-bench is a bench test over WiFi, not a designed link."
    )
    designed_transport: bool | None = Field(
        description="true for a designed link (halow, ethernet); false for wifi-bench, which "
        "must be shown as a bench test; null while no transport is chosen."
    )
    local_address: str | None = Field(
        description="This controller's address on the inter-controller link. null = not set."
    )
    peer_address: str | None = Field(description="The peer's address. null = not set.")
    port: int | None = Field(description="UDP port, the same on both controllers. null = not set.")
    protocol_version: int = Field(description="Heartbeat wire-format version.")
    period_ms: int = Field(description="Send period. Documented: 200 ms.")
    late_after_ms: int = Field(description="Age at which the peer is shown as late.")
    lost_after_ms: int = Field(description="Age at which the peer is lost. Documented: 600 ms.")
    sent: int = Field(description="Heartbeats sent since start.")
    last_sent_age_ms: int | None = Field(description="Milliseconds since the last send.")
    error: str | None = Field(description="Last transport error, if any.")


class Failover(BaseModel):
    state: FailoverState = Field(
        description="State of the documented failover state machine on this controller."
    )
    since: datetime | None = Field(description="When this state was entered. null if not running.")
    since_age_s: float | None = Field(description="Seconds in this state.")
    reason: str | None = Field(
        description="Cause of a latched fault: peer_timeout, peer_session_changed (it "
        "restarted) or peer_reported_fault (also after a restart: the latch is persisted), "
        "'persisted latch unreadable' when the stored latch could not be read at start, "
        "'unknown' when it carried no reason. else null."
    )
    rearm_required: bool = Field(
        description="true while fault_latched: the latch does not clear when the peer returns "
        "or the backend restarts."
    )
    action_taken: Literal["none", "stopped", "stop_not_confirmed"] = Field(
        description="What this controller did about the fault that is latched now. none: nothing "
        "(no fault, a latch restored after a restart, or authority is observe). stopped: "
        "authorisation revoked and every output confirmed safe. stop_not_confirmed: the stop "
        "runs, or an output did not confirm it."
    )
    detail: str = Field(description="The state in plain words.")
    documented_response: list[str] = Field(
        description="What the design documents say a surviving controller must do. authority "
        "and action_taken say what this one does."
    )
    needed_to_act: list[str] = Field(
        description="Undecided or unbuilt items between this controller and the documented "
        "response. While authority is observe the first item says why."
    )


class ServoMux(BaseModel):
    source: MuxSource = Field(
        description="Which controller's PWM the multiplexer passes. not_wired = cannot be read."
    )
    detail: str = Field(description="Why the source is what it is, or what is missing.")
    simulated: bool = Field(description="true when source is a simulated value (SIM_MODE).")


class RelayState(BaseModel):
    commanded: Literal["on", "off", "unknown", "not_configured", "not_wired"] = Field(
        description="Last state this controller commanded on the output, where it knows it."
    )
    contact: Literal["closed", "open", "no_readback", "not_wired"] = Field(
        description="Measured contact state. no_readback = the output exists but is not sensed."
    )
    detail: str = Field(description="What the value refers to and what is undecided.")


class ControllerRelays(BaseModel):
    pto: RelayState = Field(description="This controller's output in the blade (PTO) circuit.")
    engine_stop: RelayState = Field(description="This controller's engine-stop contact.")


class RelayChain(BaseModel):
    local: ControllerRelays
    peer: ControllerRelays


class HalowLink(BaseModel):
    """Per-controller HaLow link, mapped from ``models/halow_link.py`` HaLowLinkStatus."""

    state: str = Field(
        description="up, degraded, down or unknown from the link service; 'unavailable' when "
        "nothing reports this link (no service running, or the peer's link)."
    )
    interface: str | None = Field(None, description="HaLow network interface name.")
    associated: bool | None = Field(
        None, description="Associated with its access point. null = not probed."
    )
    ssid: str | None = Field(
        None, description="SSID of the access point it is associated with. null = not probed."
    )
    bssid: str | None = Field(
        None, description="BSSID (radio MAC) of that access point. null = not probed."
    )
    expected_ssid: str | None = Field(
        None,
        description="The access point this controller should be on (HALOW_EXPECTED_SSID). "
        "null = not configured.",
    )
    on_expected_ap: bool | None = Field(
        None,
        description="Associated with the expected SSID. null = no SSID expected, or not probed.",
    )
    peer_reachable: bool | None = Field(
        None,
        description="The probed address answered the probe bound to the HaLow interface, i.e. "
        "over the radio. null = not probed.",
    )
    peer_addr: str | None = Field(
        None, description="Address the link check probes. null = not configured."
    )
    route_dev: str | None = Field(
        None,
        description="Information only: the interface the routing table picks for peer_addr. "
        "Another uplink to the same LAN is normal and does not degrade the link. null = not "
        "probed or no peer configured.",
    )
    beyond_addr: str | None = Field(
        None,
        description="The address behind the access point that the second probe asks: the gateway "
        "of the HaLow interface's default route, or HALOW_BEYOND_ADDR. null = not checked.",
    )
    beyond_reachable: bool | None = Field(
        None,
        description="It answered over the radio. false for several checks makes the link degraded: "
        "the access point passes nothing on. null = not checked.",
    )
    beyond_failures: int | None = Field(
        None,
        description="Checks in a row in which the access point answered and beyond_addr did not.",
    )
    rtt_ms: float | None = Field(None, description="Round-trip time of the last probe.")
    consecutive_failures: int | None = Field(None, description="Failed probes in a row.")
    reconnect_attempts: int | None = Field(
        None, description="Recovery attempts by this process since the link was last up."
    )
    last_error: str | None = Field(None, description="Last link error.")
    last_change: datetime | None = Field(None, description="When the state last changed.")
    last_checked: datetime | None = Field(None, description="When the link was last checked.")
    recovery_mode: str | None = Field(
        None,
        description="observe (report only; the privileged halow-link ladder repairs) or "
        "actuate (this process runs the recovery ladder). null = not reported.",
    )
    recovery_permitted: bool | None = Field(
        None,
        description="Whether this process may perform recovery. null = not yet determined.",
    )


class HalowLinks(BaseModel):
    local: HalowLink
    peer: HalowLink


class Halow(BaseModel):
    state: str = Field(
        description="This controller's link state (up, degraded, down, unknown), or "
        "'unavailable' when the HaLow link service is not running."
    )
    detail: str = Field(
        description="One sentence on the local link, staleness, and why the peer's is absent."
    )
    links: HalowLinks = Field(description="One link per controller: local and peer.")


class ControllersStatus(BaseModel):
    """Full controller-status payload (REST body and WebSocket ``data``)."""

    timestamp: datetime = Field(description="When this status was built (UTC).")
    source: Literal["hardware", "simulated"] = Field(
        description="simulated under SIM_MODE, else hardware. Same information as simulated."
    )
    simulated: bool = Field(
        description="true only under SIM_MODE: peer, heartbeat, failover and mux are simulated."
    )
    authority: Literal["observe", "stop"] = Field(
        description="observe: a lost peer is reported and nothing is stopped "
        "(config/tractor.yaml: the platform is not enabled, or interlocks.stop_on_peer_loss is "
        "disabled). stop: a lost peer makes this controller revoke the authorisation and stop "
        "on its own outputs. The multiplexer and the peer's outputs are never commanded."
    )
    estop_latched: bool = Field(description="The shared E-stop latch (read-only, measured).")
    local: LocalController = Field(description="This controller.")
    peer: PeerController = Field(description="The other controller, as seen from this one.")
    heartbeat: HeartbeatLink = Field(description="The heartbeat link and its settings.")
    failover: Failover = Field(description="Failover state machine.")
    mux: ServoMux = Field(description="Steering-source multiplexer (Pololu #2806).")
    relays: RelayChain = Field(description="Blade (PTO) and engine-stop outputs per controller.")
    halow: Halow = Field(description="HaLow link per controller (local from the link service).")


class PowerChannel(BaseModel):
    channel: int = Field(description="INA3221 channel number, 1 to 3.")
    role: Literal["battery", "unused"] = Field(description="What the channel measures.")
    state: Literal["real", "simulated", "unavailable", "unused"] = Field(
        description="real = measured; simulated = SIM_MODE; unavailable = no reading; "
        "unused = nothing wired."
    )
    voltage_v: float | None = Field(description="Bus voltage in volts.")
    current_a: float | None = Field(
        description="Current in amperes; negative = discharging, by the existing convention."
    )
    power_w: float | None = Field(description="voltage_v times current_a, in watts.")
    age_s: float | None = Field(
        description="Seconds since the driver last read the bus. A large value means the "
        "numbers are a held last reading, not a live one."
    )
    detail: str | None = Field(description="Why there is no value, when there is none.")


class PowerChannels(BaseModel):
    timestamp: datetime = Field(description="When this response was built (UTC).")
    sensor: Literal["ina3221"] = Field(description="The power monitor.")
    simulated: bool = Field(description="true under SIM_MODE.")
    channels: list[PowerChannel] = Field(description="Channels 1 to 3, in order.")


__all__ = [
    "ControllerRelays",
    "ControllerRole",
    "ControllersStatus",
    "Failover",
    "FailoverState",
    "Halow",
    "HalowLink",
    "HalowLinks",
    "HeartbeatLink",
    "HeartbeatState",
    "LocalController",
    "MuxSource",
    "PeerController",
    "PeerStatus",
    "PowerChannel",
    "PowerChannels",
    "RelayChain",
    "RelayState",
    "ServoMux",
]
