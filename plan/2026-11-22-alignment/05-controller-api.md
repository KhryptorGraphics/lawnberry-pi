# Controller status API

Backend contract for the dashboard's controller panel: the two controllers (Raspberry Pi 5,
primary; Libre Alta, backup), the heartbeat between them, the failover state, the steering
multiplexer, the relay chain, and INA3221 channel detail.

The JSON examples and the field tables in this file are produced by calling the code, and
`tests/contract/test_controllers_api.py` fails if an example stops matching the response models.
Simulation only: nothing here has run on the mower.

## 1. What exists

| | |
|---|---|
| REST | `GET /api/v2/controllers`: full status. No parameters, no request body, always 200. |
| REST | `GET /api/v2/power/channels`: INA3221 readings per channel. Always 200. |
| WebSocket | Topic `telemetry.controllers` on `/api/v2/ws/telemetry`. |
| Topic rate | One message every 1.0 s, whatever cadence the client has set (the hub cadence is 1 to 10 Hz; this topic does not follow it). |
| Topic payload | `data` is exactly the body of `GET /api/v2/controllers`. |
| REST | `POST /api/v2/controllers/rearm`: clears the reported failover latch (section 8). |
| Write routes | Only the re-arm above. There is no failover or relay route. |

Subscribe like every other topic: send `{"type": "subscribe", "topic": "telemetry.controllers"}`.
Messages arrive in the standard envelope (section 5).

## 2. Rules the dashboard must follow

1. **`authority` is always `"observe"`.** The backend watches the peer and reports. On peer loss it
   does not stop the mower, switch the multiplexer or drive a relay, and `failover.action_taken`
   is always `"none"`. Do not present a latched fault as "the mower was stopped".
   `failover.documented_response` is what the design documents say should happen;
   `failover.needed_to_act` is what blocks it.
2. **`simulated: true` means the peer is not real.** It appears only under `SIM_MODE=1`. Then the
   peer, the heartbeat counters, the failover state and `mux.source` come from an in-process
   simulated peer. Show a "simulated" marker.
3. **A missing value is `null` or a named state, never a number.** `not_configured`, `not_wired`,
   `no_readback`, `unknown` and `unavailable` each come with a `detail` string written for the
   operator. Show the detail; do not substitute a default.
4. **Do not show the not-covered cases as protected.** Both controllers failed, shared power loss,
   a stuck relay, a jammed linkage and a controller that hangs while still sending heartbeats are
   not detected by anything here.
5. **`fault_latched` does not clear when the peer returns, nor on a restart.** `peer.status` goes
   back to `ok` while `failover.state` stays `fault_latched`. That is the documented behaviour.
   The latch is persisted (section 8) and is cleared only by `POST /api/v2/controllers/rearm`,
   which the backend refuses while the peer is still lost.
6. **`heartbeat.designed_transport: false` is a bench test.** It means `transport` is
   `wifi-bench`: the heartbeat runs over WiFi, which is not a designed controller link (the design
   allows HaLow or Ethernet). Show it as "bench test", never as the mower's link.

## 3. `GET /api/v2/controllers`: fields

Kinds: **real** = measured by this process; **derived** = computed from real values; **config** =
read from `config/controllers.yaml`; **constant** = fixed text or value; **placeholder** = an
explicit not-wired state that will carry a real value later. "simulated in SIM" means the value is
produced by the simulated peer when `simulated` is true.

`relays` is `{ "local": {...}, "peer": {...} }` and each side is `{ "pto": RelayState,
"engine_stop": RelayState }`. `local` is this controller, `peer` is the other one.
`halow.links` is `{ "local": HalowLink, "peer": HalowLink }`.

#### Top level

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `timestamp` | string (ISO 8601, UTC) |  | When this status was built (UTC). | real |
| `source` | string | `hardware`, `simulated` | simulated under SIM_MODE, else hardware. Same information as simulated. | derived |
| `simulated` | boolean |  | true only under SIM_MODE: peer, heartbeat, failover and mux are simulated. | real |
| `authority` | string | `observe` | This service only observes. It never commands the multiplexer or a relay. | constant |
| `estop_latched` | boolean |  | The shared E-stop latch (read-only, measured). | real |
| `local` | object |  | This controller. | - |
| `peer` | object |  | The other controller, as seen from this one. | - |
| `heartbeat` | object |  | The heartbeat link and its settings. | - |
| `failover` | object |  | Failover state machine (observe-only). | - |
| `mux` | object |  | Steering-source multiplexer (Pololu #2806). | - |
| `relays` | object |  | Blade (PTO) and engine-stop outputs per controller. | - |
| `halow` | object |  | HaLow link per controller (not available on this branch). | - |

#### `local`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `role` | string or null | `primary`, `backup` | Role of this controller, from config only. null = not configured. Under SIM_MODE with no configured role it is the simulated value 'primary'. | config (simulated in SIM if unset) |
| `name` | string or null |  | Configured display name. null = not configured. | config |
| `detail` | string or null |  | What is missing when role is null. | derived |
| `hostname` | string or null |  | Kernel hostname (measured). | real |
| `board_model` | string or null |  | Board model from the device tree (measured). null where there is none. | real |
| `uptime_s` | number |  | Seconds since this backend process started (measured). | real |
| `version` | string or null |  | Installed package version, null if not installed. | real |
| `commit` | string or null |  | Short git commit of the checkout, null if unreadable. | real |
| `boot_id` | string or null |  | Session id of this process (8 hex digits), new on every start. null while the heartbeat is not configured. | real (seeded in SIM) |

#### `peer`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `role` | string or null | `primary`, `backup` | The other role. null while local role unset. | derived |
| `name` | string or null |  | Configured display name of the peer. | config |
| `status` | string | `ok`, `late`, `lost`, `not_configured` | ok: age < late_after_ms. late: late_after_ms <= age < lost_after_ms. lost: age >= lost_after_ms, or nothing received yet. not_configured: no heartbeat. | derived (simulated in SIM) |
| `detail` | string or null |  | Human-readable reason for the status. | derived |
| `last_seen_age_ms` | integer or null |  | Milliseconds since the last accepted heartbeat, by the local monotonic clock. null = none received. | real (simulated in SIM) |
| `missed_heartbeats` | integer or null |  | Whole heartbeat periods elapsed since the last accepted heartbeat (derived). | derived |
| `received` | integer |  | Heartbeats accepted since start. | real (simulated in SIM) |
| `rejected` | integer |  | Heartbeats rejected since start (bad MAC, wrong sender or version, stale, repeated or out of order). | real (simulated in SIM) |
| `sequence` | integer or null |  | Sequence number of the last accepted heartbeat. | real (simulated in SIM) |
| `boot_id` | string or null |  | Peer session id (8 hex digits) as it reported. | real (simulated in SIM) |
| `reported_state` | string or null | `not_configured`, `boot_disarmed`, `peer_validated`, `run_authorized`, `fault_latched` | The peer's own failover state as carried in its last heartbeat. | real (simulated in SIM) |
| `reported_fault_bits` | integer or null |  | Fault flags byte from the peer. | real (simulated in SIM) |
| `hears_us` | boolean or null |  | true once the peer has echoed this process's boot_id, i.e. it receives our heartbeats. null = not known. | real (simulated in SIM) |

#### `heartbeat`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `state` | string | `not_configured`, `running`, `simulated`, `error` | Whether the heartbeat runs. not_configured is the shipped default. | derived |
| `detail` | string |  | Why the heartbeat is in this state. | derived |
| `missing` | array of string |  | Config keys / environment variables that must be set before the heartbeat runs. Empty when running or simulated. | derived |
| `transport` | string or null | `halow`, `ethernet`, `wifi-bench` | Configured inter-controller transport. null = not chosen (open decision). wifi-bench is a bench test over WiFi, not a designed link. | config |
| `designed_transport` | boolean or null |  | true for a designed link (halow, ethernet); false for wifi-bench, which must be shown as a bench test; null while no transport is chosen. | derived from config |
| `local_address` | string or null |  | This controller's address on the inter-controller link. null = not set. | config |
| `peer_address` | string or null |  | The peer's address. null = not set. | config |
| `port` | integer or null |  | UDP port, the same on both controllers. null = not set. | config |
| `protocol_version` | integer |  | Heartbeat wire-format version. | constant |
| `period_ms` | integer |  | Send period. Documented: 200 ms. | config (documented default) |
| `late_after_ms` | integer |  | Age at which the peer is shown as late. | config (not in the documents) |
| `lost_after_ms` | integer |  | Age at which the peer is lost. Documented: 600 ms. | config (documented default) |
| `sent` | integer |  | Heartbeats sent since start. | real (simulated in SIM) |
| `last_sent_age_ms` | integer or null |  | Milliseconds since the last send. | real (simulated in SIM) |
| `error` | string or null |  | Last transport error, if any. | real |

#### `failover`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `state` | string | `not_configured`, `boot_disarmed`, `peer_validated`, `run_authorized`, `fault_latched` | State of the documented failover state machine on this controller. | derived (simulated in SIM) |
| `since` | string (ISO 8601, UTC) or null |  | When this state was entered. null if not running. | derived |
| `since_age_s` | number or null |  | Seconds in this state. | derived |
| `reason` | string or null |  | Cause of a latched fault: peer_timeout or peer_reported_fault (also after a restart: the latch is persisted), 'persisted latch unreadable' when the stored latch could not be read at start, 'unknown' when it carried no reason. else null. | derived (persisted) |
| `rearm_required` | boolean |  | true while fault_latched: the latch does not clear when the peer returns or the backend restarts. | derived |
| `action_taken` | string | `none` | This phase is observe-only: the state is reported, no output is commanded. | constant |
| `detail` | string |  | The state in plain words. | derived |
| `documented_response` | array of string |  | What the design documents say a surviving controller must do (not done here). | constant (quoted from the documents) |
| `needed_to_act` | array of string |  | Undecided or unbuilt items that block wiring the documented response. | constant |

#### `mux`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `source` | string | `pi`, `alta`, `unknown`, `not_wired` | Which controller's PWM the multiplexer passes. not_wired = cannot be read. | placeholder until wired (simulated in SIM) |
| `detail` | string |  | Why the source is what it is, or what is missing. | constant |
| `simulated` | boolean |  | true when source is a simulated value (SIM_MODE). | real |

#### `relays.local.pto`, `relays.local.engine_stop`, `relays.peer.pto`, `relays.peer.engine_stop`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `commanded` | string | `on`, `off`, `unknown`, `not_configured`, `not_wired` | Last state this controller commanded on the output, where it knows it. | real for local pto when the tractor platform is enabled; else placeholder |
| `contact` | string | `closed`, `open`, `no_readback`, `not_wired` | Measured contact state. no_readback = the output exists but is not sensed. | placeholder until a read-back is wired |
| `detail` | string |  | What the value refers to and what is undecided. | constant |

#### `halow`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `state` | string |  | 'unavailable' until the HaLow link service is merged. | placeholder until the HaLow service is merged |
| `detail` | string |  | Why the block is unavailable. | constant |
| `links` | object |  | One link per controller: local and peer. | - |

#### `halow.links.local`, `halow.links.peer`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `state` | string |  | 'unavailable' until the HaLow link service is merged. | placeholder until the HaLow service is merged |
| `interface` | string or null |  | HaLow network interface name. | placeholder until the HaLow service is merged |
| `associated` | boolean or null |  | Associated with its access point. | placeholder until the HaLow service is merged |
| `peer_reachable` | boolean or null |  | The probed address answers. | placeholder until the HaLow service is merged |
| `peer_addr` | string or null |  | Address the link check probes. | placeholder until the HaLow service is merged |
| `rtt_ms` | number or null |  | Round-trip time of the last probe. | placeholder until the HaLow service is merged |
| `consecutive_failures` | integer or null |  | Failed probes in a row. | placeholder until the HaLow service is merged |
| `reconnect_attempts` | integer or null |  | Reconnects tried since start. | placeholder until the HaLow service is merged |
| `last_error` | string or null |  | Last link error. | placeholder until the HaLow service is merged |
| `last_change` | string (ISO 8601, UTC) or null |  | When the state last changed. | placeholder until the HaLow service is merged |
| `last_checked` | string (ISO 8601, UTC) or null |  | When the link was last checked. | placeholder until the HaLow service is merged |


### State meanings

`peer.status`

| Value | Condition |
|---|---|
| `ok` | Last accepted heartbeat less than `heartbeat.late_after_ms` ago (400 ms). |
| `late` | `late_after_ms` <= age < `lost_after_ms` (400 to 599 ms). |
| `lost` | Age >= `lost_after_ms` (600 ms), or no heartbeat accepted since start (`last_seen_age_ms` is then null). |
| `not_configured` | No heartbeat is running; see `heartbeat.missing`. |

`heartbeat.state`

| Value | Meaning |
|---|---|
| `not_configured` | Something in `heartbeat.missing` is unset or invalid. No socket is open. This is the shipped default. |
| `running` | The UDP heartbeat is being sent and received. |
| `simulated` | `SIM_MODE=1`: in-process peer, no socket. |
| `error` | Configured, but the socket could not be opened or a send failed; `heartbeat.error` has the reason. |

`failover.state`

| Value | Meaning |
|---|---|
| `not_configured` | The state machine is not running (no heartbeat). |
| `boot_disarmed` | Started; no two-way heartbeat yet. A peer that was never heard keeps the controller here; it does not latch. |
| `peer_validated` | The peer's heartbeats arrive and the peer has echoed this session, so traffic flows both ways. |
| `run_authorized` | In the documents' state list. **Never produced in this phase**: nothing here grants run authority. |
| `fault_latched` | The peer went silent for `lost_after_ms` after having been heard (`reason: "peer_timeout"`), or the peer reported its own latched fault (`reason: "peer_reported_fault"`). Stays until re-armed. |

`mux.source`: `pi`, `alta`, `unknown`, `not_wired`. On real hardware it is always `not_wired` in
this phase: the select line has no read-back. `pi` appears only as a simulated value.

`relays.*.commanded`: `on`, `off` (last commanded state), `unknown` (not reported to this
controller), `not_configured` (the tractor platform is disabled), `not_wired` (no such output
exists). `relays.*.contact`: `closed`, `open`, `no_readback`, `not_wired`. No contact read-back
exists anywhere today, so `closed` and `open` never appear.

## 4. Examples of `GET /api/v2/controllers`

Hostname, board model, version, commit and uptime in the examples are fixed sample identity values
so that the file is stable; on a real controller they are measured.

### 4.1 Simulation, everything healthy (`SIM_MODE=1`)

```json
{
  "timestamp": "2026-11-22T12:00:05Z",
  "source": "simulated",
  "simulated": true,
  "authority": "observe",
  "estop_latched": false,
  "local": {
    "role": "primary",
    "name": null,
    "detail": null,
    "hostname": "lawnberry-pi5",
    "board_model": "Raspberry Pi 5 Model B Rev 1.0",
    "uptime_s": 47.0,
    "version": "0.1.0",
    "commit": "cbc5eed",
    "boot_id": "d82c07cd"
  },
  "peer": {
    "role": "backup",
    "name": null,
    "status": "ok",
    "detail": null,
    "last_seen_age_ms": 0,
    "missed_heartbeats": 0,
    "received": 26,
    "rejected": 0,
    "sequence": 26,
    "boot_id": "629f6fbe",
    "reported_state": "peer_validated",
    "reported_fault_bits": 0,
    "hears_us": true
  },
  "heartbeat": {
    "state": "simulated",
    "detail": "SIM_MODE: in-process simulated peer.",
    "missing": [],
    "transport": null,
    "designed_transport": null,
    "local_address": null,
    "peer_address": null,
    "port": null,
    "protocol_version": 1,
    "period_ms": 200,
    "late_after_ms": 400,
    "lost_after_ms": 600,
    "sent": 26,
    "last_sent_age_ms": 0,
    "error": null
  },
  "failover": {
    "state": "peer_validated",
    "since": "2026-11-22T12:00:00.200000Z",
    "since_age_s": 4.8,
    "reason": null,
    "rearm_required": false,
    "action_taken": "none",
    "detail": "Two-way heartbeat established with the peer.",
    "documented_response": [
      "Latch the fault and revoke run, starter, PTO and movement permission (docs/2026-10-30-software-only-dual-controller-failover-design.md line 121).",
      "Request PTO OFF and ENGINE OFF on the surviving controller's own outputs, without waiting for the peer (docs/2026-10-30-software-only-dual-controller-failover-design.md line 122; constitution Principle VI).",
      "Request both levers NEUTRAL and throttle IDLE only on outputs the survivor controls; otherwise report NEUTRAL_NOT_COMMANDABLE (docs/2026-10-30-software-only-dual-controller-failover-design.md line 123).",
      "The engine is shut off on a controller fault. An E-stop is different: there the engine keeps running (decision D5; constitution Principle VI).",
      "Stay latched after the peer returns, until a deliberate human re-arm (docs/2026-10-30-software-only-dual-controller-failover-design.md lines 110, 125)."
    ],
    "needed_to_act": [
      "An owner decision to couple peer loss to the stop path. This phase only reports it.",
      "The engine-stop contact form and its wiring (docs/tractor-platform.md Open decisions 2).",
      "The relay coil supply and the relay GPIO pins (docs/tractor-platform.md Open decisions 3 and 5).",
      "A designed and verified PTO contact for each controller (docs/tractor-platform.md Open decisions 8).",
      "The inter-controller transport, addresses, port and shared key (config/controllers.yaml)."
    ]
  },
  "mux": {
    "source": "pi",
    "detail": "Simulated: the Pi 5 (master input) is the normal steering source.",
    "simulated": true
  },
  "relays": {
    "local": {
      "pto": {
        "commanded": "not_configured",
        "contact": "no_readback",
        "detail": "The tractor platform is disabled (config/tractor.yaml enabled: false), so no blade output is driven. No contact read-back exists. Whether this output is a permission contact or the engaging contact is not decided (conflict C1, docs/tractor-platform.md Open decisions 5 and 8)."
      },
      "engine_stop": {
        "commanded": "not_wired",
        "contact": "not_wired",
        "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
      }
    },
    "peer": {
      "pto": {
        "commanded": "unknown",
        "contact": "no_readback",
        "detail": "The heartbeat does not carry the peer's output state, and the peer's PTO contact is not in the verified inventory."
      },
      "engine_stop": {
        "commanded": "not_wired",
        "contact": "not_wired",
        "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
      }
    }
  },
  "halow": {
    "state": "unavailable",
    "detail": "The HaLow link service is not on this branch (it is on feat/halow-reconnect-resilience). Each controller will report its own link here.",
    "links": {
      "local": {
        "state": "unavailable",
        "interface": null,
        "associated": null,
        "peer_reachable": null,
        "peer_addr": null,
        "rtt_ms": null,
        "consecutive_failures": null,
        "reconnect_attempts": null,
        "last_error": null,
        "last_change": null,
        "last_checked": null
      },
      "peer": {
        "state": "unavailable",
        "interface": null,
        "associated": null,
        "peer_reachable": null,
        "peer_addr": null,
        "rtt_ms": null,
        "consecutive_failures": null,
        "reconnect_attempts": null,
        "last_error": null,
        "last_change": null,
        "last_checked": null
      }
    }
  }
}
```

### 4.2 Real hardware with the shipped configuration (nothing configured)

```json
{
  "timestamp": "2026-11-22T12:00:05Z",
  "source": "hardware",
  "simulated": false,
  "authority": "observe",
  "estop_latched": false,
  "local": {
    "role": null,
    "name": null,
    "detail": "Set controllers.local.role in config.",
    "hostname": "lawnberry-pi5",
    "board_model": "Raspberry Pi 5 Model B Rev 1.0",
    "uptime_s": 47.0,
    "version": "0.1.0",
    "commit": "cbc5eed",
    "boot_id": null
  },
  "peer": {
    "role": null,
    "name": null,
    "status": "not_configured",
    "detail": "The heartbeat is not configured; see heartbeat.missing.",
    "last_seen_age_ms": null,
    "missed_heartbeats": null,
    "received": 0,
    "rejected": 0,
    "sequence": null,
    "boot_id": null,
    "reported_state": null,
    "reported_fault_bits": null,
    "hears_us": null
  },
  "heartbeat": {
    "state": "not_configured",
    "detail": "Not configured; no socket is opened. Missing: controllers.local.role (primary | backup); controllers.heartbeat.transport (halow | ethernet | wifi-bench); controllers.local.address; controllers.peer.address; controllers.heartbeat.port; environment variable LAWNBERRY_CONTROLLER_LINK_KEY",
    "missing": [
      "controllers.local.role (primary | backup)",
      "controllers.heartbeat.transport (halow | ethernet | wifi-bench)",
      "controllers.local.address",
      "controllers.peer.address",
      "controllers.heartbeat.port",
      "environment variable LAWNBERRY_CONTROLLER_LINK_KEY"
    ],
    "transport": null,
    "designed_transport": null,
    "local_address": null,
    "peer_address": null,
    "port": null,
    "protocol_version": 1,
    "period_ms": 200,
    "late_after_ms": 400,
    "lost_after_ms": 600,
    "sent": 0,
    "last_sent_age_ms": null,
    "error": null
  },
  "failover": {
    "state": "not_configured",
    "since": null,
    "since_age_s": null,
    "reason": null,
    "rearm_required": false,
    "action_taken": "none",
    "detail": "No heartbeat is configured, so the failover state machine is not running.",
    "documented_response": [
      "Latch the fault and revoke run, starter, PTO and movement permission (docs/2026-10-30-software-only-dual-controller-failover-design.md line 121).",
      "Request PTO OFF and ENGINE OFF on the surviving controller's own outputs, without waiting for the peer (docs/2026-10-30-software-only-dual-controller-failover-design.md line 122; constitution Principle VI).",
      "Request both levers NEUTRAL and throttle IDLE only on outputs the survivor controls; otherwise report NEUTRAL_NOT_COMMANDABLE (docs/2026-10-30-software-only-dual-controller-failover-design.md line 123).",
      "The engine is shut off on a controller fault. An E-stop is different: there the engine keeps running (decision D5; constitution Principle VI).",
      "Stay latched after the peer returns, until a deliberate human re-arm (docs/2026-10-30-software-only-dual-controller-failover-design.md lines 110, 125)."
    ],
    "needed_to_act": [
      "An owner decision to couple peer loss to the stop path. This phase only reports it.",
      "The engine-stop contact form and its wiring (docs/tractor-platform.md Open decisions 2).",
      "The relay coil supply and the relay GPIO pins (docs/tractor-platform.md Open decisions 3 and 5).",
      "A designed and verified PTO contact for each controller (docs/tractor-platform.md Open decisions 8).",
      "The inter-controller transport, addresses, port and shared key (config/controllers.yaml)."
    ]
  },
  "mux": {
    "source": "not_wired",
    "detail": "The select line cannot be read. Only the Alta writes it, from a PCA9685 whose I2C bus and address are not decided, and the multiplexer supply is not chosen (docs/tractor-platform.md Open decisions 4 and 6).",
    "simulated": false
  },
  "relays": {
    "local": {
      "pto": {
        "commanded": "not_configured",
        "contact": "no_readback",
        "detail": "The tractor platform is disabled (config/tractor.yaml enabled: false), so no blade output is driven. No contact read-back exists. Whether this output is a permission contact or the engaging contact is not decided (conflict C1, docs/tractor-platform.md Open decisions 5 and 8)."
      },
      "engine_stop": {
        "commanded": "not_wired",
        "contact": "not_wired",
        "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
      }
    },
    "peer": {
      "pto": {
        "commanded": "unknown",
        "contact": "no_readback",
        "detail": "The heartbeat does not carry the peer's output state, and the peer's PTO contact is not in the verified inventory."
      },
      "engine_stop": {
        "commanded": "not_wired",
        "contact": "not_wired",
        "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
      }
    }
  },
  "halow": {
    "state": "unavailable",
    "detail": "The HaLow link service is not on this branch (it is on feat/halow-reconnect-resilience). Each controller will report its own link here.",
    "links": {
      "local": {
        "state": "unavailable",
        "interface": null,
        "associated": null,
        "peer_reachable": null,
        "peer_addr": null,
        "rtt_ms": null,
        "consecutive_failures": null,
        "reconnect_attempts": null,
        "last_error": null,
        "last_change": null,
        "last_checked": null
      },
      "peer": {
        "state": "unavailable",
        "interface": null,
        "associated": null,
        "peer_reachable": null,
        "peer_addr": null,
        "rtt_ms": null,
        "consecutive_failures": null,
        "reconnect_attempts": null,
        "last_error": null,
        "last_change": null,
        "last_checked": null
      }
    }
  }
}
```

### 4.3 Real hardware, heartbeat configured, peer lost

The addresses are the example pair from `docs/2026-10-30-intercontroller-ethernet-alternative.md`
(line 30); the port and names are sample values, not decisions. The peer sent heartbeats for 3 s
and then stopped; the status is read 2 s later.

```json
{
  "timestamp": "2026-11-22T12:00:05Z",
  "source": "hardware",
  "simulated": false,
  "authority": "observe",
  "estop_latched": false,
  "local": {
    "role": "primary",
    "name": "Pi 5",
    "detail": null,
    "hostname": "lawnberry-pi5",
    "board_model": "Raspberry Pi 5 Model B Rev 1.0",
    "uptime_s": 47.0,
    "version": "0.1.0",
    "commit": "cbc5eed",
    "boot_id": "7754c640"
  },
  "peer": {
    "role": "backup",
    "name": "Libre Alta",
    "status": "lost",
    "detail": "Last heartbeat 2000 ms ago (late at 400 ms, lost at 600 ms).",
    "last_seen_age_ms": 2000,
    "missed_heartbeats": 10,
    "received": 16,
    "rejected": 0,
    "sequence": 16,
    "boot_id": "5a17a001",
    "reported_state": "peer_validated",
    "reported_fault_bits": 0,
    "hears_us": true
  },
  "heartbeat": {
    "state": "running",
    "detail": "UDP heartbeat over ethernet.",
    "missing": [],
    "transport": "ethernet",
    "designed_transport": true,
    "local_address": "10.73.56.1",
    "peer_address": "10.73.56.2",
    "port": 47800,
    "protocol_version": 1,
    "period_ms": 200,
    "late_after_ms": 400,
    "lost_after_ms": 600,
    "sent": 26,
    "last_sent_age_ms": 0,
    "error": null
  },
  "failover": {
    "state": "fault_latched",
    "since": "2026-11-22T12:00:03.600000Z",
    "since_age_s": 1.4,
    "reason": "peer_timeout",
    "rearm_required": true,
    "action_taken": "none",
    "detail": "Peer fault latched. Observe-only: no output was commanded. The latch stays until a deliberate re-arm, also after the peer returns.",
    "documented_response": [
      "Latch the fault and revoke run, starter, PTO and movement permission (docs/2026-10-30-software-only-dual-controller-failover-design.md line 121).",
      "Request PTO OFF and ENGINE OFF on the surviving controller's own outputs, without waiting for the peer (docs/2026-10-30-software-only-dual-controller-failover-design.md line 122; constitution Principle VI).",
      "Request both levers NEUTRAL and throttle IDLE only on outputs the survivor controls; otherwise report NEUTRAL_NOT_COMMANDABLE (docs/2026-10-30-software-only-dual-controller-failover-design.md line 123).",
      "The engine is shut off on a controller fault. An E-stop is different: there the engine keeps running (decision D5; constitution Principle VI).",
      "Stay latched after the peer returns, until a deliberate human re-arm (docs/2026-10-30-software-only-dual-controller-failover-design.md lines 110, 125)."
    ],
    "needed_to_act": [
      "An owner decision to couple peer loss to the stop path. This phase only reports it.",
      "The engine-stop contact form and its wiring (docs/tractor-platform.md Open decisions 2).",
      "The relay coil supply and the relay GPIO pins (docs/tractor-platform.md Open decisions 3 and 5).",
      "A designed and verified PTO contact for each controller (docs/tractor-platform.md Open decisions 8).",
      "The inter-controller transport, addresses, port and shared key (config/controllers.yaml)."
    ]
  },
  "mux": {
    "source": "not_wired",
    "detail": "The select line cannot be read. Only the Alta writes it, from a PCA9685 whose I2C bus and address are not decided, and the multiplexer supply is not chosen (docs/tractor-platform.md Open decisions 4 and 6).",
    "simulated": false
  },
  "relays": {
    "local": {
      "pto": {
        "commanded": "not_configured",
        "contact": "no_readback",
        "detail": "The tractor platform is disabled (config/tractor.yaml enabled: false), so no blade output is driven. No contact read-back exists. Whether this output is a permission contact or the engaging contact is not decided (conflict C1, docs/tractor-platform.md Open decisions 5 and 8)."
      },
      "engine_stop": {
        "commanded": "not_wired",
        "contact": "not_wired",
        "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
      }
    },
    "peer": {
      "pto": {
        "commanded": "unknown",
        "contact": "no_readback",
        "detail": "The heartbeat does not carry the peer's output state, and the peer's PTO contact is not in the verified inventory."
      },
      "engine_stop": {
        "commanded": "not_wired",
        "contact": "not_wired",
        "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
      }
    }
  },
  "halow": {
    "state": "unavailable",
    "detail": "The HaLow link service is not on this branch (it is on feat/halow-reconnect-resilience). Each controller will report its own link here.",
    "links": {
      "local": {
        "state": "unavailable",
        "interface": null,
        "associated": null,
        "peer_reachable": null,
        "peer_addr": null,
        "rtt_ms": null,
        "consecutive_failures": null,
        "reconnect_attempts": null,
        "last_error": null,
        "last_change": null,
        "last_checked": null
      },
      "peer": {
        "state": "unavailable",
        "interface": null,
        "associated": null,
        "peer_reachable": null,
        "peer_addr": null,
        "rtt_ms": null,
        "consecutive_failures": null,
        "reconnect_attempts": null,
        "last_error": null,
        "last_change": null,
        "last_checked": null
      }
    }
  }
}
```

## 5. WebSocket message

Captured from the hub with one subscribed client (SIM). `data` has the same shape as section 4.

```json
{
  "event": "telemetry.data",
  "topic": "telemetry.controllers",
  "timestamp": "2026-11-22T12:00:00+00:00",
  "data": {
    "timestamp": "2026-11-22T12:00:05Z",
    "source": "simulated",
    "simulated": true,
    "authority": "observe",
    "estop_latched": false,
    "local": {
      "role": "primary",
      "name": null,
      "detail": null,
      "hostname": "lawnberry-pi5",
      "board_model": "Raspberry Pi 5 Model B Rev 1.0",
      "uptime_s": 47.0,
      "version": "0.1.0",
      "commit": "cbc5eed",
      "boot_id": "d82c07cd"
    },
    "peer": {
      "role": "backup",
      "name": null,
      "status": "ok",
      "detail": null,
      "last_seen_age_ms": 0,
      "missed_heartbeats": 0,
      "received": 26,
      "rejected": 0,
      "sequence": 26,
      "boot_id": "629f6fbe",
      "reported_state": "peer_validated",
      "reported_fault_bits": 0,
      "hears_us": true
    },
    "heartbeat": {
      "state": "simulated",
      "detail": "SIM_MODE: in-process simulated peer.",
      "missing": [],
      "transport": null,
      "designed_transport": null,
      "local_address": null,
      "peer_address": null,
      "port": null,
      "protocol_version": 1,
      "period_ms": 200,
      "late_after_ms": 400,
      "lost_after_ms": 600,
      "sent": 26,
      "last_sent_age_ms": 0,
      "error": null
    },
    "failover": {
      "state": "peer_validated",
      "since": "2026-11-22T12:00:00.200000Z",
      "since_age_s": 4.8,
      "reason": null,
      "rearm_required": false,
      "action_taken": "none",
      "detail": "Two-way heartbeat established with the peer.",
      "documented_response": [
        "Latch the fault and revoke run, starter, PTO and movement permission (docs/2026-10-30-software-only-dual-controller-failover-design.md line 121).",
        "Request PTO OFF and ENGINE OFF on the surviving controller's own outputs, without waiting for the peer (docs/2026-10-30-software-only-dual-controller-failover-design.md line 122; constitution Principle VI).",
        "Request both levers NEUTRAL and throttle IDLE only on outputs the survivor controls; otherwise report NEUTRAL_NOT_COMMANDABLE (docs/2026-10-30-software-only-dual-controller-failover-design.md line 123).",
        "The engine is shut off on a controller fault. An E-stop is different: there the engine keeps running (decision D5; constitution Principle VI).",
        "Stay latched after the peer returns, until a deliberate human re-arm (docs/2026-10-30-software-only-dual-controller-failover-design.md lines 110, 125)."
      ],
      "needed_to_act": [
        "An owner decision to couple peer loss to the stop path. This phase only reports it.",
        "The engine-stop contact form and its wiring (docs/tractor-platform.md Open decisions 2).",
        "The relay coil supply and the relay GPIO pins (docs/tractor-platform.md Open decisions 3 and 5).",
        "A designed and verified PTO contact for each controller (docs/tractor-platform.md Open decisions 8).",
        "The inter-controller transport, addresses, port and shared key (config/controllers.yaml)."
      ]
    },
    "mux": {
      "source": "pi",
      "detail": "Simulated: the Pi 5 (master input) is the normal steering source.",
      "simulated": true
    },
    "relays": {
      "local": {
        "pto": {
          "commanded": "not_configured",
          "contact": "no_readback",
          "detail": "The tractor platform is disabled (config/tractor.yaml enabled: false), so no blade output is driven. No contact read-back exists. Whether this output is a permission contact or the engaging contact is not decided (conflict C1, docs/tractor-platform.md Open decisions 5 and 8)."
        },
        "engine_stop": {
          "commanded": "not_wired",
          "contact": "not_wired",
          "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
        }
      },
      "peer": {
        "pto": {
          "commanded": "unknown",
          "contact": "no_readback",
          "detail": "The heartbeat does not carry the peer's output state, and the peer's PTO contact is not in the verified inventory."
        },
        "engine_stop": {
          "commanded": "not_wired",
          "contact": "not_wired",
          "detail": "No engine-stop output exists in the config or the code. The contact form is blocked on inspection of the mower (docs/tractor-platform.md Open decisions 2)."
        }
      }
    },
    "halow": {
      "state": "unavailable",
      "detail": "The HaLow link service is not on this branch (it is on feat/halow-reconnect-resilience). Each controller will report its own link here.",
      "links": {
        "local": {
          "state": "unavailable",
          "interface": null,
          "associated": null,
          "peer_reachable": null,
          "peer_addr": null,
          "rtt_ms": null,
          "consecutive_failures": null,
          "reconnect_attempts": null,
          "last_error": null,
          "last_change": null,
          "last_checked": null
        },
        "peer": {
          "state": "unavailable",
          "interface": null,
          "associated": null,
          "peer_reachable": null,
          "peer_addr": null,
          "rtt_ms": null,
          "consecutive_failures": null,
          "reconnect_attempts": null,
          "last_error": null,
          "last_change": null,
          "last_checked": null
        }
      }
    }
  }
}
```

## 6. `GET /api/v2/power/channels`

What already existed: `telemetry.power` and `/api/v2/dashboard/telemetry` carry the battery
voltage, current and power (INA3221 channel 3) but not the channel layout or a real / simulated /
unavailable mark per channel. This route adds that. It reads no hardware itself: it reports the
sensor manager's last reading. Channels 1 and 2 have nothing wired to them and are never read.

`state`: `real` (measured), `simulated` (`SIM_MODE=1`), `unavailable` (no reading; `detail` says
why), `unused` (channels 1 and 2). `age_s` is the time since the driver last read the bus: the
driver keeps returning its last value when a read fails, so a growing `age_s` means the numbers
are stale. Treat a reading older than a few seconds as stale in the UI.

#### Top level

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `timestamp` | string (ISO 8601, UTC) |  | When this response was built (UTC). | real |
| `sensor` | string | `ina3221` | The power monitor. | constant |
| `simulated` | boolean |  | true under SIM_MODE. | real |
| `channels` | array of object |  | Channels 1 to 3, in order. | - |

#### `channels[]`

| Field | Type | Allowed values | Meaning | Kind |
|---|---|---|---|---|
| `channel` | integer |  | INA3221 channel number, 1 to 3. | constant |
| `role` | string | `battery`, `unused` | What the channel measures. | constant |
| `state` | string | `real`, `simulated`, `unavailable`, `unused` | real = measured; simulated = SIM_MODE; unavailable = no reading; unused = nothing wired. | derived |
| `voltage_v` | number or null |  | Bus voltage in volts. | real (simulated in SIM) |
| `current_a` | number or null |  | Current in amperes; negative = discharging, by the existing convention. | real (simulated in SIM) |
| `power_w` | number or null |  | voltage_v times current_a, in watts. | derived |
| `age_s` | number or null |  | Seconds since the driver last read the bus. A large value means the numbers are a held last reading, not a live one. | real |
| `detail` | string or null |  | Why there is no value, when there is none. | derived |


Simulation (values from the simulated INA3221 driver):

```json
{
  "timestamp": "2026-11-22T12:00:00Z",
  "sensor": "ina3221",
  "simulated": true,
  "channels": [
    {
      "channel": 1,
      "role": "unused",
      "state": "unused",
      "voltage_v": null,
      "current_a": null,
      "power_w": null,
      "age_s": null,
      "detail": "Nothing is wired to this channel."
    },
    {
      "channel": 2,
      "role": "unused",
      "state": "unused",
      "voltage_v": null,
      "current_a": null,
      "power_w": null,
      "age_s": null,
      "detail": "Nothing is wired to this channel."
    },
    {
      "channel": 3,
      "role": "battery",
      "state": "simulated",
      "voltage_v": 12.6,
      "current_a": -2.0,
      "power_w": -25.2,
      "age_s": 0.2,
      "detail": null
    }
  ]
}
```

Sensor manager not started (also the shape for "INA3221 not online"):

```json
{
  "timestamp": "2026-11-22T12:00:00Z",
  "sensor": "ina3221",
  "simulated": false,
  "channels": [
    {
      "channel": 1,
      "role": "unused",
      "state": "unused",
      "voltage_v": null,
      "current_a": null,
      "power_w": null,
      "age_s": null,
      "detail": "Nothing is wired to this channel."
    },
    {
      "channel": 2,
      "role": "unused",
      "state": "unused",
      "voltage_v": null,
      "current_a": null,
      "power_w": null,
      "age_s": null,
      "detail": "Nothing is wired to this channel."
    },
    {
      "channel": 3,
      "role": "battery",
      "state": "unavailable",
      "voltage_v": null,
      "current_a": null,
      "power_w": null,
      "age_s": null,
      "detail": "The sensor manager has not been started."
    }
  ]
}
```

## 7. Where the numbers come from

Documented, implemented as written:

| Item | Value | Source |
|---|---|---|
| Heartbeat period | 200 ms (5 Hz), each direction | `docs/2026-10-30-software-only-dual-controller-failover-design.md` line 98; `docs/2026-10-30-primary-backup-software-control.md` line 24 |
| Peer lost | three missed periods, age >= 600 ms | failover design lines 100, 133-139 |
| Freshness | local monotonic receive time | failover design line 99 |
| Heartbeat content | protocol version, sender, session id, rising sequence, state, fault flags; authenticated; stale, repeated, replayed rejected | failover design line 99 |
| States | `BOOT_DISARMED`, `PEER_VALIDATED`, `RUN_AUTHORIZED`, `FAULT_LATCHED` | failover design lines 105-112 |
| Latch | survives peer reconnect; cleared only by a deliberate human re-arm | failover design lines 110, 125 |
| Dashboard update rate | about 1 Hz, separate from the heartbeat | failover design line 101 |
| Transport | chosen explicitly, `halow` or `ethernet`, no silent fallback (`wifi-bench` is accepted only as a labelled bench test, `designed_transport: false`) | failover design line 92; `docs/2026-10-30-intercontroller-ethernet-alternative.md` lines 14, 46 |
| Latch across a reboot | the latch survives a restart | failover design line 110 |
| INA3221 battery channel | 3 | `00-decisions.md` defaults |

Not in the documents, so left `not_configured` (config key with no default):

| Key | Why |
|---|---|
| `controllers.local.role` | Which machine this process runs on is not derivable. |
| `controllers.heartbeat.transport` | Open decision (HaLow or Ethernet). |
| `controllers.local.address`, `controllers.peer.address` | Only an example pair is documented. |
| `controllers.heartbeat.port` | Not documented. |
| `LAWNBERRY_CONTROLLER_LINK_KEY` (environment) | Authentication is required; the scheme and key are not documented. |
| `LAWNBERRY_CONTROLLER_ROLE`, `_NAME`, `_ADDRESS`, `_PEER_NAME`, `_PEER_ADDRESS`, `LAWNBERRY_CONTROLLER_LINK_TRANSPORT`, `_LINK_PORT`, `_LINK_PERIOD_MS`, `_LINK_LOST_AFTER_MISSED`, `_LINK_LATE_AFTER_MISSED` (environment) | Each overrides the matching `controllers.*` key when set and non-empty, so the deployed Pi sets them in its git-ignored `.env` and never edits the tracked `config/controllers.yaml`. A bad value keeps the link `not_configured`. `docs/controller-link-setup.md`. |

Not in the documents, defined by this implementation:

- **Wire format version 1**: 52-byte UDP datagram, a 20-byte body (magic `LBHB`, version,
  sender, state, fault flags, session id, sequence, peer session id) plus HMAC-SHA256. The
  documents target about 24 bytes and allow more for authentication. A Libre Alta implementation
  must match this format.
- **`late`**: two whole periods with nothing received (400 ms). Display only; key
  `controllers.heartbeat.late_after_missed`.
- **Peer-reported fault** latches once per report, so a re-armed controller is not latched again
  by each further heartbeat of a peer that is still latched.
- **Sequence wrap** (both implementations): the wire sequence is the send count mod 2^32
  (0xFFFFFFFF is followed by 0), and `heartbeat.sent` stays the true count. Within one session a
  frame is accepted only if it is newer by RFC 1982 serial-number arithmetic,
  `0 < (seq - last) mod 2^32 < 2^31`, so a frame exactly half the space away is rejected. The first
  frame of a session is accepted at any value. A peer restart is recognised by its new session id
  (`boot_id`), never by a low sequence, and the ended session's id is retired, so its frames stay
  rejected whatever their sequence.
- **Persisted latch**: `system_config` row 3 (`{"active": bool, "reason": str|null}`), written by
  the same persistence calls as the E-stop latch (row 2) and with its rules. No row = clear; an
  unreadable or malformed row = come up latched with reason `persisted latch unreadable`; a
  storage error is logged and never prevents the latch. The write runs off the event loop.
  Not under `SIM_MODE`: the simulated peer's latch is not persisted.

Reported as not wired because the documents leave them open (`docs/tractor-platform.md`, "Open
decisions"): the multiplexer select read-back and supply (4, 6), relay GPIO pins and coil supply
(3, 5), the engine-stop contact (2), the PTO contact role (8, conflict C1), and the Alta's I2C bus
and address (6).

## 8. Known limits of this phase

- `POST /api/v2/controllers/rearm` clears a latched fault. Body: `{"operator_confirmed": true}`.
  The service is observe-only, so the route changes the reported state and nothing on the
  machine: label the control as clearing the displayed fault, not as re-arming an output.

  | Response | When |
  |---|---|
  | 200, body as `GET /api/v2/controllers` | The latch was cleared (`failover.state` is `peer_validated`), or nothing was latched. |
  | 400 | `operator_confirmed` is `false`. |
  | 409, `detail` is a sentence | The peer is still lost or does not hear this controller, or the heartbeat is not configured. The latch stays. |
  | 422 | The body is missing or malformed. |

  Each controller holds its own latch: call the route on each backend. Do not offer "restart the
  backend" as the way to clear it: a restart does not clear it, and a restart needs physical
  access (`01-requirements-register.md` HLW-05).
- The latch survives a backend restart (section 7, "Persisted latch"). A restored latch reports
  its original `reason` and is cleared like any other, by the re-arm route once the peer is heard
  both ways; a successful re-arm writes the cleared state.
- One 600 ms gap in the heartbeat latches the displayed state on both controllers, and it then
  stays latched until the re-arm route is called.
- If the heartbeat socket cannot be opened at start (for example the interface is not up yet),
  `heartbeat.state` is `error` and the bind is retried in the background (after 1 s, then
  doubling up to 30 s) until it succeeds.
- `halow` is a fixed "unavailable" block until the HaLow link service is merged. Its `links.local`
  and `links.peer` objects already have that service's field names.
- The backend on the Libre Alta is assumed to be this same service with `role: backup`; that has
  not been run.
