# Controller link setup: Pi 5 (primary) and Libre Alta (backup)

**Status (2026-12-07): running on the bench between the Pi 5 and the Libre Alta, over the direct
Ethernet link.** The Pi side lives in the backend
(`backend/src/services/controller_link_service.py`). The Alta side is the standalone program in
`controller_agent/`, installed on the Alta as `lawnberry-controller-agent.service`. Both exchange a
heartbeat, classify the peer, run the failover state machine and report it. What a lost peer does:

- **The Pi stops the mower** (owner ruling R36, `interlocks.stop_on_peer_loss` in
  `config/tractor.yaml`; [`tractor-platform.md`](tractor-platform.md), "Losing the second
  controller"). Without this link configured the mower platform does not enable.
- **The Alta only reports.** It has no outputs.

The bench measurements are in `plan/2026-12-04-completion/RESULTS.md`, section "WP3".

## What the link is

| Item | Value | Source |
| --- | --- | --- |
| Heartbeat period | 200 ms each way | failover design, line 102 |
| Peer lost | three missed, 600 ms; both programs look at that moment, not at their next send | failover design, line 104; owner ruling R25 allows 700 ms |
| Peer shown "late" | 400 ms (display only, not in the design) | `controller_peer.py`, `LATE_AFTER_MISSED` |
| Packet | 52 bytes: 20-byte body + HMAC-SHA256 | `plan/2026-11-22-alignment/05-controller-api.md` |
| Freshness | the receiver's own monotonic clock; no timestamp is sent | failover design, line 103 |
| Sequence | send count mod 2^32; newer by RFC 1982 serial arithmetic (see below) | `05-controller-api.md` section 7 |
| Fault latch | held until a deliberate human re-arm on that controller, also across a restart | failover design, line 114 |

Sequence rule, the same in both programs: after `0xFFFFFFFF` the next sequence is `0`. Within
one session a heartbeat is accepted only if `0 < (seq - last) mod 2^32 < 2^31`, so duplicates,
replays and anything half the number space away are rejected, also across the wrap. A restarted
peer is recognised by its new session id (`boot_id`), not by its sequence starting again at 1;
the old session id is retired and its packets stay rejected.

"Failover design" is `docs/2026-10-30-software-only-dual-controller-failover-design.md`.

The backup never drives. It monitors, and on a fault it is meant to shut down, not take over
(`docs/2026-10-30-primary-backup-software-control.md` line 14;
`docs/2026-10-30-dual-controller-electrical-model.md` line 25).

## Transport, addresses and port

The heartbeat runs over a cable between the two boards' `eth0` ports (owner ruling R20; the
failover design, section 3, allows HaLow or a direct cable). There is no switch and no gateway:
a `10.73.56.0/30` puts the Pi at `.1` and the Alta at `.2`.

| | Pi 5 (primary) | Libre Alta (backup) |
| --- | --- | --- |
| Address on the link | `10.73.56.1` | `10.73.56.2` |
| Heartbeat | UDP `47800`, to the Alta's `47800` | UDP `47800`, to the Pi's `47800` |
| `transport` | `ethernet` | `ethernet` |
| Settings | `/apps/lawnberry-pi/.env` ([Configure the Pi](#configure-the-pi)) | `/etc/lawnberry/controller-agent.json` ([Install on the Alta](#install-on-the-alta)) |
| Shared key | `/apps/lawnberry-pi/.env`, owner `kp`, mode 0600 | `/etc/lawnberry/link.env`, `root:lawnberry`, mode 0640 |

The two netplan files live in `systemd/controller-link/` (`…-pi5.yaml`, `…-alta.yaml`); install
as `/etc/netplan/60-lawnberry-controller-link.yaml` (0600) and reload with
`sudo netplan generate && sudo networkctl reload && sudo networkctl reconfigure eth0` — never
`netplan apply`, which would bounce Wi-Fi and HaLow too.

The datagrams between the two boards all go over that cable:

| Port | Traffic |
|---|---|
| UDP 47800 | controller heartbeat (this document) |
| UDP 47801 | IMU stream from the Alta (`docs/imu-on-the-alta.md`) |
| UDP 47802 | Alta NPU detections (`docs/alta-npu-detections.md`) |
| UDP 47803 | Alta cut-line estimate (`docs/alta-cutline.md`) |

The Alta's detector also fetches its camera frames from the Pi's backend over it (HTTP, port
8081).

Every datagram is authenticated with the shared key in `LAWNBERRY_CONTROLLER_LINK_KEY`
([The shared key](#the-shared-key)). The key is never in this repository. `192.168.1.60` (Pi)
and `192.168.1.63` (Alta) are the boards' management addresses on the house network; the link
does not use them. On 2026-12-07 a 10 s `tcpdump` per interface on the Pi saw the heartbeat on
`eth0` only, none on `halow0` or `wlan0`.

`wifi-bench` is still accepted as a `transport`, for a run over WiFi on a desk. It is not the
designed link: it shares the house access point, so an access-point restart looks like a
controller failure to both sides. It proves the two programs talk; it proves nothing about the
mower's link.

## Still for the owner to decide

**What the Alta switches when it loses the Pi** (stop the engine, open the PTO permission). That
needs the open electrical decisions in `docs/tractor-platform.md` "Open decisions" items 2, 3, 6 and
8. Until then the Alta only reports.

## The shared key

One secret, identical on both machines. It is never written to a config file or to git. The same
key authenticates the IMU stream (47801), the detections (47802) and the cut-line estimate
(47803), so each machine holds it in one place.

Generate it once, on either machine:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Use the 64 hexadecimal characters exactly as printed (no quotes, no spaces). The heartbeat
programs use the text of the variable byte for byte; the IMU, detector and cut-line programs
decode it as 64 hex digits. A stray space or quote on one side makes packets fail
authentication, and the receiver counts them as rejected.

## Install on the Alta

The Alta has no copy of the repository. It needs only the `controller_agent/` directory and
Python 3.10 or newer (the Alta has 3.10.12); nothing is installed with pip.

From the workstation, in the repository, send the committed files (no caches) to the Alta's
management address:

```bash
git archive HEAD controller_agent systemd/lawnberry-controller-agent.service |
  ssh ubuntu@192.168.1.63 'rm -rf /tmp/lb-agent && mkdir /tmp/lb-agent && tar -xf - -C /tmp/lb-agent'
```

On the Alta:

```bash
id lawnberry-agent || sudo useradd --system --no-create-home --shell /usr/sbin/nologin lawnberry-agent
sudo mkdir -p /opt/lawnberry /etc/lawnberry
sudo rm -rf /opt/lawnberry/controller_agent
sudo cp -r /tmp/lb-agent/controller_agent /opt/lawnberry/controller_agent
sudo chown -R root:root /opt/lawnberry/controller_agent
sudo install -m 0644 /tmp/lb-agent/systemd/lawnberry-controller-agent.service /etc/systemd/system/
```

Change the owner of `controller_agent/` only: `/opt/lawnberry` also holds the IMU and NPU programs.

Config, `/etc/lawnberry/controller-agent.json`, owned by root and world-readable (it holds no
secret). It is JSON because PyYAML is not part of Python:

```json
{
  "local": { "role": "backup", "name": "Libre Alta", "address": "10.73.56.2" },
  "peer": { "name": "Pi 5", "address": "10.73.56.1" },
  "heartbeat": {
    "transport": "ethernet",
    "port": 47800,
    "period_ms": 200,
    "lost_after_missed": 3,
    "late_after_missed": 2
  }
}
```

- `transport` is `ethernet`, `halow` or `wifi-bench`. It is a label; the socket binds to
  `local.address` whatever the label says. Use `wifi-bench` only for a run over WiFi, so the
  status and the log say what it is.
- The three timing values are optional and default to the documented ones. **They are not
  negotiated: they must match the Pi's.**
- Unknown keys are an error. A key named `key` is an error: the secret does not go in this file.
- Two optional keys name the agent's directories. Leave them out: the defaults are the unit's own.
  - `status_dir`, default `/run/lawnberry-controller-agent` (the unit's `RuntimeDirectory=`):
    `status.json`, and the re-arm request and answer. systemd empties it on every stop.
  - `state_dir`, default `/var/lib/lawnberry-controller-agent` (the unit's `StateDirectory=`):
    `fault-latch.json`. It outlives a stop, a crash restart and a reboot.

Key: the unit reads `LAWNBERRY_CONTROLLER_LINK_KEY` from `/etc/lawnberry/link.env`, the Alta's one
key file (`root:lawnberry`, 0640; the IMU stream's unit reads the same file). systemd reads it as
root before it starts the agent as `lawnberry-agent`, so that user needs no access to the file.
Where the file does not exist yet:

```bash
getent group lawnberry || sudo groupadd --system lawnberry
sudo install -m 0640 -o root -g lawnberry /dev/null /etc/lawnberry/link.env
sudoedit /etc/lawnberry/link.env
# one line:  LAWNBERRY_CONTROLLER_LINK_KEY=<the 64 hex characters>
```

Check, then start:

```bash
cd /opt/lawnberry
sudo sh -c 'set -a; . /etc/lawnberry/link.env; python3 -m controller_agent --check'
sudo systemctl daemon-reload
sudo systemctl enable --now lawnberry-controller-agent
python3 -m controller_agent --status
journalctl -u lawnberry-controller-agent -f
```

`--check` prints one `OK:` line, or one plain line saying what is wrong, and exits non-zero. On the
Alta, 2026-12-07, it printed `OK: backup at 10.73.56.2:47800, peer 10.73.56.1, ethernet, every
200 ms, key present (64 bytes).` The service does not restart on a configuration error or when it
cannot use one of its two directories (exit status 2); fix it and start it again.

The unit runs as an unprivileged user with `PrivateDevices=yes`, so the process cannot open a
GPIO, I2C or serial device. It does not touch the HaLow services.

## Configure the Pi

Do **not** edit `config/controllers.yaml` on the Pi: it is git-tracked and the Pi's checkout must
stay clean. Leave its `null`s as they are and set the values as environment variables in
`/apps/lawnberry-pi/.env` (git-ignored; the backend unit reads it). A set, non-empty variable
wins over the file (`backend/src/services/controller_link_config.py`, `ENV_OVERRIDES`):

```bash
# /apps/lawnberry-pi/.env
# One assignment per line; a comment is a line of its own (see the note below).
# controllers.local.role: primary | backup
LAWNBERRY_CONTROLLER_ROLE=primary
# controllers.local.name
LAWNBERRY_CONTROLLER_NAME="Pi 5"
# controllers.local.address (the socket binds to it)
LAWNBERRY_CONTROLLER_ADDRESS=10.73.56.1
# controllers.peer.name
LAWNBERRY_CONTROLLER_PEER_NAME="Libre Alta"
# controllers.peer.address
LAWNBERRY_CONTROLLER_PEER_ADDRESS=10.73.56.2
# controllers.heartbeat.transport
LAWNBERRY_CONTROLLER_LINK_TRANSPORT=ethernet
# controllers.heartbeat.port
LAWNBERRY_CONTROLLER_LINK_PORT=47800
# Optional; the documented values apply when unset. They must match the agent's file.
# LAWNBERRY_CONTROLLER_LINK_PERIOD_MS=200
# LAWNBERRY_CONTROLLER_LINK_LOST_AFTER_MISSED=3
# LAWNBERRY_CONTROLLER_LINK_LATE_AFTER_MISSED=2
# The shared key: the same 64 hex characters as on the Alta, only ever here.
LAWNBERRY_CONTROLLER_LINK_KEY=<the same 64 hex characters>
```

A comment must be on a line of its own: systemd's `EnvironmentFile=` has no trailing comments and
keeps `# note` as part of the value (checked on the Alta, 2026-12-07: `KEY=primary  # note` is read
as `primary  # note`, and the link would stay `not_configured`). The two names are quoted because
they contain a space; systemd, python-dotenv and a shell then read them the same. Copy the file
before editing it (`cp -p .env .env.bak-<date>`); it stays mode 0600.

A value that is wrong (a port that is not a number, an unknown transport) keeps the link
`not_configured`, and `GET /api/v2/controllers` names the field under its file name
(`controllers.heartbeat.port`).

In a development checkout the same values can be written in `config/controllers.yaml` instead:

```yaml
controllers:
  local:
    role: primary
    name: "Pi 5"
    address: 10.73.56.1
  peer:
    name: "Libre Alta"
    address: 10.73.56.2
  heartbeat:
    transport: ethernet
    port: 47800
    period_ms: 200
    lost_after_missed: 3
    late_after_missed: 2
```

`transport` is `halow`, `ethernet` or `wifi-bench`, the same three values as the agent; anything
else keeps the link `not_configured`. Like the agent's, it is a label: the socket binds to
`local.address`. Use `wifi-bench` on both machines for a run over WiFi. The API then reports
`heartbeat.transport: "wifi-bench"` with `heartbeat.designed_transport: false` (and the agent's
`--status` shows the same flag), so the dashboard can mark the run as a bench test.
`designed_transport` is `true` for `halow` and `ethernet`, and `null` while nothing is set.

The key is read only from `LAWNBERRY_CONTROLLER_LINK_KEY` (never from a file in the checkout).

Then `sudo systemctl restart lawnberry-backend`. With `SIM_MODE=1` the backend never opens the
socket and shows a simulated peer instead.

## Verify

On the dashboard, open **Controllers** (`/controllers`; API `GET /api/v2/controllers`):

| Field | Expected when the link works |
| --- | --- |
| `simulated` | `false` |
| `heartbeat.state` | `running` (`not_configured` lists what is missing in `heartbeat.missing`) |
| `heartbeat.transport` | `ethernet` |
| `heartbeat.designed_transport` | `true` (`false` on a WiFi bench run, `wifi-bench`) |
| `peer.status` | `ok` |
| `peer.last_seen_age_ms` | under 400 (from 400 the peer shows `late`, from 600 `lost`) |
| `peer.hears_us` | `true` |
| `peer.rejected` | not rising. Rising means a wrong key or a wrong peer address |
| `peer.reported_state` | `peer_validated` |
| `failover.state` | `peer_validated` |

On the Alta, `python3 -m controller_agent --status` shows the same view from the other end
(`peer.status`, `peer.hears_us`, `failover.state`), with `"authority": "observe"`.

What the Pi can learn about the Alta comes only from the packet: session id (`boot_id`), sequence,
failover state and the fault-bits byte. The packet carries no uptime, hostname or version, so the
dashboard cannot show those for the peer. No fault bit has a defined meaning yet; both sides send 0.

## What happens on a fault, and how to re-arm

Stop the agent (`sudo systemctl stop lawnberry-controller-agent`) and the Pi marks the peer `late`
after 400 ms and `lost` after 600 ms without a heartbeat (counted from the last datagram's arrival,
which the Pi stamps within 10 ms of the wire); then it shows `peer.status: lost` and
`failover.state: fault_latched`, reason `peer_timeout`. Start the agent again: the peer returns to
`ok`, **the latch stays**, and the restarted agent latches too (`peer_reported_fault`), because
the Pi tells it so. A recovered link never re-arms anything (failover design, line 112).

A restart that is over within the 600 ms (`sudo systemctl restart lawnberry-controller-agent` can be)
counts as a loss too: the new session gives it away, and the Pi latches `peer_session_changed`.

The same happens the other way round. A restart of the Pi's backend (a deploy, a crash,
`sudo systemctl restart lawnberry-backend`) silences the Pi's heartbeat until the backend is up
again, so the Alta latches (`peer_timeout`, or `peer_session_changed` if it was that quick). The
backend comes back with the latch it had stored (or disarmed, if it had none), hears the Alta report
its fault, and latches (`peer_reported_fault`). **After every restart of the backend with the Alta
attached, re-arm both sides.**

Each controller clears only its own latch, and refuses while it cannot hear the other:

- **Pi:** the Re-arm button on the Controllers page
  (`POST /api/v2/controllers/rearm` with `{"operator_confirmed": true}`). The route requires
  operator authentication (`require_operator_auth`: a bearer token from `/api/v2/auth/login`, or
  an `X-Session-Id` manual-control session) unless the backend runs with
  `OPERATOR_AUTH_REQUIRED=0`, as the deployed unit did on 2026-12-07. It answers 409 while the
  peer is lost, and 200 with the new status after a re-arm.
- **Alta:** as root or as the agent's user:

  ```bash
  cd /opt/lawnberry && sudo python3 -m controller_agent --rearm
  ```

  It prints `rearmed: ...`, `not_latched: ...` or `refused: ...` (for example "the peer is still
  lost"), and exits 0, 0 or 1. The running agent makes the decision, not the command.

Do both. Either order works. The Pi refuses to authorise the mower until its own side is re-armed; a
re-arm authorises nothing by itself. The Pi does not wait for the Alta's re-arm, but until then the
Alta cannot report a new fault.

**The latch survives a restart, and a restart never clears it.** Each program writes its latch
when it is set and when it is re-armed: the Pi in its database (`system_config` row 3 of
`lawnberry.db`; row 2 is the E-stop), the agent in `fault-latch.json` in its `state_dir`
(`/var/lib/lawnberry-controller-agent`). A program that starts with a stored latch comes up
`fault_latched` with the original reason, and announces it to its peer, which then latches too
(`peer_reported_fault`). A stored latch that cannot be read comes up latched with reason
`persisted latch unreadable`. Clear a persisted latch the same way as any other: the re-arm
above, once the peer is heard both ways; the re-arm writes the cleared state. A storage error is
logged (`latch_write_failed` in the agent's log) and never prevents or undoes a latch in memory.
Under `SIM_MODE` the Pi persists nothing.

When the agent latches it writes five `would_do` log lines and lists them in `--status` under
`failover.would_do`, each with `"performed": false`: revoke permissions, PTO off, engine off,
throttle idle, steering neutral (reported as `NEUTRAL_NOT_COMMANDABLE`). That is the documented
response (failover design, lines 123-129). None of it is carried out.

## What only reports, and why

- **The Pi, while the mower platform is not enabled.** `authority` reads `observe`, and the first item
  of `failover.needed_to_act` says why. With the platform enabled it reads `stop`, and
  `failover.action_taken` says whether the stop was confirmed.
- **The Alta, always.** The agent has no GPIO, I2C, relay or PCA9685 code. The one place to add
  outputs later is `controller_agent/outputs.py` (`fault_response`).
- The Alta's outputs are blocked by `docs/tractor-platform.md` "Open decisions": the engine-kill
  contact form (2), the relay coil supply (3), the Alta's I2C bus and address (6), a PTO contact for
  each controller (8). Its relay pins are not decided either.
- **The agent keeps its latch where a restart cannot remove it.** `fault-latch.json` is in the
  unit's `StateDirectory=` (`/var/lib/lawnberry-controller-agent`), not in its
  `RuntimeDirectory=` (`/run/lawnberry-controller-agent`), which systemd empties on every stop,
  including an automatic restart, and which a reboot clears. Until 2026-12-07 the file was kept
  in `/run`, so the agent forgot a latch whenever it restarted. The Pi also sees an agent crash:
  systemd waits 1 s before restarting and the Pi's timeout is 600 ms, so the Pi latches, and its
  reported fault latches the restarted agent again.
- `run_authorized` is never entered by either side.
- A controller that has never heard its peer stays `boot_disarmed` and does not latch. The design
  pseudocode (failover design, line 143) would latch there; both programs follow the Pi-side
  behaviour.
- The 600 ms is the design's first candidate (failover design, line 104). Over loopback:
  200 cable pulls while mowing were detected within 602 ms on the Pi and 600 ms on the Alta, and
  the Pi's outputs were safe within 604 ms. The stopping time on the mower is not measured.
