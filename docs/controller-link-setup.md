# Controller link setup: Pi 5 (primary) and Libre Alta (backup)

**Status: nothing here is deployed, and nothing has been run between the two real machines.**
The Pi side lives in the backend (`backend/src/services/controller_link_service.py`). The Alta side
is the standalone program in `controller_agent/`. Both are **observe-only**: they exchange a
heartbeat, classify the peer, run the failover state machine and report it. Neither stops the
engine, opens a PTO contact, moves a servo or drives a relay.

## What the link is

| Item | Value | Source |
| --- | --- | --- |
| Heartbeat period | 200 ms each way | failover design, line 98 |
| Peer lost | three missed, 600 ms | failover design, line 100 |
| Peer shown "late" | 400 ms (display only, not in the design) | `controller_peer.py` lines 34-36 |
| Packet | 52 bytes: 20-byte body + HMAC-SHA256 | `plan/2026-11-22-alignment/05-controller-api.md` |
| Freshness | the receiver's own monotonic clock; no timestamp is sent | failover design, line 99 |
| Sequence | send count mod 2^32; newer by RFC 1982 serial arithmetic (see below) | `05-controller-api.md` section 7 |
| Fault latch | held until a deliberate human re-arm on that controller, also across a restart | failover design, lines 110-112 |

Sequence rule, the same in both programs: after `0xFFFFFFFF` the next sequence is `0`. Within
one session a heartbeat is accepted only if `0 < (seq - last) mod 2^32 < 2^31`, so duplicates,
replays and anything half the number space away are rejected, also across the wrap. A restarted
peer is recognised by its new session id (`boot_id`), not by its sequence starting again at 1;
the old session id is retired and its packets stay rejected.

"Failover design" is `docs/2026-10-30-software-only-dual-controller-failover-design.md`.

The backup never drives. It monitors, and on a fault it is meant to shut down, not take over
(`docs/2026-10-30-primary-backup-software-control.md` line 13;
`docs/2026-10-30-dual-controller-electrical-model.md` line 25).

## Decisions the owner must make first

1. **Transport.** The design allows HaLow or a direct Ethernet cable between the controllers
   (failover design, section 3). Neither is usable for this today:
   - the Alta's wired port `eth0` has no carrier (checked 2026-11-22);
   - the Alta shows no HaLow network interface, although its `halow-link` service is active;
   - the Alta is reachable only through its USB WiFi stick, `192.168.1.65`. The Pi is
     `192.168.1.32`, also on WiFi.

   **Running the heartbeat over that WiFi is a bench test, not the designed link.** It shares the
   house access point, so an access-point restart looks like a controller failure to both sides.
   It proves the two programs talk; it proves nothing about the mower's link.
2. **Addresses** of both controllers on the chosen link.
3. **UDP port**, the same on both. None is decided. The examples use `47800` only as a placeholder.
4. **Whether peer loss should act at all** (stop the engine, open the PTO permission). That needs
   the open electrical decisions in `docs/tractor-platform.md` "Open decisions" items 2, 3, 5, 6
   and 8. Until then both sides only report.

## The shared key

One secret, identical on both machines. It is never written to a config file or to git.

Generate it once, on either machine:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Use the 64 hexadecimal characters exactly as printed (no quotes, no spaces). Both programs use the
text of the variable byte for byte, so a stray space or quote on one side makes every packet fail
authentication, and each side then counts the other's packets as rejected.

## Install on the Alta

The Alta has no copy of the repository. It needs only the `controller_agent/` directory and
Python 3.10 or newer; nothing is installed with pip. Measured on the Alta 2026-11-22: Python

## The direct link (R20): 10.73.56.1 / 10.73.56.2

The Pi 5 and the Libre Alta are joined by a cable between their `eth0` ports, no switch and no
gateway: a `10.73.56.0/30` puts the Pi at `.1` and the Alta at `.2`. Every controller, IMU and
detector datagram goes over it, and nothing else does. The two netplan files live in
`systemd/controller-link/` (`…-pi5.yaml`, `…-alta.yaml`); install as
`/etc/netplan/60-lawnberry-controller-link.yaml` (0600) and reload with
`sudo netplan generate && sudo networkctl reload && sudo networkctl reconfigure eth0` — never
`netplan apply`, which would bounce Wi-Fi and HaLow too.

Ports on that link:

| Port | Traffic |
|---|---|
| UDP 47800 | controller heartbeat (this document) |
| UDP 47801 | IMU stream from the Alta (`docs/imu-on-the-alta.md`) |
| UDP 47802 | Alta NPU detections |

Every datagram is authenticated with the shared key in `LAWNBERRY_CONTROLLER_LINK_KEY` (64 hex
characters): `/apps/lawnberry-pi/.env`, mode 0600 on the Pi; `/etc/lawnberry/link.env`, mode 0640
`root:lawnberry`, on the Alta. The key is never in this repository.
3.10.12, no `lawnberry-agent` user, no `/etc/lawnberry`, no `/opt/lawnberry`.

From the workstation, in the repository:

```bash
scp -r controller_agent ubuntu@192.168.1.65:/tmp/controller_agent
scp systemd/lawnberry-controller-agent.service ubuntu@192.168.1.65:/tmp/
```

On the Alta:

```bash
sudo useradd --system --no-create-home --shell /usr/sbin/nologin lawnberry-agent
sudo mkdir -p /opt/lawnberry /etc/lawnberry
sudo rm -rf /opt/lawnberry/controller_agent
sudo mv /tmp/controller_agent /opt/lawnberry/controller_agent
sudo chown -R root:root /opt/lawnberry
sudo mv /tmp/lawnberry-controller-agent.service /etc/systemd/system/
```

Config, `/etc/lawnberry/controller-agent.json`, created with `sudo nano` and left world-readable
(it holds no secret). It is JSON because PyYAML is not part of Python:

```json
{
  "local": { "role": "backup", "name": "Libre Alta", "address": "192.168.1.65" },
  "peer": { "name": "Pi 5", "address": "192.168.1.32" },
  "heartbeat": {
    "transport": "wifi-bench",
    "port": 47800,
    "period_ms": 200,
    "lost_after_missed": 3,
    "late_after_missed": 2
  }
}
```

- `transport` is `ethernet`, `halow` or `wifi-bench`. It is a label; the socket binds to
  `local.address` whatever the label says. Use `wifi-bench` for the WiFi stick so the status and
  the log say what it is.
- The three timing values are optional and default to the documented ones. **They are not
  negotiated: they must match the Pi's `config/controllers.yaml`.**
- Unknown keys are an error. A key named `key` is an error: the secret does not go in this file.

Key, `/etc/lawnberry/controller-agent.env`:

```bash
sudo install -m 0600 -o root -g root /dev/null /etc/lawnberry/controller-agent.env
sudo nano /etc/lawnberry/controller-agent.env
# one line:  LAWNBERRY_CONTROLLER_LINK_KEY=<the 64 hex characters>
```

Check, then start:

```bash
cd /opt/lawnberry
sudo sh -c 'set -a; . /etc/lawnberry/controller-agent.env; python3 -m controller_agent --check'
sudo systemctl daemon-reload
sudo systemctl enable --now lawnberry-controller-agent
python3 -m controller_agent --status
journalctl -u lawnberry-controller-agent -f
```

`--check` prints one `OK:` line, or one plain line saying what is wrong, and exits non-zero. The
service does not restart on a configuration error (exit status 2); fix it and start it again.

The unit runs as an unprivileged user with `PrivateDevices=yes`, so the process cannot open a
GPIO, I2C or serial device. It does not touch the HaLow services.

## Configure the Pi

Do **not** edit `config/controllers.yaml` on the Pi: it is git-tracked and the Pi's checkout must
stay clean. Leave its `null`s as they are and set the values as environment variables in
`/apps/lawnberry-pi/.env` (git-ignored; the backend unit reads it). A set, non-empty variable
wins over the file (`backend/src/services/controller_link_config.py`, `ENV_OVERRIDES`):

```bash
# /apps/lawnberry-pi/.env
LAWNBERRY_CONTROLLER_ROLE=primary              # controllers.local.role: primary | backup
LAWNBERRY_CONTROLLER_NAME=Pi 5                 # controllers.local.name
LAWNBERRY_CONTROLLER_ADDRESS=192.168.1.32      # controllers.local.address (socket bind)
LAWNBERRY_CONTROLLER_PEER_NAME=Libre Alta      # controllers.peer.name
LAWNBERRY_CONTROLLER_PEER_ADDRESS=192.168.1.65 # controllers.peer.address
LAWNBERRY_CONTROLLER_LINK_TRANSPORT=wifi-bench # controllers.heartbeat.transport (WiFi addresses: a bench test)
LAWNBERRY_CONTROLLER_LINK_PORT=47800           # controllers.heartbeat.port
# Optional; the documented values apply when unset. They must match the agent's file.
# LAWNBERRY_CONTROLLER_LINK_PERIOD_MS=200
# LAWNBERRY_CONTROLLER_LINK_LOST_AFTER_MISSED=3
# LAWNBERRY_CONTROLLER_LINK_LATE_AFTER_MISSED=2
LAWNBERRY_CONTROLLER_LINK_KEY=<the same 64 hex characters>   # the shared key, only ever here
```

A value that is wrong (a port that is not a number, an unknown transport) keeps the link
`not_configured`, and `GET /api/v2/controllers` names the field under its file name
(`controllers.heartbeat.port`). The addresses above are examples from the bench.

In a development checkout the same values can be written in `config/controllers.yaml` instead:

```yaml
controllers:
  local:
    role: primary
    name: "Pi 5"
    address: 192.168.1.32
  peer:
    name: "Libre Alta"
    address: 192.168.1.65
  heartbeat:
    transport: wifi-bench   # these are WiFi addresses: a bench test, see the note below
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
| `heartbeat.designed_transport` | `false` on a WiFi bench run (`wifi-bench`), `true` on HaLow or Ethernet |
| `peer.status` | `ok` |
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

Stop the agent (`sudo systemctl stop lawnberry-controller-agent`) and within about 600 ms the Pi
shows `peer.status: lost` and `failover.state: fault_latched`, reason `peer_timeout`. Start it
again: the peer returns to `ok`, **the latch stays**, and the restarted agent latches too
(`peer_reported_fault`), because the Pi tells it so. A recovered link never re-arms anything
(failover design, line 112).

Each controller clears only its own latch, and refuses while it cannot hear the other:

- **Pi:** the Re-arm button on the Controllers page
  (`POST /api/v2/controllers/rearm` with `{"operator_confirmed": true}`).
- **Alta:** as root or as the agent's user:

  ```bash
  cd /opt/lawnberry && sudo python3 -m controller_agent --rearm
  ```

  It prints `rearmed: ...`, `not_latched: ...` or `refused: ...` (for example "the peer is still
  lost"), and exits 0, 0 or 1. The running agent makes the decision, not the command.

Do both. Either order works.

**The latch survives a restart, and a restart never clears it.** Each program writes its latch
when it is set and when it is re-armed: the Pi in its database (`system_config` row 3 of
`lawnberry.db`; row 2 is the E-stop), the agent in `fault-latch.json` in its `status_dir`. A
program that starts with a stored latch comes up `fault_latched` with the original reason, and
announces it to its peer, which then latches too (`peer_reported_fault`). A stored latch that
cannot be read comes up latched with reason `persisted latch unreadable`. Clear a persisted
latch the same way as any other: the re-arm above, once the peer is heard both ways; the re-arm
writes the cleared state. A storage error is logged (`latch_write_failed` in the agent's log)
and never prevents or undoes a latch in memory. Under `SIM_MODE` the Pi persists nothing.

When the agent latches it writes five `would_do` log lines and lists them in `--status` under
`failover.would_do`, each with `"performed": false`: revoke permissions, PTO off, engine off,
throttle idle, steering neutral (reported as `NEUTRAL_NOT_COMMANDABLE`). That is the documented
response (failover design, lines 121-123). None of it is carried out.

## What remains observe-only, and why

- **No output exists on either controller for a peer fault.** The agent has no GPIO, I2C, relay or
  PCA9685 code. The one place to add outputs later is `controller_agent/outputs.py`
  (`fault_response`).
- Blocked by `docs/tractor-platform.md` "Open decisions": the engine-kill contact form (2), the
  relay coil supply (3), the relay GPIO pins (5), the Alta's I2C bus and address (6), a PTO
  contact for each controller (8).
- **The Alta's latch does not survive a restart with the shipped unit yet.** The agent keeps
  `fault-latch.json` in `status_dir`, which defaults to `/run/lawnberry-controller-agent`, the
  unit's `RuntimeDirectory=`. systemd deletes that directory whenever the service stops,
  including an automatic restart (the unit has no `RuntimeDirectoryPreserve=`), and a reboot
  clears `/run`. Until the unit gives the latch a persistent directory (a change to
  `systemd/lawnberry-controller-agent.service`, not made here), only the Pi's latch persists.
  The Pi still sees an agent crash: systemd waits 1 s before restarting and the Pi's timeout is
  600 ms, so the Pi latches and its reported fault latches the restarted agent again.
- `run_authorized` is never entered by either side.
- A controller that has never heard its peer stays `boot_disarmed` and does not latch. The design
  pseudocode (failover design, line 139) would latch there; both programs follow the Pi-side
  behaviour.
- Timing is unmeasured: 600 ms is the design's first candidate, not a measured stopping time
  (failover design, line 100).
