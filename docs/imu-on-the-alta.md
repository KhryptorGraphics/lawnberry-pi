# The IMU: a Sense HAT on the Alta, streamed to the Pi

The mower steers on the Raspberry Pi Sense HAT's LSM9DS1. Since 2026-12-07 the HAT
is on the **Libre Alta**'s header, not the Pi 5's: the Alta is mounted where a tilt
means what the mower is doing, and it has the I2C bus the HAT needs. The Pi reads
the same chip **over the direct Ethernet cable** between the two boards.

```
        Alta 10.73.56.2                                    Pi 5 10.73.56.1
 ┌──────────────────────────────┐                   ┌───────────────────────────────┐
 │ lawnberry-imu.service        │   UDP 47801       │ BNO085Driver                  │
 │  Sense HAT LSM9DS1 @ 0x6a    │ ────────────────▶ │  transport: remote-udp         │
 │  FIFO 119 Hz → TiltFilter    │  50 Hz, 80 bytes  │  → roll, pitch, yaw, accel     │
 │  unix socket /run/lawnberry- │   HMAC-SHA256     │  → ImuReading (source: real)   │
 │  imu/api.sock ← altapanel    │                   │  → tilt cutoff, gates          │
 └──────────────────────────────┘                   └───────────────────────────────┘
```

## One owner

`lawnberry-imu` owns `/dev/i2c-1` on the Alta. The panel no longer opens the bus: it
asks the service over `/run/lawnberry-imu/api.sock` (`GET /status`, `/analysis`,
`/samples`, `/csv`; `POST /config`, `/calibrate`, `/events/clear`). The service also
runs the stream, so the sampler has exactly one thread and the panel cannot starve it.

The service unit (`systemd/lawnberry-imu.service`) is listed in
`install_services.sh` `NOT_INSTALLED_UNITS`: it runs on the Alta, and the Pi's
installer must not place it.

## The wire format (v1)

80 bytes, network byte order, one datagram per 20 ms:

| Field | Type | Meaning |
|---|---|---|
| magic | `4s` | `LBIM` |
| version | `B` | 1 |
| flags | `B` | bit0 the gyroscope's offset is known; bit1 `up` is valid |
| reserved | `H` | 0 |
| boot_id | `I` | random per process start, never 0 |
| seq | `I` | frames sent this process mod 2^32; the first is 1 |
| yaw_epoch | `I` | the tilt filter's restarts: a new epoch is a new yaw zero |
| up | `3f` | gravity direction, sensor axes (zeros when bit1 is clear) |
| accel | `3f` | specific force in g, sensor axes |
| yaw | `f` | relative yaw in degrees; NaN when unknown |
| mac | `32s` | HMAC-SHA256 of the 48 bytes above, key = the link key |

No timestamp crosses the wire: a frame is as fresh as its arrival, and the Pi's
`stale_after_s` (0.2 s) decides when that stops counting. Nothing is sent while the
sampler is not `running` or its newest sample is older than 100 ms, so a frozen value
never looks like a fresh one.

The Pi accepts a datagram only when it comes from `peer_address`, is 80 bytes, carries
a valid MAC, and its `seq` follows the last accepted one by RFC 1982 within the same
`boot_id`. A new `boot_id` starts a session and retires the old one; a new
`yaw_epoch` changes `heading_reference` (`alta_<boot_id>_<epoch>`), which is how the
heading estimator knows to drop its offset instead of taking the new zero for a turn.

## Configuration

Alta, `/etc/lawnberry/imu.json`:

```json
{
  "bus": "/dev/i2c-1",
  "settings": "/var/lib/lawnberry-imu/imu.json",
  "local": "10.73.56.2",
  "peer": "10.73.56.1",
  "port": 47801,
  "socket": "/run/lawnberry-imu/api.sock",
  "key_env": "LAWNBERRY_CONTROLLER_LINK_KEY"
}
```

The key itself lives in `/etc/lawnberry/link.env` (0640 `root:lawnberry`), read by the
unit's `EnvironmentFile`; the same 64 hex characters are in the Pi's
`/apps/lawnberry-pi/.env` (0600). It is never in this repository.

Pi, `config/hardware.yaml`:

```yaml
imu:
  type: LSM9DS1
  transport: remote-udp
  listen_address: 10.73.56.1
  port: 47801
  peer_address: 10.73.56.2
  key_env: LAWNBERRY_CONTROLLER_LINK_KEY
  stale_after_s: 0.2
  mounting: { x: "+x", y: "+y", z: "+z" }
```

## When the stream stops

An IMU that stops reading is **not** a rollover, so the E-stop is not latched: the
machine may be recovered and re-authorised. What it must not do is keep cutting or
driving on the last command (owner ruling R29). With the tractor platform enabled (it
ships disabled, and then a lost IMU stops nothing and tilt protection is just inactive):

- `TractorSafetyMonitor._imu_lost` revokes authorisation and runs the safe stop once,
  with a WARNING log line, on the transition from a reading to no reading;
- the `imu_reading` gate keeps blade-on, motion beyond neutral, throttle above idle
  and authorise refused until a reading returns. Neutral, idle and blade-off are
  always accepted, so recovery is never blocked.

Simulation (`SIM_MODE=1`) never opens a socket: the driver answers from its generator,
and `tests/unit/test_imu_remote_udp.py` covers the real path with `_sim` patched off.

## Deploying

Alta, the first time (it has no checkout: copy `alta_imu/` and `systemd/` over; later
updates: `runbooks/deploy-alta.md`):

```bash
sudo groupadd -f --system lawnberry
id lawnberry-imu >/dev/null 2>&1 || sudo useradd --system --home /var/lib/lawnberry-imu lawnberry-imu
sudo usermod -aG lawnberry,dialout lawnberry-imu
sudo install -d -m 0755 /etc/lawnberry /opt/lawnberry   # 0755: the unit's user reads imu.json
sudo cp -a alta_imu /opt/lawnberry/
sudo apt-get install -y libretech-dtoverlay             # ldto, from Libre Computer's archive
sudo install -m 0644 systemd/alta-i2c-ao.service systemd/lawnberry-imu.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now alta-i2c-ao    # the HAT's I2C bus
# write /etc/lawnberry/imu.json (the block under "Configuration") and link.env (the key), then:
sudo chown root:lawnberry /etc/lawnberry/imu.json /etc/lawnberry/link.env
sudo chmod 0640 /etc/lawnberry/imu.json /etc/lawnberry/link.env
sudo install -d -o lawnberry-imu -g lawnberry -m 0750 /var/lib/lawnberry-imu
# once, if the panel ran the sensor before:
sudo install -o lawnberry-imu -g lawnberry -m 0640 /etc/altapanel/imu.json /var/lib/lawnberry-imu/imu.json
sudo systemctl daemon-reload && sudo systemctl enable --now lawnberry-imu
```

Pi: deploy the tag, set `LAWNBERRY_CONTROLLER_LINK_KEY` in `.env`, restart the backend.

## Verifying

```bash
# the Pi sees samples
curl -s localhost:8081/api/v2/sensors/imu/status        # source: real, stream.accepted rising
# silence is a safe state, not an E-stop
sudo systemctl stop lawnberry-imu      # on the Alta
curl -s localhost:8081/api/v2/sensors/imu/status        # source: unavailable within 0.3 s
curl -s localhost:8081/api/v2/tractor/state | jq '.interlocks[] | select(.id=="imu_reading")'
```

## Not verified on the mower

The `mounting` matrix is still identity: which sensor axis points where is unmeasured
until the HAT is on the mower and a person tilts it. The 0.2 s freshness follows the
200 ms tilt-cutoff budget, not a measurement of this link.
