# GPS RTK with NTRIP corrections

How the mower's GPS gets RTK, how to check it, and how to change where the corrections come from.

- **Receiver:** a Quectel LC29H(DA) HAT on the Pi 5's UART (`/dev/ttyAMA0`, 115200 baud;
  `config/hardware.yaml`, `gps.type: LC29H-DA`). It sends NMEA.
- **Corrections (RTCM 3):** a system service brings them, not the backend. Today they come from
  the public caster RTK2go, mountpoint `WardFontaine`.
- **Own base:** a Quectel LC29H(BS) on the Pi Zero 2 W ([runbook](runbooks/rtk-base.md)). Its
  antenna has been unplugged since 2026-12-23, while the base moves, so the rover stays on the
  caster.

## What runs on the Pi 5

Only one process may own `/dev/ttyAMA0`. The units are in `systemd/rtk-rover/` (its README says
where each file goes):

| Unit | Does |
|---|---|
| `rtk-gps-bridge.service` | the only owner of `/dev/ttyAMA0`: `str2str` serves the receiver's NMEA on TCP 5015 and writes whatever arrives on TCP 5016 to the receiver. Only this machine may connect (`IPAddressAllow=localhost`; `str2str` itself listens on every address) |
| `rtk-corrections.service` | `str2str` pulls RTCM from the source set in `/etc/default/rtk-ntrip` and sends it to TCP 5016 |
| `gpsd.service` | reads `tcp://127.0.0.1:5015` |

The backend reads the same feed: the drop-in
`/etc/systemd/system/lawnberry-backend.service.d/gps-bridge.conf` sets
`GPS_DEVICE=socket://127.0.0.1:5015`. With a URL set, the GPS driver never opens the raw port.

Install or refresh from the checkout (read the dry run first; an existing `/etc/default/rtk-ntrip`
is kept):

```bash
sudo bash systemd/install_services.sh --role rtk-rover --dry-run
sudo bash systemd/install_services.sh --role rtk-rover
```

## Check it

On the Pi. All of these only read, and none prints a position:

```bash
systemctl is-active rtk-gps-bridge rtk-corrections gpsd
journalctl -u rtk-corrections -n 3 --no-pager
curl -s http://127.0.0.1:8081/api/v2/sensors/gps/status \
  | jq '.last_reading | {rtk_status, satellites, hdop, accuracy, correction_age_s, age_s}'
curl -s http://127.0.0.1:8081/api/v2/sensors/gps/rtk/diagnostics | jq '{ntrip, hardware}'
python3 /apps/lawnberry-pi/scripts/rtk_cutover_check.py --epochs 60 --window-s 600
```

- A healthy corrections line reads `[CC---] ... B ... bps (0) rtk2go.com/WardFontaine ...`: input
  and output connected (`C`; `W` waiting, `E` error, `-` closed) and a rate above 0.
- `rtk_status` is `RTK_FIXED`, `RTK_FLOAT`, `DGPS`, `GPS_FIX` or `NO_FIX`. `accuracy` is not a
  measurement: the receiver sends no GST, so it is an assumed figure for the fix type (0.03 m
  fixed, 0.20 m float), and `null` without RTK or with corrections older than 30 s.
  `correction_age_s` is the age of the corrections.
- `ntrip.enabled: false` with `external_service.state: active` is the normal answer on this Pi.
- The last command reads the bridge's NMEA and passes (exit 0) after 60 epochs in a row at RTK
  fixed with corrections under 5 s old; it fails (exit 1) after 10 minutes.

In the dashboard: `http://<pi>:3000/rtk`. The Pi 5 panel (`http://<pi>:1337`, *GPS / RTK*) shows
the fix, the satellites and the correction stream.

Autonomous driving needs RTK fixed with corrections at most 30 s old
([heading and fix rules](heading-and-fix-rules.md)).

### Without an RTK fix

| You see | Look at |
|---|---|
| no position at all | the bridge (`systemctl status rtk-gps-bridge`) and the backend's GPS warnings (below) |
| `GPS_FIX` or `RTK_FLOAT` while corrections arrive | the rover antenna: view of the sky, cable and connectors, reflections from walls, metal and trees |
| `E` or `W` in the corrections line, or 0 bps | the messages in `journalctl -u rtk-corrections -n 30`, the network, the login in `/etc/default/rtk-ntrip`. RTK2go blocks clients that reconnect quickly: wait before restarting again |

```bash
journalctl -u lawnberry-backend --since "-5 min" | grep -E "GPS (read-error|silent|no-device|no-nmea|frozen)"
```

## Change the caster

Use the Pi 5 panel's *GPS / RTK* tab, which keeps profiles, tests a source, switches to it, and
goes back to the previous one unless the receiver holds RTK fixed for 300 epochs within 20
minutes. Or by hand:

```bash
sudoedit /etc/default/rtk-ntrip
sudo systemctl restart rtk-corrections
```

| Key | Meaning |
|---|---|
| `NTRIP_CASTER`, `NTRIP_PORT`, `NTRIP_MOUNT` | caster, port (2101 for RTK2go) and mountpoint |
| `NTRIP_USER`, `NTRIP_PASS` | the login; RTK2go wants an e-mail address as the user name |
| `RTK_LAT`, `RTK_LON`, `RTK_HGT` | approximate rover position, sent to the caster every 60 s. It is the site's position: never commit it |
| `RTK_BASE_ADDR`, `RTK_BASE_PORT` | empty for a caster |

Then run the checks above. Choose a base close to the yard that sends RTCM 3 MSM with message 1005
or 1006 (the receiver takes MSM4, MSM5 and MSM7). Each base puts the same spot at slightly
different coordinates, so a map taught on one source is offset on another: after a change, look at
the boundary on the map before mowing ([runbook](runbooks/rtk-base.md), "Before S1").

## Switch to the own base

The [runbook](runbooks/rtk-base.md) has the whole procedure: the survey, the cutover rule (S7),
"When the base is away", "Back out" and "When the base moves". With
`RTK_BASE_ADDR=192.168.1.16` in `/etc/default/rtk-ntrip` (or the panel's *Own base station*
source) the corrections come as raw RTCM from the base on TCP 5017 instead of the caster; keep the
`NTRIP_*` keys, they are the way back. Not before the antenna is back and a new position is
locked. The dashboard's *Own base station* card reads `RTK_BASE_ADDR` from the backend's `.env`,
not from `/etc/default/rtk-ntrip`.

## The backend's own NTRIP client

Not used on this Pi. The backend has one (`backend/src/services/ntrip_client.py`) for a host
without the bridge: it writes the corrections to the receiver's serial port. It starts when
`gps_ntrip_enabled: true` (`config/hardware.yaml`, set) and both `NTRIP_HOST` and
`NTRIP_MOUNTPOINT` are in the backend's environment:

| Variable | Default |
|---|---|
| `NTRIP_HOST`, `NTRIP_MOUNTPOINT` | none |
| `NTRIP_PORT` | 2101 |
| `NTRIP_USERNAME`, `NTRIP_PASSWORD` | sent only when both are set |
| `NTRIP_SERIAL_DEVICE` | `GPS_DEVICE`, else the receiver type's port: `/dev/ttyACM0` for a ZED-F9P on USB, `/dev/ttyAMA0` otherwise |
| `NTRIP_SERIAL_BAUD` | 115200 for the LC29H and ZED-F9P |
| `NTRIP_STATIC_GGA`, or `NTRIP_GGA_LAT` and `NTRIP_GGA_LON` (`NTRIP_GGA_ALT`) | no position is sent |
| `NTRIP_GGA_INTERVAL` | 10 s |

Do not set them on this Pi. While `GPS_DEVICE` is the bridge's `socket://` address the client does
not start, and the log says so ("its corrections come from the service that owns the port");
pointed at `/dev/ttyAMA0` it would write into the bridge's port. Between two connections it waits
30 s, and it gives up a caster that sends nothing for 30 s.

## Another receiver

The driver also reads a u-blox ZED-F9P as an NMEA receiver (`gps.type: ZED-F9P`, with
`connection: uart` for a UART; otherwise USB, `/dev/ttyACM0`). There is no UBX support, and it has
not been tried on this mower.

## How the backend reads the feed

`backend/src/drivers/sensors/gps_driver.py` and `nmea_feed.py`:

- One thread per GPS port, shared by every `GPSDriver` in the process, reads the feed
  continuously. Nothing else reads the port. (A network feed is shared whatever module type a
  driver was built for. On a raw serial port, drivers of different module types - the hub's and
  a bare `SensorManager()`, which defaults to NEO8M - get a reader each, and only one can open
  the port: one more reason to use the bridge.)
- A fix is published only with its GGA: together with the RMC of the same UTC time, or without
  one once the next epoch starts, plus that epoch's GST when the receiver sends one (the LC29H
  feed does not). RTK status is the GGA quality field of that epoch. An RMC alone is never a fix.
  A GGA with quality 0 is published as `NO_FIX` with no position.
- Lines with a bad checksum are dropped and counted; they cannot blank the fix.
- Consumers get the latest fix with its age (`age_s`). Older than 2 s (`GPS_STALE_S`) it is not
  handed out at all: the position reads null and telemetry `position` carries
  `fix_state: "stale"`, `stale: true` and the age. `fix_state` is otherwise `fresh`,
  `unavailable` (no fix since start) or `simulated`.
- The port is reopened after a read error and after 5 s without a valid sentence (a restarted
  bridge leaves a half-open socket that reads empty for ever).
- gpsd is asked only while no NMEA port is delivering, so it cannot replace an RTK fix.

To verify after a deploy and restart, with the receiver at RTK fixed:

```bash
python3 - <<'EOF'
import collections, json, time, urllib.request
c = collections.Counter()
for _ in range(40):
    p = json.load(urllib.request.urlopen("http://127.0.0.1:8081/api/v2/dashboard/telemetry"))["position"]
    c[(p.get("rtk_status"), p.get("satellites") is not None, p.get("accuracy"))] += 1
    time.sleep(1)
print(dict(c))
EOF
journalctl -u lawnberry-backend --since "-5 min" | grep -E "GPS (read-error|silent|no-device|no-nmea)"
```

Expected: every one of the 40 is `('RTK_FIXED', True, 0.03)` (or RTK_FLOAT / 0.2 while the
corrections settle), none is `(None, False, None)`, and the journal shows no GPS warnings. Then
`sudo systemctl restart rtk-gps-bridge` once (GPS drops for a moment): one `GPS read-error` line,
and the position is back within a few seconds without restarting the backend.

## Records

### Who owns the receiver's serial port (2026-11-22)

Before the bridge, the corrections service and the backend each opened the UART as well. A second
reader on a serial port takes bytes from the first: about half of the NMEA lines failed their
checksum and the backend's fix flapped between RTK fixed and nothing. Measured on the bench after
the change: 99 % of lines valid, GGA quality 4 (RTK fixed), correction age 1 to 2 s, on a far-off
caster mountpoint. Not driven in the field. The originals of both unit files are in
`/apps/lawnberry-backups/2026-11-22-rtk-units` on the Pi.

### One reader, one complete fix per epoch (2026-11-22)

With the port contention gone the dashboard still showed `rtk_status: null, satellites: null`
on most polls while the receiver sat at RTK fixed. Measured on the Pi against a clean feed:

| What one read returned | 15 polls of `/api/v2/sensors/gps/rtk/diagnostics` |
|---|---|
| the GGA: RTK_FIXED, 28-30 satellites, 0.03 m | 2 |
| the RMC alone: a position, no fix quality, no satellites, no accuracy | 10 |
| gpsd's TPV: a position, `accuracy == hdop` about 9 m, no RTK status | 3 |

Cause: each read took lines from the socket until the first sentence carrying a position and
returned that. The receiver sends `GGA, RMC, GLL, VTG, GSA x5, GSV...` once a second, so the read
after a GGA got the RMC that follows it (position only), and a read that found neither within its
0.75 s window fell back to gpsd, which has no RTK status. Every caller took its turn, and each
call blocked the event loop while it waited on the socket. The one-reader feed above replaced it.
Checked against the live feed from a scratch copy on the Pi (not the running service): 344 of 344
reads from three interfaces polling at 20 Hz, 5 Hz, 2.7 Hz and 1 Hz were RTK_FIXED with
satellites and accuracy, with one reader thread; fix age 0 to 1.03 s. Not checked: a ZED-F9P, a
receiver on a raw serial port, and gpsd as the only source.

### Mountpoint and GGA interval (2026-12-04)

The mountpoint moved from `deepsouth` (too far away for a fix) to `WardFontaine`, the nearest
public RTK2go base; the measured fix quality is in `plan/2026-12-04-completion/RESULTS.md`. The
GGA uplink went from every 10 s to every 60 s: `str2str` counts its own GGA writes as activity, so
with a GGA every 10 s its 30 s timeout never fired and a caster that went silent left the rover
without corrections (15 minutes at 0 bps the same day, until a restart).
