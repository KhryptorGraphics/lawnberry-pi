# Rover RTK corrections on the Pi 5

`rtk-gps-bridge.service`, `gpsd.default` and `lawnberry-backend-gps-bridge.conf` are byte for byte
what runs on the Pi 5 (captured 2026-12-04, sha256 checked). `rtk-corrections.service` and
`rtk-ntrip.example` add the project's own base as a correction source (owner ruling R30, plan
WP7.6); they replace the gps-admin variant on the Pi (`RTK_SOURCE`, `RTK_TCP_*`) at its next
deploy. `rtk-ntrip.example` is `/etc/default/rtk-ntrip` with the caster login and the rover's
position left empty.

| File | Installed on the Pi as | Does |
|---|---|---|
| `rtk-gps-bridge.service` | `/etc/systemd/system/` | the only owner of `/dev/ttyAMA0`: `str2str` serves the receiver's NMEA on TCP 5015 and writes whatever arrives on TCP 5016 to the receiver. It listens on every address, so the unit lets only this machine connect (`IPAddressAllow=localhost`) |
| `rtk-corrections.service` | `/etc/systemd/system/` | `str2str` pulls RTCM3 from the source chosen in `/etc/default/rtk-ntrip` (below) and passes it to TCP 5016 |
| `rtk-ntrip.example` | `/etc/default/rtk-ntrip` (root, 0600) | own base address, caster, port, mountpoint, login, GGA uplink position |
| `gpsd.default` | `/etc/default/gpsd` | gpsd reads the bridge's TCP feed, never the serial port |
| `lawnberry-backend-gps-bridge.conf` | `/etc/systemd/system/lawnberry-backend.service.d/gps-bridge.conf` | the backend reads the same feed (`GPS_DEVICE=socket://127.0.0.1:5015`) |

Packages: `rtklib` (`str2str`, 2.4.3 b34 on the Pi) and `gpsd`.

## Install

With the installer's rover role, from the checkout (read the dry run first). It installs the
files above and enables `rtk-gps-bridge` and `rtk-corrections`; an existing
`/etc/default/rtk-ntrip` is kept, because it holds the login and the position:

```bash
sudo bash systemd/install_services.sh --role rtk-rover --dry-run
sudo bash systemd/install_services.sh --role rtk-rover
```

By hand, the same thing (from this directory):

```bash
install -m 0644 rtk-gps-bridge.service rtk-corrections.service /etc/systemd/system/
install -m 0600 rtk-ntrip.example /etc/default/rtk-ntrip   # only on a new Pi
install -m 0644 gpsd.default /etc/default/gpsd
install -d /etc/systemd/system/lawnberry-backend.service.d
install -m 0644 lawnberry-backend-gps-bridge.conf \
  /etc/systemd/system/lawnberry-backend.service.d/gps-bridge.conf
systemctl daemon-reload
systemctl enable --now rtk-gps-bridge.service rtk-corrections.service gpsd.service
```

Then fill in `/etc/default/rtk-ntrip` and `systemctl restart rtk-corrections`.

## Correction source

`RTK_BASE_ADDR` in `/etc/default/rtk-ntrip` chooses it:

- Empty (the default, and what an older file without the key means): the NTRIP caster. Today
  that is the free RTK2go mountpoint `WardFontaine`, the nearest public base to the yard
  (2026-12-04; `plan/2026-12-04-completion/RESULTS.md` has the search, the decoded stream and the
  fix quality measured with it). RTK2go asks for an e-mail address as the user name. The GGA
  uplink goes every 60 s, longer than the 30 s timeout on purpose: str2str counts its own GGA
  writes as activity, so at the original 10 s a caster that went silent was never noticed (15 min
  at 0 bps on 2026-12-04). Keep the 30 s reconnect delay: RTK2go blocks clients that reconnect
  quickly.
- Set to the base's address (the Pi Zero 2 W, `192.168.1.16`): raw RTCM3 from the project's own
  base on `RTK_BASE_PORT` (5017 when empty), owner ruling R30. Nothing is sent to the base; a base
  silent for 10 s is dropped and tried again after 5 s.

Switching to the own base, the 20-minute rule that decides whether it stays, and the way back are
in `docs/runbooks/rtk-base.md`. The backend's `GET /api/v2/rtk/base` reads its own
`RTK_BASE_ADDR`/`RTK_BASE_PORT` from `<root>/.env`, not from this file: set both.
