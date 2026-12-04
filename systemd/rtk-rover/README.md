# Rover RTK corrections on the Pi 5 (as deployed)

Captured from the deployed Pi 5 on 2026-12-04, byte for byte (sha256 checked against the Pi),
except `rtk-ntrip.example`, which is `/etc/default/rtk-ntrip` with the caster login and the
rover's position left empty. `systemd/install_services.sh` does not install anything from this
directory; these units were written by hand on the Pi and are kept here so the deployment can be
rebuilt.

| File | Installed on the Pi as | Does |
|---|---|---|
| `rtk-gps-bridge.service` | `/etc/systemd/system/` | the only owner of `/dev/ttyAMA0`: `str2str` serves the receiver's NMEA on TCP 5015 and writes whatever arrives on 127.0.0.1:5016 to the receiver |
| `rtk-corrections.service` | `/etc/systemd/system/` | `str2str` pulls RTCM from the NTRIP mountpoint in `/etc/default/rtk-ntrip`, sends a GGA every 60 s, and passes the RTCM to TCP 5016. The GGA interval is longer than the 30 s timeout on purpose: str2str counts its own GGA writes as activity, so at the original 10 s a caster that went silent was never noticed (15 min at 0 bps on 2026-12-04). |
| `rtk-ntrip.example` | `/etc/default/rtk-ntrip` (root, 0600 recommended) | caster, port, mountpoint, login, GGA uplink position |
| `gpsd.default` | `/etc/default/gpsd` | gpsd reads the bridge's TCP feed, never the serial port |
| `lawnberry-backend-gps-bridge.conf` | `/etc/systemd/system/lawnberry-backend.service.d/gps-bridge.conf` | the backend reads the same feed (`GPS_DEVICE=socket://127.0.0.1:5015`) |

Packages: `rtklib` (`str2str`, 2.4.3 b34 on the Pi) and `gpsd`.

Install on a new Pi (as root), then fill in `/etc/default/rtk-ntrip`:

```bash
install -m 0644 rtk-gps-bridge.service rtk-corrections.service /etc/systemd/system/
install -m 0600 rtk-ntrip.example /etc/default/rtk-ntrip
install -m 0644 gpsd.default /etc/default/gpsd
install -d /etc/systemd/system/lawnberry-backend.service.d
install -m 0644 lawnberry-backend-gps-bridge.conf \
  /etc/systemd/system/lawnberry-backend.service.d/gps-bridge.conf
systemctl daemon-reload
systemctl enable --now rtk-gps-bridge.service rtk-corrections.service gpsd.service
```

Correction source: the free RTK2go mountpoint `WardFontaine`, the nearest public base to the
yard (2026-12-04; `plan/2026-12-04-completion/RESULTS.md` has the search, the decoded stream and
the fix quality measured with it). RTK2go asks for an e-mail address as the user name. Keep the
30 s reconnect delay: RTK2go blocks clients that reconnect quickly. Owner ruling R30 names the
project's own base station as the long-term source (`docs/rtk-base-station-lc29h-bs.md`).
