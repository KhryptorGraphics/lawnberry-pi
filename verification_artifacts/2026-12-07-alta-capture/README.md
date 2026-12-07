# Alta (192.168.1.63) capture, 2026-12-07

Read-only capture before any change on this board, per the completion plan (WP0.5).

| File | Content |
|---|---|
| `state.txt` | unit files, `~/altapanel-src` and `/opt/altapanel` listings, `~/halow` listing |
| `units-and-config.txt` | `systemctl cat` of altapanel, halow-client, halow-watchdog, halow-overlay; `/etc/altapanel/`; `imu.json`; netplan; boot overlay lines; `/run/halow-client/state.json` |
| `hardware-and-units.txt` | `imu.json`, `/dev/i2c-*`, `i2cdetect -y 1`, module list, `ldto list`, the `npu@ff100000` DT node, groups, python version, disk |

Measured: Sense HAT addresses 0x6a (IMU), 0x1c (magnetometer), 0x5c (pressure), 0x5f (humidity),
0x46 (LED matrix) on `/dev/i2c-1` (root:dialout); `etnaviv` not loaded, `panfrost` present;
npu DT node present but no `npu` overlay in `ldto list`; Python 3.10.12; 223 GB free.
The altapanel source tree itself is not committed here — WP5 imports it under `panels/altapanel/`.
