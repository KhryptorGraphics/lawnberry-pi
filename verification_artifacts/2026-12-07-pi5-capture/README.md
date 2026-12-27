# Pi 5 (192.168.1.60) capture, 2026-12-07

Read-only capture before any change on this board, per the completion plan (WP0.5).

| File | Content |
|---|---|
| `git-state.txt` | `git log -1`, `git status --short` and `git diff` of `/apps/lawnberry-pi` (HEAD `eaf88e0`, the hand-edited login) |
| `units.txt` | unit files matching lawnberry/wifi/gps/halow/rtk/wificommand |
| `unit-files.txt` | `systemctl cat` of the backend, camera, sensors, RTK, HaLow and the three panels |
| `running-services.txt` | running services |
| `netplan.yaml` | `/etc/netplan/50-cloud-init.yaml` and `99-house-wifi.yaml` (Wi-Fi passwords redacted) |
| `netplan-and-boot.txt` | `/boot/firmware/config.txt` |
| `env-keys.txt` | `/etc/lawnberry/` listing; key names in `operator-auth.env` (values redacted); `ls` of `.env` (absent) |
| `panel-and-gps-files.txt` | file inventory of `wifi-admin/` and `/home/kp/gps` |
| `wpa-and-defaults.txt` | `/etc/wpa_supplicant/wpa_supplicant-halow0.conf` (SAE passphrase redacted), `/etc/default/rtk-ntrip` (credentials and coordinates redacted) |

Note: `/apps/lawnberry-pi/.env` does not exist on the board; the only runtime secret file is
`/etc/lawnberry/operator-auth.env` (root, 0600), referenced by a backend drop-in.
