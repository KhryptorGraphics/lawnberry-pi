# Pi 5: the HaLow station, as it runs

Source of truth for the Pi 5's HaLow station, captured from the board (`192.168.1.60`) on
2026-12-07. The Pi 5's `halow0` is a station of the Orange Pi 4 Pro's access point (SSID
`orangepi4pro-halow0`; `hardware/halow/orange-pi/ap/`). The Pi Zero 2 W's access point serves the
Alta, not the Pi 5; its earlier `giggahalow` network (`10.41.254.1`) is retired.
`docs/halow-topology.md` has the addresses and describes the network as a whole.

The repo-owned HaLow units (`halow-lan-routes`, `halow-failover`, `halow-txcap`) are in the parent
directory and installed by `install_services.sh`. This directory holds what runs on the Pi 5 but is
not installed by that script (see the note above `NOT_INSTALLED_UNITS` in it).

| File here | On the Pi 5 | Purpose |
|---|---|---|
| `halow-bringup.service`, `halow-bringup.sh` | `/etc/systemd/system/`, `/home/kp/halow/tools/halow-bringup.sh` (the unit's `ExecStart` path) | loads `morse` after the card's health preflight (the module is blacklisted for autoload by `halow-noautoload.conf`) and brings `halow0` up |
| `halow-noautoload.conf`, `morse.conf` | `/etc/modprobe.d/` | no autoload; driver options (US, `bcf_HC01P-V2.bin`, 8 MHz SPI, no powersave). The Pi 5 carries the Heltec HC01P card; the Orange Pi and the Alta carry Seeed WM1302 HATs with a different board file |
| `wpa_supplicant-halow0.conf.example` | `/etc/wpa_supplicant/wpa_supplicant-halow0.conf` (root, 0600) | the one network block of the station; the SAE passphrase is `<redacted>` here |
| `60-halow0.network`, `60-halow0.network.d/` | `/etc/systemd/network/` | DHCP on `halow0` (metric 700), MTU, a stable DHCP client id, and `95-orangepi-station.conf` |
| `halow-routing.pi5` | `/etc/default/halow-routing` (new) | interface, routing table, the access point's address and the scan channel, read by the HaLow scripts in `scripts/` and by `lawnberry-backend.service` (`EnvironmentFile`). Installed by `scripts/install_halow_routing.sh` (run once on the Pi 5; it keeps an existing file). Without it the backend has no `HALOW_PEER_ADDR` and the Controllers page reads "Not configured" |
| `halow-preferred-scan.{service,timer}` | `/etc/systemd/system/` | see below |

## What was found and changed on 2026-12-07

- **Two stale addresses on `halow0`.** Besides the DHCP lease (192.168.1.184/24) the interface held
  `192.168.77.1/24` and `10.41.254.3/16`. They came from two networkd drop-ins in
  `/etc/systemd/network/60-halow0.network.d/`: `90-wificommand.conf` (the old wificommand
  access-point mode, 192.168.77.1/24) and `95-pizero-station.conf` (a fixed peer address on the Pi
  Zero access point's subnet, 10.41.254.3/16). Both were moved to
  `~/lawnberry-backups/2026-12-07/` on the Pi and replaced by `95-orangepi-station.conf`, which asks
  for the DHCP lease alone. Rollback: copy the two files back into the drop-in directory, delete
  `95-orangepi-station.conf`, then `sudo networkctl reload && sudo networkctl reconfigure halow0`.
- **Nothing else used them.** The wificommand and Pi Zero-era services that listened there are
  stopped (`wificommand*`, `wifi-halow-hostapd`, `wifi-halow-dnsmasq`).
- **The wpa_supplicant config has one network block**, not the two the Pi Zero era carried (a
  `giggahalow` fallback and a scan pin). Old copies stay on the board as `.bak-*` files.
- **`halow-preferred-scan`** runs only while the association's SSID is `giggahalow`. That network
  no longer exists, so the condition is never true and every two minutes the service is skipped. It
  is kept as captured; remove the timer when the Pi 5 is next deployed (`systemctl disable --now
  halow-preferred-scan.timer`).
- **TX power.** `halow-txcap.service` in the parent directory now matches the live one: 26 dBm
  unless `HALOW_TX_DBM` is set in `/etc/default/halow-txpower`.
- **Link watch.** `scripts/halow_link_watch.sh` (never installed on the Pi 5, owner rule
  2026-11-08) and `scripts/halow_station_check.sh` read the access point's address and scan channel
  from `/etc/default/halow-routing`, not from constants.
