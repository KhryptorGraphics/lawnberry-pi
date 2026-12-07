# pi5panel

Admin panel of the Raspberry Pi 5 (standard-library Python, no build step), port 1337. It
replaces `wifi-halow-admin` (:1337), `gps-admin` (:8088) and `wificommand` (:1377).
Tabs: Overview, Network, HaLow, Alta link, GPS / RTK, IMU, Vision, Mower (read-only),
Services, Devices, System.

## Install

    sudo mkdir -p /opt/pi5panel && sudo rsync -a panels/pi5panel/pi5panel /opt/pi5panel/
    sudo install -m 0644 panels/pi5panel/deploy/pi5panel.service /etc/systemd/system/
    printf '%s\n' "$PASSWORD" | sudo python3 -m pi5panel passwd --state-dir /etc/pi5panel   # from /opt/pi5panel
    sudo systemctl daemon-reload && sudo systemctl enable --now pi5panel

Without a password the panel creates a setup code in `/etc/pi5panel/setup-code` (root only);
the first-run page needs it. State (`auth.json`, `halow.json`, `rtk-sources.json`) is in
`/etc/pi5panel`, mode 0600.

## Rollback to the three old panels

    sudo systemctl disable --now pi5panel
    sudo systemctl enable --now wifi-halow-admin gps-admin wificommand

(`wifi-halow-hostapd`, `wifi-halow-dnsmasq`, `wificommand-hostapd`, `wificommand-dnsmasq` stay
disabled unless the Pi must act as a HaLow access point again.) The old unit files and
`/apps/lawnberry-pi/wifi-admin` (moved to `~/lawnberry-backups/2026-12-07/`) are kept.

## Tests

    python3 -m unittest discover -s panels/pi5panel/tests -t panels/pi5panel
