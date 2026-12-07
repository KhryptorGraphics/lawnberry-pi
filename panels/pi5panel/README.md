# pi5panel

Admin panel of the Raspberry Pi 5 (standard-library Python, no build step), port 1337. It
replaces `wifi-halow-admin` (:1337), `gps-admin` (:8088) and `wificommand` (:1377).
Tabs: Overview, Network, HaLow, Alta link, GPS / RTK, IMU, Vision, Mower (read-only),
Services, Devices, System.

The Vision tab shows the Pi Camera (CSI) and the USB stereo camera (a still of each eye, the
camera service's state, frame age and mean brightness). The stereo routes proxy the backend's
`GET /api/v2/camera/stereo/status` and `GET /api/v2/camera/stereo/frame?eye=left|right`:

| Panel route (session required) | Answers |
|---|---|
| `GET /api/vision/stereo` | `{stereo: {ok, available, data: {state, error, frame_count, width, height, eye_width, last_frame_age_s}}, eyes: {left, right}}`; `eyes` (frame id, age, `fresh`, size, `brightness` 0-255, `dark`) only while the state is `active`, else `null` |
| `GET /api/vision/stereo/frame?eye=left\|right` | `image/jpeg` with `X-Frame-Eye`, `X-Frame-Id`, `X-Frame-Age-S`, `X-Frame-Width`, `X-Frame-Height`, `X-Frame-Brightness`; 400 for another eye, 503 with the backend's reason (`stereo route not available on this backend` for a 404) |

Brightness is measured by the panel (`pi5panel/jpegstats.py`, standard library: the mean of the
JPEG's luma DC coefficients, no image library), because a dark room gives black frames and that
is a scene, not a camera fault.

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
