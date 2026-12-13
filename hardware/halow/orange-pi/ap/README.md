# Orange Pi 4 Pro: the HaLow access point, as it runs

Source of truth for the access point of the LawnBerry HaLow network, captured from the board
(`192.168.1.61`) on 2026-12-07. The board has since been re-addressed to `192.168.1.36` (static,
NetworkManager profile `Binky` on `wlan0`; read back on 2026-12-13 together with `br-ap` and the
relay's `relay.json`). The Pi 5 is the station of this access point (`systemd/halow-pi5/`). The
Libre Alta was its second station on 2026-12-07; on 2026-12-13 the Alta is a station of the Pi
Zero 2 W's access point `pizero-halow` (`192.168.1.16`, `hardware/halow/alta-pi/`). The Pi Zero's
earlier OpenMANET access point (`giggahalow`, 10.41.254.1) is retired. The panel that drives all of
this is `panels/netpanel/`; the network as a whole is described in `docs/halow-topology.md`.

## Radio and network

| Item | Value |
|---|---|
| Radio | Seeed WM1302 Pi HAT with a Wio-WM6108 card (Quectel FGH100M-H, Morse Micro MM6108) on SPI3 chip select 0 of the 40-pin header, overlay `netpanel-halow` |
| Driver | DKMS `morse-sun60iw2`, loaded by `morse-halow.service` after the built-in radio has claimed `wlan0`, so interface names are stable; `morse.conf` caps TX at 26 dBm (`tx_max_power_mbm=2600`) |
| Access point | `hostapd_s1g` (Morse Micro build of hostapd 2.12), SSID `orangepi4pro-halow0`, S1G operating class 71, channel 28 (`8:28` in the panel; the stations see it as 5640 MHz; primary channel width and index are in `hostapd-halow0.conf.example`), WPA3-SAE (`sae_pwe=1`), management-frame protection required. The channel has been changed in the panel since this capture: on 2026-12-13 the driver reports `channel 36 (5180 MHz)` and the Pi 5 sees the access point at 5180 MHz |
| Bridge | `br-ap` (STP off), created by `netpanel-relay.service` and holding only the board's own address as a /32 (`192.168.1.36/32` on 2026-12-13; `192.168.1.61/32` on 2026-12-07). `halow0` is its port. The house LAN is reached through `wlan0` (the uplink); `netpanel.ap relay` answers ARP for the stations (proxy ARP), relays their DHCP from the house router with `dhcp-helper`, and adds a /32 route per station on `br-ap` |
| Stations | the Pi 5 (`halow0`) takes an ordinary house-LAN address over the radio. The lease is dynamic: 192.168.1.184 on 2026-12-07, 192.168.1.197 on 2026-12-13, each with the matching `/32` route on `br-ap`. The Alta (`halow0`, 192.168.1.93) was a station here on 2026-12-07 and is on the Pi Zero's `pizero-halow` on 2026-12-13 (one station on this access point then) |

The access point does not exist as a static file. `netpanel-ap@halow0.service` runs `python3 -m
netpanel.ap run halow0`, which reads the profile `/etc/netpanel/ap/halow0.json`
(`ap-halow0.json.example`), writes `/run/netpanel/hostapd-halow0.conf`
(`hostapd-halow0.conf.example` shows the result) and runs `hostapd_s1g` on it. Change the access
point in the panel's HaLow access point tab, never in `/run`.

## Files and where they go on the board

| File here | Installed as | Purpose |
|---|---|---|
| `netpanel-ap@.service`, `netpanel-ap@halow0.service.d/10-halow-device.conf` | `/etc/systemd/system/` | the access point of one radio; the drop-in ties it to the `halow0` device |
| `netpanel-relay.service` | `/etc/systemd/system/` | creates `br-ap` and relays the stations to the house LAN; `StopWhenUnneeded` |
| `netpanel.service` | `/etc/systemd/system/` | the admin panel, port 1337 |
| `morse-halow.service` | `/etc/systemd/system/` | `modprobe morse` once `wlan0` exists |
| `70-netpanel-halow.rules` | `/etc/udev/rules.d/` | names the radio on SPI3.0 `halow0` and starts its access point |
| `90-netpanel-ap.conf` | `/etc/NetworkManager/conf.d/` | NetworkManager leaves `br-ap`, `ap-*` and `halow*` alone (the bridge profile) |
| `91-prefer-wifi-uplink.conf` | `/etc/NetworkManager/conf.d/` | Wi-Fi connections take route metric 50, so the uplink is `wlan0` |
| `morse.conf` | `/etc/modprobe.d/` | driver options (country, board configuration file, TX cap) |
| `netpanel-halow.dts` | `/boot/overlay-user/netpanel-halow.dts` (+ the compiled `.dtbo`) | SPI3 device and its reset and interrupt lines; `user_overlays=netpanel-halow` in `/boot/armbianEnv.txt` |
| `ap-halow0.json.example` | `/etc/netpanel/ap/halow0.json` (root, 0600) | the access point profile |
| `relay.json.example` | written by the relay to `/run/netpanel/relay.json` | which interface is the uplink and the bridge address |
| `hostapd-halow0.conf.example` | generated to `/run/netpanel/hostapd-halow0.conf` | what `hostapd_s1g` runs |

## The link key is not in git

The SAE passphrase of the network is never committed. Wherever a file would carry it, the example
reads `<redacted>`: in `ap-halow0.json.example` (`passphrase`), `hostapd-halow0.conf.example`
(`sae_password`), the Pi 5's `wpa_supplicant-halow0.conf.example` and the Alta's
`settings.example.json` and `wpa_supplicant_s1g.conf.example`. A literal in angle brackets is what
`scripts/check_no_secrets.py` accepts as a placeholder (`docs/secret-scanning.md`); a real value
there fails the scan. On 2026-12-07 all three boards held the same passphrase. Change it on the
Orange Pi first (panel, HaLow access point tab), then on its station, the Pi 5 (the file above).
The Alta's `/etc/halow-client/settings.json` (applied with `halow-client-apply`) holds the
passphrase of whichever access point it is on: the Pi Zero's `pizero-halow` on 2026-12-13.

## What differs from the older files in `hardware/halow/orange-pi/`

`README.md`, `install-morse.sh`, `heltec-hc01p-spi3.dts` and `bcf_HC01P-V2.bin` describe the first
staging on this board: a Heltec HT-HC01P V2 HAT, a 20 dBm cap and the `heltec-hc01p-spi3` overlay.
The board now carries a Seeed WM1302 HAT with the Quectel FGH100M-H board configuration file
(`bcf_fgh100mhaamd.bin`), a 26 dBm cap and the `netpanel-halow` overlay. The live files in this
directory win; the Heltec files stay as the record of the card that was tried first.
