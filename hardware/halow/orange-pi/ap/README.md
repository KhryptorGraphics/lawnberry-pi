# Orange Pi 4 Pro: the HaLow access point, as it runs

Source of truth for the Orange Pi's HaLow access point, captured from the board on 2026-12-07, when
it was `192.168.1.61`; since 2026-12-11 it is `192.168.1.36`. The Pi 5 is its station
(`systemd/halow-pi5/`), and the Libre Alta (`hardware/halow/alta-pi/`) while the Pi Zero 2 W's access
point is away. The panel that drives all of this is `panels/netpanel/`; the network as a whole is
described in `docs/halow-topology.md`.

**Since 2026-12-11** the board runs on the public package `morse-halow-rpi` 0.2.4 in place of the driver,
overlay, `morse.conf` and udev rule below (`docs/netpanel.md`, "On an empty board"), and its three units
differ slightly from the ones here (they start again after a clean end too). The rest of this page is
the state of 2026-12-07.

## Radio and network

| Item | Value |
|---|---|
| Radio | Seeed WM1302 Pi HAT with a Wio-WM6108 card (Quectel FGH100M-H, Morse Micro MM6108) on SPI3 chip select 0 of the 40-pin header, overlay `netpanel-halow` |
| Driver | DKMS `morse-sun60iw2`, loaded by `morse-halow.service` after the built-in radio has claimed `wlan0`, so interface names are stable; `morse.conf` caps TX at 26 dBm (`tx_max_power_mbm=2600`) |
| Access point | `hostapd_s1g` (Morse Micro build of hostapd 2.12), SSID `orangepi4pro-halow0`; on 2026-12-07 S1G operating class 71, channel 28 (`8:28` in the panel; the stations saw it as 5640 MHz; since 2026-12-11 they see 5180 MHz; primary channel width and index are in `hostapd-halow0.conf.example`), WPA3-SAE (`sae_pwe=1`), management-frame protection required |
| Bridge | `br-ap` (STP off), created by `netpanel-relay.service` and holding only `192.168.1.36/32`. `halow0` is its port. The house LAN is reached through `wlan0` (the uplink); `netpanel.ap relay` answers ARP for the stations (proxy ARP), relays their DHCP from the house router with `dhcp-helper`, and adds a /32 route per station on `br-ap` |
| Stations | the Pi 5 (`halow0`) and the Alta as a guest (`halow0`) take ordinary house-LAN addresses over the radio; both are leases that change |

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
there fails the scan. All three boards hold the same passphrase; change it on the Orange Pi first
(panel, HaLow access point tab), then on each station (the Pi 5's file above and the Alta's
`/etc/halow-client/settings.json` followed by `halow-client-apply`).

## What differs from the older files in `hardware/halow/orange-pi/`

`README.md`, `install-morse.sh`, `heltec-hc01p-spi3.dts` and `bcf_HC01P-V2.bin` describe the first
staging on this board: a Heltec HT-HC01P V2 HAT, a 20 dBm cap and the `heltec-hc01p-spi3` overlay.
The board now carries a Seeed WM1302 HAT with the Quectel FGH100M-H board configuration file
(`bcf_fgh100mhaamd.bin`), a 26 dBm cap and the `netpanel-halow` overlay. The live files in this
directory win; the Heltec files stay as the record of the card that was tried first.
