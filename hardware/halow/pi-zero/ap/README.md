# Raspberry Pi Zero 2 W: the HaLow access point

The Zero (`pizero`, `192.168.1.16`, Raspberry Pi OS bookworm 64-bit, kernel `6.12.119+rpt-rpi-v8`)
took over the HaLow access point from the Orange Pi 4 Pro on 2026-12-07; the Orange Pi is
powered off and its hats moved to the Zero. It carries the same Seeed WM1302 Pi HAT with the same
Wio-WM6108 card (Quectel FGH100M-H, Morse Micro MM6108), so the access point keeps its
identity and the stations (the Pi 5 and the Libre Alta) change nothing but the address they
ping. This directory is the Orange Pi capture (`../../orange-pi/ap/`) adapted to this board; read
that README first for what each file does. The network as a whole is in `docs/halow-topology.md`.

| Item | Value |
|---|---|
| Radio | WM1302 HAT, Wio-WM6108 card, on SPI0 chip select 0 (`spi0.0`), interface `halow0` (renamed by udev from the `wlanN` the driver creates) |
| Access point | `hostapd_s1g` (Morse Micro build of hostapd 2.12), SSID `orangepi4pro-halow0` (kept so the stations need no change), S1G operating class 71, channel 28, WPA3-SAE, management-frame protection required; started by `netpanel-ap@halow0` from `/etc/netpanel/ap/halow0.json` |
| Bridge | `br-ap`, created by `netpanel-relay`, holding only `192.168.1.16/32` (the uplink's own address). `halow0` is its port. `wlan0` is never enslaved and keeps its address and route: it is the Zero's only way into the house LAN and the board's only management path |
| Driver | Morse Micro `morse` 2.2.3 (tag `mm8108-2.2.3`) built by DKMS from the pinned `morse-halow-rpi` 0.2.4 bookworm `.deb` (`install.sh`); loaded by `morse-halow.service`; `morse.conf` caps TX at 26 dBm and sets country US |
| Uplink | onboard Wi-Fi `wlan0` (`preconfigured` profile), `192.168.1.16/24` |

## Status (2026-12-07): the radio does not probe yet

Everything below is installed on the Zero and survives a reboot, but `morse_spi` fails to probe, so
there is no `halow0` and no access point yet. Measured on the board (kernel `6.12.119+rpt-rpi-v8`,
driver `morse` 2.2.3 from DKMS, firmware `mm6108.bin` crc32 `0xf2bfb6fc`, BCF `bcf_fgh100mhaamd.bin`
crc32 `0x941b2a82`):

- The chip answers: reset runs, `Morse Micro SPI device found, chip ID=0x0306`, and the firmware
  download starts (blocks written to `fn=2` up to base `0x001f0000`).
- Then `morse_spi_find_data_ack failed`, `cmd53_write ... (ret:-71)`, every later register access
  returns `0xffffffff`, `morse_firmware_prepare failed: -5`, `morse_spi_probe: probe failed (ret:-5)`.
  The failure comes about 0.7 s after the firmware is loaded and does not move with the SPI clock.
- Same result on four boots/loads with the overlay at 25 MHz (default), 8 MHz (`speed=8000000`),
  8 MHz with `spi_use_edge_irq=1` (set by mistake, then removed; the driver has not reached the
  interrupt at that point) and 1 MHz (`speed=1000000`); and with live `modprobe -r morse` /
  `modprobe morse spi_clock_speed=16000000|8000000|4000000` (four reloads, which this
  repo's rules forbid: see `../alta-pi/GOAL-halow-uplink.md`, "Rules"). No undervoltage is reported
  (`vcgencmd get_throttled` = `0x0`).
- Not yet tried: a cold power cycle of the board with the card reseated in its mini-PCIe socket
  (the card was moved from the Orange Pi and may have been wedged by the reloads above); the
  `default_cmd_timeout_ms` / `spi_inter_block_delay_bytes` parameters.

**Later on 2026-12-07:** the overlay line on the board was then set to `speed=10000000` and one boot at
10 MHz failed identically (still `morse_firmware_prepare failed: -5`, `probe failed -5`, no `halow0`).
`rtk-base-test` is stopped; `rtk-base.service` stays disabled until there is a verified fixed-position
record. No further frequency or module changes will be made: the gate is a card reseat plus a cold
HaLow-only boot, performed by the owner.

What is verified on the Zero with the driver loaded and failing: `gpio=25=op,dh` holds GPIO25 high from boot
(`pinctrl get 25`: `output hi`, read after a reboot), `/dev/ttyS0` carries RTCM at 115200 through
`str2str` (20 s, 11324 bytes, 120 CRC-valid frames, types 1005, 1074, 1084, 1094, 1114, 1124, no
CRC failure), `wlan0` keeps its address through all of it.

## What differs from the Orange Pi capture, and why

| File | Difference |
|---|---|
| `netpanel-halow.dts` | A Raspberry Pi overlay on SPI0 (`/boot/firmware/overlays/netpanel-halow.dtbo`, `dtoverlay=netpanel-halow`) instead of Armbian's `user_overlays` on SPI3. Pins: reset GPIO17, interrupt GPIO5, chip select GPIO8 (CE0) driven as a GPIO, 25 MHz. Not the Heltec map of the community overlay (reset GPIO5, interrupt GPIO25): on this carrier GPIO25 is the L76K reset line |
| `70-netpanel-halow.rules` | `KERNELS=="spi0.0"` instead of `spi3.0` |
| `90-netpanel-ap.conf` | also matches `driver:morse_spi`, so NetworkManager never manages the radio during the moment between its creation and the rename to `halow0` |
| `ap-halow0.json.example`, `relay.json.example` | the bridge address is this board's `192.168.1.16`, not `192.168.1.61` |
| `morse.conf` | identical |
| `netpanel-ap@.service`, its drop-in, `netpanel-relay.service`, `morse-halow.service`, `91-prefer-wifi-uplink.conf` | identical (`morse-halow.service` keeps the driver from loading before `wlan0` exists, so the onboard radio keeps its name) |
| `install.sh` | new: installs the driver the way the repo's notes build it (DKMS from the pinned `.deb`, one job at the lowest priority), the overlay, the `config.txt` lines and the units. The `.deb`'s own maintainer scripts are not run: they write the Heltec pin map into `config.txt` and configure NetworkManager and a role of their own |

`netpanel.service` (the admin panel, port 1337) was already installed on the Zero before the radio
and is not part of this directory; its unit is `../../orange-pi/ap/netpanel.service`.

## The L76K reset line

The carrier has its own L76K GPS wired to the Pi's UART (header pins 8/10). The Waveshare
LC29H(BS) RTK HAT stacked above it uses the same UART (jumpers in position B). The L76K is
released unless GPIO25 (header pin 22) is driven high, so `/boot/firmware/config.txt` carries

```
gpio=25=op,dh
```

next to the overlay line, which makes the firmware drive GPIO25 high from the moment the board
powers up, before Linux and before any service. The overlay itself never touches GPIO25, GPIO14/15,
GPIO4, GPIO18 or GPIO27.

## Pins

| Signal | Header pin | BCM | Used by |
|---|---|---|---|
| SPI MOSI | 19 | GPIO10 | `netpanel-halow` overlay (SPI0) |
| SPI MISO | 21 | GPIO9 | overlay |
| SPI SCLK | 23 | GPIO11 | overlay |
| SPI CS | 24 | GPIO8 (CE0, GPIO chip select) | overlay |
| Module interrupt (MOD_INT, active low) | 29 | GPIO5 | overlay `spi-irq-gpios`, pull-up |
| Module reset (PERST_N) | 11 | GPIO17 | overlay `reset-gpios` |
| WAKE / BUSY | 16 / 18 | GPIO23 / GPIO24 | not connected on this card (R10/R17 DNP): not claimed, no hardware power save |
| L76K reset hold | 22 | GPIO25 | `config.txt` `gpio=25=op,dh` only |
| RTK receiver UART | 8 / 10 | GPIO14 / GPIO15 (`/dev/ttyS0`) | LC29H(BS), 115200; not touched here |
| LC29H(BS) WAKEUP, PPS | 7 / 12 | GPIO4 / GPIO18 | not touched here |
| (RTK HAT) | 13 | GPIO27 | not touched here |

## Stations

The stations ping the access point's address bound to their HaLow interface. After the move that
address is `192.168.1.16`; on the Pi 5 it is `HALOW_PEER_ADDR` in `/apps/lawnberry-pi/.env`, on the
Alta the `halow-watchdog` probe list (`HALOW_PROBE_HOSTS`, default in
`hardware/halow/alta-pi/halow-watchdog`). The passphrase is the one in the Pi 5's
`/etc/wpa_supplicant/wpa_supplicant-halow0.conf` (`sae_password`) and the Alta's
`/etc/halow-client/settings.json`; it is written to `/etc/netpanel/ap/halow0.json` by piping it from
one root shell to the other, never to git (`docs/secret-scanning.md`).

## Install

1. `sudo apt-get install dkms device-tree-compiler iw dhcp-helper` (headers `linux-headers-rpi-v8`
   are already there); the install disables `dhcp-helper`'s own unit, `netpanel.ap relay` runs it.
2. Copy `panels/netpanel/netpanel` to `/opt/netpanel/netpanel` (already done on the board).
3. `sudo bash install.sh`. NetworkManager is not restarted; its drop-ins are read with
   `nmcli general reload conf`.
4. Write `/etc/netpanel/ap/halow0.json` (root, 0600; the example shows the keys).
5. Reboot once (only when nothing else holds `/dev/ttyS0`).

Rollback: remove the block between `# >>> lawnberry halow ap` and `# <<< lawnberry halow ap` from
`config.txt` (restore `config.txt.bak-20261207`), delete `/etc/udev/rules.d/70-netpanel-halow.rules`,
`/etc/NetworkManager/conf.d/9[01]-*.conf`, the three units and `/etc/modprobe.d/morse.conf`,
`dkms remove morse/2.2.3 --all`, reboot.
