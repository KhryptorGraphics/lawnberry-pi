<!-- Generated: 2026-10-06 | Files scanned: pyproject.toml, frontend/package.json, systemd/, workshop/requirements.txt | Token estimate: ~600 -->
# Dependencies

## Backend Python (pyproject.toml, Python 3.11)
- **Core:** fastapi, uvicorn, pydantic, websockets, httpx, python-multipart, PyYAML, structlog, python-dotenv, requests.
- **Auth/crypto:** PyJWT, passlib, pyotp, google-auth.
- **Geo/math:** shapely, timezonefinder, numpy, pillow.
- **Hardware:** smbus2, pyserial. The `[hardware]` extra adds adafruit-blinka, adafruit-circuitpython-vl53l0x, lgpio, python-periphery and RPi.GPIO. All hardware imports are lazy.
- **Tests:** pytest, pytest-asyncio. Lint and format with ruff only (never black).

## Frontend npm
vue, vue-router, pinia, axios, @vueuse/core, leaflet, @vue-leaflet/vue-leaflet, leaflet.gridlayer.googlemutant, @googlemaps/js-api-loader, chart.js, vue-chartjs, markdown-it, dompurify, vue-draggable-next. The server side uses express, http-proxy-middleware, compression and morgan.

## External services
- **RTK corrections:** NTRIP caster (services/ntrip_client.py, `NTRIP_*` env).
- **Maps:** Google Maps JS / tiles (`maps_settings`) and OpenStreetMap via Leaflet.
- **Weather:** core/weather_client.py with services/weather_service.py.
- **TLS:** Let's Encrypt ACME (services/acme_service.py, the cli/acme_renew timer).
- **Remote access:** services/remote_access_service.py.

## On-device runtime (Pi 5)
- **Accelerator:** Hailo-8L with HailoRT 4.24.0 (scripts/pi_build_hailort.sh, pi_install_hailort.sh); HEFs target `hailo8l`.
- **Camera:** libcamera/picamera2, owned by lawnberry-camera.service.
- **systemd units:**
  - lawnberry-{backend,frontend,camera,sensors,database,health,remote-access}.service
  - {acme-renew,cert-renewal,backup} timers
  - Never restart the backend remotely: doing so has taken HaLow down.

## HaLow network: two basestations (2026-12-11) — hand-maintained; live topology: `lb-netpanel/docs/halow-topology.md`
Two boards are basestations. The Orange Pi 4 Pro is the HaLow access point; the Pi Zero 2 W is the
RTK base and carries a second HaLow AP. Both run an admin panel on `:1337`.

| Board | HaLow | Other role |
|---|---|---|
| Orange Pi 4 Pro (`192.168.1.36`) | AP `hostapd_s1g`, SSID `orangepi4pro-halow0`, S1G `8:12` (904.5 MHz, 1 MHz primary), 26 dBm; `halow0` in `br-ap` holding `192.168.1.36/32`; `netpanel-relay.service` proxies DHCP and ARP | Netpanel `--network-only`: no Base-station tab, card, service row or RTK routes |
| Pi Zero 2 W `pizero` (`192.168.1.16`) | AP `pizero-halow`, S1G `8:44`, 26 dBm, its own relay; carries the Libre Alta | RTK base: LC29H(BS) on `/dev/ttyUSB0`; `rtk-base.service` runs `str2str` on tcp `:5017` and NTRIP `:2101/GiggaDev-BASE`; Netpanel full (RTK admin) |

- **Stations:** Pi 5 `halow0` `192.168.1.197/24` is associated to the Orange Pi AP; Libre Alta
  `halow0` `192.168.1.93/24` is associated to the Pi Zero AP (`pizero-halow`). Each basestation
  carries one station. Both stations also have Wi-Fi on the same LAN at a lower metric; the route
  table cannot judge which path carried traffic.
- **Link check:** the Pi 5 probes `HALOW_PEER_ADDR=192.168.1.36` (its AP) with
  `HALOW_EXPECTED_SSID=orangepi4pro-halow0`; the Alta's watchdog probes `192.168.1.16` (its AP,
  the Pi Zero relay) through `HALOW_PROBE_HOSTS`. Measured from a station: the AP's relay address
  answers a bound ping (`-I halow0`) at 4–7 ms, while the other basestation's address does not
  (`192.168.1.16` from the Orange Pi AP station: 100 % loss; `192.168.1.36` from the Pi Zero AP
  station: not measured). The cause of the cross-basestation loss is not established; the peer
  target is the station's own AP.
- **Boot order:** the MM6108 firmware load creates `halow0` 75–105 s after boot; the udev rule
  then starts `netpanel-ap@halow0` (a start before the interface exists exits). Judge the AP only
  after `halow0` exists.
- **Co-location:** two 26 dBm S1G APs within a few metres desense each other, but the serving link
  still passed 250/250 pings in the controlled A/B on 2026-12-11 (Pi 5 bound to the Orange Pi AP,
  250 packets): both APs up 250/250, 18.9 ms average, 27.1 % RX FCS under load; Orange Pi AP alone
  (Pi Zero AP stopped) 250/250, 25.2 ms average, 19.9 % FCS. Loss did not move; the FCS rate did.
  Deploy the basestations apart or lower one AP's power before relying on both radios at range.
- **Relay filtering:** only addresses in the uplink's subnet are relay clients; a station's
  secondary address on another interface (the Alta's `10.73.56.2` controller link) is not a relay
  client and no longer raises the relay warning.
- **Alta station resilience:** `halow-client.service` (wpa_supplicant_s1g) is enabled with
  `pizero-halow` in `/etc/halow-client/settings.json`; `halow-watchdog.service` reconnects or
  restarts it and probes `HALOW_PROBE_HOSTS=192.168.1.16` (its AP's relay address). The watchdog's
  `gateway_reachable` is true on that probe; the halow0 default gateway `192.168.1.1` does not
  answer over the radio, so the probe target, not the gateway, keeps the ladder from firing.
- **Panels:** pizero and Orange Pi run Netpanel (`:1337`); the Pi 5 runs pi5panel and the Alta runs
  altapanel, both `:1337`, all enabled at boot. Netpanel: network, Wi-Fi, interfaces, AP, services
  (+ RTK on the pizero). pi5panel: overview, mower, network, HaLow, link, RTK, services, system,
  IMU, vision, devices. altapanel: overview, network (read-only), HaLow, IMU, services.
- **Historical (retired):** `LawnBerry-HaLow` (channel 48, `br-halow`, `halow-ap.service`), the Pi
  Zero OpenMANET AP `giggahalow` (`10.41.254.1`), and the `wifi-halow-admin` wpa-template hazard.
  Backups remain on the boards (`/root/halow-*backup.*`); the live topology is the table above.

## HaLow network (Orange Pi 4 Pro) — historical, superseded 2026-12-11
- **Installed, not yet live:** `LawnBerry-HaLow` (WPA2, US S1G channel 48, 926 MHz centre,
  4 MHz wide, operating class 3). This is the farthest US 4 MHz channel from the Pi Zero's
  measured channel 24 (914 MHz centre). `halow-ap.service` adds `halow0` to `br-halow` with
  `hostapd_s1g` and waits for wired carrier. NetworkManager profiles `halow-lan` and
  `halow-lan-eth0` create that bridge and attach `eth0`. The bridge has no host IP;
  `wlan0` still manages the board at `orangepi4pro.local` (`192.168.1.131` at install).
  Connect Ethernet to the home LAN so `192.168.1.1` serves HaLow clients directly.
- **Acceptance still pending:** on the current boot the MM6108 probe failed `CMD63` with `-61`
  and did not create `halow0`; `eth0` had no carrier. Cold power-cycle after checking the adapter,
  then check `hostapd_cli_s1g -p /run/hostapd -i halow0 status` for `state=ENABLED`, and verify an
  associated client receives its lease from `192.168.1.1` and reaches another LAN host.
- **Cutover:** local `dnsmasq`, the old HaLow NAT service, its firewall rules, and the watcher
  pinned to the former Pi lease were retired. AP settings, previous DHCP config, and a firewall
  snapshot are on the Orange Pi in `/root/halow-lan-backup.DVRfmR`.
- **Pi 5:** `wpa_supplicant@halow0` loads `LawnBerry-HaLow` at priority 10 and keeps
  `giggahalow` as fallback. Both blocks are pinned: the fallback at `scan_freq=5520`, the
  preferred at `scan_freq=5835 5845 5855 5865 5875`. Those pins are **derived, not guessed**:
  the Orange Pi's own `hostapd_s1g` prints `s1g mapped ht channel 171` for `channel=48`
  (and `106` for 24, `155` for 40), and the Pi 5's own driver table
  (`s1g_channels_rules.c`, `CHANS1GHZ(48, 926, 0, IEEE80211_CHAN_4MHZ, 3000, 171)`) maps
  the same S1G channel to the same hardware channel. `iw phy phy1 info` on the Pi 5 then
  lists hardware channel 171 at **5855 MHz** (indices 167/169/171/173/175 = 5835/5845/5855/5865/5875).
  The neighbour pins cover the 2 MHz and 1 MHz variants of the same US block.
  The preferred block also sets `scan_ssid=1`, so the station actively probes for that
  SSID on the pinned frequencies instead of waiting for a passive beacon.
  **Verified scan semantics (measured, not assumed):** the driver scans the **union** of
  every block's `scan_freq` list — pinning block 0 to 5855 and block 1 to 5520 still found
  the 5520 MHz AP, so a pin on one block does not hide another block's frequency. Both
  boards' `wpa_supplicant` accept `scan_ssid=1` on two blocks without complaint, and the
  association survives the change.
  `halow-preferred-scan.timer` triggers a scan every two minutes **only while the fallback
  is associated**, so it cannot cause deauth/reauth/DHCP churn. Measured over three timer
  cycles: zero disconnects; the only disconnect in the window came from a manual
  `wpa_cli reconfigure`, not from a scan. `systemd-networkd` gets DHCP and the existing
  table 915 rule routes replies over HaLow. The old station profile is in
  `/root/halow-station-backup.AYOQ1D` on the Pi 5.
  **Hazard — the wifi-admin UI can undo this file.** `wifi-halow-admin.service` (and
  `wificommand`) rewrite `/etc/wpa_supplicant/wpa_supplicant-halow0.conf` from their own
  template on "Apply" (`app/network.py: render_halow_wpa` / `_apply_halow`). That template
  emits a **single** network block with **no `scan_freq`**, no second block, and
  `ieee80211w=0`, so applying it drops the preferred `LawnBerry-HaLow` block and its pins
  (and would also mismatch the Orange Pi AP's PMF-free setup). The working two-block file
  is preserved at `/var/lib/wifi-halow-admin/wpa_supplicant-halow0.conf.last-good` and at
  `/etc/wpa_supplicant/wpa_supplicant-halow0.conf.orangepi-pin-*`; restore it if the UI has
  been used. The UI app itself lives outside this repo (deployed at
  `/apps/lawnberry-pi/wifi-admin` on the Pi 5), so the template fix belongs to that project.
- **Alta (Libre Alta, Heltec HT-HC01P):** `wlan0` is the MM6108 station (SPI, `morse.ko`,
  driver build `mm6108_2_0_1_2026_Jun_11` — the same build and `dot11ah` srcversion as the
  Pi 5, so its frequency table is identical and 5855 MHz is index 171 there too). It runs
  the same two blocks at the same pins, so both boards converge on the Orange Pi AP when it
  comes up. Reach it as `ubuntu@<board>` with the standard key (root has no key installed);
  the board's current DHCP address is not stable, so identify it by its host key
  (`SHA256:7LMj5p6j…`, the same key stored for `alta` and for its old lease) or by the
  `wlx3c330000831e` interface MAC `3c:33:00:00:83:1e`.
- **Pi Zero OpenMANET AP (rebuilt 2026-11-25):** `giggahalow` on 914 MHz/4 MHz
  WPA2 and `giggawifi` on the local 2.4 GHz radio with the Dev-2.4 passphrase.
  Both radios and the Realtek USB Ethernet NIC are in `br-lan`; local DHCP/RA,
  NAT, relayd, Alfred and openmanetd are disabled, so the router supplies
  client leases. A forced Pi 5 renewal explicitly identified `192.168.1.1` as
  DHCP server. `br-lan` retains `10.41.254.1/16` and the Pi 5 keeps its static
  peer `.3`; the Alta's `.2` is staged. Root SSH is key-only. Default 27 dBm
  is retained on the Pi Zero and Pi 5, and staged on the Alta through its
  device-triggered `halow-txcap.service`. The configuration survived a reboot
  and the Pi 5 rejoined automatically. Later the Pi Zero became unreachable
  over Ethernet and stopped forwarding to the associated Pi 5; physical
  power/USB-NIC inspection is required before further acceptance testing.

### Previous NAT topology (historical measurements and tooling notes)
- **Notes of record:** `~/halow-build/README-STATE.md` on the Orange Pi; tested numbers are in docs/autonomy-toolchain-matrix.md.
- **Radio:** never reload `morse` live (`rmmod`/`modprobe`, warm reset); that wedges the card and can reset the host. TX cap 20 dBm in `/etc/modprobe.d/halow-morse.conf`; changes need a cold power cycle. `halow-guard` only stops the AP on an SPI error storm; it no longer unloads `morse`.
- **Failure evidence:** `/var/lib/halow-diag/` (SD card): `health.log` (UP/DOWN/BOOT), `evidence-*.log`, `kernel.log`, `guard.log`, `client-watch.log`.
- **Client watch (`halow-client-watch.timer`, 60 s):** records when the Pi's station disappears (`client-watch.log`, `client-watch.lastseen`) and repairs two AP-side failures: a mute association (station present but neither ICMP nor ARP answered) is deauthenticated after 3 checks, cooldown 10 min; zero stations for 3 checks restarts `halow-ap.service`, cooldown 30 min. Both stop once the client has been gone for 2 h, and neither reloads `morse`. A powered-off Pi is not fixed by either; that needs a cold power cycle.
- **/var/log is a 47 MB zram:** atop/sysstat are pruned by the date in the file name (`halow-log-prune.timer`), and the journal is capped at 8 MB. A full /var/log floods dmesg and destroys driver evidence.
- **Shed Pi 5:** HaLow is its only working link. On the Pi 5, `halow-lan-routes.timer` routes 192.168.1.0/24 via HaLow. Pressing Apply/Rollback in `wifi-halow-admin` (`:1337`) reloads networkd and restarts halow0, briefly cutting the Pi off.
- **Thor:** `192.168.1.64` on the house LAN (`THOR_BASE_URL=http://192.168.1.64:15454`). The Pi 5 reaches it over the Orange Pi AP (`192.168.1.64/32 dev halow0`, source `.197`); the Alta reaches it over the pizero AP (same route via `.16`, source `.93`). The old Thor subnet and jump host are retired.

## HaLow station on the Libre Alta (192.168.1.x, DHCP — read the address at runtime)
- **Notes of record and patch sources:** `hardware/halow/alta-pi/README.md` (repo) and `~/halow/alta/` on the board. The `morse` module and the patched `spi-meson-spicc-fast` driver are built from `hardware/halow/alta-pi/`; `install.sh` rebuilds and installs both, then a **cold power cycle** is required.
- **Why the patch exists:** the Amlogic SPI driver called `clk_set_rate()` on every transfer, and the clock-tree search cost ~4.8 ms per transfer regardless of size — capping the link at ~89 kbit/s. The patch caches the rate. Measured after: 30 µs per transfer, ping RTT 13 ms, and an upload of 2.08–2.11 Mbit/s sustained for 10 minutes on two cold boots (01:06 and 06:12), verified against the AP's own HaLow byte counters.
- **The wedge was a self-inflicted setting.** `spi_inter_block_delay_bytes=64` was forced at 01:47 to chase download and carried on every later boot; every one wedged within 85–293 s, one with no deliberate load. The MM6108 needs 40,000 ns between blocks (`mm6108.c:77`), which the driver computes as **80 bytes** at 16 MHz — forcing 64 cut that short. Restoring the driver default reproduced the clean result on a second cold boot (06:12): 0 failures in the first 60 s, no removal through 5 min idle, then **2.08 Mbit/s for 10 minutes, radio never removed, AP counters 164 MB**. The bulk-read retry (changed alongside it) was then isolated live on the same card — re-enabled for 5 idle minutes, no removal — so `inter=64` is the isolated cause. Under load `lost=698` / `recovered=8176`: the chip still answers short reads with `0x04` intermittently; undiagnosed, now lower priority. Next lead: `spi_clock_speed` is forced to 16 MHz while the overlay's `spi-max-frequency` is 8 MHz.
- **Same radio rules as the AP:** never `rmmod`/`modprobe` the `morse` driver, never warm-reset the radio, never unbind/rebind `spi1.0` under `morse_spi` (that segfaulted the kernel on 2026-10-27). Recovery from a wedge is a **cold power cycle** only.
- **Boot-time delays break initialisation:** `spi_pre_xfer_delay_us` must be 0 at boot (50 µs and 200 µs both cause a CMD63 timeout); `spi_inter_block_delay_bytes` 128 and `spi_post_write_status_bytes` 16 also break the firmware upload. Apply any such pause at runtime, after `wlan0` is up.
- **Download (AP → Alta) stalls at ~130 KB and does not wedge the card** under the working configuration (measured on three boots: 01:07, 01:37, 06:12). The old "1–10 MB then lock-up" result was with `inter=64`. Reads fail first; this is a driver-level (chip flow control) problem, not a tuning problem, and is unsolved.
- **Reconnect after an AP restart works:** restart `hostapd_s1g` on the AP (not the `morse` module); the Alta re-associates within 10 s and keeps its DHCP lease.
- **The radio's MAC is random per boot,** so its HaLow address changes every time. Always read it at runtime (`ip -4 -o addr show wlan0`); never hard-code it.


## Offline toolchain (workshop x86 and Thor; docs/autonomy-toolchain-matrix.md is the source of truth)
- **Isaac Sim:** nvcr.io/nvidia/isaac-sim:6.0.0 on the RTX 3080 Ti (scripts/isaacsim-headless.sh, isaacsim-rdp.sh).
- **Python env** (`$LB/env`): torch 2.7.1+cu126, transformers 4.57.1 (pinned), and ultralytics for YOLO26 training.
- **Auto-labelling:** MM Grounding DINO (workshop/autolabel.py).
- **Hailo:** Dataflow Compiler 3.34.0 (needs a Hailo login) and model zoo v2.19.0.
- **3D assets:** Objaverse CC-BY assets (workshop/objaverse_*.py).
