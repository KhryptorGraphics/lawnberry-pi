<!-- Generated: 2026-10-06 | Files scanned: pyproject.toml, frontend/package.json, systemd/, workshop/requirements.txt | Token estimate: ~600 -->
# Dependencies

## Backend Python (pyproject.toml, Python 3.11)
- **Core:** fastapi, uvicorn, pydantic, websockets, httpx, python-multipart, PyYAML, structlog, python-dotenv, requests.
- **Auth/crypto:** PyJWT, passlib, pyotp, google-auth.
- **Geo/math:** shapely, timezonefinder, numpy, pillow.
- **Hardware:** smbus2, pyserial. The `[hardware]` extra adds adafruit-blinka, adafruit-circuitpython-vl53l0x, lgpio, python-periphery and RPi.GPIO. All hardware imports are lazy.
- **Tests:** pytest, pytest-asyncio. Lint and format with ruff only (never black).

## Frontend npm
vue, vue-router, pinia, axios, leaflet, @vue-leaflet/vue-leaflet, leaflet.gridlayer.googlemutant, @googlemaps/js-api-loader, markdown-it, dompurify, vue-draggable-next. The WebSocket is the browser's own (no socket.io). `@vueuse/core`, `chart.js` and `vue-chartjs` were removed as unused. The server side uses express, http-proxy-middleware, compression and morgan.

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

## HaLow network: two access points (read back 2026-12-13)
- **Current (2026-12-13):** two access points, each bridged into the house LAN by its relay. The
  Orange Pi 4 Pro (`192.168.1.36`, re-addressed from `.61`; SSID `orangepi4pro-halow0`) carries
  the Pi 5 (`halow0`, lease `192.168.1.197`); the Pi Zero 2 W (`192.168.1.16`, SSID `pizero-halow`)
  carries the Libre Alta (`halow0`, lease `192.168.1.93`). The Pi 5 probes
  `HALOW_PEER_ADDR=192.168.1.36` with `HALOW_EXPECTED_SSID=orangepi4pro-halow0`; the Alta's
  `halow-watchdog` probes `192.168.1.16` (`HALOW_PROBE_HOSTS`). Records: `docs/halow-topology.md`,
  `hardware/halow/orange-pi/ap/`, `systemd/halow-pi5/`, `hardware/halow/alta-pi/`; the Zero's
  access point files are in PR #59.
- **Co-location (2026-12-11, PR #75 notes):** two 26 dBm S1G access points within a few metres
  desense each other; the serving link still passed 250/250 pings (Pi 5 on the Orange Pi access
  point: both up 18.9 ms average and 27.1 % RX FCS under load; Pi Zero access point stopped
  25.2 ms and 19.9 % FCS). Loss did not move, the FCS rate did. Deploy the basestations apart or
  lower one's power before relying on both radios at range. A station's bound ping reached its own
  access point's address and not the other's (`192.168.1.16` from the Orange Pi's station: 100 %
  loss); the cause is not established.
- **2026-12-07 (superseded):** the Orange Pi 4 Pro is the access point (`hostapd_s1g`, SSID
  `orangepi4pro-halow0`, S1G operating class 71, channel 28, WPA3-SAE) bridged into the house LAN
  as `br-ap`; the Pi 5 and the Libre Alta are its stations, each holding one house-LAN lease on
  `halow0`. The Pi Zero 2 W access point is retired. Records: `hardware/halow/orange-pi/ap/`,
  `systemd/halow-pi5/`, `hardware/halow/alta-pi/`, `docs/halow-topology.md`. Everything under
  "Installed, not yet live" down to "Previous NAT topology" is the November 2026 plan
  (`LawnBerry-HaLow`, channel 48, `br-halow`, the Pi Zero fallback) and is kept as history only.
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
- **Thor (2026-12-13):** `192.168.1.64` and `192.168.1.68` on the house LAN. The Pi 5 reaches `192.168.1.64` over HaLow (`192.168.1.64 dev halow0`, metric 50, in the main table and in table 915). NetworkManager "Wired connection 2" still lists `192.168.50.0/24 via 192.168.1.140` from the retired NAT access point; the kernel holds no such route. Before the relay, the Thor reached 192.168.50.0/24 only through that route (Docker's unused `app-network`, 192.168.48.0/20, overlaps it) and other LAN hosts used `ssh -J orangepi@192.168.1.140` or `192.168.1.140:2222` / `:1337`.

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
