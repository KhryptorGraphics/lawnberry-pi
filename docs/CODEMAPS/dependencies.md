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

## HaLow network (Orange Pi AP, 192.168.1.140 / 192.168.50.1)
- **Notes of record:** `~/halow-build/README-STATE.md` on the Orange Pi; tested numbers are in docs/autonomy-toolchain-matrix.md.
- **Radio:** never reload `morse` live (`rmmod`/`modprobe`, warm reset); that wedges the card and can reset the host. TX cap 20 dBm in `/etc/modprobe.d/halow-morse.conf`; changes need a cold power cycle. `halow-guard` only stops the AP on an SPI error storm; it no longer unloads `morse`.
- **Failure evidence:** `/var/lib/halow-diag/` (SD card): `health.log` (UP/DOWN/BOOT), `evidence-*.log`, `kernel.log`, `guard.log`, `client-watch.log`.
- **Client watch (`halow-client-watch.timer`, 60 s):** records when the Pi's station disappears (`client-watch.log`, `client-watch.lastseen`) and repairs two AP-side failures: a mute association (station present but neither ICMP nor ARP answered) is deauthenticated after 3 checks, cooldown 10 min; zero stations for 3 checks restarts `halow-ap.service`, cooldown 30 min. Both stop once the client has been gone for 2 h, and neither reloads `morse`. A powered-off Pi is not fixed by either; that needs a cold power cycle.
- **/var/log is a 47 MB zram:** atop/sysstat are pruned by the date in the file name (`halow-log-prune.timer`), and the journal is capped at 8 MB. A full /var/log floods dmesg and destroys driver evidence.
- **Shed Pi 5:** HaLow is its only working link. On the Pi 5, `halow-lan-routes.timer` routes 192.168.1.0/24 via HaLow. Pressing Apply/Rollback in `wifi-halow-admin` (`:1337`) reloads networkd and restarts halow0, briefly cutting the Pi off.
- **Thor:** reaches 192.168.50.0/24 only through the route `192.168.50.0/24 via 192.168.1.140` in NetworkManager "Wired connection 2". Docker's unused `app-network` (192.168.48.0/20) overlaps it. Other LAN hosts use `ssh -J orangepi@192.168.1.140` or `192.168.1.140:2222` / `:1337`.

## HaLow station on the Libre Alta (192.168.1.x, DHCP — read the address at runtime)
- **Notes of record and patch sources:** `hardware/halow/alta-pi/README.md` (repo) and `~/halow/alta/` on the board. The `morse` module and the patched `spi-meson-spicc-fast` driver are built from `hardware/halow/alta-pi/`; `install.sh` rebuilds and installs both, then a **cold power cycle** is required.
- **Why the patch exists:** the Amlogic SPI driver called `clk_set_rate()` on every transfer, and the clock-tree search cost ~4.8 ms per transfer regardless of size — capping the link at ~89 kbit/s. The patch caches the rate. Measured after: 30 µs per transfer, ping RTT 13 ms, and on **one** cold boot an upload of 2.11 Mbit/s sustained for 10 minutes with 0 lost reads (verified against the AP's own HaLow byte counters).
- **The one clean boot ran a different configuration from every boot that wedged.** The 2.11 Mbit/s boot (01:06) had `spi_inter_block_delay_bytes` at its driver default and no bulk-read retry; it passed the 60 s health gate with 0 failures, then absorbed 9,130 read failures over 29 minutes without ever being removed. `inter=64` was forced on every later boot (added at 01:47 to chase download) and every one of them wedged within 85–293 s, including one with no deliberate load. This has not yet been tested as a single variable; it is the next test, config-only. Do **not** read the later wedges as "the card is marginal" — that was an earlier, wrong conclusion drawn before the clean boot's config was checked. The underlying read errors (`0x04` replies to short commands) are still undiagnosed; `spi_clock_speed` is forced to 16 MHz while the overlay's `spi-max-frequency` is 8 MHz, which is the next lead after `inter`.
- **Same radio rules as the AP:** never `rmmod`/`modprobe` the `morse` driver, never warm-reset the radio, never unbind/rebind `spi1.0` under `morse_spi` (that segfaulted the kernel on 2026-10-27). Recovery from a wedge is a **cold power cycle** only.
- **Boot-time delays break initialisation:** `spi_pre_xfer_delay_us` must be 0 at boot (50 µs and 200 µs both cause a CMD63 timeout); `spi_inter_block_delay_bytes` 128 and `spi_post_write_status_bytes` 16 also break the firmware upload. Apply any such pause at runtime, after `wlan0` is up.
- **Download (AP → Alta) does not work:** it moves 1–10 MB and then stops; at gap=0 the chip locks up, at a 200 µs runtime pause the radio survives but no data flows. Reads fail first, then writes. This is a driver-level (chip flow control) problem, not a tuning problem.
- **Reconnect after an AP restart works:** restart `hostapd_s1g` on the AP (not the `morse` module); the Alta re-associates within 10 s and keeps its DHCP lease.
- **The radio's MAC is random per boot,** so its HaLow address changes every time. Always read it at runtime (`ip -4 -o addr show wlan0`); never hard-code it.


## Offline toolchain (workshop x86 and Thor; docs/autonomy-toolchain-matrix.md is the source of truth)
- **Isaac Sim:** nvcr.io/nvidia/isaac-sim:6.0.0 on the RTX 3080 Ti (scripts/isaacsim-headless.sh, isaacsim-rdp.sh).
- **Python env** (`$LB/env`): torch 2.7.1+cu126, transformers 4.57.1 (pinned), and ultralytics for YOLO26 training.
- **Auto-labelling:** MM Grounding DINO (workshop/autolabel.py).
- **Hailo:** Dataflow Compiler 3.34.0 (needs a Hailo login) and model zoo v2.19.0.
- **3D assets:** Objaverse CC-BY assets (workshop/objaverse_*.py).
