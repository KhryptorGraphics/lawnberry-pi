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
