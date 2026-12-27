# Alta (Libre Alta) HaLow radio: SPI performance patch

## State on 2026-12-23 (read this first)

The Alta is a **station of the Pi Zero 2 W's access point** (SSID `pizero-halow`), with the Orange
Pi 4 Pro's (`orangepi4pro-halow0`) as its fallback (R32); `docs/halow-topology.md` has the
addresses. The Pi Zero's earlier network (`giggahalow`, 10.41.254.1) is retired.
The rest of this file is the history of the radio's bring-up and the Pi Zero era; where it
disagrees with the files below, the files win. They are copies of what runs on the Alta:

| File here | On the Alta | Differs from what this file's older sections describe |
|---|---|---|
| `halow-overlay.service`, `halow-wm1302.dts` | `/etc/systemd/system/`, `/usr/local/lib/halow/halow-wm1302.dts` | the radio is a Seeed WM1302 HAT with a Wio-WM6108 card, not the Heltec HT-HC01P (`halow-hc01p.dts` is kept as the record of that card); it shares the header with a Sense HAT, so pin 22 is never driven low |
| `morse.conf` | `/etc/modprobe.d/morse.conf` | DKMS `morse-alta` 2.2.2, `bcf_fgh100mhaamd.bin`, 16 MHz SPI; replaces `morse-debug.conf` |
| `10-halow0.link`, `30-halow0.network` | `/etc/systemd/network/` | the interface is `halow0` (not `wlan0`); it takes a DHCP lease through the access point's relay at route metric 700 and has no static 10.41.254.2/16 |
| `halow-client.service`, `halow-client/` | `/etc/systemd/system/`, `/etc/halow-client/` | the S1G `wpa_supplicant_s1g` is run by `halow-client.service` from `settings.json` (SAE passphrase kept off git); `halow-client-apply` regenerates the supplicant and networkd files from it. An optional `"fallback"` network is used while the main one is off the air (`docs/halow-topology.md`) |
| `halow-watchdog`, `halow-watchdog.service` | `/usr/local/sbin/`, `/etc/systemd/system/` | replaces `halow-link.sh` / `halow-link.service` (the 10.41.254.2 peer-address supervisor): detects and recovers a stuck supplicant, a missing lease and a wedged driver, probes the gateway and both access points (`192.168.1.16`, `192.168.1.36`), looks for the main network while on the fallback, and writes `/run/halow-client/state.json` |
| `halow-routing.alta` | not installed | `HALOW_IF=halow0` and the peer, the Pi Zero |
| `mac80211-halow.conf` | `/etc/modprobe.d/` | identical to the live file |

`halow-link.sh`, `halow-link.service`, `25-halow-txcap`, `halow-txcap.*`, `halow-radio-sampler.*`,
`ap1-backhaul-watch` and the sweep scripts belong to the Pi Zero era and are not installed on the
Alta (checked 2026-12-07: its only HaLow units are `halow-overlay`, `halow-client` and `halow-watchdog`). `install.sh` now builds and installs the
WM1302 overlay and `morse.conf`. The unit files in this directory are never installed by
`systemd/install_services.sh` (that installer is for the Pi 5).

## On another Alta

The driver (DKMS `morse-alta` 2.2.2), `wpa_supplicant_s1g`, `wpa_cli_s1g`, `morse_cli` and the firmware
that run on the first Alta are not in this repository. Their sources, with a `build.sh` and an
`install.sh`, are on that board in `/home/ubuntu/halow-2.2.2` (48 MB), and a copy of 2026-12-26 is on
the first property's GPU machine (`~/lawnberry-data/boards/alta.tar.zst`). Everything in it was built
from the copy on another computer that day, both kernel modules included; the installation below was
read from the two scripts, and nobody has run it on a second board.

It needs Ubuntu 22.04 with Libre Computer's kernel 6.12: the driver builds for no other.

1. The packages. `gcc-14` comes from the PPA, the last three from Libre Computer's archive:

   ```bash
   sudo add-apt-repository -y ppa:ubuntu-toolchain-r/test
   sudo apt-get install -y zstd gcc-14 dkms device-tree-compiler make pkg-config libssl-dev \
     libnl-3-dev libnl-genl-3-dev libnl-route-3-dev \
     libretech-gpio libretech-dtoverlay linux-headers-lc-lts-arm64
   ```

2. The sources, to the same path (both scripts expect it), and the card's board file, which they lack
   (it is also in Morse Micro's public `morse-firmware`, `bcf/quectel/`):

   ```bash
   sudo tar --zstd -xf alta.tar.zst -C / home/ubuntu/halow-2.2.2 lib/firmware/morse/bcf_fgh100mhaamd.bin
   ```

3. From this directory: the faster SPI driver, the Wi-Fi stack's options, the two files that are newer
   here than among the sources, and this property's HaLow network. `install.sh` stops without
   `settings.json`:

   ```bash
   cd /tmp/lb-alta/hardware/halow/alta-pi
   make -C /lib/modules/$(uname -r)/build M=$PWD CC=gcc-14 modules
   sudo install -D -m 0644 spi-meson-spicc-fast.ko /lib/modules/$(uname -r)/updates/spi/spi-meson-spicc-fast.ko
   sudo depmod -a
   sudo install -m 0644 mac80211-halow.conf /etc/modprobe.d/
   cp halow-client-apply halow-watchdog /home/ubuntu/halow-2.2.2/files/
   sudo install -d -m 0755 /etc/halow-client
   sudo install -m 0600 halow-client/settings.example.json /etc/halow-client/settings.json
   sudoedit /etc/halow-client/settings.json          # network name and passphrase; "fallback" is optional
   ```

4. Build, install, and take the power away once (never a warm restart, see "Do not do these"):

   ```bash
   cd /home/ubuntu/halow-2.2.2
   bash build.sh && sudo B=/root/halow-backup bash install.sh && sudo poweroff
   ```

   Afterwards `cat /run/halow-client/state.json` shows the link. The driver builds itself again for a
   newer 6.12 kernel; the SPI driver of step 3 does not, repeat it then.

5. The board's own settings, which are not about the radio: the hardware watchdog and the lowest clock step
   ([`deploy-alta.md`](../../../docs/runbooks/deploy-alta.md), step 3).

**A route by hand.** The first Alta and the first Pi 5 also have house Wi-Fi, which wins over HaLow. To
keep the traffic for one machine on HaLow all the same, both have a small file for it, on the Alta in
`/etc/systemd/network/30-halow0.network.d/` (on the Pi 5 in `60-halow0.network.d/`):

```ini
[Route]
Destination=<the GPU machine's address>/32
Metric=50
```


Status as of 2026-10-27. Target host: Libre Alta, kernel `6.12.73-g6b2d05eda916`
(Libre `linux-6.12.y-lc`, branch head `6b2d05eda916`).

## Problem

The Mora/Morse MM6108 HaLow radio on the Alta's SPI bus (`ffd15000.spi`, SPI
function 1) was unusable: association worked, but every SPI transaction cost
**~4.9 ms** regardless of size (20 B and 605 B transfers both took ~4.9 ms).
That capped the link at **~89 kbit/s** and made the radio lock up under load.

## Root cause

`drivers/spi/spi-meson-spicc.c` (Libre's version, in `spi-meson-spicc-fast.c`
here) calls, on **every** transfer:

```c
clk_set_rate(spicc->clk, xfer->speed_hz);
meson_spicc_auto_io_delay(spicc, xfer->effective_speed_hz = clk_get_rate(spicc->clk));
```

The Amlogic clock tree resolves that call through a mux plus two dividers
(`clk_core_req_round_rate_nolock`), which costs **~4.84 ms** even when the
requested rate is unchanged — the clock is never actually re-programmed, so no
`clk_set_rate` tracepoint fires, but the search still runs.

Measured with ftrace entry/exit timestamps (416 transfers, low overhead):

| Step in one transfer | Median |
|---|---|
| transfer start → `clk_set_rate` called | 1 µs |
| inside `clk_set_rate` | **4,842 µs** |
| clock done → transfer finished (data + IRQ + completion) | 53 µs |
| whole transfer | 4,893 µs |

## Fix

`spi-meson-spicc-fast.c` is Libre's driver with four changes:

1. **Cache the SPI clock rate.** `clk_set_rate`/`clk_get_rate` are only called
   when `xfer->speed_hz` actually changes (`cached_req_hz` / `cached_eff_hz`
   added to `struct meson_spicc_device`).
2. **Private compatible string** `alta,meson-g12a-spicc-fast` so the built-in
   `meson-spicc` driver never claims the controller, and the driver name is
   `meson-spicc-fast`. Built as an out-of-tree module; no kernel image change.
3. `xfer->effective_speed_hz` is set from the cached rate so the IO-delay
   programming keeps working.
4. Preserve the pending PIO transmit bytes when unpadding a partial DMA
   receive. The cold-boot link tests and 10-minute soaks below passed.

**The cache is safe** because the Alta's device tree gives the SPI controller no
`resets` property, so the driver's per-message `device_reset_optional()` is a
no-op and the clock divider is not wiped between messages.

### Overlay change

`halow-hc01p.dts` (the Heltec HT-HC01P overlay for the Alta header):

- native chip-select: `pinctrl-0 = <&spicc1_pins &spicc1_ss0_pins>`, no
  `cs-gpios`. The controller's own CS deasserts between the 15-byte bursts,
  which the kernel's chip-select does not.
- `compatible = "alta,meson-g12a-spicc-fast"` on the `spicc1` node so only the
  patched module binds.
- pull-ups kept on **GPIOA_1 (RESET_N)** and **GPIOA_6 (SPI_INT)** only.
  GPIOH_6 is the native SS0 pad and must not be claimed as `gpio_periphs`
  (would return -EBUSY on the pin request).
- (The `ultrasonic_enabled: false` line in `config/limits.yaml` is about the
  **mower Pi's** HaLow HAT occupying GPIO4/9/10/11 there — commit `c761208` —
  not the Alta. The Alta runs no ultrasonic array.)

## Result

| | Before | After |
|---|---|---|
| SPI transfer time | 4,870 µs | **30 µs** |
| Ping RTT to AP | ~200 ms | **13 ms** |
| HaLow upload, 10 min | 89 kbit/s (radio removed at ~2 min) | **2.08–2.11 Mbit/s, radio never removed** — reproduced on two cold boots (01:06, 06:12) with `spi_inter_block_delay_bytes` at its driver default; AP-side counters confirm 164–166 MB |
| Reconnect after AP restart | not tested | **< 10 s, keeps its DHCP lease** |
| HaLow upload *after* an AP restart | — | 2.29 MB, then stall, radio removed |
| Same upload with the freshly rebuilt modules | — | wedged at 293 s; boot had 21 early failures |

Upload was verified with the AP's own HaLow byte counters
(`/sys/class/net/wlh0/statistics/rx_bytes` on the AP): 166 MB received over
10 minutes, matching what the Alta reported sending.

The last row is **not** evidence that an AP restart breaks the link. The card
in that boot was already failing from the moment it came up: the first
`morse_spi_dm_read failed -71` was at 04:50:15, ~15 s after boot and **before**
`hostapd_s1g` was touched, writes became continuous at 04:51:12, and the
re-probe failed with CMD63 `-61` at 04:51:45. The reconnect was therefore
exercised on a card that had already begun erroring, and the stall cannot be
attributed to the AP restart.

A clean first-minute journal is a screening check, not proof of long-term
stability. After a cold power cycle, inspect entries with monotonic timestamps
up to 60 seconds:

```sh
journalctl -k -b -o short-monotonic --no-pager \
  --grep='morse_spi_dm_read failed|morse_spi_reg32_write failed|morse_spi_reg32_read failed|morse_spi_cmd53_read failed'
```

A dedicated AP-restart test also requires a stable boot, followed by an AP
restart and a clean 10-minute upload with nothing else changed.

## Status — read this first

**Update, 2026-10-30 (remote session) — FCC cap was off; throughput ceiling isolated.**

1. **The FCC TX cap was not in force on the client.** `halow-txcap.service` was `inactive` **and
   `disabled`**, so `wlan0` sat at 27 dBm — 39 dBm EIRP against 12 dBi antennas, over the 36 dBm
   limit. `systemctl start` **and** `enable` restored 24.00 dBm; the enable is the part that was
   missing across reboots. AP1 is also 24.00 dBm. Both ends compliant.

2. **The ~3 Mbit/s ceiling is the one-skb-per-page TX handoff, not PHY.** A 30 s uplink at 24 dBm
   moved 7,383 `page_stats` pages for 10.0 MB (1,420 B/page) = **245 pages/s = 4.08 ms/page**, while
   the air needs only ~1.31 ms for that frame at MCS7 / 2 MHz primary. Throughput tracks page rate
   linearly. Measured and **rejected** as levers: `aql_enable=0` (2.91 → 2.82 Mbit/s), TX power
   24 vs 27 dBm, guard vs pre-guard `morse.ko`, BCF, DSP polarity. `max_txq_len`,
   `skbq_refill_margin`, `tx_queued_lifetime_ms` and `max_aggregation_count` have **no writable
   store** (EPERM). A-MPDU is enabled by default on both ends, so there is no lever there either.
   **The 5.31 Mbit/s figure has not been reproduced since 2026-10-29.**

3. **4 MHz is what the radio sends; "primary BW 2 MHz" is not the data width.** `morse_cli … channel`
   printing `Operating BW: 4 MHz / Primary BW: 2 MHz` invites the wrong conclusion. The client's own
   rate table settles it: across a 25 s uplink **8 rate rows accumulated attempts, all of them 4 MHz,
   none in 1 MHz or 2 MHz**, and the carrier is index 755 = **4 MHz SGI MCS7, `max_throughput`
   13.98 Mbit/s**. The 2 MHz is the sensing/control sub-channel the S1G Operation element requires.

   **A 4 MHz primary does not exist in the standard** — that field is a single bit (1 MHz / 2 MHz).
   `s1g_prim_chwidth=3` (the goal's `-p 4`) is rejected outright:
   `daemon.err hostapd_s1g: error found in config file, invalid prim_chwidth` →
   `Failed to initialize interface`. That, not any 8 MHz limit, is what made the earlier 8 MHz
   attempts die before init.

   **A valid 8 MHz BSS was then brought up and tested** (`op_class=71`, `channel=28`,
   `s1g_prim_chwidth=1`): hostapd came up, read back `916000 kHz / 8 MHz / primary 2 MHz`, and logged
   the client's auth/assoc transactions — then `did not acknowledge authentication response` /
   `deauthenticated due to local deauth request`. **The client cannot follow**: it fell back to
   `907500 kHz / 1 MHz`, and its own `morse_cli … -o 8` fails with **`-32768`** before the channel is
   applied. So 8 MHz is blocked host-side on Board1, not by the AP or the RF. This retires A1 as
   written — and the goal's own contingency applies: 4 MHz already gives a 13.98 Mbit/s PHY, 28× the
   500 kbit/s gate.

   **Where the 4 MHz budget goes:** 314 frames/s × 1,532 B at 13.98 Mbit/s ≈ **275 ms of every second,
   28 %**. The other 72 % is the page handoff — which is why widening the PHY cannot help.

4. **Frame loss is not the ceiling — nothing is dropping.** Synchronised 30 s counters: client
   `tx_packets` +7,644 vs AP `rx_packets` +7,635 (9 frames, 0.12 %, window edge), with
   `tx_dropped`/`tx_errors` static at 28/0 and `rx_dropped`/`rx_errors` at 0/0, and driver
   `Stale tx status flushed` / `TX status dropped` unchanged. The link loses nothing; it simply
   hands over ~245 pages/s.

**Verified under load (60 s, bench, 24 dBm both ends):** 2.84 Mbit/s uplink, 600/600 ping at 10 Hz
with **0 % loss**, RTT 3.96 / 141.4 / 486.8 ms (min/avg/max). Loss and RTT pass; the RTT max is
bufferbloat in the TCP sender queue, not link latency — expect it to bite at 300–400 m.

**Update, 2026-10-29 (later session) — two defects found and fixed; see
`RESULTS-track-a.md` for the full evidence.**

1. **Wrong board-calibration file on the Alta.** The board was running
   `bcf_HC01P-V2.bin` (the Heltec HT-HC01P V2 module calibration) for a card
   that is not a Heltec. Swapping to `bcf_fgh100mhaamd.bin` — byte-identical
   (md5 `4e128ad574304d1aec778c5ba5611f8f`) to the copy AP1 already runs —
   raised throughput from 2.93/3.29 to 5.29/5.99 Mbit/s at the same 24 dBm.
   **The BCF was the limiter; TX power contributed only ~1-4%.**
   The board also carried a second backup, `/etc/modprobe.d/morse.conf.before-fgh100mh`,
   showing this exact swap was staged once before (2026-10-27) and reverted
   unvalidated — so it is a *retried* change, now measured.

2. **AP->client traffic was silently using the 2.4 GHz backhaul.** AP1's
   `192.168.1.235` lives on `phy1-sta0`, and the client's address is a
   *relayed* `192.168.1.184` on the same /24, reachable only through `relayd`.
   Whenever that host route was lost (on every radio restart) AP->client
   packets left via the house WiFi instead of the radio, so the link looked
   dead — 100% ICMP loss, client associated and happy — which is the
   "drops and never comes back" symptom. Fixed by putting the client on the
   AP's own HaLow subnet (`10.41.254.2/16` on `wlan0`) and persisting the
   route in AP1's UCI (`network.lan.routes='10.41.254.2/32'`).

**Verified fresh OpenMANET AP configuration (2026-11-25):** the reimaged
Pi Zero runs OpenMANET 24.10 1.8.1 with `giggahalow` on 914 MHz / 4 MHz,
WPA2-PSK with optional PMF, and `giggawifi` on its local 2.4 GHz radio with
WPA2-PSK. Both radios and USB Ethernet are ports of `br-lan`; no local DHCP,
RA, NAT, relayd, or BATMAN service is enabled. The house router supplies all
client leases; a forced Pi 5 renewal identified `192.168.1.1` explicitly as
its DHCP server. `br-lan` retains `10.41.254.1/16` for management and the
static peer address `10.41.254.3/16` on the Pi 5; the Alta's `.2` assignment
is staged pending its radio recovery. Root SSH uses the
workstation key with password authentication disabled. Default 27 dBm TX
power is retained under the operator's authorization; no 24 dBm cap is
installed. The configuration survived a reboot; the Pi 5 automatically
rejoined, retained its router lease, and reached the router and other LAN
hosts with zero packet loss in three-packet checks. Current LAN uplink is the
USB Ethernet NIC, not the unconfigured mt7601u backhaul. The Pi 5's enabled
`halow-txcap.service` was verified applying 27.00 dBm. The Alta has the same
2700 mBm helper staged and enabled, triggered by the appearance of `wlan0`;
live power cannot be confirmed until a cold power cycle restores its radio.
After those checks the Pi Zero became unreachable over Ethernet and stopped
forwarding to the still-associated Pi 5; physical power/USB-NIC inspection is
required before further acceptance testing.

**Path-proven benchmark** (4 MHz / 914 MHz / `op_class=70` / 24 dBm, 40 s
iperf3, 256 KiB window, bench distance) — **5.31 Mbit/s up / 5.61 Mbit/s
down**, each direction verified by per-run radio counter delta with the
backhaul idle. The earlier downlink figures (5.99 / 6.23) are **withdrawn**:
their path was never verified and they are not attributable.

**8 MHz works** (`op_class=71` + S1G channel 28 = 916 MHz, via UCI
`s1g_oper_chwidth=3`) and the client follows unaided, but it buys no
throughput — the PHY ceiling doubles and the delivered rate does not move.
4 MHz is the operating configuration.

**New files here** (install to the board; the Alta is a systemd/netplan box,
the AP1 is OpenWrt/procd):

| File | Goes to | Purpose |
| :--- | :--- | :--- |
| `halow-txcap.sh` | `/usr/local/sbin/` (Alta) | Sets the Alta's HaLow TX to the operator-authorized 27 dBm via the **PHY-level** path (`iw phy phy<N> set txpower fixed 2700`). The per-interface form does not take effect on this driver (README:196-203) and a runtime `tx_max_power_mbm` write is inert (README:221-225). Bounded retry waits for radio enumeration and verifies readback. |
| `halow-txcap.service` | `/etc/systemd/system/` (Alta) | Runs the above whenever `wlan0` appears, not only at multi-user boot. |
| `halow-link.sh` | `/usr/local/sbin/` (Alta) | Re-adds `10.41.254.2/16` on `wlan0` (lost on every radio restart) and restarts a **stuck** `wpa_supplicant` (alive but `SSID-TEMP-DISABLED` with a growing BSSID ignore-list). Deliberately does **not** touch TX power — `halow-txcap` owns the clamp. If `wlan0` is absent after a Morse bus fault, it waits for a cold power cycle instead of restarting userspace. |
| `halow-link.service` | `/etc/systemd/system/` (Alta) | Supervises the above (`Restart=always`). |
| `25-halow-txcap` | `/etc/hotplug.d/ieee80211/` (AP1) | On every morse-wiphy add: sets the operator-authorized 27 dBm (PHY-level). Runs after wpad, so the setting is applied **last**. Since 2026-11-07 it pins no route: the HaLow subnet is routed by the uci rule `network.halow_peers`, and `relayd` learns the clients' DHCP leases. |
| `ap1-backhaul-watch` | `/usr/sbin/` (AP1), run every minute from `/etc/crontabs/root` (`* * * * * /usr/sbin/ap1-backhaul-watch`) | Restores AP1's LAN backhaul when its USB WiFi adapter drops. When two consecutive checks a minute apart find network `wwan` down, it makes one attempt per run: if no driver is bound under `radio2`'s USB path it re-authorizes the device (re-runs the probe), then runs `wifi up radio2`. Never touches the HaLow radio; idle while `radio2` or its station is disabled in uci; a run with no answer from netifd is skipped. Gives up after 5 consecutive failed attempts (logged once) and tries again when the link comes back, when the adapter changes (a different phy, or a new USB device number: a replug or hub reset brings one even when the driver's probe fails again), after a reboot, or after `rm -r /tmp/ap1-backhaul-watch`. A hung run holds its lock for at most 300 s; a lock with no readable start time is broken at once. Logs as `ap1-backhaul-watch`. It is alive if `/tmp/ap1-backhaul-watch/last_up` is less than a minute behind `/proc/uptime` while the link is up. |

The Alta also needs `wpa_supplicant@wlan0.service` to restart on failure —
it shipped with `Restart=no`:
```sh
mkdir -p /etc/systemd/system/wpa_supplicant@wlan0.service.d
printf '[Service]\nRestart=always\nRestartSec=5\n' > /etc/systemd/system/wpa_supplicant@wlan0.service.d/override.conf
systemctl daemon-reload
```
AP1's `wpad` already respawns via procd (`respawn 3600 1 0`).

**AP1 system settings** (set with `uci` or in place on 2026-11-07, not files from this repo; re-apply after a
reflash — the evidence is in `RESULTS-track-a.md`, session 2026-11-07):

| Setting | Value | Why |
| :--- | :--- | :--- |
| `system.@system[0].conloglevel` | `3` | AP1's kernel console is a 9600-baud UART (`console=ttyAMA0`, no baud). At the default level every kernel warning is printed there synchronously; one 6.8 s dump starved the HaLow SPI link (the driver restarted the radio) and knocked the USB backhaul adapter off the bus. |
| `alfred.alfred.disabled` | `1` | Mesh daemon for `bat0`/`br-ahwlan`, which AP mode does not have; it only logged errors, about once a second. |
| `/etc/openmanetd/config.yml` | `logLevel: error`, plus an `alfred:` section with `enable: false` | `alfred.enable` (default `true`) starts its mesh-management workers, which fail continuously in AP mode (no `bat0`, `alfred` disabled); with both settings it logs only its startup lines. It keeps running because it serves the dashboard (8080), 8081/8087 and 6969/udp. |
| `system.@system[0].log_file` | `/root/messages` | Keeps syslog across resets; rotates at `log_size` (128 KiB). |
| `system.@system[0].cronloglevel` | `9` | busybox `crond` otherwise logs every job start, a line a minute with `ap1-backhaul-watch`; at 9 it logs only errors. |
| `wireless` HaLow channel (`channel=24`, 5520 MHz in the stations' mapping) | unchanged | Both stations scan only this channel (`scan_freq=5520`, below). Changing it on AP1 means changing `scan_freq` on both stations at the same time. |
| `network.repeater_bridge.retry` | `20` (set 2026-11-08; unset = 5) | relayd's `-p`: once a host entry expires, relayd ARP-pings it once a second this many times before deleting its host route. HaLow stalls of about 5 s, roughly once a minute, outlasted 5 tries and cut LAN traffic to a lease. |

**Station settings, both stations (2026-11-08):** `/etc/modprobe.d/mac80211-halow.conf`, from `mac80211-halow.conf`,
sets `mac80211`'s `max_nullfunc_tries=10` and `probe_wait_ms=5000` (defaults 2 and 500). The values are also written
live to `/sys/module/mac80211/parameters/`, since the module is never reloaded.
- **Why:** the morse driver reports beacon loss after about 3 s of silence. `mac80211` then waits for the null
  frame's acknowledgement, and with the defaults it disconnected during the ~5 s stalls. Re-associating took about
  14 s, and getting a new lease up to minutes.
- **Trade-off:** a station now keeps its association through such a stall. A truly lost AP is declared lost after
  about 8 s instead of 3 s. With a single AP there is nothing else to roam to, so reconnecting is no slower.

**Lease restart, both stations (2026-11-08):** `halow-lan-routes.service` runs `halow-dhcp-kick.sh` (from
`scripts/halow_dhcp_kick.sh`) first, every 5 s. A station that is associated but has had no DHCP lease for two runs
gets `networkctl reconfigure`, so its lease comes back in about 12 s instead of the minutes the DHCP client's backoff
took after some re-associations.

**Scan pinned to AP1's channel, both stations (2026-11-08):** the network block in each station's
`wpa_supplicant` config (`/etc/wpa_supplicant/wpa_supplicant-halow0.conf` on the Pi 5,
`wpa_supplicant-wlan0.conf` on the Alta) has `scan_freq=5520`. The originals are kept as `.bak-20261108-scanfreq`.
- **Why:** a HaLow scan of all 48 channels takes 9.3 s; one channel takes 0.4 s. After a failed attempt,
  `wpa_supplicant` rescans before trying again. With a fresh scan, rejoining now takes 0.17–0.42 s
  (8 of 8 runs; unpinned it took 2.5–2.7 s, and 10.3 s after the failed attempt at 17:53Z).
- **Coupling:** if AP1's channel ever changes, change `scan_freq` on both stations at the same time, or they will
  never find AP1. `halow-dhcp-kick.sh` logs "not associated for … s: does scan_freq still match AP1's channel?"
  after 2 min without association.
- **Watch out:** on the Pi 5, wificommand rewrites this file when Apply is used, which drops the pin.
- **Not tunable:** `wpa_supplicant`'s wait between failed attempts is hard-coded (100 ms, 0.5 s, 1 s, 5 s, then
  10 s, by failure count).

**Check a station** after a cold power cycle, a reflash or wificommand's Apply: `sudo halow-station-check.sh`
(from `scripts/halow_station_check.sh`) prints one PASS/FAIL line per setting above and exits 1 if any fails. Set
`HALOW_SCAN_FREQ` if AP1's channel has moved. AP1's part: `ps w | grep 'relayd.*-p 20'`.

**Channel trial, on site only.** A move off AP1's channel may avoid the 900 MHz interference behind the
stalls (`RESULTS-track-a.md`, 2026-11-08). Do it only with someone at AP1: if its radio wedges, a cold power
cycle is the only fix.
1. On both stations, scan the old and the new channel: `scan_freq=5520 <new>`, then
   `wpa_cli -i <if> reconfigure`. Each scan then takes about 0.8 s.
2. Change the channel in AP1's `/etc/config/wireless` and reload its radio. Confirm both stations rejoin:
   `iw dev <if> link` shows the new frequency.
3. Re-apply the TX power cap last. A channel change resets it ("The cap must be re-applied after every boot AND
   every channel change", `RESULTS-track-a.md`); `/etc/init.d/halow-txcap` does it.
4. Capture stalls (LAN → both leases, and a station → AP1 over HaLow) for at least an hour. Alternate old and
   new channel in the same hours: the stall rate changes through the day.
5. Keep the better channel, and set `scan_freq` to it alone on both stations.

**Still open:** the radio wedge (bench power cycle only). The A4 distance sweep
(300-400 m) is still unmeasured — every figure above is bench distance.

**Two real outages observed live (2026-10-29, later session).** The link
dropped twice while this session ran, and the measurement is instructive:
the station's **authentication** to the AP times out and then the
supplicant **stops retrying for minutes** — 54 s in the first outage, 5 min
40 s in the second. The root `halow-link` ladder restarted
`wpa_supplicant@wlan0` seven times in the second outage and **did not
shorten it**; the link came back only when the path recovered. So the
supplicant restart is **not sufficient** for this failure mode, and the
beacon errors did not recur during either outage (the AP's count is still
11) — the link decoupled from the beacon path is confirmed against live
outages now, not just historical logs. Full evidence in
`RESULTS-track-a.md`.

**A sampler is now running on the Alta** to catch the next one:
`/usr/local/sbin/halow-radio-sampler.sh` writes the Morse SPI IRQ rate,
the interface counters and the association state to
`/var/log/halow-radio-sampler.log` once a second. It is read-only. The
one measurement still missing is whether the interrupt storm changes at the
moment the link drops — the sampler's `irq_delta` column answers it, and
it costs nothing but time.

**The `morse-hw.c` module was built and installed on the Alta and the cold
power cycle has been done.** Every acceptance check passed: `srcversion`
`66430051…` (the patched module booted), the Seeed BCF loaded
(`crc32 0x941b2a82`), the radio associated 3 s after boot, and **zero**
health-check failures, **zero** CRC failures and **zero** `WARNING: CPU`
splats.

**Throughput was below the recorded benchmark and the cause is not
yet isolated.** The measured upload crossed HaLow (client radio TX
7,713,619 B; AP `wlh0` RX 7,600,771 B): 3.00 Mbit/s sender versus the
recorded 5.31 Mbit/s receiver benchmark. The earlier comparison used AP
transmit rate-control counters for client upload and did not establish
matching time windows; it cannot prove PHY health or SPI contention.
The same BCF file was loaded, but runtime settings may differ. The 24 and
27 dBm measurements were not controlled against time-varying conditions.

**The card is a Seeed Studio WM6108.** The Heltec BCF name survives only in
backup files; the live `morse.conf` carries `bcf=bcf_fgh100mhaamd.bin`,
byte-identical to AP1's — the Seeed BCF that measured 5.29 Mbit/s rather
than the Heltec file's 2.93. The BCF is loaded at runtime from
`/lib/firmware/morse/`, so rebuilding the module cannot change it.

**Cleanup item.** `/etc/modprobe.d/` holds three inert copies of the BCF
config that modprobe never reads (it only reads `*.conf`, and none of these
ends in `.conf`): `morse.conf.before-fgh100mh`,
`morse.conf.pre-seeed-bcf` (both with the **Heltec** `bcf_HC01P-V2.bin`)
and `morse.conf.parity` (the Seeed BCF plus four extra params the active
config lacks: `enable_ext_xtal_init`, `enable_mcast_rate_control`,
`enable_mcast_whitelist`, `enable_rts_8mhz`). They are harmless today,
but they are exactly the kind of file that becomes the active BCF after
someone renames it. Worth removing or moving out of `modprobe.d` so the
Seeed configuration is unambiguous.

**The storm survived the cold cycle as predicted (~17,400/s idle), and its
root cause is now found: the driver watches the wrong interrupt polarity
on this board (the signal is active-HIGH: idle `lo`, pulses `hi`).**

⛔ **THE POLARITY FIX WAS APPLIED AND IT FAILS — REVERTED 2026-10-30.**
The `IRQF_TRIGGER_LOW` → `IRQF_TRIGGER_HIGH` change (`srcversion
BF032BD6…`, installed 00:44 on 2026-10-30) **made the radio deaf**. It
suppressed the storm by the opposite mechanism to the one intended: the
line pulses high for only ~50 µs, so a *level* trigger never latches, the
handler is never entered, and no command ever completes. Measured on every
boot that ran it: `Morse SPI IRQ` count **0** for 82 minutes,
`morse_cmd_get_version` timeout → health-check failure → coredump →
firmware reload, forever, with **0 associations** (654 / 400 / 328
`ops_start: failed` on boots −2 / −1 / 0). Boots that ran the previous
build were clean (**0** failures, **10** associations). This is exactly
what the repo's own acceptance criterion forbids — *"the `Morse SPI IRQ`
counter must still advance … **not zero** — zero would mean the polarity
is wrong the other way and the radio is deaf"*.

**Reverted to the previous `spi.c` (`IRQF_TRIGGER_FALLING` / `LOW`,
`srcversion 66430051…`) and the link works again**: associated 3 s after
boot, **0** coredump / **0** `crc_verify failed` / **0** `ops_start`
failures, 0 % ICMP loss, 3.11 Mbit/s up / 1.77 Mbit/s down at 4 MHz /
24 dBm. The idle-low / pulse-high *observation* stands; the level-trigger
*implementation* does not. The guard's own positive result remains **zero
coredump attempts and zero `WARNING: CPU` splats across repeated sustained
uploads** — it covers the wedge's read-failure path. Full per-boot evidence
and the exact revert/build commands: `RESULTS-track-a.md`, "REGRESSION
FOUND AND REVERTED".

**Root cause found (2026-10-29, later session).** The wedge's framing above
was wrong in two ways, and there is now a concrete upstream fix — see
`RESULTS-track-a.md`, "THE RADIO WEDGE — root cause":

- The first failure is a **CRC mismatch on a bulk payload read**, not an SPI
  timeout; the timeout 17 s later is a consequence.
- There is **no kernel core dump** — the kernel never panicked
  (`Oops|BUG:|kernel panic` count is 0). What occurs is a *Morse chip*
  coredump attempt plus 8 mac80211 `WARNING: CPU` splats. The card is
  wedged; Linux is not.
- Leading cause: a **level-triggered spurious-IRQ loop** caused by the
  **wrong polarity** (see the root-cause bullet below). The driver
  registers SPI_INT as `IRQF_TRIGGER_LOW`, and on this board the line's
  **idle level is low** (sampled six times over 3 s: always `lo`; under
  traffic it pulses high), so the interrupt re-fires forever. Measured: **25,758–25,787/s on the Alta vs
  28–30/s on the AP** (~900×), **398 million interrupts all on CPU 0**,
  consuming **57 % of that core** (24 % system + 32 % irq, measured on
  `cpu0` over 5 s). Each iteration takes the SPI bus mutex the payload
  path needs.
- **Fix: `morse-hw.c`** — upstream 2.2.2's single `INT1_STS` guard.
  **Built and installed on the Alta on 2026-10-29** (srcversion
  `44F8DA60…` → `66430051…`), dormant until the next cold power cycle.
  It hardens the **wedge's** read-failure path: when a bulk read's CRC
  fails, `status1` is left stale and 2.0.1 services garbage. It does
  **not** stop the storm.
- ✅ **STORM ROOT CAUSE FOUND (2026-10-30): wrong interrupt polarity.**
  The driver requests `IRQF_TRIGGER_LOW`, but on this board SPI_INT is
  **active-high**: it idles `lo` and pulses `hi` while an interrupt is
  pending. Measured: `gpio-567` reads `lo` at idle, and 34 of 56,616
  samples were `hi` under ping traffic; `INT1_STS` = `INT2_STS` =
  `INT2_EN` = 0 at idle (read through `/dev/morse_io`, ioctl `0x6b01`).
  A low-level trigger is therefore satisfied by the idle level, so the IRQ
  re-fires forever (~17,400/s, ~57 % of CPU 0). The line is not "stuck
  low" by the card — the driver is watching the wrong level.
  **Fix staged, applied, and REVERTED — it does not work.** `morse-spi.c`
  requested `IRQF_TRIGGER_HIGH` (`IRQF_TRIGGER_RISING` in edge mode) and
  was built and installed as srcversion `BF032BD6…`; it took effect at the
  next cold power cycle (2026-10-30, 00:44 install). **Result: the radio is
  deaf.** The GPIO line pulses high for ~50 µs, so a level trigger never
  latches and the handler is never entered: `Morse SPI IRQ` count **0** for
  82 minutes, every command timing out, **0 associations**. Reverted to
  `IRQF_TRIGGER_FALLING` / `LOW` (`srcversion 66430051…`) and the link
  works again. Per-boot evidence: `RESULTS-track-a.md`, "REGRESSION FOUND
  AND REVERTED". The storm is **not** the throughput limiter: moving the
  IRQ to CPU2 changed throughput by noise only (see `RESULTS-track-a.md`,
  "PRE-COLD-BOOT BASELINE").
- ⛔ **Do NOT use `spi_use_edge_irq=1` on the old driver.** It selects
  `IRQF_TRIGGER_FALLING`, and the edge here is **rising** — that is why it
  delivered zero interrupts when tried. The staged code maps that parameter
  to `IRQF_TRIGGER_RISING`; level mode (`HIGH`) is the default.
- **Do not replace the driver tree**: its `spi.c` is a deliberate fork
  carrying the chip-BUSY backport *and* a deliberate deviation that does
  not fail an acknowledged write on a busy timeout — upstream's version
  "would discard an acknowledged write and could fail CMD63 init".
  Upgrading the tree would delete that. See "The recommended fix, in
  order" in `RESULTS-track-a.md`.
- **The GPIOA_9 (BUSY) pull-up this repo proposed is NOT the cause.** The
  driver never reads that pin on this board (no `power-gpios`, `enable_ps=0`;
  the busy-wait polls MISO, not a GPIO). The pull-up is still worth applying
  as hygiene — BUSY sits on a 60 kΩ pull-down while the card drives it
  open-drain — but it cannot fix the wedge.

**Resolved since (2026-10-29, later session):** the intermittent
`morse_beacon_generate: ieee80211_beacon_get failed` bursts are **benign log
noise during `wlh0` teardown**, not a beacon-generation failure — the radio
beacons continuously through every burst and serves traffic at 0% loss. The
driver on both boards (`mm6108-2.0.1`) predates upstream `mm6108-2.1.1`,
which reclassifies exactly this condition as expected and logs it at debug
level. **Fix: upgrade the Morse driver** — no code change needed. Full
evidence in `RESULTS-track-a.md`.

*(This is the one place a driver upgrade is the right advice — the beacon
path lives in `beacon.c`, which the fork does not touch. But an upgrade is
**not** a freebie here: `install.sh` unconditionally copies this repo's
`morse-spi.c` — a fork of upstream **2.0.1's** `spi.c` — over whatever
`spi.c` the tree has. Upgrading the tree to 2.2.2 and then running
`install.sh` would therefore overwrite 2.2.2's `spi.c` with a 2.0.1-based
fork: an untested combination that may not even compile against 2.2.2's
struct/API changes. A tree upgrade means **re-porting the fork onto
2.2.2's `spi.c`** and re-pinning `EXPECT_SHA` — the same one-change-per-
cycle project as the wedge fix, not a shortcut. Apply the `morse-hw.c`
guard to the existing tree first; the upgrade is its own measured cycle.)*

**Canonical upstream URL:** `https://github.com/MorseMicro/morse_driver`.
The URL used previously, `https://github.com/morsemicro/morse-driver`, 404s.

### Per-board: applying the guard

The two boards need the guard applied to **different modules built from
different trees**. Do them one at a time, each with its own cold power
cycle and its own measurement — the repo's rule is one change per cycle.

**Alta (`192.168.1.132`) — SPI, `morse.ko`.** The board builds its own
module from a vendor tree at
`/home/ubuntu/halow/morse-0.20260728-mm6108`, whose `hw.c` is byte-identical
to upstream 2.0.1. `install.sh` now copies `morse-hw.c` over that tree's
`hw.c` before the build:

```sh
# 1. copy this repo's files onto the board's repo directory:
#      morse-hw.c  (the guard)
#      morse-spi.c (unchanged, but re-copy so the hashes below match)
#      morse-debug.conf, spi-meson-spicc-fast.c
#    into /home/ubuntu/halow/alta-pi/
# 2. verify the pins and build:
sudo sh ~/halow-busy-poll-apply.sh build
# 3. THE BOARD MUST THEN BE COLD POWER-CYCLED. Never reload the module
#    live - it wedges the card.
```

The script refuses to build unless `morse-hw.c` matches `EXPECT_HW`
(`043c5dab…`) and contains the guard, and after the build it re-checks that
the tree's `hw.c` really carries it. `install.sh` backs up the tree's
original `hw.c` as `hw.c.bak-<timestamp>`.

**AP1 (`192.168.1.235`) — SDIO, `mm6108_sdio.ko`.** The AP is a different
system (OpenWrt, musl, kernel `6.6.138`) and its module comes from a
vendor blob, not from this repo's tree. It carries the same unfixed
`hw.c` (`strings mm6108_sdio.ko` shows `morse_hw_irq_handle` and
`morse_health_check_work`), so the same guard applies — but it has to be
patched in the AP's own build:

1. Obtain the AP's Morse source (the `mm6108-2.2.2` tree, or the vendor's
   OpenWrt SDK) — **not** the SPI tree in this repo, which is for the Alta.
2. Apply the same `morse_hw_irq_handle()` hunk from `morse-hw.c` to that
   tree's `hw.c`. The hunk is transport-independent; only the build differs.
3. Rebuild `mm6108_sdio.ko` for kernel `6.6.138` and install it, then
   **cold power-cycle the AP**.

The AP's TX-power cap is unaffected by this change and must still be
re-applied after the power cycle (the hotplug rule
`/etc/hotplug.d/ieee80211/25-halow-txcap` does that automatically).

**Check the chip-BUSY wait for a conflict before upgrading the tree.** This
repo's `morse-spi.c` backports upstream 2.1.1's chip-BUSY wait *and*
deviates from upstream on purpose: on a busy timeout it logs and continues
rather than failing the write, because upstream's error path "would discard
an acknowledged write and could fail CMD63 init - and on this board the
radio is the only management path" (`morse-spi.c:981-987`). Upstream 2.2.2
*does* fail the write. Live counters show the backport's wait has never hit
its ceiling (`spi_chip_busy_timeouts=0`), so the deviation has not been
exercised much — but any tree upgrade must **re-port the fork's
deviations onto 2.2.2's `spi.c` and re-pin `EXPECT_SHA`**, because
`install.sh` copies this repo's 2.0.1-based `spi.c` over whatever the tree
has. An upgrade followed by `install.sh` would otherwise leave a 2.0.1-based
fork sitting on a 2.2.2 tree — an untested combination that may not even
compile.

**New since (2026-10-29, later session):** the application layer the
"Always retry until connected" table in `RESULTS-track-a.md` listed as
**does not exist** now does — `backend/src/services/halow_link_service.py`,
with `GET /api/v2/halow/link` and `POST /api/v2/halow/link/check`. It is the
only layer that can tell "associated but the traffic is not crossing the
radio" apart from "link is fine", which is the failure this whole
investigation exists to catch.

**It observes and reports; it does not actuate.** The backend runs under
`systemd/lawnberry-backend.service` as `User=pi` with
`NoNewPrivileges=true`, and there is no polkit rule anywhere in the repo —
so `ip addr add` fails with `RTNETLINK answers: Operation not permitted`
and `systemctl restart wpa_supplicant@…` fails with `Interactive
authentication required` (both verified). The recovery belongs to the
privileged `halow-link.service` ladder, which already re-applies the
address and restarts a stuck supplicant; two writers on the same mechanism
fight each other. The API reports which mode is active (`recovery_mode`:
`"observe"` or `"actuate"`) and whether a recovery attempt was even
permitted (`recovery_permitted`), so an inert ladder can never be mistaken
for a link that will not heal.

**The unit does get `CAP_NET_RAW`** — the ICMP probe needs a raw socket,
and `NoNewPrivileges=true` suppresses the file capabilities on
`/usr/bin/ping`, so without the ambient capability the probe would fail
with `socket: Operation not permitted` and report the link DOWN
permanently. `CAP_NET_RAW` is the narrowest grant that works and is safe
(a raw socket cannot reconfigure the radio). `CAP_NET_ADMIN` is
deliberately **not** granted.

---

**Update, 2026-10-28:** The upload bottleneck remains unresolved. The AP reports
914 MHz and a 4 MHz operating bandwidth; `iw` displays a compatibility-layer
80 MHz channel rather than the actual S1G bandwidth. Block-ack sessions are
active in both directions, contrary to the earlier conclusion below.

At idle, the Alta's Morse GPIO interrupt rose by 80,213 in 4.83 s (about
16,600/s), while the AP's rose by 152 in 4.19 s (about 36/s). The Alta's IRQ
pin sampled low despite its configured 60 kΩ pull-up; the AP's sampled high.
An isolated 0.1 s function trace recorded 1,717 Alta IRQ handler calls but only
four `morse_pageset_irq_handler` calls. The cause of the low line and the
interrupt storm's effect on throughput still require confirmation.

The Alta's separate 2.4 GHz USB Wi-Fi adapter was absent from `lsusb`; HaLow
was its only working management path. No AP configuration was changed.


**Current status: the 4 MHz link passes extended bidirectional tests.**
On boot `961e8adf-abfb-427a-a1ef-3d34474116d2`, the corrected controller was
installed and bound, the baseline Morse module loaded, and native CS was used.
SSH connected both over 2.4 GHz management and over HaLow via the AP; Ethernet
was down. The Morse rate table reported a 4 MHz channel.

The previously failing 886-, 887- and 1024-byte ICMP payloads each passed 3/3.
Isolated latency was 0% loss in both directions at 64 and 887 bytes. A 64 KiB
TCP payload passed SHA-256 in both directions. Scoped IPv6 link-local addresses
ensured the benchmarks used HaLow.

With 256 KiB socket buffers, 30-second TCP tests measured 5.67 Mbit/s
AP → Alta and 2.65 Mbit/s Alta → AP. UDP stepping located the practical limits
near 6 Mbit/s downlink (2/10,897 datagrams lost, 0.018%) and 3 Mbit/s uplink
(8/5,621 lost, 0.14%). Uplink at 4 Mbit/s lost 1.1%, and downlink at 10 Mbit/s
lost 1.7%. The 15 Mbit/s MCS7 PHY ceiling is for the 4 MHz channel; observed TCP
throughput includes MAC, aggregation, SPI and test-stack overhead.

| Direction | Duration | Receiver throughput | Receiver transfer |
|---|---:|---:|---:|
| AP → Alta TCP, 256 KiB window | 30 s | 5.67 Mbit/s | 20.8 MB |
| Alta → AP TCP, 256 KiB window | 30 s | 2.65 Mbit/s | 9.75 MB |
| AP → Alta UDP, 8 Mbit/s offered | 20 s | 5.96 Mbit/s | 2/10,696 lost |
| Alta → AP UDP, 3 Mbit/s offered | 20 s | 3.14 Mbit/s | 8/5,621 lost |
| AP → Alta TCP soak | 600 s | 5.49 Mbit/s | 393 MB |
| Alta → AP TCP soak | 600 s | 2.67 Mbit/s | 191 MB |

Signal varied between -8 and -23 dBm. Both 10-minute soaks completed without
disassociation. Over both soaks and the preceding tests, the shared SPI read
counters stayed `lost=0`, `recovered=0`. The journal recorded one isolated
`morse_spi_reg32_write failed` at monotonic 1115 s; throughput and association
continued, and no terminal read failure followed. The page counters ended with
`Page write fail: 1` and no invalid checksum or RX invalid byte count.

The upload soak declined from 2.99 to 2.41 Mbit/s before partially recovering.
The AP station counters included 1,873 failed transmissions and 112,003 retries
across the whole session, and the AP measured -22 dBm during the upload soak.
These tests cover one client and one AP at close range, without an RF
interference sweep; they do not establish behavior over distance or with
competing traffic.

**Uplink observations (2026-10-27).** Earlier rate observations were affected
by `bgscan`/`autoscan`. The later 18,012/18,629 successes are cumulative
rate-table totals for the **MCS2** row (index 17), not proof that MCS7 held
throughout a particular test — see "Reading the rate table" below. The
asymmetric throughput is measured, but neither radio behavior nor the
host-to-chip path had been established as the sole cause at that point.

The earlier power sweep in this section was **invalid and is retracted**. Each
`iw ... set txpower` call was followed by the driver logging `morse_mac_set_txpower`
back to 2800 mBm, so those rows were all measurements at one power. The apparent
"18 dBm optimum" was time-varying rate-controller state, not power.

A second sweep attempt on the fresh `7d5ab2bc` boot was also **not usable as a
power table**. Per-step checks showed the driver log line is a transition
record: when a request does not change the value, `morse_mac_set_txpower()`
returns early and the last line is stale. A row can therefore read `applied=0`
for a 12 dBm request, or `1600` for a 28 dBm request. Any table built by
string-matching the last log line is unreliable and must not be quoted. AP-side
`signal` also moved non-monotonically with requested power (-5 dBm at 0, -15 dBm
at 16), so it is **not** valid evidence of transmit power either and is dropped.

The retracted sweep's only defensible observation remains the fixed-MCS A/B:
with the rate pinned at 4 MHz MCS7, upload stayed in the low single-digit
Mbit/s range from 0 to 28 dBm. Power was confirmed by an exact
`-> <requested> mBm` transition only at 0 dBm and 6 dBm (1.09 and 3.12 Mbit/s);
the 12/18/24/28 dBm steps logged no matching transition, so their applied power
is **unverified**, not held at the requested value. High-MCS uplink failure
therefore does not track the power values that were confirmed.
**No power setting is recommended.**

**How the driver handles power.** The driver's own
`morse_mac_set_txpower: A -> B mBm` line is the **only** authoritative
record of the applied value; `iw` readback can lag or disagree. On 2026-10-28
per-interface requests (`iw dev wlan0 set txpower limit 2800`, then `auto`,
then `fixed 2800`) all returned zero and left `iw dev wlan0 info` showing
12 dBm with **no** driver transition line, while the applied value only
returned to 2800 mBm when a previously armed `systemd` timer fired
(`1200 -> 2800 mBm` at monotonic 1685.71 s). The PHY-level commands
(`iw phy phy1 set txpower fixed|auto`) did change the radio-wide
`/sys/kernel/debug/ieee80211/phy1/user_power` and `power` values immediately.
For a measurable power arm, use the PHY-level command, confirm the value in
`user_power`, and confirm the applied value from the driver's transition line.
Note also that `phy1/power` is a mac80211 wiphy value that does **not** track
the driver's applied mBm, and `phy1/user_power = -2147483648` is the "no user
override" sentinel rather than a power value.

Channel scans transiently re-apply the channel's regulatory maximum through
`morse_mac_set_txpower()`, then the requested value is restored: a forced scan
logged `0 -> 1600`, `1600 -> 2800`, then `2800 -> 900`, ending back at 900 mBm.
So a scan causes a spike, not a permanent reset, and a power setting can survive
one. What is not established is whether rapid `bgscan`/`autoscan` cycling leaves
a long enough low-power window to distort short throughput samples; that is why
short power-sweep rows were unreliable. Disable `bgscan`/`autoscan` before any
future power measurement.

A boot-time `tx_max_power_mbm` cap survives the channel re-apply, because
`morse_mac_set_max_txpower()` reads it once and later sets clamp with `min()`;
a runtime change to that parameter does **not** take effect, which is a driver
bug. A 3 dBm cap was staged and reverted unvalidated: link margin at distance is
unknown at 3 dBm.

The debugfs `fixed_rate` write **survives station reassociation**; a
reassociation did not clear it. Clearing it required a `wlan0` down/up, after
which the rate table showed automatic selection (`A` marker) and a normal
success history. Do not trust `enable_fixed_rate` alone, and do not assume a
reconnect cleared the latch.

**Reading the rate table.** The abridged columns after `Average` are
`Retry, Success, Attempt` for the **last interval**, then `Success, Attempt`
for the **totals**, then the MPDU columns. In one latched-MCS7 row the
interval columns read `0 0` because that interval was idle, while the totals
were 30,533 of 35,437 attempts. A `0` in the interval columns therefore does
not mean the rate was failing; conversely, a healthy total success rate does
not prove the latch is gone.

**The selection letters are roles, not a pin indicator.** The `mmrc_table`
source prints one letter per role (`mmrc_debugfs.c`): `A` = `best_tp`, `B` =
`second_tp`, `C` = `baseline`, `P` = `best_prob`, `L` = `lookaround`. The
carried rate is the `A` row; a row carrying `A` is the current
best-throughput candidate, **not** a pinned rate. The earlier statement that
"the `ABC` selection marker is the reliable indicator that a rate is pinned" is
**wrong** and is retracted. What the letters do mean for reading the table is
that a row's *totals* can look excellent while the controller is carrying a
different row: on the 2026-10-28 boot the carried row was `A` (best_tp) =
index 23, MCS3, at 83–84 %, with index 17 (MCS2, 96 %) marked `B` and index
29 (MCS4, 42 %) marked `L`. `C` is a fallback baseline, not the carried rate.
Whether any marker distinguishes a pinned rate is **untested**.

**Cite the row index when comparing rate tables.** The driver's `mmrc_table`
labels the S1G levels `MCS0`..`MCS7` and its row index is `6·MCS + 5`, so
index 5 is MCS0, 17 is MCS2, 23 is MCS3, 29 is MCS4 and 47 is MCS7. The
"97 % success" figure this README has repeatedly attributed to MCS7 belongs to
the **MCS2** row (index 17) — the label MCS7 itself is correct for index 47.
State the index so the attribution cannot drift.

The BCF hypothesis is **untested, not refuted**. The only run that could
speak to it (the 0 dBm 5.71 Mbit/s result) kept the unchanged Heltec
`bcf=bcf_HC01P-V2.bin`, so it never exercised the alternative. The staged
`bcf_fgh100mhaamd.bin` change was reverted; `/etc/modprobe.d/morse.conf` is
back to `bcf=bcf_HC01P-V2.bin`, and both files remain for reference. A BCF
swap to the AP's `bcf_fgh100mhaamd.bin` — a different calibration file for the
same chip family — is a remaining candidate for the uplink asymmetry and has
never been measured.

**2.4 GHz adapter.** A cold power cycle previously restored the mt7601u adapter,
but on 2026-10-28 it was again absent from `lsusb`. The underlying USB
disconnect is unresolved; the HaLow connection is the only current management
path.

**Reference record — different radio, not a target for this board.**
`docs/autonomy-toolchain-matrix.md` measures **Pi 5 `halow0` → AP** at the shed,
4 MHz, channel 40, `iperf3` TCP 30 s: **4.84 Mbit/s Pi→AP** and **5.17 Mbit/s
AP→Pi**, with the AP receiving the Pi at **-56 dBm**. That is a Pi 5 with its own
module, not the Alta. This Alta bench runs channel 24 and has never measured
4.84 Mbit/s. Do not use the Pi 5 figure as the Alta's expected performance.

**Measured Alta throughput.** Earlier tests recorded Alta→AP TCP at 2.65 Mbit/s
for 30 s and 2.67 Mbit/s for 600 s, with a UDP practical limit near 3 Mbit/s.
These are observations under particular conditions, not a proven hardware
ceiling or a substitute for the desired uplink performance.

**Scope: the Alta.** This work targets the Libre Alta station. The AP is
infrastructure for the test and its configuration is **not** modified here. Its
observed state on this bench (`tx_max_power_mbm=0`, `wlh0` 27 dBm, uncapped) is
recorded as an AP-owned observation only; a cap there is the AP maintainer's
call and needs a physical power cycle.

**Uplink measurements (2026-10-27, boot `7d5ab2bc`).** With 20 Mbit/s offered
UDP traffic, the reported result was 3.12–3.18 Mbit/s. The recorded 97% MCS7
success is a cumulative total, not a per-test rate distribution. The previous
12/18/24/28 dBm sweep did not verify the effective setting continuously and
does not exclude either RF or rate-control effects.

In a later 20 s TCP comparison, the AP received 2.77 Mbit/s at the Alta's
automatic 28 dBm setting and 2.75 Mbit/s with a temporary PHY-level 12 dBm
setting. AP-wide FCS failures increased by 600 of 6,049 received frames in the
first observation window and 24 of 5,329 in the second. The windows include
other traffic; one comparison does not prove an RF cause or predict range.
The PHY-level test held both `user_power` and `power` at 12 before and after;
automatic power was restored and its rollback timer stopped.

The following older payload-size experiment divides the `Data Tx` counter
delta by elapsed wall time. The reciprocal is not a measured page latency, and
the offered and received loads differ, particularly in the high-loss 200 B arm:

| Frame size | Offered | `Data Tx` pages/s | µs/page | Driver-side rate | Loss |
|---:|---:|---:|---:|---:|---:|
| 200 B | 2 Mbit/s | 780 | 1,282 | 1.25 Mbit/s | 33% |
| 800 B | 4 Mbit/s | 385 | 2,598 | 2.46 Mbit/s | 0.83% |
| 1400 B | 5 Mbit/s | 280 | 3,568 | 3.14 Mbit/s | 0.49% |

The fitted `959 us + 1.905 us/byte` describes these three reciprocal-rate
points only. It does not establish individual page latency, a fixed per-page
cost, an asymptotic throughput limit, or the proportion spent on the bus.
The underlying tests used different payloads and offered loads, with substantial
loss in the 200 B arm.

**Bus timing measured without a rebuild.** The `spi_transfer_start`/`stop`
tracepoints carry a `len=` field, so duration can be bucketed by transfer size.
Pairing in strict event order (the bus is mutex-serialised) over a **21.09 s**
capture during a saturated upload gave 24,632 valid pairs (only 4 nested-start
violations), summing to **6.27 s**. A naive same-size pairing produced impossible
durations (522 B at 6,044 us, 185 B at 200,695 us) totalling more than the window;
those are cross-pairing artifacts and are discarded. The valid set is
self-consistent: 6.27 s of transfer time inside a 21.09 s window.

| Quantity | Earlier estimate | Share of window |
|---|---:|---:|
| Paired transfer time | 6.27 s | 29.7% |
| Ideal clocking time for captured bytes | 3.81 s | 18.1% |
| Time outside paired transfers | 14.82 s | 70.3% |

Per-transfer medians, valid pairs only:

| len | n | median | ideal @16 MHz | ratio | non-clocking overhead |
|---:|---:|---:|---:|---:|---:|
| 23 B | 10,005 | 30 us | 12 us | 2.61x | 19 us |
| 26 B | 4,398 | 49 us | 13 us | 3.77x | 36 us |
| 522 B | 4,078 | 400 us | 261 us | 1.53x | 139 us |
| 1205 B | 4,080 | 893 us | 602 us | 1.48x | 290 us |

These are estimates from the captured pairs, not proof of complete trace
coverage or bus idleness. The transfer samples and payload-rate experiments
were not matched per page, so subtracting them cannot establish an off-bus
page wait or rule out SPI, host scheduling, or radio effects.

**Inter-transfer gap histogram** (31,317 starts, 26.71 s window, gaps sum exactly
to the window):

| Gap | Count | Share |
|---|---:|---:|
| < 50 us | 8,630 | 27.6% |
| 50-200 us | 9,742 | 31.1% |
| 200 us-1 ms | 9,115 | 29.1% |
| 1-5 ms | 3,543 | 11.3% |
| > 5 ms | 286 | 0.9% |

The earlier gap histogram reported median 75 us, p90 2,193 us and p99
4,859 us. The gap distribution was not correlated to individual pages.

**Why `pagesets` and `skbq_mon` are unavailable on the Alta.** The AP's driver
(2.0.1, Raspberry Pi Zero 2 W) exposes `pagesets`, `skbq_mon` and `mcs_stats`;
the Alta exposes none of them. That is not a debugfs mask and not a runtime
setting. In `debug.c` those files are created inside `#ifdef CONFIG_MORSE_DEBUGFS`,
`Kconfig` declares `config MORSE_DEBUGFS` with `default n`, the Makefile adds the
define via `ccflags-$(CONFIG_MORSE_DEBUGFS)`, and the installed `morse.ko` exports
**zero** `read_file_pagesets` symbols. `pagesets` is additionally gated on
`morse->chip_if->active_chip_if == MORSE_CHIP_IF_PAGESET`, which is set in
`pageset_init()` — so it would be reachable here, but the compile flag is off.

Consequence: the direct read of `kfifo_len(&pageset->cached_pages)` (page supply)
is **not obtainable without rebuilding** `morse.ko` with
`CONFIG_MORSE_DEBUGFS=y`. Note also that the AP's `pagesets` describe the AP's own
TX pools, not the Alta's uplink page supply, so they are not a substitute.

What *is* available on the Alta without a rebuild, and has already been used:
`page_stats`, `mmrc_abridged_table`, `mmrc_table`, `sta_tx_count_table`, the
`spi_transfer_start`/`stop` tracepoints (these carry `len=` and are what produced
the transfer-duration and gap histograms below), and the system-wide `workqueue`
tracepoints (not module-gated).

The `MCS2 at 97% success` figure above came from `mmrc_abridged_table`, which is
present, so it is unaffected by this gate.

**Aggregation and interrupt evidence (2026-10-28).** The earlier claim that
there was no TX block-ack session was wrong: absent journal messages did not
establish session state. Both the Alta's and the AP's `agg_status` show active
RX and TX block-ack sessions on TID 0. The Alta's TID 0 `aqm` state reports
`AMPDU NO-AMSDU`; that does not quantify aggregate size.

**The Alta's level-triggered IRQ is abnormally active at idle, and the chip
reports no pending interrupt.** In a 0.1 s isolated function trace,
`morse_spi_irq_handler` and `morse_hw_irq_handle` were called 1,717 times, with
1,726 `morse_spi_reg32_read` calls but only four `morse_pageset_irq_handler`
calls. Over 4.83 s of idle the Morse GPIO IRQ rose by 80,213 (about 16,600/s)
while the AP's rose by 152 in 4.19 s (about 36/s) with the same interrupt-enable
configuration (see the retraction below).

Reading the chip's interrupt registers through the read-only `/dev/morse_io`
interface settles the cause:

| Register | Value |
|---|---|
| `INT1_STS` (0x100a6050) | 0x00000000 |
| `INT1_EN` (0x100a605c) | 0x28008005 |
| `INT2_STS` (0x100a6060) | 0x00000000 |
| `INT2_EN` (0x100a606c) | 0x00000000 |

The chip has **no pending interrupt source in either bank**, so the level-held
GPIO line is not asserting a status bit the driver could clear. `INT1_EN` shows
bits 0, 2, 23, 27 and 29 enabled; `INT2_EN` is entirely zero, which rules out
the INT2-only-source hypothesis.

`morse_hw_irq_handle` (`hw.c:152,170`) reads `INT1_STS` and ignores the read's
return value, then clears only `INT1_CLR` with the status it read. With
`status1 == 0` it takes `goto exit` and clears nothing, so the still-low line
re-fires immediately: a self-sustaining loop of one memory-access handshake
plus one register read per iteration, which is exactly the observed 16–31 B
SPI traffic. `INT2_STS` is never read anywhere in the driver, though with
`INT2_EN == 0` it cannot currently be a source.

The mechanism is therefore a difference in how the IRQ line behaves on this
board, not a missing clear. The DT declares `spi-irq-gpios = <&gpio 55 0>`
(`halow-hc01p.dts:40`), and the only thing holding the line high is the 60 kΩ
internal pull-up (`pin 55 (GPIOA_6): input bias pull up`). The BCM2835 AP has
a different GPIO block and pull-up and shows no storm with the same
interrupt-enable configuration (see the retraction below).
The exact electrical cause is **not established**.

**The storm's contribution to throughput is unquantified.** No boot on this
board was ever verified storm-free, so there is no storm-free baseline to
compare against; the earlier "storm-free 2.65–2.67 Mbit/s" figures in this
README are from boots whose storm state was never checked and must not be used
as such. What is known: the storm is a confirmed CPU and robustness defect
(the interrupt thread consumed **15.0–15.3 % of one core while idle** on boot
`b8bf5207`, measured directly from the `irq/44-Morse SPI IRQ` thread's
`/proc/<tid>/stat` — 8.6 µs of CPU per interrupt, all system time), and the
**measured read-to-page ratio under load is ~11 : 1** (~4,267 driver reads/s
against ~390 payload transfers/s), each read taking the same shared bus
mutex — so it is a **plausible contributor** to the page-rate ceiling, not a
proven one. A driver fix would require a module rebuild and a cold power
cycle. **Edge-triggering (`spi_use_edge_irq=1`) is NOT one — it was tried,
measured and reverted: the pin produces no falling edge at all
(3000/3000 samples `lo`), so it would deliver zero interrupts and deafen
the radio.** The open question is why the chip never deasserts SPI_INT.

**Retraction: the interrupt-enable hypothesis was tested and is wrong.** It was
proposed that `morse_spi_setup_irq()` enabling the SDIO function-level
interrupt (`SDIO_CCCR_IEN_IEN1`) caused the storm, on the grounds that nothing
in the driver services the SDIO interrupt status. The AP's module was then
shown to contain the *same* enable (`morse_spi_setup_irq`, "Morse SPI IRQ",
"Overriding the device tree MaxClockSpeed", "delay bytes" are all present in
`mm6108_sdio.ko`) and the AP does **not** storm (~36/s). Both boards therefore
run the same interrupt-enable code, so `IEN1` cannot be what distinguishes
them, and removing it would deprive the radio of the only path by which
function-1 MAC events reach the host. The enable was restored to the vendor
form and the hypothesis is withdrawn.

**The storm's cause is still open.** The measurements above establish the
symptom (16,600 IRQ/s, line asserted low, no chip status pending) and exclude
the interrupt-enable difference. What has not been established is what holds
the line low. The two remaining candidates are the electrical bias of the
card's open-drain BUSY/IRQ pins on this SoC (see the GPIOA_9 note below) and
a card-status condition the driver does not service. Neither is confirmed.

**The next discriminator for the storm is the idle-vs-traffic split of the
IRQ rate.** The storm must be measured both with the link idle and during a
saturated upload. If the rate is the same (~16,600/s) with no traffic at all,
it cannot be caused by the write path, and the card-status and electrical
hypotheses remain. If it only appears under traffic, the write path is
implicated and the chip-BUSY wait below is the thing to test. The measurement
script takes both samples.

**New lead: this fork predates upstream's chip-BUSY wait.** Diffing this
repo's `morse-spi.c` against upstream `MorseMicro/morse_driver` `spi.c` shows
upstream added `morse_spi_wait_chip_ready()` — after a CMD53 write the chip
holds MISO=0 while committing data internally, and the next command must not
be issued until MISO returns to 0xFF. Upstream scans the captured window for
0xFF and, if it is not there, clocks 8-byte bursts of 0xFF up to 200 times
(`SPI_CHIP_BUSY_POLL_BYTES` / `SPI_CHIP_BUSY_MAX_POLLS`) before failing the
transaction. **This fork has no such wait**: its `morse_spi_cmd53_write()`
ends after the data-ack scan and returns, so the next CMD53 can be issued
while the chip is still committing the previous one.

A command issued into a busy chip gets a garbage response, which is a plausible
mechanism for this board's CMD53 read failures concentrated at
`fn=1 0x00006050` (the interrupt base register) and for the ~15 % of uplink
frames arriving FCS-corrupt at the AP while the preamble decodes. **The AP
does not run this fork either**: its `mm6108_sdio.ko` contains the SPI
transport (`morse_spi_setup_irq`, "Morse SPI IRQ", "delay bytes") but **not**
"Chip busy timeout after CMD53 write", so the upstream wait is absent there
too. The two boards therefore differ in SoC, SPI controller and clock rather
than in this code path, which is why the backport is worth testing on the
Alta but is not by itself an explanation of the board-to-board difference.

**The fix now in `morse-spi.c` ports upstream's wait**, with the poll size and
ceiling exposed as module parameters so it can be tuned or disabled without
another rebuild:

| Parameter | Default | Effect |
|---|---|---|
| `spi_chip_busy_poll_bytes` | 8 | Bytes clocked per BUSY poll; **0 disables the wait** |
| `spi_chip_busy_max_polls` | 200 | Maximum polls per CMD53 write before giving up |
| `spi_chip_busy_waits` | – | Counter: writes that had to wait for the chip |
| `spi_chip_busy_polls` | – | Counter: poll **iterations** performed |
| `spi_chip_busy_timeouts` | – | Counter: waits that hit the poll ceiling |

Both tunables are clamped at use time: `poll_bytes` to 64 (mspi->data is
`MM610X_BUF_SIZE` = 8 KB, and the parameter is writable at runtime) and
`max_polls` to 2000 (the poll holds the shared SPI bus mutex, so an unbounded
value would stall all traffic).

The three counters read unambiguously, which a single iteration counter cannot:

| Counters | Meaning |
|---|---|
| `waits == 0` | The chip never needed the wait — the fork's existing byte budgets already covered its commit time. **The busy-poll hypothesis is falsified.** |
| `waits > 0`, `timeouts == 0` | The chip needed the wait and got it. The protocol violation was real and is now fixed. |
| `timeouts > 0` | The chip was busy beyond the ceiling. Raise `spi_chip_busy_max_polls`, or disable with `spi_chip_busy_poll_bytes=0` and re-measure. |
| `polls / waits` | Average poll iterations per waiting write. |

At this board's 16 MHz an 8-byte poll costs about 4 us, so 200 polls is an
~800 us ceiling (upstream quotes ~256 us at 50 MHz). Each poll also goes
through `morse_spi_xfer()`, which applies `spi_pre_xfer_delay_us` per
iteration, so that delay multiplies the ceiling when it is non-zero. The
typical case costs **zero** extra SPI transfers: the captured window already
contains 0xFF and the poll is not entered. Only writes that land while the
chip is still committing pay for it.

**One deliberate deviation from upstream: a poll timeout does not fail the
write.** Upstream returns an error, which on this board would discard a write
the chip had already acknowledged (`morse_spi_find_data_ack()` succeeded
before the poll runs) and could fail CMD63 init — and on this board the radio
is the only management path. The backport counts the event, logs it
rate-limited to once per 64 timeouts (`/var/log` is a 47 MB zram whose flooding
destroys driver evidence), and continues. The counters record it so the
behaviour can be revisited once real numbers exist.

`morse-debug.conf` now sets `spi_chip_busy_poll_bytes=8 spi_chip_busy_max_polls=200`.

**The backport compiles.** The two added hunks were spliced into upstream
`MorseMicro/morse_driver` at tag `mm6108-2.0.1` — the exact base this fork
derives from (`MORSE_VERSION = "0-rel_mm6108_2_0_1_2026_Jun_11"`) — and built
against real Morse headers and the real tree Makefile:

```sh
git clone --depth 1 --branch mm6108-2.0.1 https://github.com/MorseMicro/morse_driver.git
cd morse_driver && git submodule update --init mmrc-submodule
# splice the two hunks from this repo's morse-spi.c into spi.c, then:
make -C /lib/modules/$(uname -r)/build M=$PWD CC=gcc \
  KCFLAGS="-Wno-error=cpp -Wno-error=missing-prototypes" \
  CONFIG_WLAN_VENDOR_MORSE=m CONFIG_MORSE_SPI=y CONFIG_MORSE_USER_ACCESS=y \
  CONFIG_MORSE_VENDOR_COMMAND=y CONFIG_MORSE_COUNTRY=US \
  CONFIG_MORSE_POWERSAVE_MODE=0 spi.o
```

`spi.o` builds, and the object contains all five new parameters
(`__param_spi_chip_busy_{poll_bytes,max_polls,polls,waits,timeouts}`). The
build emits the same diagnostic sites as the **unmodified** upstream file —
one `#warning` for the undefined `SPI_CONTROLLER_ENABLE_CS_GPIOD` and two
missing-prototype warnings for `morse_spi_init`/`morse_spi_exit` — so the
backport adds none. Both classes are pre-existing upstream issues that need the
tree's own build flags, not defects in this change.

Caveats, stated plainly: this was built against a 6.8 kernel's headers on the
workstation, not the Alta's `6.12.73-g6b2d05eda916`; the tree is upstream's
public `mm6108-2.0.1` tag, not the board's `morse-0.20260728-mm6108`
snapshot; and **only the two added hunks were compiled** — the fork's own
local modifications (the rx bit-shift mechanism, the read retries,
`spi_pre_xfer_delay_us`, the block-tail read) were not. So this is a sanity
check on the added lines against real Morse headers, not proof that the board
builds or that the whole fork file compiles.

**This is still a hypothesis, not a proven fix: it has never been run on the
board.** It predicts fewer CMD53 failures at `fn=1 0x6050` and a lower AP-side
uplink FCS-failure fraction; it may also move the interrupt rate, since a
command issued into a busy chip can leave the chip asserting SPI_INT. If it
changes nothing, the one-skb-per-page TX path remains the ceiling and the next
lever is the TX page handoff. `hardware/halow/alta-pi/halow-busy-poll-apply.sh`
carries the build and measurement steps for the next board visit.

**Do not gate this backport on "the storm is gone."** The storm is present at
idle with no traffic, and the poll only runs on CMD53 writes, so the poll
cannot be what sustains an idle storm — unless the storm is initiated once
during probe and then self-sustains. The decisive signals are therefore the
ones the write path must move regardless: the AP's `RX MPDUs with FCS fail`
(baseline ~1,700 per 40 s during upload), the AP-side received bytes per
second, and the `spi_transfer_start`/`stop` medians against the recorded
893 us at 1205 B and 400 us at 522 B.

**Matched pre-port baseline (2026-10-28, boot `edadfdb4`, iperf3 on both ends).**
The board came back up during this session, so the "before" numbers that the
earlier outage prevented were finally taken. iperf3 was installed on the AP
(`opkg install iperf3`) because it had only iperf 2.1.9, so these are directly
comparable with the 5.67 Mbit/s historical downlink.

| Measurement | Value |
|---|---|
| Uplink (Alta → AP), iperf3, 256 KiB window, 40 s | **3.09 Mbit/s** sender / 3.01 receiver |
| Downlink (AP → Alta), iperf3, 256 KiB window, 40 s | **3.28 Mbit/s** sender / 3.21 receiver |
| AP uplink FCS failures during the upload | **1,789 / 12,613 = 14.2 %** (see the caveat below - the source of these counters is not currently reproducible) |
| AP `RX signal field error` during the upload | 44 (preamble intact, payload corrupt) (same caveat) |
| **Morse IRQ rate, idle** | **~17,400 /s** (flat across 7 consecutive windows) |
| **Morse IRQ rate, during the upload** | **1,100 – 9,000 /s** (variable band, no ordering established) |
| Station carried rate | MCS3 (index 22, `A`, LGI) 1,604/1,867; MCS3 SGI (index 23) 10,330/12,096 |
| Station `Data Tx` pages | 13,298 |
| `spi_reg_read_lost` / `spi_reg_read_recovered` | 0 / 0 |
| `Invalid checksum`, `RX invalid byte count` | 0, 0 |
| `gpio-567` (SPI_INT) | **lo** (asserted) |

**Caveat on the two AP-side FCS counters.** The `RX MPDUs with FCS fail` and
`RX signal field error` names do **not** exist in either driver's current
build, and no command that reads them is recorded anywhere in this
repository. Checked on 2026-10-28 against the live AP and the live Alta:

| Searched | Result |
|---|---|
| AP `iw dev wlh0 station dump` | 30 lines, no FCS fields (only `tx retries`, `tx failed`, `signal`, `rx bitrate`) |
| AP `wlh0` sysfs `/sys/class/net/wlh0/statistics/` | `rx_crc_errors` = 0, `rx_errors` = 0, `rx_frame_errors` = 0 |
| AP `strings /lib/modules/6.6.138/mm6108_sdio.ko \| grep -i fcs` | no match |
| AP `/boot/vmlinuz-6.6.138` (the `morse_spi` driver is built into the AP kernel) | no `MPDUs with FCS fail`, no `signal field error` |
| AP dmesg, AP `/sys/kernel/debug/ieee80211/phy0/morse/*` (`fw_hostif_log`, `mcs_stats`, `page_stats`, `ap_info`) | no FCS counters; `mcs_stats` is TX-only |
| AP per-station debugfs `phy0/netdev:wlh0/stations/<mac>/` | 16 entries, no FCS counters |
| Alta `morse` driver tree (`morse-0.20260728-mm6108/`) | `monitor.c` has `IEEE80211_RADIOTAP_F_BADFCS` handling but no such counter name |
| Alta dmesg, `/sys/module/morse/parameters/` | no FCS parameters |

So the 14.2 % figure was read from **something that no longer answers on this
pair**, and the post-cycle run cannot reproduce it as written. Until the
source is identified, treat the FCS fraction as a **historical reference, not
a live control**: the honest post-cycle comparison is the 3.09/3.28 Mbit/s
throughput and the chip-BUSY counters, both of which are reproducible. Do not
report an FCS percentage for the post-cycle boot unless the reading command
is recorded alongside it.

**The storm is not traffic-driven, and that is now measured rather than
assumed.** The IRQ rate is ~16,800/s at **idle** and falls to ~2,900/s **under
a saturated upload** — the opposite of what a write-path stall would produce.
At idle there are no CMD53 writes at all, so no post-write busy state can
hold the line; the storm exists with the bus quiet. It is therefore **not** the
chip-BUSY backport's mechanism, and a null result from that backport would not
be surprising. The one-skb-per-page TX path and the 14.2 % payload corruption
remain the unexplained uplink symptoms.

Also measured: `spi_reg_read_lost = 0` and `spi_reg_read_recovered = 0`, so
the status reads are **succeeding** while returning 0 — the line is asserted
with no pending chip status, and the fault is on the board or in the card's
card-status path, not in a failing register read.

**RESULT — the chip-BUSY backport ran, and it is not the cause of anything
measured (2026-10-28, boot `f74ca13f`).** The board was power-cycled, came
back on a **new boot id** (`f74ca13f-58f2-4a0b-af2f-c4061f2864bd`), and the
backport **loaded**: running `srcversion` = installed `srcversion` =
`44F8DA607456487060B8478`, with all five `spi_chip_busy_*` parameters present.

**On the outage's cause: never adjudicated.** `/sys/class/watchdog/watchdog0/
bootstatus` read **0** after the power cycle, but a physical power cycle
removes SoC power and therefore clears the reset-reason latch — that reading
describes **this** boot, not the 22:40 outage, and it cannot be used to
adjudicate it. The register-level inference stands instead: `status` read
`0x8000` (`WDIOF_KEEPALIVEPING` alone — the ACTIVE bit clear, `WDIOF_MAGICCLOSE`
absent), so the watchdog core stopped the timer when the fd closed and the
watchdog most likely never fired; and the `1` written to `timeout` was meant
for `magicclose`, was silently refused, and left the timeout at 30 s. The
power cycle destroyed the remaining evidence. **The outage's cause is
therefore recorded as unresolved** — most plausibly the traffic wedge that
followed the dry run, but not proven.

**The wait code ran, and the chip answered every time.** Over the 40 s upload
the chip-BUSY **delta** was `waits = 9,317`, `polls = 9,319`, **`timeouts =
0`**. And in every later reading `polls == waits` **exactly** (65,091 / 90,037
/ 108,670) — so the chip released MISO on the **first** 8-byte burst, every
time. The protocol violation was therefore **real** (the chip does assert
chip-BUSY after a CMD53 write) and the backport **fixes it**, at a cost of
~0.1 % of the write path — one extra 8-byte burst per write.

**The backport is throughput-neutral: the effect is below this link's own
run-to-run spread.** Two A/B runs on one boot, each arm after a warm-up,
40 s iperf3 window, 256 KiB. `connected time` rose monotonically through
both, so **no arm crossed a re-association**.

| Run | poll **ON** (Mbit/s, receiver) | poll **OFF** (Mbit/s, receiver) |
|---|---|---|
| A | 3.08, 2.67, 2.76 | 3.11, 2.72, 3.08 |
| B | 2.99, 2.97 | 2.58, **1.05** |

**No pooled statistic is reported**, because the arms did not all carry the
same rate row and the carried row was not measured per arm at the time (see
below — it moves). **The sign is unstable**: run A has the poll *off*
nominally higher, run B has it lower, and the magnitudes sit inside the
link's own spread of **2.67–3.11 Mbit/s on a fixed configuration**. The 1.05
Mbit/s reading in run B is a single outlier. **Conclusion: the busy-poll
backport has no measurable throughput effect in either direction.** Keep it —
it is correct, it is cheap, and it fixes a real protocol violation — but **do
not spend another cycle on it.**

The earlier **2.72 Mbit/s uplink reading is withdrawn** as a comparison: it
was taken on a cold controller (`WARM=0`, rate table at index 23 with 93/105
attempts) against a baseline taken on a board up ~27 min, so it measured the
warm-up, not the backport.

**The storm is unchanged by the backport**: still **~17,400/s at idle** with
`gpio-567` still idling **`lo`**, exactly as pre-port. A wait that only runs
on CMD53 writes cannot sustain an idle storm. **The storm's mechanism is
still open.**

### The storm: a continuous spurious-interrupt loop (2026-10-29)

This section supersedes two earlier claims in this file, both of which were
wrong, and settles the mechanism. Measured on boot `b8bf5207`:

| | IRQ rate (`/proc/interrupts`) | handler calls / 5 s | `reg32_read` | reads/interrupt | IRQ-thread CPU | CPU per interrupt |
|---|---|---|---|---|---|---|
| **idle** | **~17,400/s** (flat over 7 windows) | 87,613 | 87,804 | **1.00** | **15.0–15.3 % of one core** | **8.6–8.7 µs** |
| **under load** | 1,103 – 9,012/s | 20,000 | 21,333 | **1.07** | 3.5–7.0 % of one core | 12–32 µs |

**The driver reads the chip on essentially every interrupt** — 1.00 read per
interrupt idle, 1.07 loaded — while the chip's `INT1_STS` reads **0**. This
is a **level-triggered spurious-IRQ loop**: the line asserts ~17,400 times a
second with no pending work behind it.

**The interrupt thread's own CPU time confirms the loop independently**:
15.0–15.3 % of one core at idle (all `stime`), consistent with the earlier
"13.5 % of one core while idle" measurement. At 8.6 µs of CPU per interrupt,
**17,400 × 8.6 µs = 15 %** — so the **traced 52 µs wall time is mostly
*blocked waiting*, not CPU and not proven bus occupancy.** The two numbers
cannot both be read as "the bus is busy".

**A caution on the traced intervals.** The traced mean interval (52 µs idle,
287 µs loaded) is **biased high**: it is the mean over *traced* transfers, and
the tracer loses events (it captures ~26 % of the idle reads and ~77 % of the
loaded ones). Multiplying the traced mean by the *actual* read count gives an
occupancy figure that is **legal but not directly usable**:
17,561 × 52 µs = **91 %** at idle — which is corroborated by the CPU
measurement (8.6 µs of CPU inside a 52 µs interval means ~43 µs blocked per
interrupt, i.e. busy-or-blocked ~90 % of the time at 17,400/s) — while
4,267 × 287 µs = 122 % loaded is impossible, because contended waiters each
count the same wall time. **So the loaded figure double-counts queueing, and
the 24.3 % / 41.3 % figures remain lower bounds.** What the CPU measurement
establishes independently is the *per-interrupt cost*: 8.6 µs idle, 12–32 µs
loaded — the handler spends most of its time **waiting**, not computing.

**What the traffic does.** Traffic does not remove the storm, it *slows* it:
the interrupt count falls from ~17,400/s to a **variable band of
1,100–9,000/s** during a transfer (four separate runs gave 8,012→4,050→1,834,
2,721→9,012, 1,419–1,993, 1,103→5,834 — **no ordering is established**) and
is back at ~17,400/s within ~6 s of traffic stopping. **The demand is
continuous in both states.** The causal direction — whether the reads get
slower because the bus is busier, or the line asserts fewer times because
each assertion takes longer — is **not established** by these measurements.

**The storm is essentially all of the interrupt load.** Under load the driver
issues **~4,267 register reads/s** against **~390 payload transfers/s** — about
**11 register reads for every page the TX path moves**. The interrupt stream
itself is **~4,000/s** while `morse_pageset_irq_handler` — the chip's **RX**
page-buffer request path — fires only **~18/s**, so the interrupt stream is
**~220 : 1** against the only other handler in the trace. **The TX path does
not run from an interrupt at all**: it is driven by the host's page writes, so
the storm's reads and the TX path meet on the **SPI bus mutex**, not on an
interrupt.

**What this changes.**

- The claim "the storm is idle-driven, so it cannot explain the throughput
  deficit" is **wrong** — the storm is continuous and it is present under
  load, only slower.
- The claim "traffic suppresses the storm" is **also wrong** — nothing is
  suppressed; the per-read cost rises and the count follows it down.
- **The GPIOA_9 pull-up is a genuine throughput lever**, not just
  housekeeping: it attacks the mechanism in both states by removing the
  continuous read demand that is what makes every read slow.
- The busy-poll backport still does not touch the storm.

### The throughput accounting: retries, not loss (2026-10-29)

This settles what the "frame loss" figures actually mean (they are RETRY
rates), and corrects the
denominator used for the residual.

**Two different tables, two different column sets.** `mmrc_abridged_table`
prints only the **five selected rows** (best_tp `A`, second_tp `B`,
best_prob `C`, baseline `D`, lookaround `L`) — summing its rows is **not** a
global count. **`mmrc_table` / `mmrc_table_csv` print all 32 rows** and are
the right instrument for global arithmetic. Their selection letters differ
(`A`=best_tp, `B`=second_tp, **`C`=baseline, `P`=best_prob**, `L`=lookaround)
— do not mix the two legends.

**The `Average` column is a RUNNING EMPIRICAL AVERAGE, not a model rate.**
`mmrc_debugfs.c` computes it as `rate_stats->sum_throughput /
rate_stats->avg_throughput_counter` — achieved throughput for that row, so it
already contains the retries and host stalls it would be used to explain.
**It must never be used as a denominator.** The theoretical rate is the
**`Max`** column (`max_throughput`): **7.80 Mbit/s** at index 23. That is why
the `Avg` value drifts between reads (5.89 → 5.46) — it is measuring the
present, not a constant.

**Global accounting over one 30.16 s upload** (all rows, `mmrc_table_csv`):

| | Δ over the upload |
|---|---|
| `total_success` (all rows) | **+6,455** |
| `total_attempts` (all rows) | **+7,732** |
| of which carrier row 23 | +4,311 success / +5,120 attempts |
| `Data Tx` pages (`page_stats`) | **+8,079** |
| success ratio | **83.5 %** |
| **retry rate** | **16.5 %** |

**What the counters support.** Three numbers, and they are not the same kind of
thing:

| | count | |
|---|---|---|
| `Data Tx` pages pushed to the chip | **8,079** | SPI pages, 1,360 B each = **11.0 MB pushed** |
| `total_attempts` (all rows) | 7,732 | 347 fewer than the pages pushed |
| `total_success` (all rows) | **6,455** | **1,277 short of the attempts** |

The AP's iperf received **8.88 MB**, which is *less* than the 11.0 MB pushed —
a 2.1 MB gap that is itself **not explained** by these counters. The obvious
candidate is the 347-page difference (pages pushed but never attempted, e.g.
still queued at the window's end) plus framing-overhead differences, but
**that is a hypothesis, not a measurement.**

**So the safe statement is:** successes fall **1,277 short of attempts**, which
is **consistent with a ~16.5 % retry rate**. The AP's `rx_crc_errors = 0` on
every interface shows **no *corrupt* frames** reached it — that excludes
corruption, **not** loss, and the AP's ethernet-level `rx_packets` counter is
not an MPDU counter, so it cannot bound MPDU-level loss either. What is
**not** established is that every attempt that fell short eventually
succeeded; some of those retries may have landed outside the window.

**The 16.5 % is therefore a RETRY RATE, not a loss rate** — and the docs
must say "retry rate" wherever they previously said "frame loss".

**The airtime budget, properly defined.** Using the CSV's own `airtime` column
(µs per frame per row):

| metric | value | meaning |
|---|---|---|
| attempt airtime, all rows | 19.65 s / 30.16 s | every transmission's airtime, *including* retries — **not** a channel-occupancy figure |
| **success airtime, all rows** | **16.33 s / 30.16 s = 54.1 %** | what actually went out the antenna |
| carrier (idx 23) attempt airtime | 38.5 % | |
| carrier (idx 23) success airtime | 32.4 % | |

**The channel is at 54 % airtime occupancy — it is NOT saturated.** So the
deficit is **not** a lack of air, and **not** a loss of frames. The
theoretical rate is the **`Max`** column, **7.80 Mbit/s** at index 23; the
measured 2.47–3.06 Mbit/s is **32–39 %** of it.

**Where the residual sits.** In three units, so nothing is mixed: the host
pushed **8,079 pages in 30.16 s (268 pages/s)**, the driver made **7,732
attempts (256/s)**, and **6,455 succeeded (214/s)** — the difference is the
347 pages never attempted (still queued) and the 1,277 retries. With
the air only 54 % occupied and 16.5 % of transmissions retried, the missing
throughput is **retries (each costing a full airtime) plus airtime the link
never uses** — not an air limit. **The storm is the leading candidate for the
contention that produces those stalls, but its share of the residual is not
apportioned** — the storm, the retry rate and the unused airtime all sit
inside the same gap, and the two bus figures are lower bounds. **Do not claim
the storm is the throughput lever.**

### The spread is NOT rate selection (2026-10-29, boot `b8bf5207`)

Four rounds of a 20 s upload with `mmrc_abridged_table` sampled either side of
each, identifying the carrier by the row whose `total_sent` moved:

| Round | Uplink | Carrier | Δ attempts |
|---|---|---|---|
| 1 | **3.08 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +5,787 |
| 2 | **2.40 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +21,443 |
| 3 | **3.03 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +5,579 |
| 4 | **2.19 Mbit/s** | idx 23 (MCS3 4 MHz SGI) | +3,128 |

**The carrier was index 23 in every round, and the throughput still varied
2.19–3.08 Mbit/s — a 29 % spread on an unchanged rate row.** So **the
run-to-run spread is NOT rate selection.** The rate-ladder walk seen at idle
(the `A` marker moving between rows) is real, but it does not explain the
spread: under load the carrier stays put and the throughput moves anyway.

**That leaves the contention as the leading explanation** — and it is
consistent with the bus measurement: the storm's reads occupy 41.3 % of the
window exclusively under load, and 92 % of payload transfer time has storm
reads inside it, so the same controller lock that the payload path needs is
being contested. **The ~1 Mbit/s residual is not a rate-selection artefact
and remains unexplained.**

### The carried rate, and the retry rate on it

**The `A`/`B`/`L` selection markers are not a stable selector**, and the
carried row **moves between measurement windows** — across runs the traffic
appeared on index 22 (MCS3 4 MHz LGI), index 23 (MCS3 4 MHz SGI) and index
16/17 (MCS2 LGI/SGI), and the guard interval switched between LGI and SGI
mid-session. The whole ladder switched to LGI rows at one point. **Any
throughput number must therefore be annotated with the carried row and its
**`max`** (the theoretical rate)**, read at measurement time.

Find the carried row by **diffing `mmrc_table_csv`'s per-row
`total_attempts`/`total_success` before and after the transfer** — it prints
**all 32 rows**, so the index-keyed diff is sound even when the carrier changes
mid-window. **Do not use the `Last Attempt` column**: it is the *last cycle's*
attempt count and reads **0** in most snapshots even while traffic is flowing.
**Do not diff the abridged table by index**: it prints only the 5 *selected*
rows, so a row entering or leaving that set mid-window produces impossible
negative deltas.
**Cumulative `total_sent` must not be used to infer the carrier either** — an
idle row can hold the largest cumulative count (index 23 read 264,476 while
carrying nothing).

Two **independent single-snapshot readings**, each read on its own, not diffed
(the carrier differs between them, which is the finding):

```
  3 4 SGI idx17   total_sent  1521  total_success  1475  ok=97.0%  retry_gap= 3.0%
  1 4 SGI idx11   total_sent    14  total_success    13  ok=92.9%  retry_gap= 7.1%
```

and in another window the carrier was index 22, whose raw line reads:

```
 1   3  4   LGI      A       22      100      83     6      21      27     42540     53911      21     6
```

**Column semantics, settled against `mmrc_debugfs.c`** (the `seq_printf`
order), because they are easy to misread:

| Field | Meaning |
|---|---|
| 7 | `Evidence` — the controller's confidence in the rate |
| 8 | `Average` — the controller's own view of the success rate |
| 12, 13 | `total_success`, `total_sent` — packet attempts and successes |
| 14, 15 | `back_mpdu_success`, `back_mpdu_failure` — **MPDU-level** counters |

**The retry rate is rate-dependent.** Two rows
measured in a **single snapshot during traffic**, with the fields labelled
against the `seq_printf` order:

| Row | MCS / BW / Guard | `Evidence` | `Average` | retry gap | MPDU success/fail |
|---|---|---|---|---|---|
| **idx 17** (carrier this window) | MCS2 4 MHz SGI | 100 | 96 | 69,257 − 66,134 = **4.5 %** | 13 / **0** |
| idx 23 (idle this window) | MCS3 4 MHz SGI | 0 | 0 | 264,476 − 211,619 = **19.9 %** (cumulative) | 0 / **1** |

and an earlier snapshot of idx 22 (MCS3 4 MHz **LGI**) read
42,540 / 53,911 = **21.1 %** retry gap with `back_mpdu_success` 21 /
`back_mpdu_failure` 6 = **22.2 %** of MPDUs failed.

**So: MCS2 loses ~3–4.5 % of attempts and records no MPDU failures; MCS3
loses ~20–22 % and does record them.** The loss belongs to the **rate**, not
to the link. The MPDU-level counters **are** populated — an earlier reading
that showed them at 0 was taken on rows that were not carrying traffic.

**The carrier moved from MCS3 to MCS2 between windows, and the lossy rate is
not the slow one.** On the MCS2 carrier the controller's view is **accurate**:
`Evidence = 100`, `Average = 96` against an observed 95.5 %. But the *best*
throughput of the session was measured on the **MCS3** row with its ~21 % gap:
sample 5 of the oscillation run carried idx 23 (MCS3 4 MHz SGI) and delivered
**3.10 Mbit/s** with a 16.8 % retry gap and `back_mpdu_fail = 6`. The MCS2
rows at 4.5 % never exceeded ~3.1 either.

**So the MCS3 loss does not cause the throughput dips** — that reading is
**withdrawn**. Throughput ran **~2.2–3.16 Mbit/s on MCS2 and MCS3 carriers
alike**, so the carrier's loss rate does not explain the throughput. What
survives is that the carrier **oscillates** (idx 17 / 22 / 23 across windows,
with the guard interval switching LGI↔SGI mid-session) and that the link's own
spread
is **2.67–3.11 Mbit/s on a fixed configuration** — wider than any effect
being chased, and therefore the first thing to characterise before chasing
anything else.

**A measurement trap worth recording.** Several iperf3 runs failed with
`unable to send control message: Connection reset by peer` and
`the server is busy running a test`. Those were **iperf3 server contention on
the AP**, not link failures: the link stayed up throughout (`connected time`
rose monotonically, `wlan0` still `Connected`, ICMP **0 % packet loss** with
4–12 ms RTT), the AP's server was listening the whole time, and a loopback
client against the AP's own server ran at 3.41 Gbit/s. The cause was
overlapping transfers from parallel scripts hitting the single-threaded
server. **Immediately afterwards a single clean 10 s transfer succeeded at
3.29 Mbit/s sender / 2.87 receiver** on the same boot with no intervention.

**A failed iperf3 run is not evidence of a wedge.** Check `connected time`,
the AP's server, and an ICMP ping before reading anything into it. And **do not
run overlapping transfers against the AP's single iperf3 server** — the
resulting failures will be mistaken for link degradation. **Two of this
session's A/B campaigns were run with that contention present, so parts of
them may have been measuring the contention rather than the poll**; that is
the reason the A/B is reported as *inconclusive-to-neutral* rather than as a
clean null, and the reason the poll's effect is described as "below this
link's own run-to-run spread" rather than as zero.

**Against the model.** `mmrc_table` prints `BW Guard Sel MCS SS Index max avg`
— but **`max` is the theoretical rate (`max_throughput`) and `avg` is a
RUNNING EMPIRICAL AVERAGE** (`sum_throughput / avg_throughput_counter`),
i.e. the throughput actually achieved on that row, retries and host stalls
included. **Never use `avg` as a denominator** — it already contains the
defect you are trying to measure, so comparing a window against it is
circular. **Use `max`:** 4 MHz SGI MCS3 (idx 23) **7.80**, 4 MHz LGI MCS3
(idx 22) **6.96**, 4 MHz SGI MCS2 (idx 17) **5.85**, 4 MHz LGI MCS2 (idx 16)
**4.69** Mbit/s. (The `avg` values read live on 2026-10-29 were 5.46 / 5.10 /
4.10 / 3.21 — and they **move between reads**, which is the tell that they
are measurements, not constants.)

Today's 2.67–3.11 Mbit/s is **34–53 % of `max`**, depending on which row was
carried (2.67/7.80 = 34 % against idx 23; 3.11/5.85 = 53 % against idx 17) —
and the carried row was not recorded per arm, so **no single percentage may be
quoted for those figures**. The only like-for-like comparison available is
from a window where the carrier *was* identified: index 17 (MCS2 SGI, `max`
5.85) against a throughput measured in that same window. **A percentage must
never be paired with bytes counted on a different row** — which is why the
row must be recorded with every number.

### The wedge is reproducible, and it follows sustained traffic

**Third occurrence, 2026-10-28/29.** After a long run of back-to-back
**30–45 s uploads** (the step-2 bus capture, the pairing rounds, and the
retry-accounting windows — many sustained transfers in a row), the Alta became
**unreachable** while the AP stayed reachable. **The board is currently down
and needs a bench power cycle; no remote recovery was attempted, per the
standing rule** (no `rmmod`/`modprobe morse`, no watchdog, no warm reboot).

The measured fingerprint, from the **AP** (the Alta could not be asked):

| Signal | Value in the wedged state |
|---|---|
| `iw dev wlh0 link` | **"Not connected."** |
| Station entry for the Alta (`a8:dd:9f:4d:c6:b1`) | **present**, `associated: yes`, `authenticated: yes`, `authorized: yes`, signal **−2 dBm** |
| `inactive time` | **302,180 ms** (~5 min) — the peer had transmitted nothing for that long |
| `rx bytes` / `rx packets` | one sample only (rx bytes 298,865,962 / rx packets 195,853) — **frozen-ness not verified** |
| `tx bytes` / `tx packets` | 6,897,039 / 72,419; `tx retries` 7,623, `tx failed` 243 |
| ICMP from the AP to 192.168.1.3 | **100 % loss** (3/3) |
| `ip neigh` on the AP | `STALE` |
| SSH to the Alta (via the AP hop) | **times out during banner exchange** — 3 consecutive attempts over ~90 s |
| Station dump, later re-read | **came back empty** — the entry disappeared between the two reads, so the outage progressed from *associated-but-silent* to *no station entry at all* |
| AP `dmesg` | the last driver error is at AP uptime **197,910 s** — `morse_skbq_mon_adjust: [8a:a2:9e:7d:49:e1 a8:dd:9f:4d:c6:b1] Unexpected ctr 2/0 22415/34008 28/39`. **This is ~3 hours BEFORE the probe** (AP uptime 208,684 s), so it is a *pre-existing* condition, not the trigger. |
| AP `dmesg`, the `set_channel` errors | 48 in total, all at AP uptime 193,070–193,097 s, and **not repeating** (48 → 48 over a 20 s sample) — a ~3-hour-old condition, not active |

**The MAC pairing, so the next session does not re-derive it:** the **Alta is
`a8:dd:9f:4d:c6:b1`** (as the AP sees it, and as the AP's own
`morse_skbq_mon_adjust` line names it as the peer) and the **AP is
`a8:dd:9f:4d:c6:17`** (as the Alta's `mmrc` table reports it as "Peer"). The
AP's local morse0 MAC is `8a:a2:9e:7d:49:e1`.

**Two AP-side anomalies that are separate from the wedge, and may bear on the
AP's HaLow fragility:**

1. `morse_skbq_mon_adjust: [8a:a2:9e:7d:49:e1 a8:dd:9f:4d:c6:b1] Unexpected
   ctr 2/0 22415/34008 28/39` at AP uptime **197,910 s** — the AP's own
   driver reporting anomalous queue counters for the Alta's station. This is
   **~10,800 s before the outage**, so it is evidence from *before* the
   outage, not during it.
2. The `morse_cmd_vendor_set_channel ... rc -32755 (0x7ff3)` loop — 48
   occurrences, **stopped** ~15,600 s before the outage (48 → 48 over a 20 s
   sample at AP uptime 208,684 s). A **separate, already-stopped** AP-side
   defect: the AP's driver was failing a channel-set command every few
   seconds for a period, and it is not currently failing.

**A tooling note for the next session:** the AP's `morse0` netdev counters
read **0/0 even while the link was healthy**, and `phy2-ap0`'s
`rx_packets` was static at 1022 all session — so the AP's `iw` and netdev
statistics are **not** a usable view of the HaLow link. The AP's usable
instruments are **its own `mmrc` table and `page_stats`**. Note also that the
AP's debugfs entries must be read **without `sudo`** — it is already a root
shell, and `sudo -n` returns empty there. And **there is no `/sys/module/morse`
on the AP**: its driver is built into the kernel, so the module parameters
that exist on the Alta (`spi_chip_busy_waits`, `srcversion`) are **not
readable there** — the AP's debugfs is the only window into it.

### The AP's HaLow state at the time of the outage (measured 2026-10-29)

Found while investigating the wedge. **These are the observed facts — and the
AP's state is consistent with NORMAL, not with a failure.**

| Signal | First read | Later read | Reading |
|---|---|---|---|
| `morse0` netdev | — | **state DOWN** | the AP's HaLow netdev is administratively down |
| `ap_info` | `Num assoc STAs: 0`, `Largest AID: 0`, AID bitmap all zero | unchanged | **no stations associated** |
| `mmrc_table_csv` | header row only | header row only | no peer entry |
| `mmrc_abridged_table` | **0 lines** | 0 lines | likewise |
| `skbq_mon` | index 0: `8a:a2:9e:7d:49:e1 → a8:dd:9f:4d:c6:b1`, **Total 294,876, Q Size 48, Max Size 90**; index 1: `a8:dd:9f:4d:c6:17 → a8:dd:9f:4d:c6:b1`, Total 16; `All Tx 366,346` | **all zero** (`Multicast 0 / All Tx 0`) | the AP's **transmit queue toward the Alta held 48 entries** against an observed max of 90, then emptied |
| `page_stats` `Data Tx` | 1,794,256 | **1,794,256 (unchanged, over 3 reads)** | **cumulative, NOT reset** |
| `page_stats` `Beacon Tx` | 2,045,276 | **2,046,676** | **the AP is still beaconing** |
| `page_stats` `Command Tx` | 22,017 | 22,031 | still incrementing |
| AP `dmesg`, last morse line | — | **still at uptime 197,910 s** | **the AP logged nothing about the transition** |

**The driver did not re-initialise.** `Data Tx` is byte-identical across
three reads while `Beacon Tx` and `Command Tx` keep growing, so the
cumulative counters are intact and no reload or re-init happened. (An
earlier hypothesis that the AP's morse driver re-initialised is
**withdrawn** — a re-init would have reset these counters.)

**The AP's empty state is consistent with NORMAL.** **An AP with no
associated client is expected to show exactly this**: `morse0` DOWN, an empty
rate-control table, an empty per-peer queue view, and beacons continuing —
hostapd brings the netdev up only when a client associates. The empty reads
are **exactly what "the Alta went away" looks like**. **So this is NOT
evidence that the AP is in a failed state, and the wedge remains an Alta-side
event on this evidence.** The question of **which end failed first** is
**open**: the Alta going silent and the AP's peer entry expiring is the
reading these facts support, but the AP-side behaviour *during* the wedge was
never observed (see below), so the reverse order is not excluded.

**What it does establish, and it is worth having:**

1. **The AP's transmit queue toward the Alta had been sitting at 48 entries
   (max 90) with `All Tx 366,346` and `Multicast/Broadcast 71,454`** — i.e.
   essentially **all** of the AP's unicast HaLow traffic was queued toward
   the Alta and undrained — and later emptied. That is a **queued backlog
   that never drained while the Alta was silent**, which is consistent with
   the AP waiting on an ack that would never come.
2. **The AP logged nothing** about the transition — its last morse line is
   still at uptime 197,910 s. So **the AP's silence is not evidence of a
   clean AP-side exit**, and the AP-side behaviour during the wedge is
   simply unobserved.

**What to do with it.** **Do not assume the AP is at fault.** Before any
measurement, **verify the AP has a client associated** (or that hostapd
brings `morse0` up) — that is a one-command check (`ap_info`'s
`Num assoc STAs`, `iw dev wlh0 link`), and it distinguishes "the AP is
down" from "the AP is fine and simply has no client". The AP's empty
rate-control table is **precisely what no-peer looks like**, so it is not
evidence of an AP-side fault either way.

**Two readings of the same state, and the honest caveat.** The station entry
was **still present and associated** with good signal, which matches the
documented wedge signature (association survives, traffic stops). But
`iw dev wlh0 link` reported **"Not connected."**, and in the two earlier
occurrences that element was **not recorded** — so it cannot be shown that the
`iw link` state was the same then. **Record it as "the same fingerprint on
every measured element, with one previously-unmeasured element"**, not as a
confirmed third instance of the identical state.

**A data point on trigger sensitivity.** The README previously said to run the
step-2 bus split **early** because the wedge threatened the board. **Step 2 is
now DONE**, and it was measured *under a heavy sustained-upload load* — and the
board wedged anyway. **So the wedge did not spare the board for a light
measurement**: it follows sustained traffic, and a measurement session is
sustained traffic. Plan for a bench power cycle into the measurement budget.

**Second occurrence, 2026-10-29 ~00:45**, after **~90 minutes of
near-continuous** upload (repeated 40 s windows at 227 pages/s). The first was
2026-10-28 ~22:40, after **~160 s** of continuous upload. The AP-side
fingerprint, which lets the next session recognise it instantly:
…
| Signal | Value in the wedged state |
|---|---|
| Station entry | **still present** — `connected time` **keeps climbing** (2845 → 2862 s), so there was **no re-association** |
| `rx bytes` / `rx packets` | **frozen** at 600,601,158 / 390,801 |
| `tx failed` | frozen at 347 |
| `inactive time` | climbing (22 s → 40 s) |
| ICMP to the station | **100 % loss** |
| `ip neigh` | `STALE` on `br-lan`, `FAILED` on `phy1-sta0` |
| SSH | fails — but **whether the TCP connection is accepted is not established**: the `ProxyCommand`'s own failure is reported as a banner timeout, so a 15 s timeout cannot distinguish "host alive but starved" from "radio path dead" |

**The association survives while the radio stops carrying traffic.** That is
the documented wedge signature, and it is now a **reproducible failure mode
(3 of 3)**: all three outages followed sustained upload, none was caused by a
reset attempt, and none happened at idle. **One element of the fingerprint was
not recorded for occurrences 1–2** (`iw dev wlh0 link` read "Not connected."
here), so the third occurrence is the same on every *previously measured*
element but not provably identical in that one. **The poll setting differed
between the first two outages** — the first ran the **pre-port** build
(`srcversion F6FAF26B`, which has no `spi_chip_busy_poll_bytes` parameter at
all), the second ran the ported build with `poll_bytes=8` — so **neither the
poll nor the backport is the trigger**. Two different driver builds, the same
wedge, both after sustained traffic. It is **not** the `/dev/watchdog` attempt
either.

**Consequence for the plan.** The tracepoint split in step 2 (below) is the
measurement that distinguishes "the host waits on the air" from "the storm
starves the payload path" — and **it needs a board that stays up**, which the
wedge now threatens. Run it **early**, not after other experiments, and keep
the board's traffic load low while doing it.

**The split is measurable: the tracepoints exist.**
`/sys/kernel/debug/tracing/events/spi/spi_transfer_start` and
`.../spi_transfer_stop` are present on this board — the kernel's generic SPI
provider. The README's **earlier transfer-duration histograms** (893 µs at
1205 B, 400 µs at 522 B) were built from these same tracepoints and their
`len=` field, so they do fire for this driver — but **verify that on the first
capture**: the count of **paired transfers must be in the thousands**, not
zero. A provider that does not fire yields an empty histogram, which would be
misread as "no bus contention".

**The script that does it is prepared and self-tested:**
`hardware/halow/alta-pi/halow-bus-split.sh`, to be copied to
`~/halow/halow-bus-split.sh` on the board. Its trace-extraction and its
per-CPU pairing are each a single implementation, and `--selftest` exercises
both — including the nested-stack pairing, the unmatched-stop counter, and a
sub-100 µs duration that catches a timestamp-precision regression (awk's
default `OFMT` is `%.6g`, which truncates a realistic 3,214 s uptime to
10 ms resolution and would flatten every duration being measured). **Run the
self-test first; it must print `SELF-TEST PASSED`:**

```sh
sh ~/halow/halow-bus-split.sh --selftest          # must print SELF-TEST PASSED
sudo sh ~/halow/halow-bus-split.sh 192.168.1.235 20
```

It exits **2** on an empty trace, **3** if fewer than 1,000 transfers paired,
and **4** if the ring buffer overran — the first two mean the tracepoints did
not fire, **not** that there is no bus contention, and the third means events
were dropped (the small reads are dropped first, which would make the storm
look absent). It prints the fallbacks in those cases. The occupancy
percentages use the **trace's own span**, not the requested duration, so a
stalled upload cannot understate them.

### The carrier row during a transfer (2026-10-29, boot `b8bf5207`)

A 25 s upload with `mmrc_abridged_table` sampled either side. The **carrier
was index 23 (MCS3, 4 MHz SGI)** — the `A`-marked row, whose counters moved
(4,093/4,728 → 9,670/11,430):

| Field | Value |
|---|---|
| `Evidence` | **100** |
| `Average` | **80** |
| true success ratio | 9,670 / 11,430 = **84.6 %** |
| MPDU success / fail (fields 14/15) | 4 / 0 |
| `Data Tx` pages | 12,919; `Queue stop` 241 (**1.9 %**); `Page write fail` **0** |
| chip-BUSY after | waits 13,008, polls 13,009, **timeouts 0** |

**What is measured, and nothing more:** the driver's probability estimate
`prob` for the carried MCS3-SGI row was **80**, while that row's cumulative
success ratio was **84.6 %** — the estimate sits *below* the observed ratio.
There is no optimism gap to explain here; the MCS2 comparison (`prob = 96`
against 95.5 %) was a near-coincidence. What the MCS3 row does show is a
**21.2 % retry gap on the rate the controller chose**, which is the thing
still to explain.

> **Column names in this table are misleading — read them from the driver.**
> `mmrc_debugfs.c` prints the columns as `SS MCS BW Guard Selection Index
> Evidence Average Retry Success Attempt Success Attempt Success Fail`, and
> fills them with `evidence`, `prob`, `sent - sent_success`, `sent_success`,
> `sent`, `total_success`, `total_sent`, `back_mpdu_success`,
> `back_mpdu_failure` in that order. **The column headed "Average" prints
> `prob`, and the one headed "Retry" prints `sent - sent_success`.**
>
> **`prob` is NOT a success estimate.** It reads **100** on rows whose own
> success ratio is **82.5 %** (index 22: 1,396/1,692) and **84.6 %**
> (index 23: 9,670/11,430), so it cannot be the fraction of frames that
> succeed. The driver tracks `tb->best_tp` and `tb->best_prob` as **separate**
> selections (`mmrc_debugfs.c:172,267,301,381`), so **`prob` is the
> probability-based ranking metric that `best_prob.index` is chosen on** —
> not a success estimate. **Compute the success ratio yourself from fields
> 12/13** (`total_success` over `total_sent`).
>
> **Read the `max` column of the row actually carried**, rather than a
> remembered constant: MCS3 4 MHz SGI (index 23) is **7.80 Mbit/s**,
> MCS3 4 MHz LGI (index 22) is **6.96**. **The `avg` column is a rolling
> empirical average** (it read 5.89 and then 5.46 on index 23 between
> reads) and **must not be used as a denominator**.

**The `Selection` letters are a controller decision, not a traffic indicator,
and the two tables use DIFFERENT letters.**

| letter | `mmrc_abridged_table` | `mmrc_table` / `mmrc_table_csv` |
|---|---|---|
| `A` | `best_tp.index` | `best_tp.index` |
| `B` | `second_tp.index` | `second_tp.index` |
| `C` | **`best_prob.index`** | **`baseline.index`** |
| `D` | **`baseline.index`** | *(unused)* |
| `P` | *(unused)* | **`best_prob.index`** |
| `L` | `current_lookaround_rate_index` | `current_lookaround_rate_index` |

(The abridged table prints the letters in the order **L A B C D**; the full
and CSV tables print them **A B C P L**.)

So `A` moving means **the controller re-selected**, and `L` marks the row the
probe is currently using. **And it re-selects on idle probe evidence alone**
— the sequence above. `L` was index 28 (MCS4 LGI) throughout, gathering only
~1 attempt per sample, while `A` moved between 23, 29 and 17.

**Consequence for reading the carrier: use the row whose totals move during a
transfer, never the `A` marker.** At idle the marker can sit on a row that
has carried nothing (index 29 held 336 attempts against index 23's 11,497),
and it moves without any payload being carried.

**How to find the carrier reliably.** Take **`mmrc_table_csv`** before and
after the transfer and **diff `total_attempts` and `total_success` per row** —
the carrier(s) are the rows whose totals moved. Use `page_stats`' `Data Tx`
as the host-side cross-check. **Do not use the `Last Attempt` column**: it is
the *last cycle's* attempt count and reads **0** in most snapshots even while
traffic is flowing. **Do not diff the abridged table by index either** — it
prints only the five *selected* rows, so a row that enters or leaves that set
mid-window yields impossible deltas. The full CSV prints **all 32 rows**, so
its index-keyed diff is sound. **Note that up to five rows carry traffic at
once** (index 23 + 22 + 17 all carried real traffic in one window), so a
per-row denominator is not the link's denominator — the rates have to be
**blended**.

**The denominator for criterion E is now measured**: the carrier was MCS3
4 MHz **SGI** (index 23), whose **`max`** (theoretical) is **7.80 Mbit/s** in
`mmrc_table`. The uplink measured **3.00 Mbit/s** in this window = **38 % of
`max`** for the rate carried — and **51 %** of what the *MCS2* row (`max`
5.85) would have allowed. **Note the `avg` column would have said 5.98 and
produced a meaningless "50 % of the model average"** — that figure is
circular, because `avg` is the achieved throughput including the very
retries and stalls in question. The storm's cost is the difference between
those two numbers, and the retry rate accounts for the rest.

**The carrier DOES move within a boot, and it needs no traffic to do it.**
Four rate tables spanning ~2 minutes on this boot, with **no user transfer at
all** (the idle IRQ held at 16,787/s throughout):

| Time | `A` row (the controller's selection) | that row's totals |
|---|---|---|
| 00:51:15 | idx 23 (MCS3 SGI) | 9,713 / 11,481 |
| 00:52:15 | idx 29 (MCS4 SGI) | 84 / 336 |
| 00:52:37 | idx 23 (MCS3 SGI) | 9,727 / 11,497 |
| 00:53:23 | **idx 17 (MCS2 SGI)** | 1,294 / 1,361 |

So within two idle minutes the **`A` marker** moved 23 → 29 → 23 → 17. But the
**carrier's counters barely moved**: index 23 gained only **+0** and then **+16**
attempts across the whole period, while index 29 gained **+103** — the
look-around probe. **So the `A` marker was following the probe row, and the
carrier did not move.** The marker is a *selection* (`A` = `tb->best_tp.index`)
and it can point at a row that carries nothing but probe traffic.

**Under load, though, the marker and the carrier agree** — in all four pairing
rounds the `A` row was index 23 and index 23's counters were the ones moving.

**Two further facts from the same sampling.** The **IRQ rate is constant at
~16,630–16,887/s regardless of which rate is selected** — the storm's *interrupt
rate* is independent of rate selection. (The storm's *bus* cost is not fixed:
it rose from 24.0 % of the window idle to 41.3 % under load.) And the **`A`
marker can vanish entirely from a table or sit on a row with 6 attempts**, so
it is not a carrier indicator **at idle**.

**So the run-to-run throughput spread is NOT a rate-selection effect** — see the
pairing measurement below: the carrier stayed on index 23 across a 29 % spread.
The rate-ladder walk at idle is real but does not explain the spread.

**Criterion E's denominator must still be re-read per window** (the carrier
*can* change between sessions and at idle), and every throughput number must
carry the carried row with it.

### The bus-occupancy split — measured (2026-10-29, boot `b8bf5207`)

**This is the measurement the investigation was reduced to, and it answers
it.** Two matched 20 s captures on the same fresh boot, same tracepoints,
one with traffic and one without, analysed by the **union** of the traced
in-flight intervals (not their sum — the intervals overlap, and the storm's
reads are issued *inside* payload transfers):

| | **Idle** (19.96 s) | **Under load** (20.55 s) |
|---|---|---|
| small reads (≤32 B) | 91,590 → **4,590/s** | 67,349 → **3,278/s** |
| payload transfers (>128 B) | 219 → 11/s | 8,004 → **390/s** |
| **small reads per payload page** | 418 : 1 | **8.4 : 1** |
| mean cost per small read | **52 µs** | **287 µs** |
| union of all in-flight intervals | 24.3 % of window | **98.4 %** |
| payload only | 0.2 % | **4.4 %** |
| small/mid only | 24.0 % | **41.3 %** |
| both (overlapped) | 0.0 % | **52.7 %** |

**What this establishes.** The storm's **own rate barely changes** between
the two windows — 91,590 small reads when idle (4,589/s) and 67,349 under
load (3,285/s) over the same 20 s. **What changes is the cost of each read:
52 µs at idle, 287 µs under load — 5.5× more expensive.**

**And the inclusion–exclusion says exactly why.** Under load, of the 20.55 s
window: the storm's **exclusive** demand is **41.3 %** (8.49 s), payload's
**exclusive** demand is only **4.4 %** (0.90 s), and they **overlap over
52.7 %** (10.82 s). So **~92 % of payload transfer time has storm reads
issued inside it** — the storm's register reads are issued *during* payload
transfers and delay them. That is the queueing signature, and it is why each
read inflates 52 → 287 µs while the read *count* stays roughly flat.

**So the storm's exclusive demand is a large standing tax** — 24.0 % of the
window even at idle, and 41.3 % under load — while payload's exclusive
demand is only 4.4 %. Note that the **overlap is 0.0 % at idle and 52.7 %
under load**: with no payload running, storm reads never overlap anything.
The overlap appears only when payload is present, which is the contention
story in one number.

**The lever is the serialisation**: the storm's interrupt-driven
`spi_reg_read_*` path must stop competing with the payload path. That points
at the **card-status path** (the reads the driver issues on every interrupt,
which is what the storm is made of) and at the **GPIOA_9 bias** that could
stop the interrupt asserting in the first place.

**It is a substantial tax but not a complete explanation.** With the model's
4.32 Mbit/s for the carried MCS2-SGI row against ~3.1 Mbit/s measured, the
~1 Mbit/s residual is **not fully accounted for** by the storm, and the
rate-dependent retry gap and the airtime still matter.

**Two caveats that must travel with these numbers.**
1. **A traced interval includes the WAITING for the chip, not just the
   clocking.** The mean small-read interval is 287 µs while 32 B at 16 MHz is
   ~16 µs of actual data, so most of each interval is queueing and latency.
   The correct phrase is "the union of traced in-flight intervals", not "the
   bus is busy".
2. **Event loss is unmeasurable on this kernel.** There is no
   `trace_stat/overrun` file and no per-CPU `overrun`/`dropped` column, so
   the earlier "overrun events: 0" was never actually checked. **The
   tracepoint trace is an undercount of unknown size.** The *counts* are
   solid (the extraction is exact and the ratios are 8.4:1 and 418:1), but
   the percentages are lower bounds.

   **But the trace IS lossy, and the loss is state-dependent.** Comparing the
   **traced small (≤32 B) read rate** against the **actual** read rate from
   the function trace:

   | | actual reads/s | traced small reads/s | capture |
   |---|---|---|---|
   | idle | ~17,561 | 4,590 | **~26 %** |
   | under load | ~4,267 | 3,278 | **~77 %** |

   **So the tracer is dropping most events at idle** — most likely reader or
   ring-buffer overrun, since idle has the higher event rate. Two consequences:

   - **The 24.3 % / 41.3 % occupancy figures are lower bounds**, not
     approximately right. The traced mean interval is likewise an
     **upper-biased** estimate of per-read occupancy, since the tracer keeps
     the events it can see rather than a random sample.
   - **The 27 % figure is NOT a driver behaviour.** The function trace shows
     the driver performs **~1.00 read per interrupt** at idle
     (87,804 reads / 87,613 handler calls), so the driver reads the bus on
     essentially every interrupt; it is the *tracepoint* that misses most of
     them.

**What this removes.** The earlier "15.6 % bus duty" figure was not wrong
about the payload pages — it counted only those, and treated them as the
whole bus load. With the small reads included, the union of traced in-flight
intervals is 98.4 % under load. And the remainder that was previously
unmeasured is now measured: it is the storm's register reads.

**The bus is not the ceiling, and the TX queue is not full either (measured
2026-10-28).** One 40 s upload on boot `f74ca13f`, with `page_stats` sampled
either side:

| Quantity | Value |
|---|---|
| `Data Tx` pages | +9,119 over 40.18 s → **227 pages/s** |
| Bytes per page | **1,360 B** (12.4 MB ÷ 9,119) — one skb per page, no aggregation |
| Goodput cross-check | 227 × 1,360 × 8 = **2.47 Mbit/s**, exactly the 2.47 measured |
| `Queue stop` | +147 → **1.61 %** of page writes |
| `Page write fail` | **0** |
| Bus time per page | 1,360 B at 16 MHz = **688 µs** |
| Page interval | 4,406 µs |
| **SPI bus duty** | **15.6 %** |

**So the 16 MHz SPI clock has roughly 6× headroom and cannot be the ceiling** —
reaching MCS3-SGI's `max` of 7.80 Mbit/s would need 550 pages/s, which is only **38 %
bus duty**. And the TX queue stops on 1.6 % of writes, so **the one-skb-per-page
handoff is not queue-starved either**. That retires the "the TX page path is
the binding constraint" claim (the older section above) **with arithmetic
rather than inference**, and it retires the SPI clock as an explanation for
the shared deficit.

**What occupied the remaining ~84 % of the wall clock is now MEASURED.** (This
section previously said the split was unknown and suggested the IRQ count
"double-counts level-triggered re-fires" — **that escape hatch is withdrawn.**
The interrupts are real: the function trace shows ~1.00 driver read per
interrupt, and the IRQ thread burns 8.6 µs of CPU on each. The reconciliation
is simpler than "one figure is wrong": **the 15.6 % counts ~16 µs of
*clocking* per payload page, while the ~87–91 % figure is *wait-inclusive*
wall time.** The two measure different things and are not additive.

**The split (measured 2026-10-29, see the bus-occupancy section above):**

- **The storm's small/mid reads occupy ≥24.0 % of the window idle and ≥41.3 %
  under load** — exclusively of the payload, and lower bounds (the tracer
  captures ~26 % of reads idle, ~77 % loaded).
- **~92 % of payload transfer time has storm reads issued inside it** — the
  two serialise on one controller lock. (That figure comes from the same
  lossy trace, so it is a lower bound too.)

So the storm's reads are the **dominant identified occupant of the bus**:
they take **≥41.3 % of the window exclusively under load** (a lower bound —
the tracer captures ~77 % of the driver's reads loaded) and **~92 % of payload
transfer time has storm reads issued inside it**, the two serialising on one
controller lock. **But the CHANNEL was only ~54 % occupied** (success airtime
16.33 s of a 30.16 s window), so **≈46 % of the window was idle airtime** —
the storm's contention is real, but it is contention for a bus that was not
exhausted. **The storm's share of the throughput residual is NOT
established**, because the residual also contains a ~16.5 % retry rate and
the unused airtime, and the bus figures are lower bounds. **Do not claim the
storm is the throughput lever**; claim that it is a *confirmed* CPU and
robustness defect whose effect on throughput is measured but not apportioned.
The remaining uncertainty is the residual between the carried row's `max`
(7.80) and the measured throughput (~3.06) — **~40 % of `max` reached**.

**Still to measure:** the split above is done, and the **retry rate is now
measured** (16.5 % globally, 16–19 % on MCS3 rows). What is *not* yet
established is **the storm's share of the throughput residual** — the residual
is ~40 % of `max` unreached, and the storm, the retry rate and the unused
airtime all sit inside it. That needs no AP cooperation and no power cycle:
re-run the bus split with and without the storm (i.e. before and after the
GPIOA_9 pull-up) and compare the residual, not the counters.

**Note on the carrier-finding rule:** the retry gap is read from the row whose
`total_attempts`/`total_success` **moved in a before/after
`mmrc_table_csv` diff** — not from `Last Attempt` (the last *cycle's* count,
which reads 0 in most snapshots even under load) and not from a single
abridged-table snapshot.

**The deficit is shared, not uplink-specific.** Both directions today deliver
~3.1–3.3 Mbit/s — uplink 3.08–3.16, downlink 3.19–3.28 — each on a different
rate row, each short of its own `max`. **A TX-path-only defect cannot
explain a downlink that is equally degraded**, which demotes the
one-skb-per-page TX handoff from "leading suspect" and promotes a shared-path
cause: the ~17,400/s IRQ storm contends for the same SPI bus mutex the
host-to-chip TX path needs. Note also that the uplink has **not** changed
(3.09 pre-port, 3.08–3.16 today) while the downlink is well below its
historical 5.67 — a downlink-side regression of unknown cause, whose
historical figure may not be comparable (different AP state, 28 vs 27 dBm,
unknown carried row).

For context only, **not** as a measurement of today's link: the AP historically
reported `RX MPDUs with FCS fail` at ~14 %. That counter's reading command is
**not recorded anywhere in this repo** and the name exists in neither current
driver build, so it cannot be re-read on this pair — see the caveat above.

**What this promotes.** The question is now one measurement: **does the host
wait on the air, or on the storm's small reads?** The bus-occupancy split
above decides it, and the retry gap on the carried row is the lever if the
answer is "the air". If the answer is "the storm", the GPIOA_9 pull-up and
the card-status path become the throughput fix as well as the storm fix.
Whichever way, read `Evidence`/`Average`/`Retry` on whichever row is carrying
at the moment, to see why the controller climbs into MCS3.

**What this removes.** The chip-BUSY hypothesis as an explanation for the
uplink ceiling: the wait is real, it is now handled, and throughput did not
move. Also withdrawn: the "21 % of MPDUs failing on the carried rate" reading
— the ~20 % belongs to MCS3, and the carrier in that window was MCS2 at
~4.5 %.

**State of the board (2026-10-29, ~01:00).** The board is **wedged for the
second time** — see "The wedge is reproducible" above for the fingerprint.
Recovery is a **physical power cycle at the bench**; there is no remote reset
path, and none should be attempted (see "Do not do these" below).

What the board holds, and what it does not:

- The backport **was loaded and measured** on boot `f74ca13f`
  (`srcversion 44F8DA60`, running = installed). It is **throughput-neutral but
  correct** — keep it, do not re-test it.
- The measure script on the board was re-pushed and hash-verified at
  `6957fa3e…`, so **repo and board are in sync**. No re-push is needed for
  it; the new `halow-bus-split.sh` does need copying (it was written after
  the board went down).
- The pre-port modules are backed up on the board as
  `morse-before-busy-poll-*.ko` and `spicc-before-busy-poll-*.ko`.

**On the next boot, run these first — they are the whole recovery plan:**

```sh
cat /sys/module/morse/srcversion                # expect 44F8DA60
cat /proc/sys/kernel/random/boot_id            # must be NEW: a genuine cold cycle
```

The new boot id is what criterion H needs: no result from this session has
been shown to reproduce across a cycle.

**Then the bus-occupancy split — first, with light load.** The board wedges
under sustained upload, and this measurement needs a live board, so it comes
before any throughput campaign:

```sh
scp hardware/halow/alta-pi/halow-bus-split.sh ubuntu@<board>:~/halow/
ssh ubuntu@<board> 'sh ~/halow/halow-bus-split.sh --selftest'   # must print SELF-TEST PASSED
ssh ubuntu@<board> 'sudo sh ~/halow/halow-bus-split.sh 192.168.1.235 20'
```

Keep the window to ~20 s. The script is verified **only** by its self-test —
the tracepoints firing for this driver is still unproven on real hardware —
so **read its exit code**: 2 (empty trace), 3 (fewer than 1,000 paired
transfers) and 4 (ring overrun) all mean the result is not a measurement, and
the script prints the fallbacks.

**Be at the board with console access.** If it wedges again during the
upload, only the console recovers it. (On the deployed mower the radio is
the only inbound path; on this bench the Alta also has a 2.4 GHz USB dongle
at 192.168.1.132 on `wlx3c330000831e`, which is how SSH stayed up through
both outages observed on 2026-10-29 — but the *radio's* own state is only
observable from the board.)

If the board returns on its own before you reach it, treat that boot as a
**warm reset**, not the sanctioned cold cycle: a warm reload can wedge the
card, so its numbers are not comparable to a clean cold boot and must be
labelled as such rather than reported as the planned cycle.

**And check the AP's iperf3 server before the measurement.** It was started
by hand (`iperf3 -s -D`, pid 2195) and will not survive an AP reboot:

```sh
ssh root@192.168.1.235 'pgrep -af iperf3; netstat -ltn | grep 5201'
# if 5201 is not listening:
ssh root@192.168.1.235 'iperf3 -s -D -p 5201'
```

Otherwise the whole cycle can end with an empty throughput number and no
explanation.

**Before the measurement, run these two commands.** They settle questions the
measurement itself cannot:

```sh
cat /sys/class/watchdog/watchdog0/bootstatus   # did the watchdog fire?
cat /sys/module/morse/srcversion                # which module is running?
```

`bootstatus` is non-zero if the last boot was caused by the watchdog, which
settles the open question from the 2026-10-28 incident below. `srcversion`
must be `44F8DA607456487060B8478` (the built busy-poll module); if it is
`F6FAF26BBF4C459B89618F7` the new module did not load and the measurement is
meaningless. Also record `cat /proc/sys/kernel/random/boot_id` and
`cat /proc/uptime`, so the fresh boot is distinguishable from the pre-cycle
one (`edadfdb4-0d3d-4115-a23f-afe9f913b5a1`).

**There is no remote reset path.** The radio cannot be reset over the
network. On the deployed mower the Alta's only route in is the HaLow link
through the AP; on this bench the 2.4 GHz dongle keeps the board
reachable (shell, kernel log, `/proc/interrupts`, the driver's debugfs) —
but it cannot reach the *chip*, because resetting the card needs the
board's reset GPIO and `morse_cli` talks to the chip over SPI. So a radio
that is down still cannot be brought back over the network; the power
cycle is physical either way.
Do not try to reset the card through its reset GPIO
(`reset-gpios = gpio 50` in the overlay): that requires unbinding and
rebinding `spi1.0` under `morse_spi`, which the "Do not do these" list below
records as causing a kernel Oops on 2026-10-27.

iperf3 was installed on the AP (`opkg install iperf3`) during the session, so
the post-cycle measurement uses the same tool as the baseline. The AP's
iperf3 server listens on **5201**; the measure half connects to it and starts
its own server on the Alta for the downlink arm, so neither arm needs the
Alta to ssh to the AP (it has no key for it).

### The same-boot A/B (run it in the same window)

`spi_chip_busy_poll_bytes` is a `0644` module parameter and the CMD53 write
path reads it **on every write** (`if (cp == end && spi_chip_busy_poll_bytes)`),
so the poll can be turned off live. That gives a clean A/B **on one boot** —
same RF, same rate-controller state, same warm-up — which removes the
fresh-vs-soaked confound between the baseline and the post-cycle numbers, and
needs no second power cycle:

```sh
# 0. MAKE SURE THE POLL IS ON. If you booted via the safe-boot path above
#    (spi_chip_busy_poll_bytes=0), the poll is currently OFF and step 1
#    would measure the CONTROL instead of the treatment. The parameter is
#    read on every CMD53 write, so this takes effect immediately - no
#    reload, no rebuild.
echo 8 | sudo tee /sys/module/morse/parameters/spi_chip_busy_poll_bytes
cat /sys/module/morse/parameters/spi_chip_busy_poll_bytes   # expect 8

# 1. with the poll ON (the ported build):
sudo sh /home/ubuntu/halow/halow-busy-poll-apply.sh measure 192.168.1.235

# 2. turn the poll OFF at runtime:
echo 0 | sudo tee /sys/module/morse/parameters/spi_chip_busy_poll_bytes

# 3. warm up the same way, then measure again:
sudo sh /home/ubuntu/halow/halow-busy-poll-apply.sh measure 192.168.1.235

# 4. turn it back on:
echo 8 | sudo tee /sys/module/morse/parameters/spi_chip_busy_poll_bytes
```

Step 2 is the **control**: it is the pre-port behaviour on the *same* boot,
so any difference between the two measurements is the backport and nothing
else. The measure half samples the chip-BUSY counters immediately before and
after the 40 s upload and prints the **delta**, because the absolute counters
also include the CMD53 writes of the firmware upload at boot.

**In the control arm the counters are zero by construction.** With
`spi_chip_busy_poll_bytes=0` the wait code never runs, so
`spi_chip_busy_waits` is 0 — that is the *point* of the control arm, not a
falsification. The measure half reads `spi_chip_busy_poll_bytes` and, when it
is 0, prints **"THE POLL IS DISABLED … the counters are 0 by construction …
this is the CONTROL arm"** and suppresses the "hypothesis falsified" wording
entirely. Read the **throughput** and the **IRQ rate** in that arm; the
chip-BUSY counters there carry no information.

**Restore path if the cycle produces a bad boot.** The pre-install modules
are on the board at
`~/halow/alta-pi/morse-before-busy-poll-20261028-222127.ko` and
`~/halow/alta-pi/spicc-before-busy-poll-20261028-222127.ko`, and the tree's
pre-install `spi.c` is at
`~/halow/morse-0.20260728-mm6108/spi.c.bak-20261028-222151`. Copy them back
over the installed modules and cold-cycle once more. Note that a
power-cycled board has taken **hours** to re-associate on this link before,
so "no radio for 10 minutes" is not yet a failure.

**What this cycle actually tests: one variable.** The chip-BUSY wait
backport is new to the board. The DMA-tail aliasing fix is **not** — the
board's *installed* controller module already carries it
(`spi-meson-spicc-fast.ko`, SHA-256 `5cd737ff…`, installed and soaked on boot
`961e8adf`), and the ~15 % uplink FCS corruption was measured with that fixed
module already in place. Shipping the source file again therefore adds no new
variable; it exists to stop `install.sh` (which unconditionally rebuilds and
reinstalls `spi-meson-spicc-fast.ko` from `$SRC`) from **regressing** a
working module, because the fix was missing from this repository's source.

Correction to that reasoning, made after the board came back: the fix was
absent from **git** but was **never missing from the board**. The board's
installed `spi-meson-spicc-fast.c` already hashed to `55d0debd…`, identical
to the corrected file, and the board's own tree copy of `spi.c` was
byte-identical to the pre-port `morse-spi.c` (the two board copies differed
only in one comment). So the regression risk was real for a **fresh clone**
— `install.sh` rebuilds the controller unconditionally from `$SRC` — but it
did not materialise on this board, whose controller was already correct.

| Change | New to the board? | What to look for |
|---|---|---|
| Chip-BUSY wait backport (`morse-spi.c`) | **yes - the only variable** | The **failed-CMD53 count at `fn=1 0x6050`** and the three chip-BUSY counters move |
| DMA-tail aliasing fix (`spi-meson-spicc-fast.c`) | no - rebuild of the already-installed fix | The installed controller's `.ko` hash is recorded, so the build that ran is known. It is **not** a control: the rebuild changes the hash by construction, and a change in the FCS fraction is the backport's own effect, not evidence of a wrong module |

Read the three signals separately, not as one:

- **chip-BUSY `waits` / `polls` / `timeouts`** - did the wait engage at all?
  Compare the **delta over the 40 s upload**, not the absolute value: the
  absolute counters also include the CMD53 writes of the firmware upload at
  boot, so a non-zero absolute `waits` cannot be attributed to the load test.
- **AP-side FCS fraction** - the busy poll's own effect. It is strongly
  **TX-power dependent** (0.45 % at 12 dBm versus 14.2 % at 28 dBm), so it is
  a poor module-identity control and a drop in it is a **success** signal,
  not a warning.
- **installed `.ko` hashes** - which module actually ran.

The baseline above sharpens both readings. `waits == 0` falsifies the
busy-poll hypothesis cleanly. And because the storm is **16,800/s at idle**
versus **2,900/s under load**, the backport cannot be the storm's mechanism —
so a null storm result is the expected outcome, not a surprise, and the storm
needs a different fix (the card-status path or the board's GPIO bias).

The DMA-tail aliasing **cannot** explain the uplink corruption on its own:
the corrupted frames were observed with the fixed module already running, so
the fix is not the missing piece. That is a statement about the mechanism,
not about the FCS fraction being a control.

The aliasing defect itself is `meson_spicc_unpad_data()` copying
`spicc->words` words when only `spicc->words - spicc->words_remain` had
actually been received, so the PIO tail of the shared buffer was handed to the
chip with stale content. That was a direct mechanism for the symptom it was
found against, and it remains a latent hazard for any build made from a tree
without the fix — but it is not the cause of the ~15 % uplink FCS failures
seen with the corrected module installed. The source-level defect was
reproduced in a local harness and the corrected module was installed and
soaked; what had never happened is the fix being *committed*, so the recorded
history is not reproducible from this tree.

The per-interface `iw dev wlan0 set txpower` probe was not a valid power test:
interface readback stayed at 12 dBm even after requesting 28 dBm or auto.
PHY-level `iw phy phy1 set txpower` changed the radio-wide `user_power` and
`power` values; the temporary 12 dBm test above was followed by PHY auto.

**The uplink asymmetry is on the Alta's transmit side, and the two ends'
rate tables now show it directly.** Both ends run the same driver
(`rel_mm6108_2_0_1_2026_Jun_11`) and the same firmware, on the same 4 MHz
channel, with the AP at 27 dBm and the Alta at 28 dBm, so the channel is not
the variable. The per-peer rate tables give:

| Direction | Rate table | Row (marker) | Success |
|---|---|---|---|
| AP → Alta (downlink) | AP's table for `a8:dd:9f:4d:c6:b1` | MCS7 (index 47, `A`) | 24,254/26,826 = **90 %** |
| Alta → AP (uplink) | Alta's table for `a8:dd:9f:4d:c6:17` | MCS3 (index 23, `A`) | 102,287/123,231 = **83 %** |
| Alta → AP (uplink) | same | MCS2 (index 17, `B`) | 35,112/36,515 = **96 %** |
| Alta → AP (uplink) | same | MCS4 (index 29, `L`) | 2,109/5,014 = **42 %** |

`A` marks the controller's carried rate (`best_tp`). The AP carries MCS7
toward this station at 90 % success; the station's carried rate toward the AP
is **MCS3 (index 23) at 83 %**, with MCS4 (index 29) failing 58 % of attempts.

**The binding constraint was thought to be the host TX page path** — *superseded,
and now retired with arithmetic rather than inference.* The Alta's
own `mmrc_table` lists 4 MHz SGI MCS3 at **`max` 7.80 Mbit/s** (read live:
the average is the last number on the row), roughly
2x the 2.88–2.92 Mbit/s the uplink actually delivers, and the 12 dBm arm
reached the same 2.88 Mbit/s with a clean RF margin (24 FCS failures in 5,329
received frames). The radio therefore has headroom that is not being used, and
the station pushes only ~250 TX pages/s with one skb per page
(`morse_pageset_write`). That page rate was taken to be what sets the ceiling.
**Later measurement shows otherwise:** 227 pages/s at 1,360 B per page is
**688 µs of a 4,406 µs page interval — 15.6 % SPI bus duty** — and the TX
queue stops on only **1.6 %** of page writes. Neither the 16 MHz clock nor the
page handoff is the constraint. **The earlier conclusion here — that the
host's 84 % of wall clock was "waiting on the chip, i.e. on airtime", with
the ceiling in the air/MAC — is superseded:** that 84 % is now measured to be
**the storm's register reads interleaved with the payload's**, not idle
airtime. The storm's reads occupy 41.3 % of the window exclusively under
load and ~92 % of payload transfer time has storm reads inside it. See "The
bus is not the ceiling" in the RESULT block above and the bus-occupancy
section.

**The corruption is on the Alta's transmit path.** During an upload the AP
counted ~1,700 `RX MPDUs with FCS fail` per 40 s while `RX signal field
error` stayed at ~30 — the preamble and signal field decode, so the RF link
is intact and only the payload is corrupted. The Alta's own
`Invalid checksum: 0` and `RX invalid byte count: 0` describe its **receive**
path and say nothing about the frames it transmits. The candidates are the
host-to-chip write (`morse_pageset_write` → `morse_pager_hw_page_write`), the
TX calibration (the untested BCF swap), or the chip's own TX side; a TX
EVM/calibration fault fits the same observations, since MCS4 fails at every
power tried. `morse_pageset_write` is a **candidate, not a proven culprit**,
and the BCF swap is the test that discriminates it.

**A four-arm PHY-level power sweep was run and then discarded.** Its own
capture recorded `applied: false` for every arm and produced negative rate-table
deltas (the table's cycle counter reset between arms), so neither its per-arm
throughput nor its per-MCS percentages can be defended and **none of its
numbers may be quoted**. Two measurements from it survive because they come
from separate, self-consistent captures: **2.77 Mbit/s at 28 dBm** and
**2.88 Mbit/s at 12 dBm** (PHY-level, `iw phy phy1 set txpower fixed`,
readback-confirmed). Across that 16 dB range the throughput barely moved
(2.77 vs 2.88) while the AP's FCS failures fell from ~1,700 to 24 in 5,329
received frames. Better RF and worse RF gave the same throughput, so **RF
quality is not the limiter**. Note that the 12 dBm arm's MCS7 row read 6/7 in
the *interval* columns; the 96.7 % figure for that row is a cumulative total
and does not describe the window, exactly the trap described above.

**The SPI clock differs by 3.1x between the ends, and the bus *bandwidth* is
not what binds — but the per-page handshake cost, which the clock does affect,
has never been isolated.** The Alta runs `spi_clock_speed=16000000`; the AP
leaves the parameter at 0 and therefore uses its device-tree value of
50,000,000 Hz. `MAX_SUPPORTED_SPI_CLK_SPEED` is 50 MHz (`morse-spi.c:150`), so
50 MHz is supported. Measured bus duty during upload was ~23 %, so raw bus
bandwidth is not saturated. That does **not** exclude the clock: each TX page
costs a fixed number of transfers, and at 16 MHz their fixed per-transfer
overhead (~22 us plus a per-byte slope) is a large share of a ~4 ms page
budget. The page-rate difference runs the same way — the Alta pushes ~250 TX
pages/s while the AP pushes ~490 RX pages/s — but separating a clock effect
from a per-page protocol cost needs the `pagesets` debugfs, which this driver
build does not expose (`CONFIG_MORSE_DEBUGFS` is off). Raising the clock is
therefore the cheapest discriminating test of the host-bound hypothesis, but it
is **unproven** and needs a cold power cycle.

**`/dev/morse_io` performs no address validation.** The character device's
read path (`uaccess.c:119`) calls `morse_reg32_read` → `request_mem_access`
with the caller's address unchecked, so an address outside the chip's register
map is issued as a real bus transaction. **Only read addresses from the
driver's `MORSE_REG_*` map** (`hw.h:41-48`, `mm6108.c`).

**Status: the Alta was unreachable at the end of this session, cause not
established.** After the power sweep completed and its restore ran, the station
stopped responding on **both** IPv4 and IPv6 while remaining associated at the
MAC level, with the AP's `rx bytes` frozen at 234,144,644 and `inactive time`
climbing past 150 s: the radio went silent. A read of the unmapped address
`0x1000` through `/dev/morse_io` preceded this, but that read **completed and
returned a value**, and the full four-arm sweep and its restore ran afterwards,
so the read cannot be shown to be the cause. Candidate causes not yet
separated: the unmapped-address bus transaction, the repeated PHY-level
`txpower` transitions, the sweep's load itself, or an unrelated radio fault.
The AP's radio remained healthy throughout.

**The wedge is finer-grained than "the radio is silent".** The AP logged
`AP-STA-POLL-OK` from the station every ~5 minutes throughout, and the
station's `connected time` never reset, so the chip was powered, associated
and answering at MAC level the whole time. But **not one data frame crossed
the radio**: the AP's per-station `rx bytes` stayed at exactly 234,144,644 and
its firmware `RX total` at 1,642,366 across 15 s samples and over an hour,
while the AP's own 2.4 GHz uplink and firmware counters advanced normally. The
station's IPv4 and IPv6 addresses were unreachable and the AP's neighbour entry
went to `FAILED`. So the radio and chip MAC were alive and the **host-to-chip
data path was dead** — consistent with the shared SPI bus mutex never being
released, and not recoverable without resetting the board.

**An AP-side deauthentication does not recover it.** `hostapd_cli_s1g -p
/var/run/hostapd_s1g -i wlh0 deauthenticate a8:dd:9f:4d:c6:b1` was accepted
(`OK`, `AP-STA-DISCONNECTED` at 03:58:41, `deauthenticated due to local deauth
request`), which removed the stale station entry. The station then did **not**
re-associate, because a station whose host-to-chip path is wedged cannot
re-authenticate. This is AP-side only and touches no driver, so it is safe,
but it is not a repair: it only clears the stale entry. Note that this AP
instance does **not** carry the client-watch ladder documented in
`docs/CODEMAPS/dependencies.md:33` — there is no `/var/lib/halow-diag`, no
`client-watch` script and no related timer here — so that repair path is
unavailable on this board.

Its last known configuration state was: PHY txpower restored to automatic
(28 dBm), IRQ 44 affinity restored to `0-5`, and the power-probe systemd timers
stopped. Verify that state and the boot-health gate (0 `dm_read failed`/
`reg32_write failed` in the first 60 s) after the next cold power cycle before
measuring again.

**Final state 14 h later (2026-10-28 18:14): the board had not returned.** It
is absent from the AP's station table, its IPv4 and IPv6 are unreachable, the
AP has no DHCP lease or ARP entry for it, and its HaLow `RX total` advanced by
only 20 frames in 14 h. It is not on the 2.4 GHz network either. The board
was no longer on the air by then — the deauthentication above was issued some
14 h earlier and the station never re-registered. A powered-off board, a
wedged radio and a failed boot are indistinguishable from the AP side, so
which of the three it was cannot be determined from here. The AP's own log ring
had rotated past the association events by then, so the 14 h window is not
reconstructible from the AP.

**After a user power cycle (2026-10-28 18:38–18:45): the station still never
transmits a frame.** The AP is healthy throughout — beacons advancing
(1,693,278 sent, `Beacons TX failed count: 0`), `state=ENABLED`, the interface
UP, `morse_cli channel` still reporting the original 4 MHz / 2 MHz / index 1
and `hostapd_s1g` still reporting `s1g_bw=4` — but the AP's firmware
`RX total` stayed frozen at **1,642,387 across more than 90 s of continuous
watching**, with zero stations in the table and no `AP-STA-CONNECTED` event.
The board is on neither the HaLow nor the 2.4 GHz radio. **The station is
not scanning, not associating, and not transmitting anything at all.** A board
that reaches the point of sending beacons and probe requests would show up as
an RX increase on the AP; zero RX means the radio never came up or never
associated. The next check must therefore be on the board itself — its kernel
journal for the boot-health gate, whether `morse` bound to `spi1.0`, and
whether `wpa_supplicant` started and attempted to associate — not on the AP.

**Still absent 3 h later (2026-10-28 21:43).** The AP's `RX total` moved by
one frame in that time (1,642,387 → 1,642,388), no station entry exists, and
the board answers neither its old IPv4 lease nor its IPv6 link-local. Sweeping
the AP across 24 channel/bandwidth combinations (1 MHz indices 1/9/17/25/33/41
at operating BW 2/4/8 MHz) produced **no frames at all**. So the board is
**not on the air in any channel the AP can tune to**; from the AP side a
powered-off board, a wedged radio and a failed boot are indistinguishable, so
the next step is to power it on and read its console. The AP was left exactly
as found (4 MHz / 2 MHz / index 1, `s1g_bw=4`, 0 beacon failures,
`health check: success`, 2.4 GHz uplink at MCS7).

**The board was never changed.** The `spi_clock_speed` edit was never applied
to it — it still carries 16 MHz — and no BCF, `spi_use_edge_irq`, or module
change was made. The 16 MHz baseline for comparison is already recorded
above: **2.77 Mbit/s at 28 dBm** and **2.75–2.88 Mbit/s at 12 dBm**.

**Methodology caveat for the next measurement — RESOLVED 2026-10-28/29.** The
historical baselines (5.67 Mbit/s downlink, 2.65 Mbit/s uplink, 30 s, 256 KiB
window) were taken with **iperf3**, and this session's runs also used
**iperf3**: the AP has **both** `/usr/bin/iperf` (2.1.9) and `/usr/bin/iperf3`
(**3.22**, installed 2026-10-28 06:10), and every run reported here in the
iperf3 interval format (`[ 5] 0.00-30.09 sec ... receiver`). **The two are
directly comparable and the earlier "this session used iperf2" caveat is
withdrawn.** The one real caveat that remains: the *first* run of that
session reported `2.50 MBytes 1.56 Mbits/sec` over a 13.4 s window, which is
slow-start and a truncated tail — it was superseded by the 40 s and 62 s runs,
and only runs of **≥ 30 s with a 256 KiB window** are comparable.

**Expected bandwidth, and the configuration gap that explains the gap to it
(2026-10-28).** The IEEE 802.11ah 1-spatial-stream PHY rates (Table 1; 4 MHz is
twice the 2 MHz column) are:

| MCS | Modulation/coding | 1 MHz | 2 MHz | 4 MHz | 8 MHz |
|---|---|---:|---:|---:|---:|
| MCS0 | BPSK 1/2 | 0.30 | 0.65 | 1.30 | 2.60 |
| MCS1 | QPSK 1/2 | 0.60 | 1.30 | 2.60 | 5.20 |
| MCS2 | QPSK 3/4 | 0.90 | 1.95 | 3.90 | 7.80 |
| MCS3 | 16QAM 1/2 | 1.20 | 2.60 | 5.20 | 10.40 |
| MCS4 | 16QAM 3/4 | 1.80 | 3.90 | 7.80 | 15.60 |
| MCS5 | 64QAM 2/3 | 2.40 | 5.20 | 10.40 | 20.80 |
| MCS6 | 64QAM 3/4 | 2.70 | 5.85 | 11.70 | 23.40 |
| MCS7 | 64QAM 5/6 | 3.00 | 6.50 | 13.00 | 26.00 |
| MCS8 | 256QAM 3/4 | 3.60 | 7.80 | 15.60 | 31.20 |

The board's own `mmrc_table` is the authority to read, and its `max` column
sits below these PHY numbers by its own overhead model: on boot `b8bf5207` at
4 MHz SGI it lists MCS2 **max 5.85**, MCS3 **max 7.80**, MCS4 **max 11.97**
Mbit/s. (**`max` is a per-boot, per-row value** — index 23 read **7.32** on
boot `f74ca13f` and **7.80** on `b8bf5207`, and index 16 read **4.86** and
**4.69** — so **read it live in the window being measured**, never from a
remembered constant.) So the **4 MHz channel's PHY ceiling at MCS7 is
13 Mbit/s** and its practical TCP payload is in the 8–9 Mbit/s range; the
historical 5.67 Mbit/s downlink is a legitimate result for MCS6–7 on 4 MHz.

**The configuration gap: the link runs a 4 MHz operating bandwidth.** The AP
reports `Operating BW: 4 MHz` with `Primary BW: 2 MHz`, and its
`/var/run/hostapd-phy0-wlh0.conf` sets `channel=24`, `op_class=70`,
`s1g_prim_chwidth=1` (Morse's own spec: `0 = 1 MHz`, `1 = 2 MHz`),
`s1g_prim_1mhz_chan_index=1`, `s1g_capab=[SHORT-GI-ALL]` — and **no `s1g_bw`
key at all**. `hostapd_s1g` supports `s1g_bw` (it is in the binary), so the
operating bandwidth is falling back to a default of 4 MHz. That default is the
direct reason the ceiling is ~13 Mbit/s PHY rather than ~26 Mbit/s at 8 MHz,
and why the practical target is 5 Mbit/s rather than 10.

**The chip supports 8 MHz, but `hostapd_s1g` cannot configure it.**
`morse_cli -i wlh0 channel -c 914000 -o 8 -p 4 -n 1` was **accepted** on the
AP and the chip reported `Operating BW: 8 MHz / Primary BW: 4 MHz`; the
original 4 MHz / 2 MHz setting was restored immediately afterwards. The
driver implements 8 MHz — the module contains the string "RTS disabled for
8MHz operating bandwidth" and an `enable_rts_8mhz` parameter. But the
**hostapd path cannot reach it**: parsing a config with `s1g_bw=8` fails with
`Line 10: unknown configuration item 's1g_bw'`. Probing each key against this
build's parser gives the exact accepted set:

| Key | This build |
|---|---|
| `s1g_capab` | accepted |
| `s1g_prim_chwidth` | accepted |
| `s1g_prim_1mhz_chan_index` | accepted |
| `s1g_bss_color` | accepted |
| `s1g_bw`, `s1g_chanbw`, `s1g_freq` | **unknown** |
| `s1g_max_mpdu`, `s1g_ampdu`, `s1g_max_ampdu_len_exp`, `s1g_basic_mcs_nss_set`, `s1g_traveling_pilots`, `s1g_short_guard_1mhz` | **unknown** |

So the operating bandwidth is **not** set by a hostapd key in this build — it
comes from the chip's **channelization scheme**, which `hostapd_s1g` derives
from `op_class` and the country. With `country_code=US` and `op_class=70` the
AP logs `channelization scheme 3`; every other operating class tested (71–76)
produced configuration errors under this config, so 70 is the only valid
choice here. The scheme is what fixes the 4 MHz operating bandwidth, and
`morse_cli` can override the chip's channel *after* the fact but the AP must be
restarted to re-derive the scheme. **Achieving 8 MHz therefore needs either a
channelization scheme that permits it in this firmware build, or a
`hostapd_s1g` that accepts the bandwidth key — a vendor-side change, not a
config edit.** Until that is settled, treat 4 MHz as the ceiling for this
pair.

**Two AP-side knobs that do work at runtime.** `morse_cli ampdu
{enable|disable}` exists and "must be run before association", and
`morse_cli maxampdulen [-r] [<bytes>]` sets the maximum A-MPDU length. Both
are runtime-tunable on the AP without a rebuild. The 8 MHz probe is also
constrained by the channel plan: only primary index 1 (914 MHz) was accepted
at 8 MHz, indices 9/17/25/33/41 all failed, so the usable 8 MHz block is
fixed by this channel.

**Expected vs measured, summarised.** For this link, at 4 MHz operating
bandwidth, 1 spatial stream, short guard interval:

| | Value | Source |
|---|---|---|
| PHY ceiling at MCS7 (4 MHz, 1SS) | 13.0 Mbit/s | IEEE 802.11ah Table 1 |
| PHY ceiling at MCS7 (8 MHz, 1SS) | 26.0 Mbit/s | IEEE 802.11ah Table 1 |
| Board's own model, MCS3 4 MHz SGI (idx 23) | **max 7.80** Mbit/s (`avg` 5.46 — empirical, not a denominator) | Alta `mmrc_table`, read live |
| Board's own model, MCS3 4 MHz LGI (idx 22) | **max 6.96** Mbit/s (`avg` 5.10) | Alta `mmrc_table`, read live |
| Board's own model, MCS2 4 MHz SGI (idx 17) | **max 5.85** Mbit/s (`avg` 4.10) | Alta `mmrc_table`, read live |
| Board's own model, MCS2 4 MHz LGI (idx 16) | **max 4.69** Mbit/s (`avg` 3.21) | Alta `mmrc_table`, read live |
| Historical downlink (iperf3, 30 s) | 5.67 Mbit/s | README status section |
| Historical uplink (iperf3, 30 s) | 2.65 Mbit/s | README status section |
| Measured uplink this session (iperf2, boot `f74ca13f`, 40–62 s) | 2.75–2.92 Mbit/s | this session |
| Measured downlink this session (iperf2, boot `f74ca13f`) | 3.09–3.84 Mbit/s | this session |

**This framing is superseded — the deficit is shared, not uplink-specific.**
The historical 5.67 Mbit/s downlink was measured on **MCS6–7**, not MCS3, so
comparing it to the MCS3 model row was never like-for-like. Measured on boot
`f74ca13f` (2026-10-28), **both directions deliver ~3.1–3.3 Mbit/s** —
uplink 3.08–3.16, downlink 3.19–3.28 — each on a different rate row, each
short of that row's own `max` (32–53 %, depending on the row, which
was not recorded per arm). **A TX-path-only defect cannot explain a downlink
that is equally degraded**, which demotes the host-to-chip TX page path from
"the binding constraint" and promotes a shared-path cause: the ~17,400/s IRQ
storm contending for the same SPI bus mutex the TX path needs. Note also that
the uplink has **not** changed (3.09 pre-port, 3.08–3.16 today) while the
downlink is well below its historical 5.67 — a downlink-side regression of
unknown cause, whose historical figure may not be comparable (different AP
state, 28 vs 27 dBm, unknown carried row). The 8 MHz operating bandwidth
would raise the ceiling for **both** directions, but it is blocked on the
AP's hostapd/driver combination, not on the Alta.

**The BUSY pin's level cannot be read from Linux on this board (measured
2026-10-28).** The DTS maps BUSY to **GPIOA_9 (gpio 58)**, and the debugfs
GPIO dump lists `gpio-567` (`mm610x_spi_irq_gpio`) — but **no `gpio-570`**.
Line 58 of the periphs bank is **not exported by any driver**, so
`/sys/class/gpio/gpiochip512/gpio58/value` and `.../direction` do not exist,
and the pin is absent from the pinmux/pinconf debugfs under the name
`GPIOA_9`. **The "read BUSY before trying the pull-up" test is therefore not
executable** — the pull-up has to be tried and the boot watched, or the pin
read with hardware (scope or meter).

What *is* readable already points the same way. The DTS's own comment says
these pads default to a **60 kΩ pull-down**, and the overlay's pull-up group
covers **GPIOA_1** (RESET_N) and **GPIOA_6** (SPI_INT) but **not GPIOA_9**
(BUSY) — so BUSY sits on a pull-down while the card may drive it open-drain.
And `gpio-567` (SPI_INT) idles **`lo`** despite *being* in the pull-up group:
the card is holding the open-drain line asserted while its own status
registers read 0. That is the storm's signature, and it is why the pull-up on
BUSY is the next candidate — but it must be tried, not assumed.

**The BUSY pin is still biased the wrong way — the likely root of the interrupt
storm (2026-10-28).** The overlay's own comment already names the mechanism:
"These pads default to a 60k pull-DOWN on the Alta … the open-drain active-low
SPI_INT would read asserted all the time (an interrupt storm)." The fix
applied was a pull-up on **RESET_N (GPIOA_1) and SPI_INT (GPIOA_6)** — but
**BUSY (GPIOA_9, gpio 58) was left with its default 60 kΩ pull-down**, and
BUSY is likewise an open-drain output from the card. On the AP the equivalent
pin idles high and the AP's device tree carries a `morse_busy` node (although
this driver build never claims it, and the AP's IRQ line idles high). The
Alta's `pinconf-pins` confirms the asymmetry: `pin 55 (GPIOA_6): input bias
pull up` while `pin 58 (GPIOA_9)` keeps the SoC default pull-down.

This is consistent with every measurement: the Alta's SPI_INT idles **low**
with `INT1_STS == 0`, `INT2_STS == 0` and both trigger status registers
reading 0 — no chip event is pending, yet the line is asserted — while the
AP's line idles **high** and its IRQ rate is ~36/s against the Alta's
~16,600/s. A permanently-low open-drain line that no register state
corresponds to is exactly what a wrongly-biased open-drain pin produces.

**Candidate fix, unproven and unapplied.** Add GPIOA_9 to the pull-up group
in `halow-hc01p.dts:57` (`groups = "GPIOA_1", "GPIOA_6", "GPIOA_9";`) so BUSY
is not held down, and check whether the IRQ storm disappears and the IRQ
line idles high. Two cautions: (a) the pin's true function on this card must
be confirmed — if the card drives BUSY low *while busy*, a pull-up changes the
idle level but not the signalling, whereas if the card never drives it at all
the pull-up is the whole fix; (b) the overlay's own history records that
pull-down on this board has already caused a storm and that GPIOH_6 (native
SS0) must not be claimed as `gpio_periphs`. This needs a cold power cycle to
apply (the overlay is installed by `install.sh` and the driver must never be
reloaded live), and it is **not** the same fix as `spi_use_edge_irq=1`: that
one masks the symptom by edge-triggering a low line, which on a permanently
low line would silence the radio entirely.

**Verifying that a raised SPI clock actually took effect.** The probe log line
`morse_spi spi1.0: clock=%d MHz, delay bytes=%d, max block count=%d`
(`morse-spi.c:1786`) prints `spi->max_speed_hz` — the **request** — not the rate
the clock tree actually delivered. This SoC resolves the request through a mux
plus two dividers, so a silent round-down prints "clock=50 MHz" exactly as a
successful 50 MHz would. **That log line cannot prove the clock moved.** Two
checks that can:

- `cat /sys/kernel/debug/clk/clk_summary | grep -i spicc` — the achieved rate
  for the controller's clock. **Read it while traffic is running**: the
  controller's divider is only valid while the controller is initialised, and
  `meson_spicc_pow2_recalc_rate` returns 0 when `host->cur_msg` is unset
  (`spi-meson-spicc-fast.c:1367`), so an idle read reports 0 rather than a
  rate. The node is `CLK_GET_RATE_NOCACHE`, so it reports the live value
  rather than a stale one.
- The measured transfer times. The recorded medians at 16 MHz were 893 us for
  a 1205 B transfer and 400 us for 522 B, so at 50 MHz expect roughly 290 us
  and 130 us. A 1205 B median still near 893 us means the clock did not move,
  and the cycle's measurement is void.

A slower actual clock is not itself a hazard: the inter-block delay is derived
from the **requested** rate (`morse_spi_set_inter_block_delay`,
`morse-spi.c:1313-1315` — 250 delay bytes at 50 MHz), so if the tree delivers
less than requested each delay byte occupies more time and the inter-block gap
grows beyond the chip's 40 us minimum. The failure mode is over-delay, not
under-delay. Use both checks above; a null `clk_summary` is not evidence either
way, and only the transfer medians are conclusive.




**Caveat.** The 200 B arm ran at 33% loss, so its pages/s reflects the driver
sending into a saturated PHY, not a clean host-cost measurement; it reproduced
anyway, but treat the fixed term as approximate. The 800 B and 1400 B arms are
under 1% loss and are the reliable points.

Tunables tested against this, all flat: `tx_status_lifetime_ms` at
15000/2000/1000/500/250 ms gave 3.12-3.18 Mbit/s, and `max_txq_len` at
32/64/128/256 gave 3.10-3.13 Mbit/s. Stale-status flushes fell to near zero while
throughput did not move, retiring that hypothesis.











After two earlier failed boots, the operator reseated the HAT and replaced the
Seeed Studio HaLow card. Boot `f7e18c88-e23c-4011-8546-419df76d2881` loaded
the baseline module (`F6FAF26BBF4C459B89618F7`) and associated with the AP.
Both the card and seating changed, so the cause of the earlier failure cannot
be isolated.

During the first 60 s, the journal recorded 32 failed low-level CMD53 read
attempts, but no `morse_spi_dm_read failed` or `morse_spi_reg32_write failed`
messages. At 170 s, the shared retry counters were `recovered=55`, `lost=0`.
These are observations, not proof of long-term stability.

The replacement card's 4 MHz S1G width was observed in the Morse rate table.
Tests used IPv6 link-local addresses scoped to the AP bridge and Alta `wlan0`,
avoiding the separate 2.4 GHz route:

- AP → Alta: the receiver reported 60 bytes in the first 30 s and zero in
  the next 90 s; the client was terminated after 135 s. The radio remained
  associated. The shared `lost` counter increased from 0 to 21.
- Alta → AP: a 30 s test delivered 8.50 MiB in 32.0 s, or 2.23 Mbit/s,
  confirmed by both iperf endpoints. The shared `lost` counter increased
  from 21 to 43 during or around the upload. This is not a 10-minute test.

The kernel journal also recorded bulk-read failures and five register-write
failures during the later 600–800 s boot interval. Shared counters do not
identify the failing operation. Neither direction establishes a fix.

**Status-bypass experiment and DMA-tail defect.** On boot `8a96c8f6`, the
4 MHz link associated. The first 60 seconds contained 31 failed low-level
CMD53 reads, but no logged terminal bulk-read or register-write failure.
At about 84 seconds, the register-read counters were `recovered=33`, `lost=0`.

With the experimental bypass enabled, 887- and 1024-byte ICMP payloads passed
3/3, while 886 bytes failed 3/3. With strict status handling, 886 bytes
passed 3/3, while 887 and 1024 bytes failed 3/3. A subsequent bypass-enabled
retry remained inconsistent: 886 passed 3/3, 887 failed 3/3 and 1024 passed
2/3. An AP → Alta 64 KiB TCP transfer received only 1 KiB before an 18-second
receive timeout; the journal recorded repeated register-write failures.
The bypass was disabled, the baseline Morse module restored for the next boot,
and the bypass removed from the source and boot options. A CRC match from one
four-byte response does not establish that accepting an IDLE status is safe.

The controller has a separate, reproducible buffer-aliasing bug: for a
1199-byte transfer it DMA-transfers 1192 bytes and leaves seven for PIO.
Unpadding all 1199 receive bytes overwrote those seven pending transmit bytes
when TX and RX used the same buffer. A local harness using the driver helper
reproduced seven overwrites before the change and none afterward; the
no-remainder case and simulated remainders 1–7 also passed. This proves the
source-level defect, not that it caused the radio's observed errors.

The corrected controller module is installed at
`/lib/modules/6.12.73-g6b2d05eda916/updates/spi/spi-meson-spicc-fast.ko`
(SHA-256 `5cd737ff9005fdb330f7d05f0d360455e883be99582322368f8ef5f647a48625`).
The previous module is saved as
`~/halow/alta-pi/spi-meson-spicc-fast-before-dma-tail-fe903db4.ko`. The kernel
was built with GCC 14.2; this module built with GCC 14.3 and matching vermagic.
No HaLow modules were found in the inspected initramfs. Boot `961e8adf` bound
the controller and passed the tests above.
Do not reload either driver live; subsequent module changes require a cold
power cycle.

**Packet-size and trace evidence (GPIO-CS boot).** The AP captured two
1024-byte-payload echo requests on `wlh0`; neither appeared on the Alta's
`wlan0`. Both 768-byte-payload requests appeared and were answered. With a
`spi_transfer_start`/`spi_transfer_stop` trace on `spi1.0`, the failing
1024-byte ICMP exchange produced `fn=2`, block mode, two 512-byte blocks.
The shared transfer buffer contained a nonzero response byte and a later data
token in one 1199-byte transfer. Because TX and RX use the same buffer, a
post-transfer trace's TX field is not proof of the bytes sent on MOSI. Passing
and failing traffic both included two-block reads, so block count alone does
not isolate the cause.

The two preceding boots, using the experimental module
(`735B34DF8F6ABD108F19EFD`) and the baseline module respectively, returned
all-zero SPI responses and failed chip identification (`ret:-5`) before
firmware loaded. On the baseline failure the controller reported 22 transfers
without SPI errors or timeouts. The four SPI pins were muxed to the
controller; RESET_N and SPI_INT read high after the failed probe.

The baseline Morse module is loaded on the current boot. The earlier full-block
tail experiment remains disabled and its binary is saved as
`~/halow/alta-pi/morse-tailblk-735B34DF8F6ABD108F19EFD.ko`.

**GPIO chip-select comparison.** The native-CS boot used `spi1_ss0` without
`cs-gpios`. The upstream
[Meson SPICC driver](https://github.com/torvalds/linux/blob/v5.15/drivers/spi/spi-meson-spicc.c)
describes native chip select rising between FIFO bursts. GPIO CS was tested
as a framing hypothesis, not as a proven cause.

The GPIO-CS boot (`b341a425-3d57-4228-a85b-fe4bc1c19a00`) bound GPIOH_6
(GPIO 22, active low) as `spi1 CS0` and associated at 4 MHz. Clock,
controller driver, and Morse module remained unchanged. In the first 60 s,
41 low-level CMD53 reads failed, versus 32 on the native-CS boot. One bulk
read exhausted its retries at 187 s during idle.

The same scoped AP → Alta test returned 60 bytes in the first 30 s and zero
over the next 90 s; the client timed out after 135 s. The shared `lost`
counter rose from 1 to 21. This one comparison shows no download improvement
and does not establish the physical chip-select waveform.

The current `961e8adf` boot uses native CS. The native overlay is staged at
`/usr/local/lib/halow/halow-hc01p.dtbo`; the GPIO-CS candidate remains at
`~/halow/alta-pi/halow-hc01p-gpio-f7e18c88.{dts,dtbo}` and the native backup
at `~/halow/alta-pi/halow-hc01p-native-b78d4611.dtbo`. Do not reapply an overlay
or reload `morse` live.

The following boot record describes an earlier wedge. The correlation with
`spi_inter_block_delay_bytes=64` does not explain the all-zero probe failures.

The per-boot record, with settings:

| boot | `inter_block_delay_bytes` | bulk-read retry | padding | what ran | first-60 s failures | outcome |
|---|---|---|---|---|---|---|
| 01:06 | 0 (driver default) | code absent | 0 | 10-min upload | 0 | **2.11 Mbit/s, never removed** — 9,130 read failures over 29 min, every one recovered by the register-read retry (`lost=0`) |
| 04:50 | 64 | 4 | 0 | AP restart + upload | (erroring from 15 s) | removed ~85 s |
| 05:06 | 64 | 4 | 0 | upload | 21 | removed 293 s |
| 05:17 | 64 | 4 | 64 | nothing deliberate | — | removed 85 s |
| 05:54 | 64 | 4 | 0 | nothing deliberate | 19 | removed 144 s |
| **06:12** | **0 (driver default)** | **0** | 0 | 5 min idle, then 10-min upload | **0** | **2.08 Mbit/s, 150 MB, never removed; AP counters 164 MB** |

The 06:12 boot is the reproduction. It restored the 01:06 configuration —
`inter` back to its default and `spi_dm_read_retries` 4 → 0 (the 01:06 code
predates that retry entirely) — and matched the 01:06 boot on every
measure: gate 0, no removal through 5 min idle (105 retried reads,
`lost=0`), then a full 10-minute upload at 2.08 Mbit/s with the AP's own
HaLow byte counter confirming 164 MB received.

**The retry was then isolated on the same card, live:** `spi_dm_read_retries`
is runtime-writable, so it was set back to 4 on the healthy 06:12 boot and
left idle for 5 minutes — no removal, `lost` unchanged (699), 113 more reads
recovered. The bulk-read retry was present in every wedging boot and is
harmless on its own, which leaves **`inter=64` as the isolated cause.**

`inter=64` was forced at 01:47 to chase the download problem (it moved 10 MB
and then wedged) and was carried on every boot afterwards. It changes the
write path — `cmd53_write` appends that many bytes after every block — and
block-mode reads. Every boot with it wedged within 85–293 s, including one
with no deliberate load. **Leave it at the driver default.**

The earlier conclusions "the card is marginal" and "1 in 5 boots is clean"
were wrong: they were drawn before the clean boot's configuration had been
checked, and the 05:17 boot additionally had padding 64. Retracted.

**Throughput investigation (boot 07:04, 4 MHz channel):** shortening
`tx_status_lifetime_ms` changed the measured AP receive counter rate.
The mechanism and the cause of missing TX statuses remain unverified.

The rate controller reported MCS 7 with 104,070 successes in 108,595 attempts;
CPU snapshots showed idle capacity. BBR and lower transmit power were slower
in the recorded runs, and an 8 Mbit/s offered UDP run yielded approximately
3.08 Mbit/s in the AP receive counter. Those observations alone do not rule
out air, CPU, SPI, or TCP limits.

The cumulative `page_stats` included 21,095 stale TX status flushes,
188,399 data transmissions, and 4,107 queue stops. These counters suggest
an area to investigate, not a proven cause for the throughput ceiling.
A late status with no matching pending packet is skipped in the observed
code path; this does not establish that the 250 ms timeout is safe for all
traffic or firmware timing conditions.

Measured live, AP-side `wlh0` byte counters, 60 s each:

| `tx_status_lifetime_ms` | `spi_dm_read_retries` | AP rx (Mbit/s) |
|---|---|---|
| 15000 (default) | 0 | 2.38 |
| 15000 | 4 | 2.25 (lost/min 99 → 31; stale rate unchanged) |
| 2000 | 4 | 2.70 |
| 1000 | 4 | 2.91 |
| 500 | 4 | 2.98 |
| **250** | **4** | **3.07 (+29 %)** |
| 500 | 8 | 2.78 |
| UDP, 8 Mbit/s offered | 4 / 250 ms | 3.08 |

`tx_status_lifetime_ms=250 spi_dm_read_retries=4` remains in the board's
`morse-debug.conf`. The upstream lifetime default is 15 s; the 250 ms setting
is an experimental mitigation, not a validated long-term setting. The rates
above are single 60 s counter measurements rather than repeated,
receiver-confirmed benchmarks.

**Why statuses go missing — open.** Increasing bulk retries reduced the
shared lost-read counter in one comparison, but the stale-status count remained
high. The counters and measurements do not establish how many stale statuses
were caused by failed page reads, FIFO handling, firmware, or other causes.

The repo's `morse-spi.c` contains an experimental `spi_block_mode_tail`
parameter, disabled by default. Its full-block read can extend past the
requested chip page; the fallback only handles reported errors. **Do not
enable it** until page/window bounds and byte-exact results are verified for
the affected read paths. A zero checksum-error count alone is not sufficient.
The known-working locally modified source is saved on the board as
`~/halow/morse-0.20260728-mm6108/spi.c.pre-tailblk`; `install.sh` also
creates dated source backups.

## Boot health gate

**Check the first 60 s of the kernel log before running any traffic.** A boot
is only usable if it starts error-free.

```sh
# monotonic timestamps - the wall clock is unreliable early in boot
journalctl -k -b -o short-monotonic | grep -E "dm_read failed|reg32_write failed" \
  | sed 's/^\[ *//; s/\].*//' | awk '$1 < 60' | wc -l
```

Must be 0. Use `--no-pager` and compare against `journalctl -k -b` only —
`--since "-3min"` spans boot boundaries and mixes in the previous boot's
failures.

Observed on 2026-10-27 (boot 05:06, `gap=0`, fresh modules): **21 failures in
the first 60 s**, then 38 / 39 / 34 / 27 in each following minute. The radio
stayed up for 293 s and was then removed during an upload test
(`Morse SPI device removed` → `Restarting HW` → CMD63 `-61` on re-probe).

Profile for that boot: 141 `dm_read failed -71`, 3 `reg32_write failed
(-71)`, 15 `reg32_write failed (-95)`, 1 device removal. **Reads fail
throughout; writes only at the end**, when the chip had already stopped
answering.

**This boot did not pass the gate**, so the upload it ran is **not** a
clean-baseline result: the test was launched before the accurate count was
obtained. The 2.11 Mbit/s / 10-minute figure above comes from the earlier
boot (02:54) that *was* error-free for its first 60 s. The fresh modules have
**not** reproduced a 10-minute upload.

### Where the failures actually are

Counting the failing **CMD53 attempts** by address (this boot). Note the two
different counters: 1,750 failed *attempts* (each retry logs one line) versus
141 `morse_spi_dm_read failed` *logical* read failures, and 21 distinct
`reg32_write`/error lines.

| failed attempts | read |
|---|---|
| **1,750** | `fn=1 0x00006050:4` |
| 130 | `fn=2 0x000048e0:72` |
| 96 | `fn=2 0x000046e0:1` |
| 76 | `fn=2 0x00005a30:1` |
| 50 | `fn=2 0x000048e0:88` |

`0x100a6050` is `MM6108_REG_INT_BASE` (`mm6108.c:21`), wired as
`.irq_base_address` in the register map — the chip's **interrupt base
register**. The driver reads it at high frequency, so failures concentrate
there. This is a 4-byte *status* read, not data traffic; the bulk page reads
(`fn=2`) fail far less often and the write path is nearly clean.

The captured dumps show the chip's reply byte at a **fixed offset 3** in
every dump (`ff ff ff 04 ff ff ...`), with one instance of `0x08`. The reply
arrives, it is not `0x00`, and the driver treats it as a protocol error.

**The logged count does not identify byte or block mode.** The byte-mode
branch logs a byte count, but the block-mode branch logs a number of 512-byte
blocks using the same field. Earlier claims that every failure was a short
byte-mode read, or that block reads never failed, are unsupported. In the
replacement-card test, a failed 140-byte tail was followed by retries logged
at an address 1024 bytes earlier with count 2, consistent with two-block
reads; the log does not explicitly record the mode.

`morse_spi_cmd53_read` lays the transaction out as command, an R1 response
window, then the data/token window. The reply is sampled before the data.

`spi_short_read_extra_bytes` (currently **0** here; the driver's own default
is **64**) extends that trailing window. It **cannot** turn an already
non-zero R1 into a valid one, because R1 is reserved *ahead* of the window it
extends. So this knob is **not** a fix for the `0x04` reply — it is a
diagnostic: if the failure rate changes, the chip's reply timing is sensitive
to the trailing window, which points at the *start* of the transaction (how
long the chip has to see the command) rather than the end.

**Padding A/B result (boot 05:17, `spi_short_read_extra_bytes=64`).**

**Reading the log fields correctly** — three traps here, all of which
produced wrong conclusions earlier in this session:

- `r=`/`b=` in `spi: cmd53_read ... r=0x... b=0x...` are the driver's own
  `mspi->register_addr_base` / `bulk_addr_base` (`spi.c:879-881`), **not**
  chip reply bytes.
- The `ret` field does **not** identify the failure kind for CMD53 reads:
  `morse_spi_cmd53_read` funnels a bad R1, a missing data token and a CRC
  failure all through the same `exit:` and returns `-EPROTO` unconditionally
  (`morse-spi.c:734-760`). `-61` (`ENODATA`) comes from other call sites
  (e.g. `set_address_base`), not from CMD53 attempts.
- `morse-badr1` dumps the whole 64-byte response window, and is only emitted
  when the **first non-0xff byte is non-zero** — so `0x00` can never be the
  reply in a dump, and counting `0x00` bytes anywhere in a dump means
  nothing.

With that reading, the padding-64 boot's 32 `morse-badr1` dumps have their
first non-0xff byte at offset 3 in 30 of them (offset 1 in 2), and the byte
is:

| reply byte | count | meaning |
|---|---|---|
| `0x04` | 27 | chip answered, status non-zero |
| `0x08` | 3 | chip answered, status non-zero (other bit) |
| `0x01` | 2 | chip answered, status non-zero (other bit) |

**No `0x00` and no `0xfe`.** The earlier "14 × 0x00" figure was an artefact
of grepping a fixed offset in the data window, and the "2 × 0xfe" was the
same artefact — there is no evidence of a bit-shifted reply in this boot.
(`0xfe` would have been meaningful: `find_response` returns `-ECOMM` "SPI
response bit shifted" for it.)

Observed counts, both boots:

| | padding 0 | padding 64 |
|---|---|---|
| failed `cmd53_read` attempts on `fn=1 0x6050:4` | 1,750 | 23 |
| `morse-badr1` dumps | 8 (saturated limit) | 32 |
| radio | up 293 s, then removed | up: firmware 11.5 s, params 12.46 s, associated 20.4 s, **removed 85.4 s** |

**Causation is undetermined.** The 1,750 → 23 comparison is confounded: the
padding-64 boot lived 85 s instead of 293 s, so it had far less time to
accumulate failures, and its 24,623 `ret:-61` lines are log entries emitted
*after* the address-window programming failed, not 24,623 independent
no-reply events. The `morse-badr1` dump limit (8 in the padding-0 boot) also
means that boot's reply-byte mix is not comparable.

**What is established:** padding 0 is the better setting on this board — the
chip keeps answering and the errors are recoverable by retry, whereas the
padding-64 boot died sooner with the address window unprogrammed.
**What is not established:** that padding fixes or causes anything. The reply
byte is `0x04` in both boots; the chip is answering with a non-zero status to
a short command, and why remains unproven.

**Also not established:** whether the 1,750 failures are 1,750 independent
register reads or a smaller number of logical reads multiplied by the retry
loop. The bulk-read retry code shares the `spi_reg_read_{recovered,lost}`
counters with the register path, so those counters cannot separate the two.
The address concentration is solid; the "one persistent logical read" reading
is not yet proven.

## Download: stalls at ~130 KB, does not wedge the card

Measured three times with `spi_inter_block_delay_bytes` at its driver
default — boots 01:07 (bg_70), 01:37 (bg_72) and 06:12 — and the result is
the same each time: **AP → Alta moves ~125–140 KB in the first 20–30 s,
then nothing**, with the radio staying up and no removal (06:12: 137 KB,
AP-side counter 215 KB, `wlan0` UP, 0 removals). That is the download
result under the working configuration.

The results below were taken with `inter=64`, which is now the known-bad
setting. They are kept as a record: with it, download moved 1–10 MB and then
wedged the card — more data, then a fatal failure, versus the working
config's early stall with no fatal failure.

Failure shape depends on the pre-transfer pause (`spi_pre_xfer_delay_us`):

| pause | outcome |
|---|---|
| 0 µs | chip locks up: `reg32_write failed (errno=-95)` → `Morse SPI device removed` |
| 200 µs | radio **stays present**; iperf stalls after ~2 min; 407 page-read failures, 0 bulk-write failures, 1 register-write failure |

At 200 µs the failure is no longer a lock-up, but no data flows either. The
download path is a driver-level problem (chip flow control / page handling),
not a parameter-tuning problem, and is not solved by this patch.

### Observed failure timeline (boot of 2026-10-27 04:50, gap=0)

| time | event |
|---|---|
| 04:50:15 | first `morse_spi_dm_read failed -71` (page read) |
| 04:50:15–04:51:12 | 31 page-read failures, 53 `reg32_write failed (errno=-71)`, 15 `(errno=-95)` |
| 04:51:12 | write failures become continuous |
| — | `Morse SPI device removed`, radio gone |

The **reads fail first**, then the writes. The `errno=-95` on writes is a
*consequence*: the driver returns it when it cannot program the chip's address
window, which fails because the chip stopped answering.

## Reconnect after AP restart: re-association works

Tested 2026-10-27. The AP is a Raspberry Pi Zero 2 W running `hostapd_s1g` on
the HaLow radio (`wlh0`).

1. `killall hostapd_s1g` then restart it on the AP.
2. The Alta re-associated and was reachable **within 10 s** (`ping` up, RTT
   5.6 ms, still on `giggahalow`).
3. The Alta kept its DHCP lease (`192.168.1.146`) across the AP restart.

**The reconnect itself works** — association, lease and ping all recover
automatically, with no intervention on the Alta.

The **upload** that followed the restart moved 2.29 MB in the first 20 s and
127 KB in the next 20 s, then the radio was removed
(`No such device (-19)`). **This is not attributable to the AP restart**: that
card was already failing from 04:50:15, ~15 s after boot and before the AP
was touched, and the driver re-probe failed with CMD63 `-61` at 04:51:45. The
reconnect was exercised on a card that had already begun erroring, so what
this test proves is the re-association, not a sustained transfer afterwards.

**Do not reload `morse` on the AP to simulate a restart** — that wedges the
AP's card and can reset the AP. Restart `hostapd_s1g` only.


### Driver tunables added (morse module)

In `morse-spi.c` (Morse Micro driver, version `0-rel-mm6108_2_0_1_2026_Jun_11`):

| parameter | default | purpose |
|---|---|---|
| `spi_reg_read_retries` | 4 | re-issue a failed 32-bit register read |
| `spi_dm_read_retries` | 4 (current config) | re-issue a failed bulk data (page) read |
| `spi_pre_xfer_delay_us` | 0 | sleep before every SPI transaction |
| `spi_post_write_status_bytes` | 4 | extra status bytes clocked after a CMD53 write |

Counters exposed read-only at
`/sys/module/morse/parameters/spi_reg_read_{recovered,lost}`.

`spi_pre_xfer_delay_us` **must be 0 at boot**: 50 µs and 200 µs both break the
radio's initialisation (CMD63 timeout, `ret:-61`). Set it at runtime after
`wlan0` is up, if at all.

## Do not do these

Recorded because each one was tried and each cost a power cycle or a crash:

- **Never `rmmod morse` / `modprobe morse` / warm-reboot the radio.** It wedges
  the card and can leave the host unreachable. Same rule as the Orange Pi AP
  (`docs/CODEMAPS/dependencies.md`).
- **Never reset the board through `/dev/watchdog`.** Tried on 2026-10-28 as a
  way to get the cold cycle remotely instead of by hand. The board was
  **armed, then went unreachable** — the AP's station `rx bytes` froze at
  101,538,060, `inactive time` climbed past 188 s, `ip neigh` went STALE on
  `br-lan` and FAILED on `phy1-sta0`, and both the IPv6 link-local and IPv4
  SSH paths stopped answering. **Whether the watchdog fired is still
  unconfirmed**, but the balance of evidence now points at *not* firing:
  - `status` read `0x8000` — that is `WDIOF_KEEPALIVEPING` **alone**. The
    active bit `WDIOF_ACTIVE` (0x0001) was **clear**, and
    `WDIOF_MAGICCLOSE` (0x0100) was **absent**, so the driver's
    `watchdog_release()` stopped the timer when the fd closed. The timer was
    therefore cancelled at close, not left running to expiry.
  - The AP's station entry kept its original association stamp
    (`associated at: 1793224590367 ms`) on every probe afterwards, so the
    Alta never re-associated — a reset is not visible from the AP side.
  - `echo 1 > timeout` was intended to disable magic close, but **`timeout`
    is the timeout attribute, not `magicclose`** — writing `1` to it would
    have set a 1 s timeout, and it was silently refused (it stayed at 30).
    Magic close was never disabled.

  The **leading candidate is the traffic wedge**: the full dry run had just
  pushed ~160 s of sustained traffic (120 s warm-up plus a 40 s upload)
  through the pre-port module immediately beforehand, and a wedge after
  sustained traffic is precisely the failure this investigation exists to
  fix. If that is what happened, it is a **reproduction of the bug**, not a
  side effect of the watchdog.

  **The decisive check is `/sys/class/watchdog/watchdog0/bootstatus`**, read
  as the first command after the board returns: a non-zero bit
  `0x0020` (`WDIOF_CARDRESET`) proves a watchdog reset, zero disproves it.

  Regardless of cause: **the only sanctioned reset is the physical power
  cycle**, and there is **no remote reset path** — the radio itself cannot
  be reset over the network (on the deployed mower the Alta's only route in
  is the HaLow link through the AP; on this bench the 2.4 GHz dongle
  reaches the shell but not the chip). Two traps worth recording: a probe
  taken 20 s after arming cannot distinguish a stopped timer from one
  still counting down, and a watchdog attribute write can fail silently or go to
  the wrong attribute — read it back, and check which attribute you are
  writing.

  **`halow-link-watch` cannot reboot this board.** The repo's
  `systemd/halow-link-watch.service` reboots a host whose link has been down
  for 10 min, which on the Alta would be exactly the forbidden warm reset —
  and a reboot it triggered would strand the radio (the radio is the
  deployed mower's only route in; on this bench the 2.4 GHz dongle would
  survive the reboot, but the radio would still come back without its
  address). It is safe here by construction: the unit carries
  `ConditionPathExists=/sys/class/net/halow0` and the script's default
  `HALOW_WATCH_IFACE` is `halow0`, while the Alta's radio is `wlan0` and its
  AP is `192.168.1.235` (the shed Pi's). It therefore cannot run on the Alta
  at all. Do not set `HALOW_WATCH_IFACE=wlan0` for it, or it would gain the
  reboot path it currently lacks.
- **Never unbind/rebind `spi1.0` under `morse_spi`.** It caused a kernel
  paging fault (Oops) in the driver's sync path on 2026-10-27; trace saved as
  `~/halow/alta/dmesg-20261027-0445-spi-unbind-oops.log` on the Alta.
- **Do not force `spi_inter_block_delay_bytes`.** The MM6108 needs 40,000 ns
  between blocks (`MM6108_SPI_INTER_BLOCK_DELAY_NANO_S`, `mm6108.c:77`); at
  16 MHz the driver computes that as **80 bytes**. Forcing 64 — *shorter*
  than the chip's requirement — wedged the card within 85–293 s on every
  boot it was present, one of them idle. Leave it at the driver default.
- **Do not add a boot-time delay anywhere in the SPI path.** Every attempt
  (`spi_pre_xfer_delay_us` 50/200, `spi_inter_block_delay_bytes` 128,
  `spi_post_write_status_bytes` 16) broke firmware upload at init.
- **On AP1, do not read `/sys/devices/platform/soc/soc:firmware/get_throttled`.**
  The attribute is deprecated and raises a kernel warning once per boot. On
  2026-11-07 that warning's dump went to AP1's 9600-baud serial console and
  took 6.8 s; the HaLow SPI transfers timed out (the driver restarted the
  radio) and the USB backhaul adapter dropped off the bus. `conloglevel=3`
  now keeps warnings off the console; use `vcgencmd get_throttled` instead.

## Install

**Not on an Alta that has the DKMS driver `morse-alta` (since 2026-12-06):** this directory's
`install.sh` builds the driver of October, 2.0.1. For a new board see "On another Alta".

Run `install.sh` as root with `MORSE_SRC` pointing at the Morse Micro source
tree. It builds and installs the patched SPI driver, the overlay, `morse.ko`
and `dot11ah.ko`, installs and enables `halow-overlay.service`, installs
`morse-debug.conf`, and runs `depmod`. A cold power cycle is required after.

```sh
MORSE_SRC=/home/ubuntu/halow/morse-0.20260728-mm6108 sudo -E sh install.sh
```

It selects the compiler by the kernel's major gcc version and fails closed if
none is found; pin `CC=` for a warning-free build against the exact release.

The overlay is applied once per boot by `halow-overlay.service`
(`DefaultDependencies=no`, `Before=network-pre.target`); udev loads `morse`
once when the overlay creates `spi1.0`.

## Configuration to install

`/etc/modprobe.d/morse-debug.conf` — the current file in this repository
(`hardware/halow/alta-pi/morse-debug.conf`), copied verbatim:

```
options morse spi_clock_speed=16000000 default_cmd_timeout_ms=3000 spi_dump_init=2 \
  spi_short_read_extra_bytes=0 spi_fail_dumps=32 spi_post_write_status_bytes=4 \
  spi_pre_xfer_delay_us=0 spi_dm_read_retries=4 tx_status_lifetime_ms=250 \
  spi_chip_busy_poll_bytes=8 spi_chip_busy_max_polls=200
```

The two `spi_chip_busy_*` options are the chip-BUSY poll added by the
backport in `morse-spi.c`. **Omitting them disables the poll**, so a boot
without them measures the pre-port behaviour and not the port. This
configuration is **untested**: the *chip-BUSY backport* has never been run on
the board, and has never been compiled against the board's own tree. (The
DMA-tail fix in `spi-meson-spicc-fast.c` is a different matter — it was
compiled, installed and soaked on the board; it was only missing from this
repository's source.) So the block above is "what to install", not "what was
measured". The last *measured* configuration is the same string without the
two `spi_chip_busy_*` options.

The HaLow address is DHCP-assigned and the radio's MAC is random per boot, so
**read the address at runtime** (`ip -4 -o addr show wlan0`), never hard-code it.
## AP-side wedge anatomy (2026-10-29)

When the Alta wedged at the end of the 2026-10-28/29 session, the AP's own
debugfs showed a silent peer loss distinct from any driver reload:

- `morse0` state **DOWN**, `Num assoc STAs: 0`, AID bitmap all zero.
- `mmrc_table_csv` = header only (the Alta's peer entry was gone).
- `skbq_mon` = all zero (per-peer queue view empty); earlier in the same
  boot it had held **294,876 frames** toward the Alta with Q Size 48/90.
- `page_stats` Data Tx **1,794,256** retained across the transition while
  Beacon Tx / Command Tx kept climbing → **no driver re-init**; the device
  dropped, it did not reload.
- Last morse dmesg line at AP uptime 197,910 s
  (`morse_skbq_mon_adjust ... Unexpected ctr`); nothing logged for the
  drop itself.
- MAC pairing confirmed: AP HaLow radio = `a8:dd:9f:4d:c6:17` (Alta's peer
  view), AP phy2-ap0 netdev = `8a:a2:9e:7d:49:e1`, Alta =
  `a8:dd:9f:4d:c6:b1`. The AP's morse device carries two source-MAC
  identities in `skbq_mon`.
- `set_channel` rc -32755 loop: 48 occurrences at AP uptime
  193,070–193,097 s, stopped ~15,600 s before the outage; pre-existing,
  not the trigger.

Conclusion: the wedge has an AP-side component — the AP's HaLow stack
silently lost the peer and took its device down without a logged event.
**This is the downstream consequence of the Alta's wedge, not a second
fault.** When the Alta's radio stops answering, the AP loses its peer and
its own stack reacts; the AP is the victim, not the cause.

### The interrupt storm, measured (2026-10-29, later session)

The idle Morse SPI IRQ rate, summing **all** per-CPU columns of the
`Morse SPI IRQ` line in `/proc/interrupts`:

| Board | Idle rate |
| :--- | :--- |
| Alta (`192.168.1.132`) | **~25,700/s** |
| AP1 (`192.168.1.235`) | **~30/s** |

The absolute rate is method-dependent (the repo's own
`halow-busy-poll-apply.sh` says so about the historical 16,600/s figure);
**the ~850× ratio is the finding.** The mechanism is the level-triggered
IRQ loop in `morse_hw_irq_handle()` described in `RESULTS-track-a.md`
("THE RADIO WEDGE — root cause"), and upstream fixed it in `mm6108-2.2.2`
(`b566725`, 2026-10-23). Both boards are on `mm6108-2.0.1`.

The AP's rate is low because the AP is **SDIO** (`spi0.0`): it never uses
this repo's SPI transport, so it never runs the storm. That is the same
driver defect presenting differently on two transports — the AP is
exposed to it only through the fork's `hw.c`, which it carries unfixed
too (`strings /lib/modules/6.6.138/mm6108_sdio.ko` contains
`morse_hw_irq_handle` and `morse_health_check_work`).

So the two symptoms are **one fault with two transports**: the Alta wedges
itself because it runs the storm over SPI; the AP does not wedge itself,
but when its peer disappears its stack takes its own device down silently.
The fix is the same on both boards — the `INT1_STS` read guard — and it
must be applied to each board's own module (the AP's is
`mm6108_sdio.ko`, built from a different tree; see the per-board
instructions below).
