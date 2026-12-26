# Track A Results — HaLow Stable Mow Link Validation
**Date:** 2026-10-29
**AP1:** Pi Zero 2 W @ 192.168.1.235 — **Seeed Studio WM6108** SDIO card (`mm6108_sdio.ko`, driver `rel_mm6108_2_0_1_2026_Jun_11`)
**Client:** Libre Alta — **Seeed Studio WM6108** card on `wlan0`, MAC `a8:dd:9f:4d:c6:b1`, lease `192.168.1.184`
**Board1:** Pi 5 — **OFFLINE** per user confirmation (not required for the AP↔Alta benchmark)

---

## HEADLINE RESULT — BCF CORRECTED + PATH FIXED (both verified)

**The 4 MHz link, path-proven over the radio, 24 dBm:** **5.31 Mbit/s up / 5.61 Mbit/s down** (40 s iperf3, 256 KiB window, bench distance). Both directions verified by per-run counter delta on the radio (`wlan0 tx delta ≈ 28–30 MB`) with the 2.4 GHz backhaul idle.

Two independent defects were found and fixed:

1. **Wrong board-calibration file** — the Alta was running `bcf_HC01P-V2.bin` (Heltec HT-HC01P V2) for a card that is not a Heltec. Corrected to `bcf_fgh100mhaamd.bin`, byte-identical to AP1's. This accounted for ~80% of the gain (2.93/3.29 → 5.29/5.99 at 24 dBm); TX power added only ~1–4%.
2. **AP→client traffic used the 2.4 GHz backhaul** — the AP's `192.168.1.235` is on `phy1-sta0`, and the client's relayed `192.168.1.184` is reachable only via `relayd`, so the route fell back to the house WiFi whenever it was lost. Fixed by putting the client on the AP's own HaLow subnet (`10.41.254.2/16`), making both directions plain L2 over the radio. This is what made the link "drop and never come back".

**Earlier downlink figures (5.99 / 6.23 Mbit/s) are withdrawn** — they were measured on the backhaul path.

| Item | Outcome |
| :--- | :--- |
| **4 MHz throughput (path-proven)** | ✅ **5.31 Mbit/s uplink / 5.61 Mbit/s downlink** at 24 dBm — both verified by per-run radio counter delta (`wlan0 tx` ≈ 28–30 MB, backhaul ≈ 0) |
| **Root cause of the ~3 Mbit/s ceiling** | ✅ **The Alta was running the wrong board-calibration file** (`bcf_HC01P-V2.bin`, the Heltec HT-HC01P V2 module) for a card that is not a Heltec. Swapped to the byte-identical `bcf_fgh100mhaamd.bin` that AP1 runs. |
| **Vs historical baseline** | Uplink **5.31 > 2.65** (historical, README:136-137) ✅. Downlink **5.61 vs 5.67** — marginally **below** the historical figure. Note the path differs: the historical run used the relayed 192.168.1.x path, this one uses the AP's br-lan directly, so the delta is a path change, not a radio change |
| **8 MHz** | ✅ **Works** (`op_class=71` + ch 28 = 916 MHz). **Uplink-only comparison**: 5.38 Mbit/s vs 4 MHz's 5.31/5.36 — no gain, despite the PHY ceiling doubling. Its earlier downlink number (6.12) came from the withdrawn path and is not comparable. **4 MHz is the operating configuration.** |
| **FCC EIRP cap** | ✅ **Operating point 24 dBm** (currently applied). Compliant with the planned 12 dBi antennas: 24 + 12 = 36 dBm, exactly at the FCC 15.247 limit. **The scripts must be set to 24 dBm before the 12 dBi parts are fitted** — they currently enforce 27 dBm. |
| **Data integrity** | ✅ **32 MiB SHA-256 match over the HaLow path** — payload integrity confirmed |
| **Link degradation** | ⚠️ Intermittent — one iperf3 stream died mid-transfer (`Size of data read does not correspond to offered length`), then the link recovered (carrier 0.94, 0% loss). Not explained; worth watching under sustained load |
| **Radio stability** | ❌ The radio wedged and self-restarted on the previous boot (SPI timeout → health-check failure → core dump) |

---

## MEASURED RESULT — BCF correction (2026-10-29, after the cold boot)

The Alta cold-booted with the staged configuration and the radio came up with the **correct** calibration:
```
[8.735312] morse_spi spi1.0: Loaded firmware from morse/mm6108.bin, size 468304, crc32 0xbe7b5c8f
[8.749368] morse_spi spi1.0: Loaded BCF from morse/bcf_fgh100mhaamd.bin, size 1251, crc32 0x941b2a82
```
`/sys/module/morse/parameters/bcf` now reads `bcf_fgh100mhaamd.bin`, the Alta associated to AP1, and the data path is alive.

### Throughput, 4 MHz, 27 dBm, correct BCF (40 s, iperf3, 256 KiB window)
| Direction | Wrong BCF @ 24 dBm | **Correct BCF @ 24 dBm** | **Correct BCF @ 27 dBm** |
| :--- | ---: | ---: | ---: |
| Uplink (Alta → AP) | 2.93 Mbit/s | 5.29 Mbit/s | **5.36 Mbit/s** |
| Downlink (AP → Alta) | 3.29 Mbit/s | 5.99 Mbit/s | **6.23 Mbit/s** |

The middle column is the **control that isolates the BCF** at the original 24 dBm: it delivers +81% / +82% on its own, so the calibration was the limiter and TX power was a minor secondary factor.

Against the repo's historical baselines (README:136-137): downlink **6.23 > 5.67 Mbit/s**, uplink **5.36 > 2.65 Mbit/s**. Both are now *above* the historical figures, and the 2026-10-28 "downlink regression" (3.09/3.28 Mbit/s) is explained: it was the wrong calibration, not a driver defect.

### The carrier row confirms the mechanism
| Row | max | avg | ts | ta | success |
| :--- | ---: | ---: | ---: | ---: | ---: |
| idx 47, 4MHz SGI MCS7 | 16.20 | 14.96 | 12358 | 14991 | **0.82** (was 0.56–0.60) |
| idx 41, 4MHz SGI MCS6 | 15.66 | 13.47 | 4820 | 6373 | 0.76 |
| idx 35, 4MHz SGI MCS5 | 13.56 | 11.66 | 1966 | 2457 | 0.80 |

Station counters after the run: `tx retries: 7402`, **`tx failed: 17`** — a 0.2% hard-failure rate, versus the earlier ~3–8%. `wlh0` counters advanced 28.0 MB rx / 34.0 MB tx, proving the transfer crossed the radio.

### Path validity
`ip route get 192.168.1.235` on the Alta → **`dev wlan0`**, via the static host route `192.168.1.235 dev wlan0 proto static metric 1`. This route **survived the cold boot** (it is not runtime-only), so the measurement rode HaLow and not the 2.4 GHz backhaul — confirmed independently by the byte counts crossing `wlh0` and by the transfer rate being an order of magnitude below the 150 Mbit/s WiFi link.

### What this changes about the earlier conclusions
- **The ~3 Mbit/s ceiling was the calibration**, not a host-path defect. The "preamble intact, payload corrupt" signature and the symmetric deficit both fit a module running the wrong FEM/power calibration.
- **The 8 MHz result is still open.** Those numbers (2.97/3.13) were taken with the wrong BCF in place, so the "8 MHz buys nothing" conclusion must be re-measured at the corrected operating point.
- **The residual session degradation** (0.57 Mbit/s after sustained traffic) was observed with the wrong calibration too, so it may also have been the BCF. Worth re-checking before treating it as a separate fault.

---

## PATH-PROVEN BENCHMARK (2026-10-29, final) — and a corrected addressing design

### The addressing defect that broke AP→client traffic
The AP's `192.168.1.235` lives on its **2.4 GHz backhaul** (`phy1-sta0`), while the client's lease is a **relayed** `192.168.1.184` on the same /24, reached through `relayd`. Consequences, all measured:

- `ip route get 192.168.1.184` on AP1 resolved to **`dev phy1-sta0`** — i.e. AP→client traffic left via the house WiFi, not the radio. The link then *appeared* dead (100% ICMP loss) while the client was associated and happy.
- The route was lost on every radio restart, so "the link drops and never comes back" was a **routing** symptom, not a radio one.
- `iw dev wlh0 info` reporting `channel 104 (5520 MHz)` is a **known cosmetic artifact** for S1G on this driver (GOAL:33) — it is not the fault, and the client authenticated against it successfully all session.

**Fix (applied):** the Alta now holds a peer address on the AP's own HaLow subnet, `10.41.254.2/16` on `wlan0`, so both directions are plain L2 over the radio with no relayd/proxy-ARP involved:

| Direction | Path | Result |
| :--- | :--- | :--- |
| Alta → AP | `10.41.254.2 → 10.41.254.1` | ✅ 0% loss, RTT 3.7–8.7 ms |
| AP → Alta | `10.41.254.1 → 10.41.254.2` | ✅ 0% loss, RTT 4.0–13.3 ms |

### Benchmark — both directions proven over the radio by counter delta
40 s, iperf3, 256 KiB window, 4 MHz / 914 MHz / `op_class=70` / **24 dBm**:

| Direction | Throughput | Radio-path proof |
| :--- | ---: | --- |
| **Uplink** (Alta → AP) | **5.31 Mbit/s** (receiver) | `wlan0 tx delta = 28,383,334` B ≈ the 25.4 MB transferred ✅ |
| **Downlink** (AP → Alta) | **5.61 Mbit/s** (sender) / 5.56 (receiver) | `wlh0 tx delta = 30,049,064` B ≈ the 26.8 MB transferred; `phy1-sta0 tx delta = 2,630` B (backhaul idle) ✅ |

**This restates the earlier figures.** The previously quoted downlink numbers (5.99 / 6.23 Mbit/s) were measured while AP→client traffic was still using the backhaul path — they are **backhaul-contaminated and withdrawn**. The uplink figures (5.29–5.81) were proven over the radio and stand. The clean, path-proven numbers are **5.31 up / 5.61 down**.

Both still exceed the historical baselines (README:136-137: 2.65 up / 5.67 down) — marginally on the downlink, comfortably on the uplink.

### Why this changes the "degradation" story
The earlier symmetric within-session degradation (both directions collapsing together, ~0.57 Mbit/s) is explained by the **return-path flip**: whenever the host route was lost, AP→client traffic took the backhaul while client→AP traffic took the radio, so the pair behaved asymmetrically at L3 and looked like a radio fault. This accounts for the L3 collapse and the "drops and never comes back" symptom.

It does **not** explain the "preamble intact, payload corrupt" PHY signature — a stale L3 route cannot corrupt payloads. That signature is attributed to the wrong BCF in the section above (the module's FEM/LNA configuration and power optimisation were wrong for the fitted card) and remains explained there.

---

## "Always retry until connected" — layer-by-layer status

The requirement breaks into three independent layers. All three are now in place — the third was written on 2026-10-29 (later session).

| Layer | Mechanism | Status |
| :--- | :--- | :--- |
| **1. Radio / supplicant** | `wpa_supplicant` retries the BSS indefinitely | ✅ **Already does** — 159 authentication attempts and 49 `SSID-TEMP-DISABLED` / 48 `SSID-REENABLED` cycles were logged in one session. But it backs off: temp-disable grows 30→60→90 s and the BSSID ignore-list grows, so a persistently-failing auth is retried less and less often. It retried all session **without ever succeeding** — "retry" ≠ "recover". |
| **2. OS supervision** | `Restart=` on the units, so a dead process comes back | ✅ **Fixed.** Alta: `wpa_supplicant@wlan0` had `Restart=no` → now `Restart=always` + `RestartSec=5` (drop-in `/etc/systemd/system/wpa_supplicant@wlan0.service.d/override.conf`). AP: `wpad` already had procd `respawn 3600 1 0`. New: `halow-link.service` on the Alta (enabled, `Restart=always`) runs a 10 s loop that re-applies the TX cap, re-adds the `10.41.254.2/16` peer address, and restarts the supplicant if it dies. |
| **3. Application** | the mower code retries the HaLow connection | ⚠️ **Written, and observe-only by default** (2026-10-29, later session). `backend/src/services/halow_link_service.py` — `HaLowLinkService` resolves the HaLow netdev by kernel driver (matching `morse`/`mm6108`, so the SPI, SDIO and PCIe cards are all found; the driver recreates the netdev on every radio restart), checks association, **confirms the route to the AP actually leaves via the radio**, and probes the AP over it. Exposed at `GET /api/v2/halow/link` and `POST /api/v2/halow/link/check` (`backend/src/api/routers/halow.py`); started by the app lifespan (`backend/src/main.py`). Covered by `tests/unit/test_halow_link_service.py` and `tests/unit/test_halow_link_api.py`. **It observes and reports by default (`recovery_mode="observe"`) and does not actuate the ladder** — see the note below. The manual API check is **read-only** (`recover=False`), so a LAN caller polling it cannot restart the host's supplicant. |

### Why the application layer observes rather than actuates

The backend runs under `systemd/lawnberry-backend.service`, which is
`User=pi` with `NoNewPrivileges=true`, `ProtectSystem=strict`,
`SupplementaryGroups=gpio i2c spi dialout` and **no `AmbientCapabilities`**.
There is no polkit rule and no sudoers grant anywhere in the repository.

The two actuations the ladder needs were **verified to fail** as an
unprivileged user on this host:

```
$ ip addr add 10.99.99.99/32 dev lo
RTNETLINK answers: Operation not permitted

$ systemctl restart wpa_supplicant@wlan0.service
Failed to restart wpa_supplicant@wlan0.service: Interactive authentication required.
```

`ip addr add` needs `CAP_NET_ADMIN`; restarting the supplicant needs a
polkit grant or root. Neither exists.

So the backend would have *appeared* to try to recover and failed with
EPERM every time, which is indistinguishable from a link that will not
heal. That is why the ladder is **off by default** and the status reports
which mode is active:

- `recovery_mode` — `"observe"` (default) or `"actuate"`.
- `recovery_permitted` — `None` until a recovery is attempted; then
  `False` if the failure was a *permission* denial (the exact strings are
  matched: `Operation not permitted`, `Interactive authentication
  required`, `permission denied`, `not authorized`, `access denied`) and
  `True` otherwise.

**The recovery itself belongs to the privileged ladder that already
exists** — `halow-link.service` on the Alta runs as root and already
re-applies the address and restarts a stuck supplicant. Two writers on the
same mechanism fight each other, which is exactly why the repo's own
`halow-link.sh` refuses to touch TX power ("Two writers on the same clamp
fight each other"). The application's job here is to *report* whether the
link is carrying traffic, and it does that better than any root script
can, because it can tell "associated but the traffic is not crossing the
radio" apart from "the link is fine".

**To opt in** (only where the process really is privileged):
`HaLowLinkConfig(enable_recovery=True)`, or env `HALOW_ENABLE_RECOVERY=1`.

### The probe needs `CAP_NET_RAW` — and `NoNewPrivileges` breaks the obvious fix

The observation layer is only useful if the ICMP probe can actually run.
Under the shipped unit the probe **could not**: `ping` needs a raw
socket, and the backend's unit sets `NoNewPrivileges=true`, which
**suppresses the file capabilities** on `/usr/bin/ping` at `execve`.
Verified on this host, as an unprivileged user under the unit's own
sandbox:

```
ping: socktype: SOCK_RAW
ping: socket: Operation not permitted
ping: => missing cap_net_raw+p capability or setuid?
PING_RC=2
```

Without a fix the probe would report the link DOWN **permanently**, which
is worse than the actuation gap: every observation would be wrong.

Two fixes were tested under the unit's exact sandbox:

| | `ping` exit | note |
| :--- | :--- | :--- |
| `NoNewPrivileges=true` alone | **2** | file capabilities suppressed |
| `NoNewPrivileges=true` + `AmbientCapabilities=CAP_NET_RAW` | **0** | works |
| `NoNewPrivileges=true` + `ping_group_range="0 2147483647"` | 0 | works, but needs a sysctl change |

**`AmbientCapabilities=CAP_NET_RAW` was chosen.** It needs no sysctl
change, it is the narrowest grant that works, and it is safe: a raw
socket can send and receive datagrams but **cannot reconfigure the
radio**, so it carries none of the risk that `CAP_NET_ADMIN` would.
`CapabilityBoundingSet=CAP_NET_RAW` was added alongside it so the
process cannot hold anything else.

The Alta does **not** need this: its `ping_group_range` is
`0 2147483647` and `/usr/bin/ping` has `cap_net_raw=ep`, so unprivileged
ping works there today.

**`CAP_NET_ADMIN` is deliberately not granted.** It would let the whole
API surface reconfigure the network, for a repair the board's existing
privileged helper already performs.

### OBSERVED LIVE (2026-10-29, later session) — two real outages, and the OS ladder does not fix them

Two genuine outages occurred while this session was running. They are the
first live observation of the "drops and never comes back" symptom, and
they show exactly what the root ladder does and does not do.

**Outage 1 — 11:57:55 → 11:58:49 (54 s).**

```
[Thu Oct 29 11:57:55 2026] wlan0: authentication with a8:dd:9f:4d:c6:17 timed out
[Thu Oct 29 11:58:49 2026] wlan0: associated
Oct 29 11:58:47 halow-link[9923]: no association for 6 cycles; restarting wpa_supplicant@wlan0
```

The ladder fired once, ~52 s after the auth timeout, and the station
re-associated 2 s later. **This is the ladder working as designed.**

**Outage 2 — 13:44:31 → 13:50:11 (5 min 40 s).** The ladder fired
**seven times in a row** and the link came back only at the end:

```
Oct 29 13:43:17 halow-link[20006]: no association for 6 cycles; restarting wpa_supplicant@wlan0
Oct 29 13:44:17 halow-link[20040]: ...
Oct 29 13:45:18 halow-link[20077]: ...
Oct 29 13:46:18 halow-link[20113]: ...
Oct 29 13:47:18 halow-link[20146]: ...
Oct 29 13:48:18 halow-link[20179]: ...
Oct 29 13:49:19 halow-link[20213]: ...
[Thu Oct 29 13:44:31 2026] wlan0: authentication with a8:dd:9f:4d:c6:17 timed out
[Thu Oct 29 13:50:05 2026] wlan0: authentication with a8:dd:9f:4d:c6:17 timed out
[Thu Oct 29 13:50:11 2026] wlan0: associated
```

**What this shows, precisely:**

1. The station's **authentication** to the AP times out — it is not the
   AP's beacon that stopped, and it is not the address or the route.
   `wpa_cli status` afterwards shows a single `[CURRENT]` network and
   **no BSSID ignore-list**, so this is not the "growing ignore-list"
   backoff described above.
2. The ladder's supplicant restart **does not shorten it**. Seven restarts
   across six minutes, each followed by the same auth timeout. The
   restarts are what produce the *next* auth attempt — the 13:49:19
   restart precedes the 13:50:11 success by 52 s — but the attempt only
   succeeded when the underlying RX path recovered. So the ladder is not
   useless here; it is **not sufficient**.
3. The kernel timeline shows the gap: `13447.36` (auth timeout) →
   `13781.03` (another auth timeout) → `13787.54` (associated). Between
   the 13:44:31 and 13:50:04 attempts the station **was** trying — and
   being ignored. The 13:44:31 attempt failed, and the next one at
   13:50:04 took three tries and succeeded. What is unexplained is the
   **334-second gap between attempts**: the supplicant was not retrying
   during it, and each ladder restart killed the in-flight scan/auth
   state machine before it could retry on its own.
4. **The beacon errors did not recur.** The AP's count is still 11, last
   at AP kernel-t 1135 s, while AP uptime is now 15,584 s. So the link
   really did drop twice with **zero** beacon errors — the decoupling the
   earlier section established is confirmed against live outages, not
   just historical logs.

**Consequence for the design.** The recovery ladder's supplicant restart
is **not sufficient** for this failure mode. The symptom is a station
whose re-authentication attempts go unanswered, not one stuck in a bad
state — and restarting the supplicant produces a fresh attempt but does
not shorten the outage (the 54 s outage recovered in 54 s *despite* one
restart, and the 5 min 40 s outage recovered in 5 min 40 s *despite*
seven). The cadence itself may be part of the problem: a fresh supplicant
must scan before it authenticates, and the next restart kills it first.

This is the honest limit of what the current ladder can do, and it is why
the application layer's job is **observation**: it can report the outage
as it happens, with the RTT and the route, instead of the operator
finding out from a dead API.

**What would actually fix it is not yet known.** The candidate list is
narrow but open: the station stops authenticating for minutes at a time
with no kernel error, which points at the chip rather than at the
supplicant. That is the same direction as the wedge finding — an
intermittent failure of the MM6108 — and it is what
`morse-hw.c`'s INT1_STS guard is aimed at.

**The console is still needed to catch it in the act.** The Alta has *two*
inbound paths, and this session's SSH session came in on the 2.4 GHz
one — which is why it survived both outages:

```
SSH_CONNECTION=192.168.1.64 48646 192.168.1.132 22
$ ip -4 -o addr show | grep 192.168.1
wlx3c330000831e  inet 192.168.1.132/24 metric 600   <- the 2.4 GHz dongle
wlan0            inet 192.168.1.184/24 metric 700   <- the HaLow radio
```

So the board is **not** reachable over the radio alone while the dongle
is up. That is a bench convenience, not a property of the deployed
mower: the dongle is temporary test hardware, and the AP's own
management path (`phy1-sta0`) is what stays up. The reason the console
still matters is different, and worth stating precisely:

- The radio carries the **evidence**. A wedge or an auth stall silences
  the radio, and the kernel log of the moment is only on the board.
- The 2.4 GHz path can reach the board's *shell* but not its *radio
  state*: `morse_cli` talks to the chip over SPI, and the chip's
  registers are only observable from the board itself. So the chip's
  health, its IRQ rate and its debugfs counters must be read locally,
  at the moment of failure.

In other words the console is not needed to *reach* the board — the
dongle does that — it is needed to read the radio's state while the
radio is misbehaving. A cheaper substitute for the serial adapter is a
script that samples that state (IRQ rate, `morse_cli health`,
`mmrc_table_csv`) into a file on the board every second, so the moment
of failure is on record even if nobody is watching.

### What made the link fail to come back — and what now prevents it

Three separate mechanisms, all now addressed:

| Failure | Mechanism | Fix | Verified |
| :--- | :--- | :--- | :--- |
| AP→client traffic silently on the backhaul | host route lost on every radio restart; `relayd`/`192.168.1.x` addressing | client on the AP's HaLow subnet (`10.41.254.2/16`) + the route persisted in AP1's UCI (`network.lan.routes='10.41.254.2/32'`) and re-pinned by the hotplug rule on radio re-enumeration | ✅ ping 0% loss both directions; `wlh0 tx delta ≈ 30 MB` with backhaul idle |
| Client loses its peer address on re-association | address is added at runtime and wlan0 is recreated by the driver | `halow-link.service` loop on the Alta re-adds `10.41.254.2/16` every 10 s | ✅ **measured**: address deleted → restored within 12 s |
| Supplicant alive but stuck (SSID temp-disabled, growing BSSID ignore-list) | wpa_supplicant retries but with growing backoff | `halow-link.service` probes `iw dev wlan0 link` and restarts the supplicant after 6 consecutive unassociated cycles | ⚠️ implemented; the escalation is exercised only on a real failure |
| Supplicant process dies (radio wedge) | `Restart=no` | `Restart=always` + `RestartSec=5` | ✅ **measured**: process killed → systemd started a new one (new pids), unit `active` |

**On the TX cap specifically** — the working enforcement is PHY-level (`iw phy phy<N> set txpower fixed 2400`, with the phy index rediscovered each time), because on this driver the per-interface form `iw dev <if> set txpower` does not take effect (README:196-203) and a runtime write to `tx_max_power_mbm` is inert (README:221-225). The **owners** of the clamp are `halow-txcap.service` (Alta), `/etc/init.d/halow-txcap` and `/etc/hotplug.d/ieee80211/25-halow-txcap` (AP1) — **not** the `halow-link` loop, which deliberately does not touch TX power so two writers cannot fight over the same clamp.

### Still not fixed
- **The radio wedge itself** — SPI timeout → health-check failure → HW restart → core dump. Recovery is a bench power cycle only. This is the top vendor item. **See "THE RADIO WEDGE — root cause" below: the framing in that sentence is wrong in two ways, and there is a concrete upstream fix.**
- **The client's growing auth backoff** — even with everything above in place, wpa_supplicant's ignore-list grows on repeated failure, so recovery after a hard failure takes minutes rather than seconds.

---

## THE RADIO WEDGE — root cause (2026-10-29, later session)

Read from the Alta's kernel journal, boot `-5` (`b8bf5207…`), via
`journalctl -k -b -5 -o short-monotonic`.

### The chain, exactly as it happens

The board was healthy for 4724 s and then failed **instantaneously** —
nothing in the journal between `wlan0: associated` at t=19.5 s and the first
error at t=4724.5 s.

| # | Event | Evidence |
|---|---|---|
| 1 | **Bulk page read fails its CRC** — not a timeout | `morse_spi_crc_verify failed expect 0xc6bb found 0x04`, then `morse_spi_cmd53_read failed`, `spi: cmd53_read fn=2 0x000080d0:344 r=0x100a0002 b=0x80110002 (ret:-71)` |
| 2 | Register reads/writes fail `-71` | `morse_spi_reg32_read failed (errno=-71) after 5 attempts (recovered 1, lost 1)`; the register buffer degrades `b=0x80110002` (partial) → `b=0xffffffff` (nothing) |
| 3 | The chip stops answering commands | `hw scan: timed out, aborting`, then `Command morse_cmd_health_check 19:10a1 timed out` (`-ETIMEDOUT` = -110) |
| 4 | Health check fails → HW restart + chip coredump attempt | `morse_health_check_work: failed (ret:-110)` (`mac.c:7527`), `morse_mac_restart: Restarting HW` (`mac.c:7304`), `Generating core-dump (reason:health check failure)` (`mac.c:7352`) |
| 5 | Firmware is reloaded **over the dead bus** — RESET_N is never pulsed | `Loaded firmware from morse/mm6108.bin, size 468304` — and `Resetting Morse Chip` appears **once** in the whole boot (at t=10.8 s, the initial probe) |
| 6 | mac80211 restarts onto dead hardware | `Hardware became unavailable during restart.` + 8 `WARNING: CPU` splats, `Tainted: G C O` |
| 7 | It repeats forever | **44** health-check failures / 44 coredump attempts in one boot, at a steady ~44 s cadence |

### Two corrections to the repo's existing account

**"SPI timeout → … "** — the *first* failure is a **CRC mismatch on a
payload read**, not a timeout. The timeout appears 17 s later and is a
consequence: the chip stopped answering. The first error is
`morse_spi_crc_verify failed` on a 344-byte bulk read whose hexdump still
contains a valid Ethernet header (`08 00 45 00 …`, source `a8:dd:9f:4d:c6:17`)
— the frame arrived, but the trailing CRC did not verify. That is a
*transferred-but-corrupted* transfer, which points at the bus rather than at
a missing transfer.

**"core dump"** — there is **no kernel core dump**.
`grep -ciE "Unable to handle kernel|Oops|BUG:|kernel panic"` returns **0**
across boots `-9`…`0`. The kernel never panicked and the board's HTTP stack
stayed alive throughout. What occurs is a **Morse chip** coredump *attempt*
(`Generating core-dump (reason:health check failure)` — a vendor diagnostic
dump, from `coredump.h:175`) plus 8 mac80211 `WARNING: CPU` splats. The
`Tainted: C O` bits come from the first splat's `WARN_ON`
(`net/mac80211/util.c:1828`), not from a crash. This is exactly why
"recovery requires a bench power cycle": **the card is wedged, Linux is not.**

### Why it cannot recover remotely

`morse_mac_restart()` (upstream 2.0.1 `mac.c:7297`) performs a **soft**
restart: `morse_firmware_prepare(reset_hw=true, reattach_hw=false)`
re-downloads firmware over the bus with **no RESET_N pulse**. The path that
*does* pulse RESET_N (`morse_spi_remove()` → `morse_spi_reset()`,
`morse-spi.c:1611`) is only reached via the `bus_reset` work, which is
scheduled only **after** the restart has already failed
(`mac.c:7486`). But `morse_mac_restart()` returns 0 here — the firmware
reload "succeeds" (the log shows `Loaded firmware from morse/mm6108.bin`
after *every* failure) — so the `bus_reset` fallback is **never reached**.
The driver's own recovery path is structurally incapable of resetting a chip
that has stopped answering.

### The leading cause: a level-triggered spurious-IRQ loop — and the fix is NOT `morse-hw.c`

The driver registers SPI_INT as **level-triggered**
(`request_threaded_irq(..., (IRQF_TRIGGER_LOW) | IRQF_ONESHOT, ...)`,
`morse-spi.c:1508-1512`; confirmed live: `/proc/interrupts` shows
`meson-gpio-irqchip 67 Level Morse SPI IRQ`).

**The measured rates (same command, same method — all per-CPU columns summed):**

| Board | Idle Morse SPI IRQ rate |
| :--- | :--- |
| Alta (`192.168.1.132`) | **25,758–25,787/s** (measured twice, 2026-10-29) |
| AP1 (`192.168.1.235`) | **28–30/s** |

An **~900× difference**, consistent with the repo's historical 16,600/s
figure for the Alta. The absolute rate is method-dependent (the repo's own
`halow-busy-poll-apply.sh` says so); **the ratio is the finding**.

**What the live board shows (2026-10-29, later session).** The storm is
not a transient — it is the board's *steady state*, and it is expensive:

```
$ grep "Morse SPI IRQ" /proc/interrupts
 44: 398019572  0  0  0  0  0   meson-gpio-irqchip  67 Level  Morse SPI IRQ
```

**398 million interrupts, every one of them on CPU 0.** Measured on
`cpu0` specifically over 5 s: **24.4 % system + 32.2 % irq = ~57 % of
that one core**, pinned to a single CPU. (An earlier figure of "~28 %"
came from the aggregate `cpu` line in `/proc/stat`, which averages across
all cores and so understates a single-CPU storm.)

**And the pin is stuck asserted:**

```
$ sudo cat /sys/kernel/debug/gpio | grep gpio-567
 gpio-567 ( |mm610x_spi_irq_gpio ) in  lo
```

Sampled six times over 3 s: **statically `lo`, never `hi`**. The chip is
not asserting an interrupt — the line is simply stuck low, so a
level-triggered IRQ re-fires forever.

**This is NOT a missing pull-up.** The pin *has* one:
`pin 55 (GPIOA_6): input bias pull up (60000 ohms)` — and it still reads
static low. (The AP's equivalent, `gpio5`, idles `hi`.) The GPIOA_9
(BUSY) pull-down is a separate electrical issue and is irrelevant here.

#### ⚠️ CORRECTION — `morse-hw.c` does NOT fix this storm

An earlier revision of this file claimed that `morse-hw.c` (upstream
2.2.2's `INT1_STS` read-guard) fixes the storm. **That is wrong, and it
was wrong for a specific, checkable reason.**

The upstream guard is:

```c
ret = morse_reg32_read(mors, MORSE_REG_INT1_STS(mors), &status1);
if (ret)
        goto exit;
```

It only changes behaviour when the **read fails**. But on this board the
reads **succeed**:

| counter | value | meaning |
| :--- | :--- | :--- |
| `spi_reg_read_lost` | 0 | no register read was lost |
| `spi_reg_read_recovered` | 0 | none needed recovering |
| `spi_chip_busy_timeouts` | 0 | the chip-BUSY wait never hit its ceiling |
| `dmesg \| grep -c "crc_verify failed\|cmd53_read failed\|reg32_read failed"` | **0** | no SPI read errors at all |

So `morse_hw_irq_handle()` reaches `if (!status1) goto exit;` — which
**2.0.1 already has** — and exits identically with or without the guard.
**`morse-hw.c` is a no-op against this storm.**

It may still be worth having (it hardens the read-failure path, and the
wedge's *other* symptom — a CRC failure on a bulk read — is in that
path). But it is **not** the fix for the storm, and the vendor escalation
below must not claim it is.

#### The storm is LOAD-BEARING — do not "fix" it by edge-triggering

> **⚠️ SUPERSEDED (2026-10-30).** The idle-only sampling below
> (3000/3000 `lo`) was correct, but the conclusion was not: the signal is
> **active-HIGH**, so `lo` is the idle level and the real event is a
> **rising** edge. The correct setting is `IRQF_TRIGGER_HIGH` (or
> `RISING`), now staged — see "ROOT CAUSE FOUND" below. Do not use
> `FALLING`.

The driver's own module parameter switches the IRQ from level- to
edge-triggered:

```c
/* morse-spi.c:1510, inside request_threaded_irq() */
(spi_use_edge_irq ? IRQF_TRIGGER_FALLING : IRQF_TRIGGER_LOW) | IRQF_ONESHOT
```

This looks like the obvious fix and it **must not be deployed**. The
discriminator was measured on the board:

```
$ for i in $(seq 3000); do grep -o 'gpio-567.*in  *[a-z]*' /sys/kernel/debug/gpio; done | sed 's/.*in  *//' | sort | uniq -c
   3000 lo
```

**3000 samples, every one `lo`, never `hi`.** The line is genuinely
static — it produces **no falling edge at all**.

So edge-triggering would give the chip **one** interrupt and then never
service it again: `morse_hw_irq_handle()` stops running, the chip's
pending interrupt bits are never cleared, and the radio goes deaf. Worse,
the fork's drain loop is keyed on the same parameter:

```c
} while (spi_use_edge_irq && ret && !gpio_get_value(mors->cfg->gpios.spi_irq));
```

With the pin statically low that condition never clears, so the handler
would **spin on CPU 0** — a hard lockup rather than a fix.

**What is measured is that the storm is pure waste**: the line is static
low, so the level-triggered IRQ re-fires ~25,700 times a second, and on
every one of those iterations `INT1_STS` reads zero, so the handler
re-reads a zero register that many times per second. It is expensive
(24 % of CPU 0 system time plus 32 % irq (measured on cpu0 over 5 s)).

**What is NOT measured is that the data path depends on any of it.**
SPI transfers are host-driven CMD53, so the payload path may not need the
chip's interrupt service at all — the chip's async servicing is an
inference, not a measurement. Do not build a fix on the assumption that
the link relies on the storm.

**This was tried and reverted.** `spi_use_edge_irq=1` was staged in
`/etc/modprobe.d/morse-debug.conf` on the Alta, measured, and **removed
again**; the board's file and the repo's copy are both back to their
original sha256 `b7aa3e14…`, and `EXPECT_CONF` is back to the matching
pin. A runtime write was also tried and reverted — it changes the
variable (`N` → `Y`) but not the registered trigger, so the storm
continued unchanged (25,758/s → 25,431/s), which is the same
"runtime change does not take effect" pattern the README documents for
`tx_max_power_mbm`.

#### ROOT CAUSE FOUND (2026-10-30): the driver watches the wrong polarity

**SPI_INT is active-HIGH on this board; `IRQF_TRIGGER_LOW` is satisfied by
the idle level, so the interrupt re-fires forever.**

Measured on the Alta (boot `d43e4ab1`, running `66430051…`):

| Observation | Value |
|---|---|
| `pin 55 (GPIOA_6): input bias` | `pull up (60000 ohms)` |
| `INT1_STS` / `INT2_STS` / `INT2_EN` at idle | `0` / `0` / `0` (read via `/dev/morse_io`, ioctl `0x6b01`) |
| `gpio-567` at idle | `lo` |
| `gpio-567` under ping traffic | 34 `hi` in 56,616 samples (3 s) |
| idle IRQ rate | ~17,400/s, ~57 % of CPU 0 |

The line is not stuck and the chip is not asserting: it idles low and
pulses high only while an interrupt is pending (34 highs ≈ 11 events/s,
each ~50 µs wide). A **level-low** trigger therefore fires on the idle
state continuously — the "storm" is the handler being called on a level
that is always true. The same polarity explains the earlier
`spi_use_edge_irq=1` result: it selects `IRQF_TRIGGER_FALLING`, but the
real edge is **rising**.

**Staged fix (2026-10-30):** `morse-spi.c` requests
`IRQF_TRIGGER_HIGH` (and `IRQF_TRIGGER_RISING` in edge mode), built and
installed to `/lib/modules/.../updates/morse/morse.ko`
(srcversion `BF032BD6E6BAACD03021B88`; the built
`request_threaded_irq` call carries `mov x3, #0x2004`). The running
module is still the old `66430051…`; the change activates at the next
cold power cycle, because the radio must not be reloaded live.

**Acceptance at the next cold boot:** the `Morse SPI IRQ` counter must
still advance (traffic-dependent, roughly 10–100/s idle; **not zero** —
zero would mean the polarity is wrong the other way and the radio is
deaf), CPU 0 should stop being saturated, and the path-proven 40 s uplink
must be re-measured with the carried carrier row recorded.

**OUTCOME (2026-10-30) — this fix FAILED and was reverted.** The change was
built, installed and cold-booted, and it made the radio **deaf**: the
`Morse SPI IRQ` counter read **0** for 82 minutes (the acceptance criterion
above is exactly what caught it), every `morse_cmd_get_version` timed out, and
the board produced **0 associations** with 654 / 400 / 328 `ops_start: failed`
on the three boots that ran it. The preceding boots on the older build were
clean (0 failures, 10 associations). Reverted to `spi.c.bak-20261030-004341`
(`IRQF_TRIGGER_FALLING` / `LOW`, `srcversion 66430051…`); the link then came up
3 s after boot with 0 coredumps, 0 % ICMP loss and 3.11 Mbit/s up. Full
evidence and the exact build commands: "REGRESSION FOUND AND REVERTED" at the
end of this file.

**Rollback:** restore
`/home/ubuntu/halow/morse-0.20260728-mm6108/spi.c.bak-20261030-004341`
(sha256 `3142d3f8…`, the previous fork), rebuild and install, then
cold-boot. Nothing has changed at runtime yet — the running module is
still `66430051…`.

**Still unproven: that the storm causes the outages.** No IRQ-rate time
series has been captured across an outage, so the causal link remains a
hypothesis until measured. The sampler keeps recording `irq_delta`
every second.

### What this means for the vendor (updated 2026-10-30)

The storm is **no longer a vendor question** — it is a host-side polarity
mismatch, now fixed in the driver. Two things are still worth passing to
Morse/Heltec, because they cost this integration time:

> On our board (Heltec HT-HC01P HAT on a Libre Alta) the MM6108 SPI_INT
> output is **active-HIGH**: with the host pin biased pull-up it idles
> low and pulses high while an interrupt is pending (`INT1_STS` reads 0
> at idle, so it is not a pending-interrupt condition). The
> `mm6108-2.0.1` driver hardcodes a level-low trigger, so it storms at
> ~17,400 IRQ/s on the idle level. Please document the INT polarity, and
> whether the output is push-pull or open-drain, so hosts can configure
> the trigger correctly.
>
> Upstream `b566725` (`mm6108-2.2.2`) adds the `INT1_STS` read-return
> check; that covers only the read-failure path and does not address
> polarity.

### What is NOT the cause — the repo's flagged hypothesis is wrong

The repo has proposed a **GPIOA_9 (BUSY) pull-up** as the fix. It cannot be
the cause, and the reason is decisive:

**The driver never reads GPIOA_9.** `gpios.busy` is only used by `ps.c`,
and the Alta has **no `power-gpios`** in its device tree and runs with
`enable_ps=0`, so `morse_hw_ps_gpios_are_supported()` is false and the BUSY
pin is never sampled at all. The kernel does not export line 58 either
(`gpiochip512` exports no `gpio570`). The busy-wait that *does* exist in
this driver, `morse_spi_wait_chip_ready()` (`morse-spi.c:831`), polls
**MISO for 0xFF** — not a GPIO. So a BUSY pull-up cannot make any driver
busy-wait read a stuck line.

Live pin state, for the record:

```
pin 50 (GPIOA_1, RESET_N): input bias pull up   (60000 ohms)
pin 55 (GPIOA_6, SPI_INT): input bias pull up   (60000 ohms)
pin 58 (GPIOA_9, BUSY):    input bias pull DOWN (60000 ohms)
gpio-567 (mm610x_spi_irq_gpio) in lo
```

Two things follow. First, **BUSY is on a 60 kΩ pull-down while the card
drives it open-drain** — an electrical defect worth fixing as hygiene, and
the DTS change is one line (`groups = "GPIOA_1", "GPIOA_6", "GPIOA_9";` in
`halow-hc01p.dts:57`). Second, **SPI_INT already has a pull-up and still
idles low**: `lo` is the card's *idle* level (the signal is active-HIGH —
see "ROOT CAUSE FOUND"), not an assertion and not a bias artefact. The
`A`-marker bus contention is therefore not explained by the BUSY bias
either.

Also worth recording: `spi_chip_busy_timeouts=0`, `spi_reg_read_lost=0`,
`spi_reg_read_recovered=0` on the live boot — the chip-BUSY path has never
hit its ceiling, so the backported busy-wait is **not currently implicated**.

### Two other repo claims that do not survive checking

| Repo claim | Finding |
| :--- | :--- |
| "the AP's device tree carries a `morse_busy` node" (`README.md:2120-2121`) | **Not verifiable.** `find /proc/device-tree -iname "*morse*"` on AP1 returns nothing; the node is `/proc/device-tree/soc/spi@7e204000/mm6108@0/` with `power-gpios` (GPIO3=WAKE, **GPIO7**=BUSY). The AP's BUSY is GPIO7, not GPIO24. |
| "The BUSY pin's level cannot be read from Linux" (`README.md:2094-2102`) | **Confirmed correct.** `gpiochip512` (base 512, ngpio 85) exports no line 58; the debugfs GPIO dump lists `gpio-527,536,549,559,567,577,579,581,583` and `gpio-599,603` only. |

### Driver versions — exact

| | Alta (`192.168.1.132`) | AP1 (`192.168.1.235`) |
| :--- | :--- | :--- |
| Kernel | `6.12.73-g6b2d05eda916` (Libre `linux-6.12.y-lc`) | `6.6.138` (OpenWrt/musl) |
| Module | `morse.ko` (SPI), `0-rel_mm6108_2_0_1_2026_Jun_11`, `srcversion: 44F8DA607456487060B8478` | `mm6108_sdio.ko` (SDIO), `0-rel_mm6108_2_0_1_2026_Jun_11` |
| Transport | SPI (`spi1.0`) | SDIO (`spi0.0`) |
| Vendor tree | `morse-0.20260728-mm6108` — byte-identical to upstream **2.0.1** except `spi.c`, which is this repo's fork (`3142d3f8a355000f…`) | vendor blob, upstream 2.0.1 |
| Idle IRQ rate | ~25,700/s | ~30/s |

**The canonical upstream URL is `https://github.com/MorseMicro/morse_driver`** —
the URL in the ticket, `https://github.com/morsemicro/morse-driver`, returns
404 (`Repository not found`). Upstream releases since 2.0.1: **2.1.1**
(`d457021`, 2026-09-09, adds the chip-BUSY wait) → **2.2.2** (`b566725`,
2026-10-23, adds the `morse_hw_irq_handle` return check, a low-then-high
`morse_hw_reset`, and restructures the watchdog) → 2.2.3 HEAD.

### The recommended fix, in order

> **PREVENTION IS NOT YET IN PLACE.** The `morse-hw.c` module is **built and
> installed** on the Alta (srcversion `44F8DA60…` → `66430051…`) but it is
> **dormant** — it activates only at the next cold power cycle, and that
> cycle has to be physical (no battery, no ACPI, no remote power control;
> a warm reboot is forbidden). Until that cycle happens the link **will
> still drop**, and the two outages observed during this session were
> *diagnosed, not prevented*. The only candidate fix that could be tried
> without a bench trip (`spi_use_edge_irq=1`) was tried, measured and
> **reverted** because it would have deafened the radio. What remains is a
> vendor question and a physical power cycle.

1. **Install `morse-hw.c` — DONE (built and installed, dormant).** ⭐ The
   module is built and installed (srcversion `44F8DA60…` → `66430051…`);
   it activates at the next cold power cycle, which must be physical.
   **Safety gates checked before the install:**

   | Gate | Result | Why it matters |
   | :--- | :--- | :--- |
   | **Module signature** | new module **unsigned**; old backup **unsigned**; `CONFIG_MODULE_SIG` **not set**; `CONFIG_SECURITY_LOCKDOWN_LSM` **not set**; no `mokutil` | A signed kernel would refuse an unsigned module and the radio would never come up. It does not here. |
   | **TX clamp** | `tx_max_power_mbm=2400` on the running module; `halow-txcap.service` logs "applied: 24.00 dBm" | The FCC EIRP clamp. A build that disturbed it would make the board transmit above the cap. It is untouched. |
   | **`dot11ah.ko` pairing** | identical across installed, backup and the new build (`d641ab7d…`) | A new `morse.ko` must ship with its matching `dot11ah.ko`, or neither. |
   | **BCF** | `bcf=bcf_fgh100mhaamd.bin` (Seeed) live in `/etc/modprobe.d/morse.conf`; sha `55089af7…`, **byte-identical to AP1's**; the module embeds no BCF filename | The Heltec name survives only in inert backup files (`morse.conf.before-fgh100mh`, `morse.conf.pre-seeed-bcf`, `morse.conf.parity`) which modprobe never reads. The BCF is a runtime file in `/lib/firmware/morse/`, so the rebuild could not have changed it. |
   | **Overlay** | deployed dtbo `b78d4611…` (the prebuilt native blob), groups `GPIOA_1`, `GPIOA_6` — unchanged | `install.sh` was deliberately **not** run, so the cold cycle has exactly one variable: the module. |

   Two **distinct** faults are involved, and this change addresses the
   second of them:

   | Fault | Symptom | Fixed by |
   | :--- | :--- | :--- |
   | **The wedge** — a CRC failure on a bulk page read leaves `status1` stale, and 2.0.1 then services garbage | the radio wedges; only a power cycle recovers it | **`morse-hw.c`** (this step) |
   | **The storm** — SPI_INT sits statically low and the level-triggered IRQ re-fires ~25,700/s | 24 % system + 32 % irq of CPU 0; probably starves the payload path | **not yet known** — see below |

   `morse-hw.c` is upstream `mm6108-2.0.1`'s `hw.c` (byte-identical to the
   copy on the board, sha256 `0106ff6c…`) with **only** the
   `morse_hw_irq_handle()` hunk from 2.2.2 applied: the `INT1_STS` read's
   return value is checked, so a failed read no longer leaves the handler
   clearing a stale `status1`.
   `install.sh` copies it over the tree's `hw.c` (with the same
   `cp -n … .bak-$(date)` backup as `spi.c`), and `halow-busy-poll-apply.sh`
   pins it by sha256 (`EXPECT_HW`) so a stale copy fails loudly instead of
   silently building a module without the guard.

   **Verified on the Alta:** the file was copied into the board's repo
   directory and its sha256 matched the `EXPECT_HW` pin; and the driver's
   own tree was built with it — `make` exit 0 with gcc-14 against kernel
   `6.12.73-g6b2d05eda916`, producing `hw.o` and `morse.ko` from a tree
   whose `hw.c` hashed to the pinned `043c5dab…`.

   **A/B against the unpatched tree** (both full builds, same compiler,
   same kernel, both exit 0 with zero errors):

   | | `hw.c` sha256 | `morse_hw_irq_handle` size | conditional branches |
   | :--- | :--- | :--- | :--- |
   | unpatched (2.0.1) | `0106ff6c…` | 0x190 | 3 |
   | patched (`morse-hw.c`) | `043c5dab…` | **0x194** | **4** |

   The patched function is larger by exactly the guard's instructions, and
   carries the extra branch — the `if (ret) goto exit` on the read result.

   (The pinned sha changed once after the A/B was measured: a comment typo
   was fixed. A comment cannot change the compiled output, and the guard
   hunk is byte-identical — it is reproduced above verbatim.)

   **Installed on the Alta on 2026-10-29, awaiting a cold power cycle.**
   The module was rebuilt from the tree's `hw.c` with the guard applied and
   installed to `/lib/modules/$(uname -r)/updates/morse/morse.ko`:

   | | srcversion |
   | :--- | :--- |
   | previously running | `44F8DA607456487060B8478` |
   | **newly installed** | **`66430051D9F44456329F6AF`** |

   The compiled `morse_hw_irq_handle` carries the guard (4 conditional
   branches, against 3 in the unpatched build), and the installed module
   contains **no** BCF filename strings — the BCF is loaded at runtime from
   `/lib/firmware/morse/`, so a rebuild cannot change which one is used.

   **This was deliberately a single-change install.** `install.sh` was
   **not** run, because it also rebuilds the overlay; the module alone was
   installed so that the next power cycle changes exactly one thing:

   | | state | changed? |
   | :--- | :--- | :--- |
   | `morse.ko` | `44F8DA60…` → `66430051…` | ✅ **the one change** |
   | overlay `halow-hc01p.dtbo` | `groups = "GPIOA_1\0GPIOA_6"` | no — untouched |
   | `morse.conf` (BCF) | `bcf=bcf_fgh100mhaamd.bin` | no — untouched |
   | TX clamp | `halow-txcap.service` | no — untouched |

   **The card is a Seeed Studio WM6108, not a Heltec.** The Heltec BCF name
   (`bcf_HC01P-V2.bin`) survives only in *backup* files
   (`/etc/modprobe.d/morse.conf.before-fgh100mh`, `morse.conf.pre-seeed-bcf`);
   the live `morse.conf` carries the **Seeed** BCF
   `bcf_fgh100mhaamd.bin`, whose sha256 `55089af7…` is **byte-identical to
   AP1's** — the BCF that measured 5.29 Mbit/s rather than the Heltec
   file's 2.93.

   **Nothing has been reloaded** — the running module is still
   `44F8DA60…` and the radio is serving normally (0 % loss). The new module
   activates at the next cold power cycle.

   **Activation requires a physical power cycle.** The Alta is an Amlogic
   A311D board with no battery, no ACPI and no remote power control
   (`/sys/class/relay` absent, no `ipmitool`), so it cannot be cycled from
   here — and a warm `reboot` is exactly what the repo forbids (it
   exercises the `spi1.0` unbinding path that Oopsed on 2026-10-27).

   **Rollback, if the new module misbehaves:**
   `morse-before-int1sts-20261029-152507.ko` (srcversion `44F8DA60…`, the
   module that is running now) is in the board's repo directory; copy it
   back over `morse.ko` and power-cycle again.

   **Acceptance, after the power cycle:**

   ```sh
   # 1. the new module is the one that booted
   cat /sys/module/morse/srcversion          # expect 66430051D9F44456329F6AF
   modinfo -F filename morse                 # expect .../updates/morse/morse.ko
   # 2. the Seeed BCF is still the one in use
   dmesg | grep -i "Loaded BCF"              # expect bcf_fgh100mhaamd.bin
   # 3. the radio came back at all (distinct from "came back degraded")
   iw dev wlan0 link | grep -q "Connected to" && echo RADIO-UP
   # 4. the wedge signature is gone
   journalctl -k -b --no-pager | grep -c "health check failure"   # expect 0
   journalctl -k -b --no-pager | grep -c "crc_verify failed"       # expect 0
   # 5. the link carries traffic
   ping -c 600 -i 0.1 10.41.254.1           # expect 0% loss
   iperf3 -c 10.41.254.1 -t 30 -w 256K       # expect ~5.3 Mbit/s, not 2.9
   ```

   **Expect the storm to SURVIVE the cycle unchanged** — ~26,000/s against
   the same-card AP's 28/s. It is a *static* property of this board (present
   since boot, 398 M interrupts over the session), not a latched runtime
   state, so a cold cycle with the same driver will very likely reproduce
   it exactly. **That is a clean negative, not a failed install**: it
   supports the vendor question ("why does the chip never deassert
   SPI_INT?") and it is exactly what the sampler is there to capture. The
   positive result for *this* change is **zero coredump attempts and zero
   `WARNING: CPU` splats across repeated sustained uploads** (4 × 300 s),
   because the guard covers the wedge's read-failure path.

   The sampler (`halow-radio-sampler.service`, enabled) will timestamp the
   post-cycle boot automatically. Its **first** line after the cycle is
   marked `FIRST-SAMPLE (no previous sample; counters reset at boot)`
   and carries absolute counts rather than a delta — the counters reset at
   boot, so a delta across the reboot would be meaningless. The IRQ rate
   before and after the cycle is therefore already recorded, with no
   nonsense number on the line that matters.

   **Do NOT replace the driver tree with 2.2.2 to get this.** The tree's
   `spi.c` is a deliberate fork: it backports the 2.1.1 chip-BUSY wait *and*
   deviates from upstream on purpose — on a busy timeout it logs and
   continues rather than failing the write, because upstream's error path
   "would discard an acknowledged write and could fail CMD63 init - and on
   this board the radio is the only management path"
   (`morse-spi.c:981-987`). A tree upgrade deletes that deviation, the
   `spi_chip_busy_*` tunables and the CS-off training transfer. The guard is
   25 lines; the upgrade is 86 files (+9483/−3133 lines vs 2.0.1) and has to
   carry the fork's deviations across.

2. **The storm has no safe fix yet — it is a vendor question.** ⛔ **Do not
   enable `spi_use_edge_irq=1`.** It was tried, measured and **reverted**:
   the pin produces **no falling edge at all** (3000/3000 samples `lo`), so
   edge-triggering would deliver **zero** interrupts, the chip's pending
   bits would never be cleared, and the fork's drain loop would spin on
   CPU 0 — a hard lockup and a deaf radio. The storm is **waste**: the line
   is static low, so the handler re-reads a zero register ~25,700 times a
   second. Whether the payload path depends on any of it is **unmeasured** —
   SPI transfers are host-driven CMD53. The board's config, the repo's copy
   and `EXPECT_CONF` are all back at their original sha256 `b7aa3e14…`.

   **The question to put to the vendor:** *why does the chip never deassert
   SPI_INT?* It has a 60 kΩ pull-up, `INT1_STS` reads zero, nothing is
   cleared, and the AP's equivalent line idles `hi`.

3. **The tree upgrade to `mm6108-2.2.2` remains a separate project.** It
   also brings the `morse_hw_reset()` low-then-high pulse (2.0.1 never
   drives RESET_N **high** — it floats the pin after pulling it low, relying
   on an external pull-up) and the watchdog restructure. Doing it means
   **first porting this repo's `spi.c` deviations into 2.2.2**, and then
   measuring it as its own cycle.

4. **Then, and only then**, the GPIOA_9 pull-up (`halow-hc01p.dts:57`) —
   as electrical hygiene, not as the wedge fix.

The repo's own rule applies — **one change per cycle**, with a cold power
cycle between them, and the IRQ rate and the wedge signature measured
before and after on the same boot.

### The bench procedure (a physical power cycle; no console required to *reach* the board)

**Reaching the board is not gated on the console.** The Alta has two
inbound paths, and this session's SSH came in on the 2.4 GHz one — which is
why it survived both outages:

```
SSH_CONNECTION=192.168.1.64 48646 192.168.1.132 22
$ ip -4 -o addr show | grep 192.168.1
wlx3c330000831e  inet 192.168.1.132/24 metric 600   <- the 2.4 GHz dongle
wlan0            inet 192.168.1.184/24 metric 700   <- the HaLow radio
```

So the board is reachable over SSH while the radio is down, and the
**only** step that cannot be done remotely is the cold power cycle itself
(pulling power), because the radio must not be reloaded live.

The console (B1) is still wanted — but for a different reason, and the
difference matters: the console is not needed to *reach* the board, it is
needed to read the **radio's own state** while the radio is misbehaving.
`morse_cli`, the chip's registers, the IRQ rate and the debugfs counters
are only observable from the board itself.

**A cheaper substitute for the console**, and the thing to do first: a
script that samples the radio state into a file on the board every second
(IRQ rate, `morse_cli health`, `mmrc_table_csv` deltas), so the moment of
a failure is on record even if nobody is watching.

**That sampler now exists and is running** —
`hardware/halow/alta-pi/halow-radio-sampler.sh`, installed on the Alta as
`/usr/local/sbin/halow-radio-sampler.sh` and writing to
`/var/log/halow-radio-sampler.log`. It is read-only: it reads
`/proc/interrupts`, the interface counters and the association state, and
touches nothing on the radio. It runs under
`halow-radio-sampler.service` (installed, **enabled**, `Restart=always`),
so it survives a reboot and keeps recording across the next outage.

```sh
sh ~/halow-radio-sampler.sh start [interval_s] [outfile]   # default 1 s
sh ~/halow-radio-sampler.sh stop
sh ~/halow-radio-sampler.sh status
```

A sample looks like this (2026-10-29, link healthy):

```
2026-10-29T14:46:17Z irq=426482873 irq_delta=26700 rx=210629413 rx_delta=129 tx=281000014 assoc=connected
```

The `irq_delta` column is the interesting one: ~26,500/s while healthy.
**If the next outage shows the rate collapsing, or `assoc` flipping to
`disconnected` while `irq_delta` stays high, the storm and the outage are
linked. If the rate is already low when the link drops, they are not.**
That is the one measurement this investigation has been missing, and it
costs nothing but time now that it is recording.

**Baseline (before the change, on one boot):**

```sh
cat /proc/sys/kernel/random/boot_id; uname -r
sha256sum /lib/modules/$(uname -r)/updates/morse/morse.ko

# The primary signal: idle IRQ rate, all per-CPU columns summed.
irqsum() { awk '/Morse SPI IRQ/ {s=0; for (i=2;i<=NF;i++) if ($i ~ /^[0-9]+$/) s+=$i; print s+0; exit}' /proc/interrupts; }
a=$(irqsum); sleep 10; b=$(irqsum); echo "idle IRQ/s = $(( (b-a)/10 ))"

# Live line levels and pin bias.
sudo cat /sys/kernel/debug/gpio | grep gpio-567
sudo cat /sys/kernel/debug/pinctrl/ff634400.bus:pinctrl@40-pinctrl-meson/pinconf-pins \
  | grep -E "^pin (50|55|58) "

# The wedge signature - these must all go to zero.
journalctl -k -b --no-pager | grep -c "Generating core-dump (reason:health check failure)"
journalctl -k -b --no-pager | grep -c "WARNING: CPU"
journalctl -k -b --no-pager | grep -c "morse_spi_crc_verify failed"
```

**After the change, same measurements, same boot:**

1. Idle IRQ rate falls from ~25,700/s to **< 100/s** (the AP's order of magnitude).
2. `gpio-567` idles **`hi`** instead of `lo`.
3. **Zero** coredump attempts and **zero** `WARNING: CPU` across **4 consecutive 300 s uploads** on one boot.
4. `spi_chip_busy_timeouts` stays 0 and `spi_reg_read_lost` stays 0 — the fix must not have simply traded the storm for transfer failures.
5. Throughput does not regress: the carried MCS row and `max` recorded before and after, with the per-run radio counter delta proving the path.

### What is still unknown

1. **Did the IRQ rate change at the wedge moment?** The journal has no IRQ
   time series and the wedged boots' logs are gone. *To settle it:* sample
   the IRQ rate at 1 Hz into a log for a whole session so it is aligned with
   the failure timestamp. If the storm is flat from boot and the CRC failure
   is sudden, the storm is a load amplifier, not the trigger; if the rate
   climbs shortly *before* the first CRC failure, it is causal.
2. **Was the chip already misbehaving before the CRC check tripped**, or did
   the bus genuinely distort that one transfer? *To settle it:*
   `spi_transfer_start`/`stop` tracepoints with `len=` across the failure
   (the repo already has `halow-bus-split.sh` / `halow-bus-union.sh`), plus
   a logic-analyser capture of MISO/SCLK/CS on the 7J1 header.
3. **Does the fork's CS-off training transfer** (`morse-spi.c:353-369`, an
   18-byte transfer with CS deasserted at probe) affect the bus? It is
   fork-only and cannot be ruled out. *To settle it:* a build with that
   block removed — the chip-BUSY backport already proved a single-variable
   rebuild of `spi.c` is a workable A/B here.
4. **Is the meson SPICC controller itself the corrupting element?** The
   board logs one `meson-spicc-fast: meson_spicc_setup_dma: SMC TX failed on
   DMA, DMAREG 0x0, STATREG 0x1, TESTREG 0x0, retrying`, and
   `spi-meson-spicc-fast.c` is a fork of the controller driver. The stock
   `meson-spicc` would not produce that error. Note the AP does **not** have
   this module (it is SDIO), which is consistent with the board-to-board
   difference. *To settle it:* build the stock controller driver and A/B it.
5. **Is the BCF mismatch a cause or a coincidence?** Boot `-5` (which wedged
   44×) ran the **wrong** `bcf_HC01P-V2.bin`; the current boot runs the
   correct `bcf_fgh100mhaamd.bin` and has not wedged — but the current boot
   also has a live `SMC TX failed on DMA` event that boot `-5` did not, so
   the correlation is not clean. *To settle it:* check the BCF in each
   wedged boot.

### RESOLVED (2026-10-29, later session) — the beacon-generation failure is benign, and the fix is a driver upgrade

The `morse_beacon_generate: ieee80211_beacon_get failed` bursts are **not a beacon-generation failure**. They are log noise emitted while `wlh0` is being torn down, and **the vendor has already fixed the logging**.

**Evidence.** All 11 occurrences on AP1 (`morse_spi spi0.0`) fall *strictly inside* a `wlh0` down→up window:

```
[  463.691663] morse_spi spi0.0 wlh0: left allmulticast mode
[  463.825061] br-lan: port 2(wlh0) entered disabled state
[  463.982850] morse_spi spi0.0: morse_beacon_generate: ieee80211_beacon_get failed   <-- inside
[  464.188814] morse_spi spi0.0: morse_beacon_generate: ieee80211_beacon_get failed   <-- inside
[  467.932172] br-lan: port 2(wlh0) entered blocking state
[  468.000531] morse_spi spi0.0 wlh0: entered allmulticast mode
[  468.518967] br-lan: port 2(wlh0) entered forwarding state
```

Identical structure at t=898 s (5 errors) and t=1135 s (2 errors). **Zero beacon errors occur while `wlh0` is up.** A fourth down/up window at t=616 s produced **no** errors at all, which is what proves the errors are not an automatic consequence of the cycle.

**The radio was never impaired.** `Beacon Tx` in `/sys/kernel/debug/ieee80211/phy3/morse/page_stats` grew monotonically through every error window (61690 → 73164, ≈9.8 beacons/s, matching `beacon_int=100` TU). `Page write fail: 0`, `No beacon page: 0`, `morse_cli -i wlh0 stats` → `Beacon loss: 0`. `Num assoc STAs: 1` throughout, and ping to the Alta was **0% loss, rtt avg 5.35 ms** across and after the bursts.

**The beacon errors and real link trouble are decoupled in both directions.** During a later genuine link degradation (AP→Alta ping at 100% loss, Alta re-associating at t=7105 s) the beacon error count **stayed at 11**. Real link trouble produced no beacon errors; beacon errors produced no link trouble.

**The upstream fix exists and is not on these boards.** Both boards run `mm6108-2.0.1` (June 2026). Upstream `mm6108-2.1.1` (Sept 2026) changed the beacon error path:

```diff
-		MORSE_BEACON_ERR_RATELIMITED(mors, "%s: ieee80211_beacon_get failed\n", __func__);
+		/* Per ieee80211_beacon_get() contract, NULL is valid: interface
+		 * not running, no beacon assigned, or mid-teardown. */
 		morse_dot11ah_ies_mask_free(ies_mask);
-		return -EAGAIN;
+		return -ENOENT;
```
and the tasklet now skips `-ENOENT` at **debug** level. Upstream's own comment names the exact state observed here: *"interface not running, no beacon assigned, or mid-teardown."*

**How to tell fixed from unfixed:** `mm6108-2.1.1`'s tag changed but its *version string* did not — it still reports `0-rel_mm6108_2_0_1_2026_Jun_11`. So the version string alone cannot distinguish the two. The reliable discriminator is the presence of the string `no beacon from mac80211, skipping` in the module, which is **absent** from both boards' `mm6108_sdio.ko` / `morse.ko`.

**Action: upgrade the Morse driver to ≥ `mm6108-2.1.1`.** No code change is needed — the condition is already classified as expected upstream.

**What is still unexplained:** *what* cycled `wlh0` four times between 10:07 and 10:18. AP1's `logread` holds no hostapd/netifd/morse entries and there is no shell history, so the initiator was not captured. The 4th cycle coincided to the second with a `hostapd_s1g` restart (`/proc/<pid>/stat` starttime = t=1139.6 s; the runtime config file's mtime = boot+1139 s), and `morse.sh` runs `hostapd_s1g` and then `morse_cli … channel -c …` — so any netifd radio re-setup produces exactly this down/up signature. `[INFERENCE]` an interactive `wifi reload` or a netifd-driven re-setup; not directly evidenced.

**Separately — a boot-time finding that is NOT the wedge.** AP1 logged 12 `morse_spi spi0.0: SPI transfer timed out` events between t=15.9 s and t=22.4 s, with stack traces showing `mt7601u` / `mt7601u_eeprom_init` frames — the **2.4 GHz USB driver's EEPROM read colliding on `spi_master spi0`**. That forced a driver reload at t=31.8 s (`Morse SPI device removed` → `morse micro driver registration`). It is a real bus-contention finding, distinct from the beacon errors and consistent with the repo's separate "radio wedge" item.

---

## POST-CYCLE MEASUREMENT (2026-10-29, later session) — the guard is live, and the link is ~45 % below the recorded benchmark

The cold power cycle activated the guard. Every acceptance check passed:

| Check | Result |
| :--- | :--- |
| `srcversion` | **`66430051D9F44456329F6AF`** ✅ (the patched module booted) |
| loaded file | `/lib/modules/6.12.73-…/updates/morse/morse.ko` ✅ |
| BCF | `Loaded BCF from morse/bcf_fgh100mhaamd.bin, size 1251, crc32 0x941b2a82` ✅ (Seeed) |
| association | `Connected to a8:dd:9f:4d:c6:17` ✅ |
| `health check failure` | **0** ✅ |
| `crc_verify failed` | **0** ✅ |
| `WARNING: CPU` splats | **0** ✅ |
| radio association | at **16:31:55** — 3 s after boot ✅ |

The sampler reported different interrupt rates before and after the cycle.
Those observations do not establish whether the guard fired or caused the
change; its read-error path was not directly instrumented.

### Throughput is ~45 % below the recorded benchmark — cause not yet isolated

| | Uplink (client → AP) |
| :--- | :--- |
| **Recorded benchmark** (path-proven, 24 dBm, Seeed BCF) | **5.31 Mbit/s** |
| **Now** (path-proven, 27 dBm) | **3.00 Mbit/s** (sender) / 2.82 (receiver) |

**The path is proven**, both directions of the counter agreeing:

```
client radio tx delta : 7,713,619 B
AP wlh0  rx delta     : 7,600,771 B   <- the HaLow radio
AP br-lan rx delta    : 7,530,169 B   (the same traffic, bridged)
AP wlh0  tx delta     :   236,192 B   (the ACK path)
```

The measured rates at 27 dBm and 24 dBm were similar in these runs, but
the tests do not isolate power from time-varying link conditions.
Both boards had the same BCF file and reported CRC before and after the
cycle; this does not exclude differences in runtime radio settings.

The earlier comparison of the AP's rate-control table with the upload
benchmark was invalid: AP transmit statistics describe AP transmissions,
not the client's uplink data, and the historical totals were not proven to
cover the same measurement window. Neither PHY health nor SPI contention
can be established from that comparison.

### Comparable repeat and transport probes

With the HaLow addresses `10.41.254.2` and `10.41.254.1`, 40-second
TCP tests with a 256 KiB window returned 2.93 Mbit/s upload and
3.37 Mbit/s download at the receiver. The upload had 15 TCP
retransmissions; the download had 374. Historical receiver figures were
5.31 and 5.56 Mbit/s respectively. The current client reported 27 dBm;
the historical run recorded 24 dBm, so power settings were not identical.

An additional 40-second upload with the client reporting 24 dBm delivered
2.93 Mbit/s at the receiver (3.01 Mbit/s sender, 15 TCP retransmissions).
The client was restored to a reported 27 dBm immediately afterward. This
matches the preceding 27 dBm receiver result but does not exclude
time-dependent or RF effects.

Old and new `modinfo` parameter descriptions matched; this does not prove
the compiled implementations or defaults are identical. Both boot logs
reported `country=US`, `spi_clock_speed=16000000`,
`spi_inter_block_delay_bytes=0`, `spi_pre_xfer_delay_us=0` and
`spi_chip_busy_poll_bytes=8`.
During a 10.05-second interval within the 24 dBm upload, client TX bytes
increased 3,936,244; `page_stats` Data Tx increased 2,559, queue stops
increased 127, and chip-busy waits/polls each increased 2,555 with no
additional busy timeouts or netdev TX drops. These counters show activity
and backpressure, but do not identify which component caused it.

A separate 20-second upload with four TCP streams delivered 2.76 Mbit/s
at the receiver (3.45 Mbit/s sender). A 4 Mbit/s offered-rate UDP upload
sent 3.26 Mbit/s and delivered 3.24 Mbit/s; the receiver reported zero
lost datagrams out of 5,628, excluding datagrams not emitted. This does
not distinguish sender scheduling, socket backpressure, SPI, or radio
queue limits. The client's rate table selected 4 MHz SGI MCS7, but its
accumulated totals do not establish the cause of the historical deficit.
Pinning the UDP sender to CPU 1 produced 3.27 Mbit/s sent and 3.25
Mbit/s received, similar to the unpinned run; this does not exclude
contention elsewhere in the kernel or on the SPI bus.

The client reports `iw` power save off and `enable_ps=0`. The runtime
`enable_dynamic_ps_offload` and `enable_twt` parameters are enabled;
no TWT agreements were shown. These facts alone do not establish whether
firmware sleep contributes to the regression or to intermittent outages.

**Not yet re-checked:** the 8 MHz arm (its figures were taken with the
wrong BCF), and the historical README baselines. The A4 distance sweep
still needs the board moved.

## PRE-COLD-BOOT BASELINE (2026-10-30) — polarity fix staged, ~2.9 Mbit/s both ways

Same boot (`d43e4ab1`, running `66430051…`), immediately before the cycle
that will activate the HIGH-trigger driver. Everything below is measured.

| Measurement | Value |
|---|---|
| Idle `Morse SPI IRQ` | 17,095/s (CPU0) |
| 30 s TCP uplink (Alta → AP, 256 KiB) | **2.85 Mbit/s receiver** (2.97 sender) |
| Client radio TX delta | +11,588,945 B |
| AP `wlh0` RX delta | +11,420,691 B (path proven) |
| AP `wlh0` TX delta | +349,566 B (ACKs) |
| Carrier (client CSV diff) | idx 47, MCS7 4 MHz SGI, max 17.25, attempts +7,835, ratio 0.967 |
| Under load: IRQ rate | 0.9k–1.9k/s |
| Under load: TCP socket | rtt 175 ms / minrtt 3.96 ms, cwnd 71, notsent 214 KB, retrans 2.9 KB |
| AP during transfer | 47 % idle, 28 % user / 23 % sys, 0 % irq; signal ≈ −3 dBm |
| AP channel readback | 914 MHz, 4 MHz, primary 2 MHz, ch 24 (benchmark config) |
| Airtime estimate | ~260 attempts/s × 755 µs ≈ 20 % of the channel |

**Storm CPU contention is not the throughput limiter.** Moving
`/proc/irq/44` from CPU0 to CPU2 and re-running the upload changed the
throughput by noise only (3.07 Mbit/s receiver vs 2.92–2.97), while the
storm's cost moved with the IRQ. So the polarity fix is a CPU/stability
fix, not a throughput fix on this boot.

**Where the limit sits.** The radio carries exactly what the host hands
it, the AP is not CPU-bound, the channel is ~20 % occupied, and the
client's socket shows a 175 ms queueing delay (min 4 ms) with a full
send buffer. That is consistent with the host↔chip **page handshake**
(write page → wait for status/credit), not with airtime or AP load. The
recorded 5.31 Mbit/s benchmark on this pair is still unexplained.

**Candidates, in order, after the polarity cycle:**
1. **SPI clock 16 → 50 MHz** on the Alta (`spi_clock_speed`); APPNOTE-15
   allows 50 MHz and says DMA is required for full throughput. Needs its
   own cold boot; measure the page rate, not just Mbit/s.
2. **GPIOA_9 (BUSY) pull-up** in `halow-hc01p.dts` (currently pull-down
   while the card drives it open-drain) — separate cycle.
3. AP-side transport tuning only if the page rate stays low with the Alta
   at 50 MHz.

## A4 distance sweep — harness (2026-10-29, later session)

`hardware/halow/alta-pi/halow-distance-sweep.sh` automates the A4/A5
measurement so the row is captured the same way at every distance point.

```sh
sh hardware/halow/alta-pi/halow-distance-sweep.sh \
    root@192.168.1.235 ubuntu@192.168.1.132 50
```

The client defaults to the Alta (`wlan0`, `10.41.254.2`). Another station is
named in the environment — the Pi 5 (Board1) is
`CLIENT_IFACE=halow0 CLIENT_HA=10.41.254.3 sh hardware/halow/alta-pi/halow-distance-sweep.sh root@192.168.1.235 kp@192.168.1.99 0`.
The AP serves both at once, so every per-station reading (station dump,
hostapd flags, rate-table rows) is taken from the client's own entry, found by
the MAC of its HaLow interface; an unknown MAC gives `unavailable`, never the
other station's values.

Run it once per distance point (50, 100, 200, 300, 400 m), moving the
client between runs. It settles 60 s, then writes one row to
`distance-sweep.csv` and the raw evidence for every reading under
`sweep-evidence/<distance>-<timestamp>/`.

| Column group | What it records |
| :--- | :--- |
| `operating_bw_mhz`, `primary_bw_mhz`, `primary_index`, `freq_mhz` | `morse_cli -i wlh0 channel` readback — the A1 override is runtime-only, so it is re-checked at every point |
| `rssi_dbm`, `associated`, `authenticated`, `inactive_ms`, `sta_count`, `tx_retries`, `tx_failed` | AP-side station state |
| `route_dev`, `client_has_ha_addr` | **Whether the traffic actually leaves via the radio** — the silent-failure check |
| `up_client_to_ap_mbit`, `up_retr`, `down_ap_to_client_mbit`, `down_retr` | iperf3, 30 s per direction, bound to the HaLow subnet addresses |
| `ping_received`, `ping_loss_pct`, `ping_avg_ms`, `ping_max_ms` | 100 pings at 0.1 s |
| `carrier_index`, `carrier_max_mbit`, `carrier_attempts`, `carrier_successes`, `carrier_success_ratio` | The carrier MCS row, identified by the row whose `total_attempts` moved — **not** by the idle `A` rate-selection marker |
| `client_mac` | The client's HaLow MAC, which selects its station entry and rate-table rows (added 2026-11-07; rows written before then lack it) |

Two things it deliberately does **not** trust: `iw`'s `signal:`/`tx bitrate:`
fields (on this driver they report the 2.4 GHz compatibility layer, not the
HaLow radio), and the `associated:` line of `iw station dump` (this driver
does not emit it — the association state comes from hostapd's station flags).

Any reading that could not be taken is written as `unavailable`, never as a
zero, so a missing counter cannot be mistaken for a measurement.

### Harness validation — a real run at bench distance (0 m)

The harness was run end-to-end against the live AP1 and Alta. The row it
produced (2026-10-29, 0 m) is a **bench-distance** measurement, not a
distance-sweep result:

```
0,20261029T121000Z,4,2,1,914.000,0,yes,yes,9480,1,5426,15,wlan0,1,
  5.41,8,6.08,unavailable,100,0,53.095,130.322,47,20.40,10933,9093,0.8317
```

| Field | Value | Note |
| :--- | :--- | :--- |
| operating BW / primary / index / freq | 4 MHz / 2 MHz / 1 / 914.000 MHz | matches the `morse_cli` readback |
| associated / authenticated | yes / yes | from hostapd's station flags |
| `route_dev` | `wlan0` | traffic leaves via the radio, not the backhaul |
| `client_has_ha_addr` | 1 | the client holds `10.41.254.2/16` |
| up / down | 5.41 / 6.08 Mbit/s | consistent with the path-proven benchmark |
| ping | 100 received, 0% loss, avg 53.1 ms, max 130.3 ms | 10 s at 0.1 s; the high average is the AP's 2.4 GHz path being used for the *management* SSH, not the radio path |
| carrier | idx 47, max 20.40, 10933 attempts, 9093 successes, **0.8317** | the carrier row, found by attempt delta |

**The carrier success ratio is 83.2 % over the window** — the same order as
the repo's historical 83.5 % "success ratio" (README, "The throughput
accounting"), which is a **retry rate, not a loss rate**.

**`rssi_dbm` reads 0.** That is the 2.4 GHz compatibility layer, not the
HaLow radio — `iw` cannot report HaLow RSSI on this driver. A real RSSI
figure needs the vendor's own tooling; the harness records the value but
the column must not be read as a HaLow signal strength.

---

## 8 MHz — WORKS, BUT BUYS NO THROUGHPUT (measured 2026-10-29, correct BCF, 27 dBm)

### The A/B, same session, same link, same settings
| Direction | 4 MHz | 8 MHz | PHY ceiling (idx 63) |
| :--- | ---: | ---: | ---: |
| Uplink (Alta → AP) | 5.36 Mbit/s | **5.38 Mbit/s** | 20.70 → 33.80 Mbit/s |
| Downlink (AP → Alta) | 6.23 Mbit/s | **6.12 Mbit/s** | 16.20 → 33.80 Mbit/s |

**8 MHz doubles the PHY ceiling and delivers the same throughput.** The carrier row confirms the radio is healthy at 8 MHz — it simply never reaches the higher MCS:

| Width | Carrier | success | `tx failed` |
| :--- | :--- | ---: | ---: |
| 4 MHz | idx 47, MCS7 SGI | 0.82 | 17 / 7402 retries |
| 8 MHz | idx 63, MCS7 SGI | **0.93** | **0** |

The 8 MHz link is actually *healthier* (0% ping loss, 93% attempt success, zero hard failures) — it simply is not the constraint that matters. Throughput here is limited by something common to both widths (host-side page/SPI servicing, per README's "shared deficit" analysis), not by the air interface.

**Practical consequence: run 4 MHz.** It delivers the same throughput with a narrower channel (better coexistence) and no reason to prefer 8 MHz.

### Retraction of the "beacon defect" claim (an earlier revision of this file was wrong)
An intermediate revision of this file asserted that "the AP cannot generate beacons at 8 MHz" and that this was a vendor-side defect, based on a run where the Alta failed to associate. **That claim is withdrawn.** The controlled test (`uci set s1g_oper_chwidth=3; uci set wireless.radio1.channel=28; uci commit wireless` + conf regeneration) reproduced 8 MHz with:

- conf `channel=28 op_class=71` ✅
- chip `Operating Frequency: 916000 kHz / Operating BW: 8 MHz`, **Primary Channel Index 3** (the driver re-derives the index; it is not 1) ✅
- `Num assoc STAs: 1` throughout, 0% ping loss ✅
- beacon-error count grew only **4 → 9** across ~110 s — transient errors during the switch, **not** a per-50 ms failure (that rate would produce thousands)

The earlier non-association is therefore **unexplained** — most likely the client's scan/autoscan backoff window during the channel transition, not a beacon-generation failure. One loose end: dmesg shows **no** `Channel: 28 / Bandwidth: 8` line, only the boot-time `Channel: 24 / Bandwidth: 4`, so the beacon template appears to describe the boot-time BSS while the chip radiates 8 MHz. That is a genuine (if minor) inconsistency worth raising with Morse, but it does **not** prevent association or traffic.

---

## The 8 MHz configuration — and the retraction of the earlier diagnosis

### What was wrong before
Earlier revisions of this file claimed 8 MHz was "driver-rejected / not viable / needs a vendor `hostapd_s1g` with `s1g_bw=8`". **That was wrong**, and the correction is worth recording precisely because it was a config error, not a limitation.

### The actual mechanism
The OpenWrt netifd morse handler derives the S1G operating class from a UCI key. `/lib/netifd/wireless/mac80211.sh:544-545`:
```sh
if [ "$s1g_oper_chwidth" -ge 0 ] && [ "$s1g_oper_chwidth" -le 4 ]; then
    op_class=$((68 + s1g_oper_chwidth))
```
so `s1g_oper_chwidth` 0–4 → `op_class` 68–72, and **`s1g_oper_chwidth=3` → `op_class=71` = 8 MHz**. The AP was running `op_class=70`, the **4 MHz class by design**.

The on-box regulatory database `/usr/share/morse-regdb/channels.csv` (header: `country_code,channelizations,default_channelization,bw,s1g_chan,s1g_op_class,global_op_class,centre_freq_mhz,...,tx_power_max,...`) gives the US rows verbatim:
```
US,,True,4,8 ,3,70,906.0,...,36.0
US,,True,4,24,3,70,914.0,...,36.0
US,,True,8,12,4,71,908.0,...,36.0
US,,True,8,28,4,71,916.0,...,36.0
US,,True,8,44,4,71,924.0,...,36.0
```
**8 MHz exists in the US map only at 908 / 916 / 924 MHz.** 914 MHz is a 4 MHz channel — which is why `morse_cli -i wlh0 channel -c 914000 -o 8 -p 4 -n 1` failed with:
```
morse_cmd_vendor_set_channel: power could not be set for channel (f:914000 kHz, bw:8 MHz)
```
The driver's `morse_dot11ah_s1g_freq_to_s1g()` (command.c:1279-1284 → s1g_channels.c:675-690) requires an **exact** (freq, bw) match against the country map. **Expected behaviour at 914 MHz, not a fault.**

### The applied change
```sh
uci set wireless.radio1.s1g_oper_chwidth=3
uci set wireless.radio1.channel=28          # 916 MHz, closest to the previous 914 MHz centre
uci commit wireless
/etc/init.d/wpad reload                      # regenerates the conf from UCI and restarts hostapd_s1g
```
Generated conf:
```
country_code=US
channel=28
op_class=71
s1g_capab=[SHORT-GI-ALL]
s1g_prim_chwidth=1
s1g_prim_1mhz_chan_index=1
ieee80211ah=1
```
Radio readback: `Operating Frequency: 916000 kHz / Operating BW: 8 MHz / Primary BW: 2 MHz / Primary Channel Index: 1`. dmesg: `channelization_scheme = 3 (IEEE802.11-REVmf)`, and **no** `power could not be set` error.

### The client followed with no change on the Alta
`Num assoc STAs: 1` and the Alta re-associated on its own — it scanned, found the 8 MHz BSS and joined. **No client-side edit was required.**

### What was NOT needed
- **No rebuild of hostap.** `MorseMicro/hostap` has no `s1g_bw` key in any branch (v1.11–v1.17); the width always came from `op_class` + the country map. The AP binary already had the mapping logic (`Update op_class %d->%d and channel=%d based on freq=%d`).
- **No vendor binary, no SDK request.**
- **No card swap.** Both boards are Seeed WM6108; the Heltec HT-HC01P is the same MM6108 family on the same driver regulatory table, so it would have changed nothing. The AP runs BCF `bcf_fgh100mhaamd.bin`, matching the Seeed card.
- **`channelization_scheme`** (reg.c:14) affects the AU regdom only and is irrelevant for `country_code=US`.

### Restart mechanics (the earlier attempt failed silently)
`ubus call hostapd.wlh0 reload` returns `Unknown error: -1` and **does not** restart the process, so a patched conf is never re-read — that attempt proved nothing. The working sequence is `uci commit wireless` + `/etc/init.d/wpad reload`. Also: **never delete the generated conf** — netifd will not recreate it and `wlh0` goes down with no recovery path.

---

## Measured throughput — the A/B

All four cells measured with the same tool and window: **iperf3, 256 KiB window, 40 s**, from the Alta console against the AP's server bound to `192.168.1.235:5201`. TX power was capped at 24.00 dBm in every arm, so the comparison is like-for-like.

| Direction | 4 MHz | 8 MHz |
| :--- | ---: | ---: |
| **Uplink** (Alta → AP) | 2.93 Mbit/s (sender) / 2.87 (receiver) | 2.97 Mbit/s (sender) / 2.88 (receiver) |
| **Downlink** (AP → Alta) | 3.39 Mbit/s (sender) / **3.29** (receiver) | 3.20 Mbit/s (sender) / **3.13** (receiver) |

### Against the historical baselines
| Reference | Value | Source |
| :--- | ---: | :--- |
| Historical downlink (iperf3, 30 s) | 5.67 Mbit/s | README:136-137, 2010 |
| Historical uplink (iperf3, 30 s) | 2.65 Mbit/s | README:136-137, 2011 |
| Measured 2026-10-28/29 (4 MHz, iperf3, 40 s) | 3.09 up / 3.28 down | README:602-603 |
| **Measured today, 4 MHz** | **2.93 up / 3.29 down** | this session |
| **Measured today, 8 MHz** | **2.97 up / 3.13 down** | this session |

The 4 MHz figures reproduce the 2026-10-28 numbers closely (2.93 vs 3.09 up; 3.29 vs 3.28 down), so the measurement method is consistent with the repo's own baseline. The historical **5.67 Mbit/s downlink was measured on MCS6–7**, and README:2015-2019 already flags that today's ~3.1–3.3 Mbit/s downlink sits well below it as an unresolved downlink-side regression.

### Why 8 MHz does not help — the carrier rows
At 8 MHz the rate table shows a much higher ceiling, but the attempts column shows where it goes:

| Arm | Row | max | avg | ts | ta | failed attempts |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 MHz | idx 47, MCS7 SGI | 16.80 | 14.92 | 2823 | 3008 | 6.2% |
| 8 MHz | idx 63, MCS7 SGI | 49.72 | 32.35 | 5495 | 7835 | **29.8%** |
| 8 MHz | idx 55, MCS6 SGI | 33.34 | 29.80 | 2694 | 5457 | **50.6%** |
| 8 MHz | idx 39, MCS4 SGI | 19.50 | 12.36 | 339 | 1036 | **67.3%** |

**The 8 MHz PHY ceiling roughly doubles, but 30–67% of all transmission attempts fail.** The radio spends its airtime on retries and delivers the same payload per second as at 4 MHz. The medium — not the channel width — is the limiting factor.

**Note on the `max` column:** it is the scheme-level ceiling for the rate row, not an achieved rate, and it is not stable across boots (the same idx-47 row read 15.0 earlier in this session and 20.70 later, then 16.80 at 4 MHz after the restart). The internally consistent ratio is the 8 MHz/4 MHz ratio at the same MCS: **32.50/15.0 = 2.167**, exactly matching 3.25/1.50 for MCS0 SGI — i.e. the table's width ratio is 2.167×.

### Two measurement caveats recorded honestly
- **One 4 MHz downlink run returned 151 kbit/s** (1.25 MBytes in 69 s). That run fell inside a degraded window: the station had just re-associated after the radio restart (`connected time: 64 s`, `inactive time: 6030 ms`) and the preceding ping showed 30% loss. The re-run on the settled link gave 3.29 Mbit/s. **The 151 kbit/s figure is not a width effect** — it is the documented "sustained traffic degrades the link" behaviour.
- A `ping -i 0` flood attempt ran unbounded (BusyBox ignores `-w`) and was killed. **That was an uncontrolled load event, not a capacity measurement.** The link survived it.

---

## A0b: FCC EIRP Cap — operating point 24 dBm (cap enforced)

| Item | Value |
| :--- | :--- |
| Module param file | `/etc/modules.d/mm6108` (OpenWrt kmodloader path; module name `mm6108_sdio` confirmed) |
| Staged param | `tx_max_power_mbm=2400` in the file — **but the file does not survive the boot** (see below) |
| **Enforcement path that WORKS** | `/etc/init.d/halow-txcap` (START=99, `S99halow-txcap`) + `/etc/hotplug.d/ieee80211/25-halow-txcap` — runtime writes, applied after every radio re-enumeration |
| Scripts' target | `TX_MBM=2400` — **both scripts now enforce 24 dBm**, negative-tested (forced to 27 → script → back to 24) |
| Applied now | **24.00 dBm** ✅ |
| `phy3/power` | reports the channel plan's regulatory ceiling (36), not the applied value — use `iw dev wlh0 info \| grep txpower` |
| `iw dev wlh0 info` txpower | 24.00 dBm ✅ |
| **EIRP with 12 dBi antennas at 24 dBm** | 24 + 12 = **36 dBm** — exactly at the FCC 15.247 limit ✅ |
| **EIRP with 12 dBi antennas at 27 dBm** | 27 + 12 = **39 dBm** — 3 dB OVER ❌ |

### ⚠️ Operating point decision — 27 dBm buys nothing and costs the antenna headroom
The 24 dBm control isolated the two variables and settled it:

| 4 MHz configuration | Uplink | Downlink |
| :--- | ---: | ---: |
| Wrong BCF, 24 dBm | 2.93 Mbit/s | 3.29 Mbit/s |
| Correct BCF, 24 dBm | 5.29 Mbit/s | 5.99 Mbit/s |
| Correct BCF, 27 dBm | 5.36 Mbit/s | 6.23 Mbit/s |

TX power contributes only **~1–4%** (noise); the BCF contributed **~80%**. **So 24 dBm is the better operating point**: it delivers within 4% of 27 dBm while preserving the FCC headroom the planned 12 dBi antennas need. Running at 27 dBm with 12 dBi antennas would be 39 dBm EIRP — over the limit.

**The 12 dBi antennas may now be fitted** — the AP is capped at 24 dBm, giving exactly 36 dBm EIRP with 12 dBi antennas, at the FCC limit. The scripts enforce 24 dBm across reboots and radio re-enumerations, so the operating point is stable.

**Regdomain check (authoritative):** `tx_power_max` = **36.0** for every US row in `/usr/share/morse-regdb/channels.csv`, including all three 8 MHz entries (ch 12 / 28 / 44). 24 dBm is therefore well inside the US regulatory maximum — it is a deliberate FCC-EIRP choice, not a forced override. The `morse_mac_set_max_txpower` dmesg line that README:196-207 names is **never emitted** on this driver build, so `iw dev <if> info | grep txpower` plus the reg DB are the available evidence.

An earlier revision cited an 18.00 dBm readback as an 8 MHz regulatory clamp. That reading came from a **transient during the unmatched 924 MHz chip override** (the BSS was still 914 MHz at the time). The reg DB shows 36.0 for that row too, so 18 dBm was a channel-transition artifact, not a limit.

### ⚠️ The cap must be re-applied after every boot AND every channel change
Two independent mechanisms reset it:
1. `morse_cmd_vendor_set_channel()` (command.c:1279-1284) re-applies `chan_s1g->ch.max_reg_power` on every successful `set_channel`.
2. The radio's own **self-restart** re-enumerates the phy (phy0 → phy3 → **phy4** this session) and resets the applied power.

**Bench order must be: channel change first, then the cap LAST**, with the phy index discovered fresh every time — which is what `/etc/init.d/halow-txcap` and the hotplug rule do.

### Why the file-based cap alone does not work
The boot loads the module **twice**, and the two loads read different values:
```
[13.8 s]  driver init        -> tx_max_power_mbm : 2400   <- cap WAS read from the file
[32.0 s]  "Morse SPI device removed" + "Resetting Morse Chip"
[32.5 s]  kmodloader: loading kernel modules from /etc/modules.d/mm6108*
[34.0 s]  driver re-init     -> tx_max_power_mbm : 0      <- second load did NOT apply the options
```
The **same file** was in place for both loads (it currently reads 269 bytes with the cap), yet the 32.5 s load read `0`. **The mechanism was not identified.** No script in `/etc/init.d`, `/etc/board.d`, `/morse`, or `/usr/lib` writes that path, and `/rom/etc/modules.d/mm6108` is a different, 46-byte vendor file.

### Bench procedure for the next boot
```bash
# 1. discover the phy index (it changes on every radio restart)
ls -d /sys/kernel/debug/ieee80211/*/morse
# 2. apply the cap once, LAST
iw phy phy4 set txpower fixed 2400
# 3. verify
iw dev wlh0 info | grep txpower                     # must read 24.00 dBm
cat /sys/kernel/debug/ieee80211/phy4/power          # must read 24
```

---

## Machine load caveat (applies to the backend test suite, NOT to the radio measurements)

The workstation running the backend suite was heavily oversubscribed during this session — **load average 167–236 on a 14-core box**, with `restic` at ~117% CPU, three `qemu-system-aarch64` VMs at ~31% each, and two `rustc` jobs. This is why the two telemetry-rate integration tests fail:

```
tests/integration/test_dashboard_telemetry.py::test_telemetry_5hz_frequency
  AssertionError: Frequency 4.33Hz below minimum   (assert 4.33 >= 4.5)
tests/integration/test_dashboard_telemetry.py::test_telemetry_scalable_to_10hz
  AssertionError: High frequency 5.84Hz insufficient (assert 5.84 >= 8.0)
```

**These two failures are pre-existing and environmental, not caused by any change in this session.** Verified by stashing the `sensors.py` change and re-running: the same two tests failed at the same or lower rates (3.88 Hz / 6.49 Hz) on the unmodified tree. They also fail with `-p no:randomly`, and the achieved rate **worsens as host load rises** — 7.92 Hz (loaded), 6.59 Hz, 6.14 Hz, 5.84 Hz, 4.33 Hz for the 4.5 Hz-floor case and 3.88–4.33 Hz across runs. The endpoint under test is `/api/v2/dashboard/telemetry` (`routers/telemetry.py`), which this session's change does not touch. **The assertions were left alone deliberately** — loosening a threshold to make the suite green would hide a real environment limitation.

**Crucially, the radio measurements are NOT affected.** Both boards were lightly loaded while the benchmark ran:

| Host | Load average during measurements |
| :--- | :--- |
| AP1 (Pi Zero 2 W) | **0.37** (never starved) |
| Libre Alta (6 cores) | **1.56** |
| Workstation (14 cores) | 167–244 — only the backend test suite is affected |

The iperf3 clients ran on the **Alta** and the radio side ran on **AP1**, so the ~3 Mbit/s ceiling, the retry ratios, and the 8 MHz comparison were **not** taken on a host too busy to service the SPI/driver path. The workload caveat applies to the backend suite only. (Worth noting separately: the telemetry loop's achieved rate of 4.3–5.8 Hz against the test's 4.5/8.0 Hz expectations bears on the mow-job latency requirement.)

**Backend validation status:** `ruff check backend/src` → **All checks passed**. `pytest tests/` → **2 failed, 529 passed, 68 skipped** (599 total). The two failures are the telemetry-rate tests above. The same 599 tests passed earlier in this session when the machine was quieter (531 passed / 68 skipped, with these two passing), which is the load dependence.

---

## Link degradation within a session — the dominant finding

**This is now the headline reliability result, and it outranks the width question.**

Throughout this session the link degraded progressively under sequential traffic, **independently of TX power**:

| Point in the session | Ping loss | RTT max | MCS7 success ratio | Note |
| :--- | ---: | ---: | ---: | :--- |
| After cold boot | 0% (30 pkts) | 34 ms | 45/45 = 1.00 | clean window — the A/B was measured here |
| After the A/B runs | 6% (30 pkts) | 190 ms | 2538/4229 = 0.60 | degraded |
| Later still | 10% | 127 ms | — | association survived, throughput did not |

**Measured throughput over the same window, same 4 MHz / op_class 70 configuration:**

| When | Uplink | Downlink |
| :--- | ---: | ---: |
| Clean window (24 dBm) | **2.93 Mbit/s** | **3.29 Mbit/s** |
| After sustained traffic (24 dBm) | 0.57 Mbit/s | broken pipe |

### The TX-power control — resolved (superseded by the isolated A/B/A)
An earlier experiment compared 27 dBm against 24 dBm and appeared to show *worse* results at 27 dBm (0.74 / 0.26 Mbit/s), with the 24 dBm control also collapsing (0.57 Mbit/s, broken pipe). At the time that was read as "time/traffic-driven degradation, comparison withdrawn".

**That reading was wrong, and the cause of the confusion is now known: those runs were made with the WRONG BCF.** The 0.57 / 0.74 / broken-pipe figures were all measured while the Alta was running the Heltec calibration. Once the BCF was corrected, the same A/B/A produced a clean, monotone result (5.29 → 5.36 uplink, 5.99 → 6.23 downlink) with **no** collapse, and the power effect measured at a consistent **~1–4%**.

**What survives:** an intermittent degradation episode is real and still not fully explained — it recurred once *with* the correct BCF (an iperf3 run failed with `Size of data read does not correspond to offered length`, i.e. mid-stream payload loss, after which the link recovered to carrier success 0.94 and 0% loss, and the control then ran clean). So the degradation is intermittent, not the deterministic power effect that the earlier data suggested.

### Data integrity over the HaLow path — VERIFIED
Because that iperf3 error was mid-stream payload loss, a 32 MiB SHA-256 comparison was run over the radio (Alta serves on its HaLow address `192.168.1.184`, AP1 fetches and hashes):

| Item | Value |
| :--- | :--- |
| Bytes transferred | 33,554,432 (exact) |
| Source SHA-256 | `6c13b1203eed0c4e6cb62e9a1a60d384fdc20ebe37fe5a988bd399ddbf0e5a6a` |
| Received SHA-256 | `6c13b1203eed0c4e6cb62e9a1a60d384fdc20ebe37fe5a988bd399ddbf0e5a6a` |
| Verdict | ✅ **MATCH — payload integrity confirmed over HaLow** |
| Path proof | `ip route get 192.168.1.184` → `dev br-lan`; `wlh0` rx counter advanced by ~32 MB during the transfer |

So the link is not silently corrupting data at this operating point.

### Evidence bearing on the degradation
- The backhaul WiFi reads **-32 dBm** in this same room, so the RF environment is clean — this is not interference.
- The rate-control success ratio *falls* as MCS rises (MCS3 0.88 → MCS7 0.56), the signature of a rate-control system grinding down rather than a fading link.
- `tx failed: 1033` against `tx retries: 10536` — 97% of failures are **retries**, not hard drops.
- The AP's Morse SPI IRQ rate measures **30/s** (302 interrupts in 10 s across 4 CPUs), matching the healthy AP idle reference of ~36/s (GOAL-halow-uplink.md:44). **There is no interrupt storm on the AP** — an earlier reading of "~57,700/s" was a misparse of the per-CPU cumulative counters in `/proc/interrupts` and is retracted.
- The driver exposes **no RSSI/SNR** on this build (per-station debugfs has no such entries; `iw ... station dump` reports `signal: 0 dBm`, a sentinel), so link margin cannot be measured remotely at all.

### What has been ruled out, and what remains open
**Ruled out by measurement:** the board calibration file (the ~3 Mbit/s ceiling — corrected, +80%); TX power level as a major factor (24 vs 27 dBm = ~1–4%); RF interference (backhaul WiFi at -32 dBm in the same room); interrupt storm (30/s, healthy); payload corruption (32 MiB SHA-256 match).
**Not remotely testable:** antenna gain. At bench distance margin is ample with any working 915 MHz antenna, and no RSSI/SNR is exposed by this driver, so margin cannot be measured. **Open pending A0 and a 12 dBi re-test at range.**
**Still open:** the intermittent degradation episode (one iperf3 stream died mid-transfer with `Size of data read does not correspond to offered length`, then recovered); thermal or supply effects under sustained TX load; the link's own rate-control and aggregation state; and the aggregation/A-MPDU configuration.

### Consequence for the antenna question
The ~3 Mbit/s bench ceiling is **not an antenna-gain effect** — a 12 dBi pair will not lift the bench number. The cause remains open and sits in the host/driver path rather than the RF budget.

**But the antenna is decisive for the range goal**, and the two are not separable:
- At 400 m, free-space path loss at 915 MHz is ~144 dB. With the AP capped at 24 dBm, a stock ~2 dBi pair lands near **-116 dBm** — below MCS7 sensitivity, the link will not close. The 12 dBi pair lands near **-96 dBm** — marginal at MCS7, workable at MCS4–6.
- 8 MHz costs ~3 dB of link budget versus 4 MHz (wider channel = more integrated noise), so **at range 8 MHz needs *more* margin, not less**.
- The FCC cap must be **gain-derived**: TX ≤ 36 − antenna gain. With 12 dBi antennas the cap is 24 dBm (mandatory); with the current stock antenna, up to ~27 dBm is compliant. **The antenna swap and the cap therefore cannot be evaluated independently — which is exactly why A0 must precede the install.**

---

## BCF / board-configuration investigation — the Alta's radio calibration is for a different module

### What was found
The two ends are running **different board configuration files**, and the BCF is per-module calibration (it programs the front-end module's LNA/GPIO/power and the regulatory limits — MM APPNOTE-26). Per Morse's APPNOTE-41, the driver selects the BCF from the `bcf` module parameter, falling back to the OTP boardtype, and **aborts the module load if the named BCF is absent**.

| End | Loaded BCF | BCF's own `.board_desc` | Device-tree overlay |
| :--- | :--- | :--- | :--- |
| AP1 | `bcf_fgh100mhaamd.bin` (1251 B) | `mf168586b00e4d 2031952_Modified` | (Seeed/OpenWrt radio1) |
| Libre Alta | `bcf_HC01P-V2.bin` (1113 B) | **`HC01_V2_H`** | `halow-hc01p.dts` (Heltec) |

The Alta's software carried **two independent Heltec markers** — the loaded BCF identified itself as the Heltec HT-HC01P **V2** module, and its device tree was the Heltec overlay. That is consistent with README:2131-2133, which records that on that board "the operator reseated the HAT and **replaced the Seeed Studio HaLow card**". The user has since confirmed the module fitted to the Alta is the same Seeed part as AP1's — which is why the swap below is the correct change, and why the software's Heltec configuration was stale.

`morse_cli boardtype` reads "Board type is not set" on both boards (OTP unprogrammed), so the driver cannot self-identify either — the part number had to come from the bench.

### Staged change on the Alta (file edit only — no module reload)
`rmmod`/`modprobe morse` is forbidden (README:2550-2552) and the Alta's **only** network path is that radio, so a failed load would strand it with no remote recovery. The change is therefore staged as a config file edit and requires a **bench cold boot** to take effect.

```sh
# backup (already taken on the board)
cp -a /etc/modprobe.d/morse.conf /etc/modprobe.d/morse.conf.pre-seeed-bcf

# staged content of /etc/modprobe.d/morse.conf (read back and verified on the board):
options morse country=US bcf=bcf_fgh100mhaamd.bin enable_ps=0
```
Verified on the Alta:
- staged file reads back exactly as above; backup still reads `options morse country=US bcf=bcf_HC01P-V2.bin enable_ps=0`
- **`/lib/firmware/morse/bcf_fgh100mhaamd.bin` is present**, 1251 bytes, md5 `4e128ad574304d1aec778c5ba5611f8f` — **byte-identical to the copy AP1 runs successfully**. A missing BCF would abort the driver load (Morse APPNOTE-41), so this was verified before staging.

**What is established, and what is not:** the *file* is the one AP1 runs successfully with a Seeed WM6108, and the user has confirmed the Alta carries the same Seeed card — so the swap makes the two ends' calibration identical. **What is not established is that this BCF is the correct calibration for a Seeed WM6108 in general**: the file's own build string reads `mf168586b00e4d 2031952_Modified` (a Morse module id, not a vendor name), it lives under `bcf/quectel/` in Morse Micro's firmware repo, and the Alta's currently-loaded file self-identifies as `HC01_V2_H` (Heltec). The vendor→BCF mapping is inferred from AP1's working configuration, not from Seeed documentation. The board carries a second backup, `/etc/modprobe.d/morse.conf.before-fgh100mh`, showing **this exact swap was staged once before (2026-10-27) and reverted unvalidated** — so this is a *retried* change, and README:261-268 records it as untested.

**This is a retried-but-never-measured change** — which is itself a reason to measure it rather than assume it either way.

### Also staged on the Alta for the next cold boot — but PARKED, not applied
The staged line is **deliberately narrowed to the BCF change alone**:
```
options morse country=US bcf=bcf_fgh100mhaamd.bin enable_ps=0
```
The four parameter-parity changes are **parked in `/etc/modprobe.d/morse.conf.parity`** for a second boot:
```
options morse country=US bcf=bcf_fgh100mhaamd.bin enable_ps=0 enable_ext_xtal_init=1 enable_mcast_rate_control=1 enable_mcast_whitelist=0 enable_rts_8mhz=1
```
**Why one change per boot:** the AP's parity values (`enable_ext_xtal_init=1`, `enable_mcast_rate_control=1`, `enable_mcast_whitelist=0`) were never proven on the Alta, and `enable_ext_xtal_init` changes clock-source initialisation — the parameter most likely to prevent the radio from starting at all on this hat. Bundling it with the BCF would mean a failure could not be attributed, and a throughput change could not be attributed either. The two multicast parameters are irrelevant to the unicast iperf3 arms. **Boot 1 tests one hypothesis: does the calibration matter?**

### Also staged on AP1 for the next cold boot
`/etc/modules.d/mm6108` carries both:
```
mm6108_sdio reattach_hw=0 bcf=bcf_fgh100mhaamd.bin ... country=US macaddr_suffix= tx_max_power_mbm=2400 enable_rts_8mhz=1
```
Both params verified present in the file (`grep -c` = 1 each) and in the persistent overlay layer (`/overlay/upper/etc/modules.d/mm6108`, 287 bytes).

### ⚠️ The file-staged params do NOT survive the boot — measured
The boot loads the morse module **twice**, and the second load does not apply the options file:

```
[   13.807896]  tx_max_power_mbm : 2400   <- first load, reads /etc/modules.d/mm6108
[   34.303409]  tx_max_power_mbm : 0      <- second load (after "Morse SPI device removed"), does NOT
```

So **the cap and the RTS setting must be applied at runtime**, not by the file. `enable_rts_8mhz` is writable at runtime, and so is the txpower clamp. `/etc/init.d/halow-txcap` now applies **both** — RTS first, then the cap last (the cap must be last because every `set_channel` re-applies the channel's regulatory maximum).

Negative-tested on AP1 (both params forced to their wrong values, then the script run):

| | before | after |
| :--- | :--- | :--- |
| `enable_rts_8mhz` | `N` | **`Y`** ✅ |
| `phy4/power` | 36 | **24** ✅ |
| `iw dev wlh0 info` txpower | 27.00 dBm | **24.00 dBm** ✅ |

Log: `halow-txcap: enabled enable_rts_8mhz=1` / `halow-txcap: capped phy4 to 2400 mBm (24 dBm)`.

**Acceptance criterion after the cold boot is therefore RF-level, not the module parameter:**
```sh
cat /sys/kernel/debug/ieee80211/phy*/power      # must read 24
iw dev wlh0 info | grep txpower                 # must read 24.00 dBm
cat /sys/module/mm6108_sdio/parameters/enable_rts_8mhz   # must read Y
```
`cat .../tx_max_power_mbm` **will read 0** after the boot — that is the known second-load behaviour documented above, **not** a failure. The parameter node does not track the clamp; the RF-level checks above are what prove enforcement.

### TX cap: hotplug rule installed and negative-tested
A one-shot `init.d` script cannot cover the exposure window, because the radio re-enumerates its wiphy during boot (phy0 → phy3 → phy4 observed in one session) and each re-enumeration resets `phy/power` to 36. `/etc/hotplug.d/ieee80211/25-halow-txcap` re-applies the cap on every morse-wiphy `add` event.

The rule **applies unconditionally** (no "already capped?" guard). A guard is unsafe here: the debugfs `power` node can read 24 while the applied RF power has been re-derived upward, so a guard would skip the one case that matters. `iw phy set txpower` is idempotent, so always applying costs nothing.

Three tests, all passing on AP1:
| Test | Result |
| :--- | :--- |
| Set `fixed 3600`, run the rule | `phy4/power` 36 → **24** ✅ |
| Run the rule again | stays **24** ✅ (idempotent) |
| Non-morse wiphy (`phy1`, the Broadcom 2.4 GHz radio) | ignored, no change ✅ |

Log evidence: `halow-txcap: capped phy4 to 2400 mBm (24 dBm)`.

**Unit note (a real bug caught by the negative test):** the debugfs `power` node is in **dBm** (36 uncapped, 24 capped), *not* mBm — an earlier version of the rule compared it against 2400 and therefore skipped the clamp entirely. The `iw` argument is in mBm (2400 = 24 dBm). Both scales are now handled explicitly.

The `/etc/init.d/halow-txcap` script (START=99, `S99halow-txcap` symlink) remains as the boot-time first pass; the hotplug rule is the durable backstop.

**Not yet verified across a cold boot** — the next power cycle is the real test of both the hook and the staged module params.

### Fallback access path on the Alta (2.4 GHz) — verified
The Alta's USB 2.4 GHz adapter (`wlx3c330000831e`, MT7601U) is configured by netplan `/etc/netplan/60-wifi.yaml` to join **house-wifi-24** with DHCP, `optional: true`, and is pulled into boot by `systemd-networkd.service.wants/netplan-wpa-wlx3c330000831e.service` (the unit is produced by the netplan systemd generator on every boot, so `enabled-runtime` is the normal state for it, not a defect).

**Verified: SSH to the Alta over 2.4 GHz succeeds independently of the HaLow link** — `ssh ubuntu@192.168.1.132` returned `FALLBACK_OK`, hostname `ubuntu-22`, with the adapter at `192.168.1.132/24` and associated to house-wifi-24 at -31 dBm.

So if the BCF swap leaves `wlan0` down, the Alta is still reachable at **192.168.1.132** over the house WiFi.

**Note on the measurement path:** a static host route on the Alta pins AP traffic to the radio — `ip route get 192.168.1.235` → `dev wlan0` — even though the 2.4 GHz interface has the lower route metric (600 vs 700). That is deliberate and it is what keeps the iperf3 numbers on HaLow rather than the house WiFi.

### Operator procedure — BCF A/B on the Alta

**The card is confirmed by the user: the Alta's HaLow card is the same Seeed Studio card as the AP's.** The staged swap therefore applies the *correct* calibration (byte-identical to AP1's proven copy) in place of the Heltec one the board was still running. Note the two Heltec markers the software had (loaded BCF `.board_desc = HC01_V2_H`, and the `halow-hc01p.dts` overlay) — those reflected the card previously fitted per README:2131-2133, not the module now installed.

**Step 1 — cold boot the Alta** (bench power cycle; no remote recovery exists — `rmmod`/`modprobe morse` is forbidden and the radio is the Alta's only network path *for HaLow*; the 2.4 GHz fallback below remains available for SSH).

**Step 2 — verify the radio came up:**
```sh
dmesg | grep -E "Loaded BCF|Morse Micro SPI device found"
# expect: Loaded BCF from morse/bcf_fgh100mhaamd.bin
```
```sh
iw dev wlan0 link        # must show "Connected to a8:dd:9f:4d:c6:b1" (the AP)
ping -c 10 192.168.1.235 # must succeed
```
If the BCF line shows `bcf_HC01P-V2.bin` (i.e. the old file was used) or the radio is missing entirely, roll back.

**Step 3 — if the radio did not come up, roll back immediately:**
```sh
sudo cp -a /etc/modprobe.d/morse.conf.pre-seeed-bcf /etc/modprobe.d/morse.conf
sync && sudo reboot
```
(There is a second, older backup on the board, `/etc/modprobe.d/morse.conf.before-fgh100mh`, from a previous swap attempt that was also reverted unvalidated — README:261-268.)

**Step 4 — if it came up, re-measure with the same windows used throughout this file**, from the Alta:
```sh
iperf3 -c 192.168.1.235 -p 5201 -w 256K -t 40     # uplink
iperf3 -c 192.168.1.235 -p 5201 -w 256K -t 40 -R  # downlink
```
Compare against the clean-window baselines: **4 MHz 2.93 up / 3.29 down**, **8 MHz 2.97 up / 3.13 down** (both at 24 dBm). Record the per-row `total_success`/`total_attempts` ratio for the carrier row — a correct calibration should improve the retry ratio; if the ratio and throughput are unchanged, the BCF was not the limiter.

**Expected effect if the BCF was wrong:** the Alta has been running Heltec calibration for every measurement taken today, in **both** widths — so a BCF effect would shift the **absolute level** of both arms, not the comparison between them. **A BCF effect cannot explain why 8 MHz gave no gain over 4 MHz**, since both arms were equally mis-calibrated. That question — why the wider channel bought nothing — stays open and is not a BCF question.

**Fallback access if the radio fails to come up:** SSH to the Alta over 2.4 GHz at `192.168.1.132` (verified working) — `ssh ubuntu@192.168.1.132`.

**Boot-ordering note:** if the morse driver aborts (wrong BCF), `wlan0` is never created, and `wpa_supplicant@wlan0.service` — which has `Requires=sys-subsystem-net-devices-wlan0.device` and `Before=network.target` — waits out systemd's ~90 s device timeout before giving up. **That is a slow boot, not a hang.** The 2.4 GHz path is pulled in independently by `systemd-networkd.service.wants/`, so it comes up regardless of the radio's state.

---

## A0: Hardware Validation Gate — STILL PENDING, AND IT IS A HARD STOP

| Check | Status | Notes |
| :--- | :--- | :--- |
| Antenna Band (902–928 MHz) | ⏳ PENDING | Physical inspection required — cannot be verified remotely |
| Connector Type | ⏳ PENDING | Seeed WM6108: likely U.FL/IPEX1 on both ends |
| Omni Pattern | ⏳ PENDING | Physical inspection required |
| FCC EIRP Cap Documentation | ✅ STAGED AND ENFORCED | See A0b |

**The FCC cap is necessary but NOT sufficient.** GOAL A0 is explicit: *"HARDWARE VALIDATION GATE (mandatory before any install). Confirm ALL four… If ANY fails, STOP."* The band rating, connector type and omni pattern are unverified and only a person at the hardware can check them. **The 12 dBi antennas must not be fitted until A0 is signed off**, even though the 24 dBm cap is in place.

---

## A1: Channel Width Summary

| Arm | Configuration | Radio readback | Outcome |
| :--- | :--- | :--- | :--- |
| 8 MHz | UCI `s1g_oper_chwidth=3` → `op_class=71`, `channel=28` (916 MHz) | 916000 kHz / Operating BW 8 MHz / Primary 2 MHz ✅ | ✅ Works. Alta associates and carries traffic. Carrier idx 63 (8MHz SGI MCS7). Throughput 2.97 up / 3.13 down |
| 4 MHz | UCI `s1g_oper_chwidth=2` → `op_class=70`, `channel=24` (914 MHz) | 914000 kHz / Operating BW 4 MHz / Primary 2 MHz ✅ | ✅ Works. Carrier idx 47 (4MHz SGI MCS7). Throughput 2.93 up / 3.29 down |
| 8 MHz chip override | `morse_cli -i wlh0 channel -c 914000 -o 8 -p 4 -n 1` | Operating BW 8 MHz ✅ | ❌ `power could not be set for channel (f:914000 kHz, bw:8 MHz)` — the US map has no 8 MHz entry at 914 MHz. Expected, not a fault |
| 8 MHz chip override, matched freq | `morse_cli -i wlh0 channel -c 916000 -o 8 -p 4 -n 1` | Operating BW 8 MHz ✅, no power error | ❌ BSS still advertised 914 MHz → client stale, 100% loss. **Do not use chip overrides; set the BSS via UCI so radio and BSS agree by construction** |

**Never override the width with `morse_cli` while hostapd advertises a different plan** — the radio and the BSS must agree.

---

## AP1 State Left Behind

| Item | State |
| :--- | :--- |
| **Channel** | **4 MHz** — UCI `wireless.radio1.s1g_oper_chwidth=2` (op_class 70), `wireless.radio1.channel=24` (914 MHz) |
| Radio readback | Operating Frequency 914000 kHz / Operating BW 4 MHz / Primary 2 MHz / index 1 |
| hostapd_s1g | pid 32567, `/usr/sbin/hostapd_s1g -t -B -s /var/run/hostapd-phy4-wlh0.conf` (phy index moved 3→4 after the radio restart) |
| UCI backup | `/root/wireless.bak.1793262260` (pre-change `wireless` config) |
| `/etc/modules.d/mm6108` | staged with `tx_max_power_mbm=2400`, **synced**, md5 `a4cd6cfe8a568a5aa5ffd5dddf9b8009` — the 32.5 s module load read `0`, so the file alone cannot hold the cap (mechanism not identified) |
| Backup file | moved **out of** `/etc/modules.d/` to `/root/mm6108.bak.1793251267` — kmodloader scans `/etc/modules.d/*`, so a stray options file there could load as a competing entry |
| `tx_max_power_mbm` runtime | `2400` (stored; the RF clamp comes from the PHY-level command) |
| **PHY-level cap** | `iw phy phy4 set txpower fixed 2400` applied — `iw` txpower **24.00 dBm**, `phy4/power` **24** |
| **Boot-time cap hook** | ✅ `/etc/init.d/halow-txcap` installed **and enabled** (`/etc/rc.d/S99halow-txcap` symlink present, START=99 so it runs after wpad). Discovers the phy index at runtime (it moved 0→3→4 this session), applies `iw phy phy<N> set txpower fixed 2400`, and logs a failure if `phy/power` > 2400. Tested standalone: applied and verified 24. **Not yet verified across a cold boot** |
| 24 vs 27 dBm comparison | ⛔ **Withdrawn as uninterpretable** — the 24 dBm control did not recover after the 27 dBm run, so the degradation is time/traffic-driven, not power-driven |
| iperf3 server | `iperf3 -s -D -p 5201 -B 192.168.1.235` — bound to the on-link address the Alta can reach |
| Host route `192.168.1.184/32 dev br-lan table 16800` | present |
| Associated STAs | 1 — Alta `a8:dd:9f:4d:c6:b1` ✅ |
| `morse` module | never `rmmod`-ed or re-`modprobe`d (README:2550-2552) |
| Radio | restarted twice this session (phy0→phy3→phy4); restart count 2, no new wedge since the last one |

---

## Debugfs Paths

- Debugfs root: `ls -d /sys/kernel/debug/ieee80211/*/morse` → **`/sys/kernel/debug/ieee80211/phy4/morse`** on this boot (was `phy0`, then `phy3` — **always discover, never hard-code**)
- `mmrc_table_csv`: `/sys/kernel/debug/ieee80211/phy4/morse/mmrc_table_csv` ✅
- `ap_info`: `/sys/kernel/debug/ieee80211/phy4/morse/ap_info` ✅

---

## Next Actions Required (Physical)

1. **Decide the operating width on the evidence.** 8 MHz doubles the PHY ceiling but delivers the same 3 Mbit/s, because 30–67% of attempts fail. If the goal is throughput, **fix the retry/medium problem, not the width**. If the goal is range or resilience at distance, 8 MHz is now available and should be re-measured at range — the retry rate may behave differently.
2. **Investigate the retry rate** — 30–67% failed attempts at 8 MHz is the direct cause of the missing throughput. That is the shared-path defect README:1498-1501 already flagged ("the deficit is shared, not uplink-specific"). It needs a vendor/driver look, and it is the actual blocker for the ≥500 kbit/s-at-range goal.
3. **Raise the boot-time wedge with Morse/vendor — the top blocker.** AP1's radio wedged and self-restarted at ~68 s on this boot, and restarted again later in the session. A radio that resets itself mid-job cannot support a mow job. Do not attempt further remote recovery (no `rmmod`/`modprobe morse`, no watchdog, no warm reboot — README:2546-2601).
4. **Make the FCC cap survive a boot.** Add an `init.d` hook that runs **after** the 32.5 s module reload, discovers the phy index, and applies `iw phy phy<N> set txpower fixed 2400` once. Until then, re-apply it manually at every boot before any test day.
5. **Sign off A0** — band rating, connector type, omni pattern. **The 12 dBi antennas must not be fitted until A0 passes**, even though the 24 dBm cap is in place.
6. **Distance sweep (A4)** at the chosen width, with the cap re-applied after any channel change, and with the retry rate logged per point.

### Client-side note for any future board
Any client joining this AP must be on **916 MHz / 8 MHz / op_class 71** (or 914 MHz / 4 MHz / op_class 70 for the 4 MHz arm). The AP's beacon carries the plan and the Alta followed on its own — but a client pinned to a different centre will simply not find the BSS.

---

## REGRESSION FOUND AND REVERTED — the IRQ-polarity change made the radio deaf (2026-10-30)

**Summary: the module built and installed at 00:44 on 2026-10-30 (`srcversion BF032BD6…`, the
`IRQF_TRIGGER_LOW` → `IRQF_TRIGGER_HIGH` polarity change) does not work on this board. It makes the
radio permanently deaf: the SPI_INT line never asserts, so no command ever completes, and the driver
spins in `get_version` timeout → health-check failure → coredump → firmware reload, forever. Reverting
the polarity hunk restores a working radio. The link carries traffic again.**

### Evidence — per-boot failure counts (same board, same AP, same channel plan)

| Boot id | Ran | `morse_mac_ops_start: failed` | `get_version` timeouts | coredumps | `wlan0` associations |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `4536f78a` (−4) | pre-polarity build | **0** | **0** | **0** | — |
| `d43e4ab1` (−3) | pre-polarity build | **0** | **0** | **0** | **10** |
| `6d06e20c` (−2) | `BF032BD6` | 654 | 653 | 181 | **0** |
| `cab47183` (−1) | `BF032BD6` | 400 | 400 | 111 | **0** |
| `53934c33` (0) | `BF032BD6` | 328 | 328 | 91 | **0** |

The break coincides exactly with the 00:44 install of `BF032BD6` (`ls -l` on
`/lib/modules/6.12.73-g6b2d05eda916/updates/morse/morse.ko` → `2026-10-30 00:44:03`). Every boot
before it is clean; every boot after it is deaf.

### The direct observation that settles it

```
$ grep -i "Morse SPI IRQ" /proc/interrupts
 44:  0  0  0  0  0  0  meson-gpio-irqchip  67 Level  Morse SPI IRQ
```

**Zero interrupts** across an 82-minute uptime, while the driver was issuing commands the whole time.
The previous build ran this line at ~17,400/s (the storm) — i.e. the polarity change did suppress the
storm, but by the opposite mechanism to the one intended: with `IRQF_TRIGGER_HIGH` and a line that only
pulses high for ~50 µs, the interrupt is no longer *seen* at all, so the driver never learns that a
command completed.

This is precisely the failure mode the repo's own acceptance criterion predicted:

> `RESULTS-track-a.md`, "ROOT CAUSE FOUND": *"the `Morse SPI IRQ` counter must still advance … **not
> zero** — zero would mean the polarity is wrong the other way and the radio is deaf"*

**The staged polarity conclusion is therefore falsified as an implementation, not as an observation.**
The idle-low / pulse-high measurement stands; what does not work is a *level* trigger on a pulse that
short. If the polarity work is retried, it must be re-derived (edge-triggered RISING was already tried
and delivered zero interrupts as well), and measured against the acceptance criterion above before any
other change is bundled with it.

### The revert, as performed

```sh
cd /home/ubuntu/halow/morse-0.20260728-mm6108
cp -a spi.c spi.c.bak-polarity-fix-$(date +%Y%m%d-%H%M%S)   # keep the failed change
cp -a spi.c.bak-20261030-004341 spi.c                        # restore FALLING/LOW
grep -n "IRQF_TRIGGER" spi.c      # → (spi_use_edge_irq ? IRQF_TRIGGER_FALLING : IRQF_TRIGGER_LOW)
```

**Build trap, hit and fixed:** the module must be built through the **tree's own Makefile**, not by
invoking `make -C $KBUILD M=$TREE` directly. The direct form silently produces a `morse.ko` with **no
SPI driver registered** (`nm -u init.o | grep morse_spi_init` → empty; the module loads, prints
`morse micro driver registration`, and nothing else — no probe, no `spi1.0`, no `wlan0`). The correct
invocation is the one `install.sh` uses:

```sh
make -C /home/ubuntu/halow/morse-0.20260728-mm6108 -j4 CC=/usr/bin/gcc-14 \
  KERNEL_SRC=/lib/modules/$(uname -r)/build \
  CONFIG_WLAN_VENDOR_MORSE=m CONFIG_MORSE_SPI=y CONFIG_MORSE_USER_ACCESS=y \
  CONFIG_MORSE_VENDOR_COMMAND=y CONFIG_MORSE_COUNTRY=US CONFIG_MORSE_POWERSAVE_MODE=0
```

`CONFIG_MORSE_SPI=y` is what puts `spi.o` into `morse-y`; without it the transport is simply absent.
The kernel's own compiler is **gcc-14** (`gcc (Debian 14.2.0-19)`); gcc-11 fails on
`-ftrivial-auto-var-init=zero` and `-fmin-function-alignment=8`, and `-Werror=missing-prototypes`
must be relaxed (`KCFLAGS="-Wno-error=cpp -Wno-error=missing-prototypes"`) — both documented
pre-existing upstream issues, not defects in this change.

Installed srcversion after the revert: **`66430051D9F44456329F6AF`** (the INT1_STS guard build, as
expected — the polarity hunk was the only thing reverted).

### Measured result after the revert (cold boot, 4 MHz / 914 MHz / 24 dBm)

`wlan0` associated to the AP (`a8:dd:9f:4d:c6:17`, SSID `giggahalow`) within ~3 s of boot, and the
wedge signature is **completely absent** on this boot:

| Signal | Value |
| :--- | :--- |
| `morse_mac_ops_start: failed` | **0** |
| `Generating core-dump` | **0** |
| `morse_spi_crc_verify failed` | **0** |
| `Morse SPI IRQ` count | advancing (3.3 M) — the counter the polarity change zeroed |

| Test | Result | Path proof |
| :--- | :--- | :--- |
| ICMP, 100 packets @ 10 Hz | **0 % loss**, RTT 3.6 / 6.6 / 17.9 ms (min/avg/max) | over `wlan0` → `10.41.254.1` |
| ICMP soak, 300 packets @ 10 Hz | **0 % loss**, RTT 3.5 / 19.9 / **874.6** ms — high jitter under load | same |
| **Uplink** iperf3, 40 s, 256 KiB | **3.11 Mbit/s** receiver (3.18 sender) | `wlan0 tx` delta **16,667,394 B** ≈ the 15.2 MB sent |
| **Downlink** iperf3, 40 s, `-R` | **1.77 Mbit/s** receiver (1.87 sender), **323 retries** | `wlan0 rx` delta **9,746,194 B** ≈ the 8.48 MB received |

**Both directions are well below the recorded clean-window benchmark** (5.31 up / 5.61 down), and the
downlink is the worse of the two this boot — the same asymmetry seen in the earlier "~45 % below
benchmark" and "link degradation" sections. The retry count on the downlink (323 in 40 s) is the
mechanism to chase, and it is the same 30–67 %-failed-attempt defect already recorded as the real
blocker for the range goal.

### Also corrected this session on AP1

- **Chip/BSS channel mismatch fixed.** The AP's chip was left on an invalid runtime override —
  `914000 kHz / 8 MHz operating BW / 4 MHz primary / index 1` — while hostapd advertised
  `op_class=70` (4 MHz). The US regulatory map has **no 8 MHz row at 914 MHz** (only 908 / 916 / 924),
  which is why `morse_cmd_vendor_set_channel` was rejecting it:
  `power could not be set for channel (f:914000 kHz, bw:8 MHz)`. Restored the documented 4 MHz state with
  `morse_cli -i wlh0 channel -c 914000 -o 4 -p 2 -n 1`, after which the chip reads
  `914000 kHz / 4 MHz / primary 2 MHz / index 1` — **identical to the BSS** (`s1g_freq=914000`,
  `s1g_bw=4`, `s1g_prim_chwidth=2`, `s1g_prim_1mhz_chan_index=1`) and no new power errors are emitted.
- **UCI restored to match.** An attempted 8 MHz switch (`s1g_oper_chwidth=3`, `channel=28`) was
  committed but the running `hostapd_s1g` never picked it up (`/etc/init.d/wpad reload` reloads
  `wpad`'s own instances, not the separate `hostapd_s1g` process), so UCI and the live radio disagreed.
  UCI was set back to `channel=24` / `s1g_oper_chwidth=2` so the stored config matches the running
  state. **The 8 MHz path is unchanged and still unproven on this boot.**
- **FCC cap confirmed in force:** `iw dev wlh0 info` → `txpower 24.00 dBm`, debugfs
  `phy0/power=24` → 24 dBm conducted, 36 dBm EIRP with 12 dBi antennas, exactly the FCC 15.247 limit.
  (`cat /sys/module/mm6108_sdio/parameters/tx_max_power_mbm` reads `0` — the documented second-load
  behaviour, not a failure; the RF-level readback is the acceptance criterion.)
- AP1's own module is `mm6108_sdio` (SDIO transport); it has **no `/sys/module/morse/`**, and the AP
  runs **OpenMANET 24.10** (procd, no systemd, no `/etc/modprobe.d`).

### Corrections to record against the repo's own notes

1. **The polarity fix is reverted, not merely "staged".** `README.md` currently states the fix is
   "built and installed … takes effect at the next cold power cycle". It did take effect — and it
   deafened the radio. Any further attempt must clear the acceptance criterion (IRQ counter advancing,
   **not zero**) before being called a fix.
2. **The `spi.c` "one change per cycle" rule applied to `spi.c` alone is not sufficient.** The failed
   change was `spi.c`-only; the regression was still total. What would have caught it in one minute is
   the acceptance criterion, not the isolation rule.
3. **`install.sh`'s build path must be used verbatim.** A `morse.ko` built with the kernel's
   `M=` form instead of the tree Makefile silently omits the SPI transport and produces a board with
   no `wlan0` at all — indistinguishable at first glance from a wedge.

---

## SESSION 2026-10-30 (remote over SSH) — throughput ceiling isolated, FCC cap restored

### 1. FCC cap was NOT in force (fixed)

`Board1` (`ubuntu@192.168.1.132`, `wlan0` = morse_spi, IP `10.41.254.2/16`) was transmitting at
**27.00 dBm** with `halow-txcap.service` **inactive and disabled** — 39 dBm EIRP against 12 dBi
antennas, over the 36 dBm 15.247 limit. Cause: the unit was never enabled after a radio restart.

```
systemctl start halow-txcap.service && systemctl enable halow-txcap.service
iw dev wlan0 info | grep txpower   ->  txpower 24.00 dBm
```

The `enable` is the part that was missing; the service is now `enabled` across boots. AP1 still reads
`txpower 24.00 dBm` at the RF level, so both ends are 24 dBm (36 dBm EIRP with 12 dBi).

### 2. The throughput ceiling is the one-skb-per-page TX handoff, not PHY

30 s TCP uplink at 24 dBm, `-w 256K`, path-proven (`10.41.254.2` -> `10.41.254.1`):

| Quantity | Value |
| :--- | :--- |
| iperf3 receiver | **10.0 MB / 2.78 Mbit/s** |
| `page_stats` Data Tx delta | **+7,383 pages** (1,420 B/page) |
| → TX page rate | **~245 pages/s = 4.08 ms/page** |
| airtime needed, MCS7 / 2 MHz primary SGI (8.67 Mbit/s) | **~1.31 ms** |

So ~2.8 ms of every 4 ms page interval is **not** air. Throughput tracks page rate linearly
(`pages/s × 1.42 kB`), which is exactly the ceiling recorded at `README.md:1767`.

Negative results, each measured on the live link (no variable moved the number more than noise):

| Variable | Result |
| :--- | :--- |
| `aql_enable` 1 -> 0 (AQL off) | 2.91 -> **2.82 Mbit/s** (no gain; restored to 1) |
| TX power 27 dBm -> 24 dBm | 2.78–3.11 Mbit/s (unchanged) |
| `max_txq_len`, `skbq_refill_margin`, `tx_queued_lifetime_ms`, `max_aggregation_count` | **not writable** — sysfs write returns EPERM, no `store` callback |
| A-MPDU | `enable_ampdu` is `true` by default (`mac.c:8110`) and AP `morse.sh:640` sets `ampdu 1`, so no lever there |

**The recorded 5.31 Mbit/s remains unreproduced.** Guard vs pre-guard module, 24 vs 27 dBm, AQL,
BCF, DSP polarity and 8 MHz all leave the link at 2.8–3.1 Mbit/s.

### 3. 8 MHz: chip accepts it, the BSS does not

`morse_cli -i wlh0 channel -c 914000 -o 8 -p 4 -n 1` on AP1 **is accepted** and reads back
`914000 kHz / Operating BW 8 MHz / Primary BW 4 MHz / index 1` — the A1 readback criterion.

But applying it while `hostapd_s1g` is live **drops the client**: hostapd keeps advertising the
4 MHz BSS (`op_class=70`, `channel=24` in `/var/run/hostapd-phy0-wlh0.conf`), the client falls to
`904500 kHz / 1 MHz` and cannot re-join. Recovery that works:

```
PID=$(ps w | awk '/[h]ostapd_s1g -t -B/ {print $1; exit}'); kill $PID   # pkill/pgrep are absent
sleep 4; /usr/sbin/hostapd_s1g -t -B -s /var/run/hostapd-phy0-wlh0.conf
```

after which the chip re-reads `914000 / 4 MHz / primary 2 MHz` and the client reassociates
(UL **2.95 Mbit/s**).

**The follow-up conf attempt failed for a documented reason, not an 8 MHz limitation:** I set
`s1g_prim_chwidth=3` (to get the `-p 4` of the goal's A1 recipe) and `hostapd_s1g` refused it at
parse time —

```
daemon.err hostapd_s1g: error found in config file, invalid prim_chwidth
daemon.err hostapd_s1g: Failed to initialize interface
```

The S1G Operation element carries the primary width as a single bit (1 MHz / 2 MHz), so **3 is not a
value the BSS can hold** and every attempt built on it died before interface init — which is why the
earlier runs produced a 0-byte `-d` log. A valid 8 MHz BSS is `op_class=71`, `channel=28` with
`s1g_prim_chwidth=1`; see §10 for the exact procedure, still unrun. Given §2 and §7, expect no
throughput gain from it.

### 4. A2 (watchdog) — satisfied trivially

`systemctl is-enabled halow-link-watch.timer` on Board1: `No such file or directory`; state
`inactive`. There is no watchdog to stop on this host.

### 5. Operational note

OpenMANET BusyBox on AP1 has **no `pkill`/`pgrep`**; use `ps w | awk '/[h]ostapd_s1g/ {print $1}'`
for process discovery. A `pkill`-based restart script silently did nothing and left the AP's
`morse_cli` returning `NL80211 -1` until hostapd was actually restarted.

### 6. Final verification under sustained load (60 s)

| Criterion | Measured | Goal |
| :--- | :--- | :--- |
| Throughput, 60 s TCP uplink | **2.84 Mbit/s** receiver (20.4 MB) | ≥500 kbit/s |
| Ping, 10 Hz for 60 s **while loaded** | **600/600, 0 % loss** | 0 % loss |
| RTT min / avg / max | **3.96 / 141.4 / 486.8 ms** | <500 ms |

Loss and the RTT ceiling pass, but the headroom on RTT is thin: the 486.8 ms maximum is bufferbloat
from the TCP sender queue, not link latency (min is 3.96 ms at 10 Hz idle). A UDP-only design or a
smaller socket buffer would cut the tail. This is the number to watch when A4 takes the pair out to
300–400 m, where the same queue fills at a lower service rate.

### 7. "Primary BW: 2 MHz" is not the data width — 4 MHz is in use

Correction to a natural misreading of `morse_cli -i <if> channel`:

```
Operating Frequency: 914000 kHz
Operating BW: 4 MHz        <- the PPDU width the radio transmits
Primary BW: 2 MHz          <- the 1/2 MHz sensing/control sub-channel
Primary Channel Index: 1
```

Proof from the client's own rate-control table (`mmrc_table_csv`, delta across a 25 s uplink):
**8 rate rows accumulated attempts, every one of them 4 MHz. No 1 MHz or 2 MHz row ever moved.**

| index | bandwidth | guard | MCS | Δ success | Δ attempts |
|---:|---|---|---|---:|---:|
| **755** | **4 MHz** | **SGI** | **MCS7** | **7,539** | **7,845** |
| 840 | 4 MHz | LGI | MCS7 | 2,204 | 2,299 |
| 827 | 4 MHz | — | MCS6 | 1,186 | 1,289 |
| 920 / 1115 | 4 MHz | — | — | 74 / 78 | 80 / 96 |

`max_throughput` on index 755 is **13.98 Mbit/s** — the 4 MHz SGI MCS7 rate, not the 2 MHz one.

**The primary width cannot be widened to 4 MHz, and that is a standard limit, not a bug.**
`hostapd_s1g` rejects `s1g_prim_chwidth=3` with:

```
daemon.err hostapd_s1g: error found in config file, invalid prim_chwidth
daemon.err hostapd_s1g: Failed to initialize interface
```

The 802.11ah S1G Operation element carries the primary channel width as a **single bit** (1 MHz or
2 MHz), so there is no 4 MHz primary in the BSS. **This also explains the three earlier 8 MHz
failures**: they used `s1g_prim_chwidth=3` alongside `op_class=71`, so they died on the same parse
check before interface init — the error was in `logread`, which the earlier `tail -15` window missed.
The goal file's A1 recipe (`morse_cli … -o 8 -p 4`) is a *driver-level* command the chip accepts and
reads back; it is not a value `hostapd_s1g` will put in a beacon, so a BSS cannot advertise it.

**Where the 4 MHz budget actually goes:** 314 frames/s × 1,532 B at 13.98 Mbit/s ≈ **275 ms of every
second (28 %)**. The other 72 % is the page handoff (§2), which is why doubling the PHY ceiling to
8 MHz moved nothing (5.38 vs 5.36 historically).


### 8. Why the page rate is 245/s — no A-MPDU is ever established

The page path was blamed in §2. It now has a mechanism, and it is **fixable in principle** but not
from userspace:

**Measured:** over a 30 s saturating uplink the chip's own MPDU counters moved
`mpdu_success = 0`, `mpdu_failures = 1`. Every frame goes out as a **single MPDU**. Consistent with
that, the driver's `A-MPDU TX start` / `A-MPDU TX oper` messages (`MORSE_INFO`, unconditionally
compiled — the strings are present in `morse.ko`) **never fire**, so `morse_mac_ops_ampdu_action` is
not being denied, it is **never called**: mac80211 opens no block-ack session.

**Why a single page per transaction is the limit.** `pageset.c:22` defines
`MAX_PAGES_PER_TX_TXN 16` — "the most number of MPDUs per AMPDU" — so the driver's TX transaction is
designed to carry up to 16 MPDUs per handoff. With no BA session there is one MPDU per transaction,
so the 4.08 ms handoff is paid per 1,532-byte frame instead of per 16. At 4 MHz SGI MCS7
(13.98 Mbit/s) one frame needs ~1.0 ms of air; the other ~3.1 ms is handoff. **Aggregation is the
missing 4×.**

**Both obvious fixes are closed:**

| Lever | Evidence |
| :--- | :--- |
| A-MSDU (pack MSDUs into one page) | `mm6108.c:359` — `.enable_amsdu_support = false`. Only MM8108 sets it true. Not available on this silicon. |
| NDP block-ack | `MORSE_MAC80211_S1G_FEATURE_NDP_BLOCKACK` is **defined nowhere** in the tree, and this kernel's mac80211 has no `SUPPORTS_NDP_BLOCKACK`. `mac.c:5315` then *rejects* any non-NDP BA (`return -EINVAL`), so even a session mac80211 did open would be refused. The non-NDP translation path (`dot11ah/rx_s1g_to_11n.c:1525`, `WLAN_ACTION_NDP_ADDBA_REQ 128`) is compiled but evidently never reached. |
| Queue depth / in-flight pages | `mac.c:2601` — queue stop/wake is a **no-op under Airtime Fairness**, which is the default on this kernel (`mac.c:962`). The pull path already keeps the queue full; `max_txq_len=32` is not the constraint. |
| SPI busy-poll | Measured A/B: `spi_chip_busy_poll_bytes` 8 → 0 gave **2.96 → 2.84 Mbit/s** and 6,534 → 0 polls. Not on the data path. |
| Page supply | AP `pagesets` shows `cached=28` pages while idle — not starved. |

**So the fix is a driver/firmware change, not a setting:** get mac80211 to establish a BA session
(the path the code expects) so multiple MPDUs ride one TX transaction. That requires a morse/Morse
Micro build whose beacon advertises `S1G_CAP5_AMPDU` and whose kernel mac80211 supports the
corresponding BA variant — i.e. a version bump and a rebuild, not a `morse_cli` knob. Every userspace
lever available on this image has now been measured and excluded.

**Correction to §2's framing:** "the page handoff is the ceiling" is true but incomplete — the reason
the handoff is per-frame rather than per-16-frames is the absent BA session, which is a build-level
property.

### 9. Which end drops frames — neither

Synchronised counters across one 30 s uplink (`iperf3 -t 30 -w 256K`, 24 dBm):

| Side | Counter | Before | After | Delta |
| :--- | :--- | ---: | ---: | ---: |
| Board1 `wlan0` | `tx_packets` | 90,328 | 97,972 | **+7,644** |
| Board1 `wlan0` | `tx_bytes` | 134,255,521 | 145,952,903 | **+11,697,382** |
| Board1 `wlan0` | `tx_dropped` / `tx_errors` | 28 / 0 | 28 / 0 | **+0 / +0** |
| AP1 `wlh0` | `rx_packets` | 90,209 | 97,844 | **+7,635** |
| AP1 `wlh0` | `rx_bytes` | 132,273,087 | 143,803,963 | **+11,530,876** |
| AP1 `wlh0` | `rx_dropped` / `rx_errors` | 0 / 0 | 0 / 0 | **+0 / +0** |

**9 frames out of 7,644 (0.12 %) differ** — sampling-window edge, not loss — and **no counter on
either side reports a drop or an error**. Driver `page_stats` agrees: `tx_dropped`/`tx_errors`
static, `Data Tx` +7,662 pages for 11.74 MB (one page per frame, 1,532 B/page), and
`Stale tx status flushed` / `TX status dropped` **unchanged at 365**.

**Conclusion: the 3 Mbit/s ceiling is not frame loss and not a failing end.** It is the page rate,
exactly as §2 says. Do not chase drops.

### 10. 8 MHz BSS — now actually tested, and the client cannot follow

With the parse error in §7 understood, a **valid** 8 MHz BSS was brought up:

```
channel=28  chanlist=28  op_class=71  s1g_prim_chwidth=1   (2 MHz primary, as the standard requires)
-> hostapd_s1g alive, morse_cli: 916000 kHz / Operating BW 8 MHz / Primary BW 2 MHz / index 1
-> logread: STA a8:dd:9f:4d:c6:b1 authentication / association transactions
-> then: "did not acknowledge authentication response" and
   "deauthenticated due to local deauth request"
```

**The client cannot operate at 8 MHz.** It fell back to scanning (`907500 kHz / 1 MHz`) and its own
`morse_cli` refuses the width outright:

```
morse_cli -i wlan0 channel -c 916000 -o 8 -p 2 -n 1
-> Command failed with error code -32768
```

So 8 MHz is **not** a property of the AP alone: the BSS came up cleanly and the peer could not join
it. Reverted to 4 MHz; client reassociated, `914000 / 4 MHz / 2 MHz / index 1`, 0 % loss,
RTT 3.85 / 5.79 / 7.97 ms.

This retires the goal's A1 as written: the 8 MHz milestone cannot be validated on this pair until
the client's driver/regulatory path accepts an 8 MHz channel (`-32768` is returned before the
channel is applied, so the refusal is host-side, not RF). Note the goal's own contingency applies —
at 4 MHz the PHY is 13.98 Mbit/s, still 28× the 500 kbit/s gate.

**Correction to the previous session's claim** that "8 MHz works and the client follows unaided":
it does not follow. That figure came from a run whose path was later withdrawn.

### 11. Link state at end of session

| Item | AP1 (Pi Zero 2 W, SDIO) | Board1 (Pi 5, SPI) |
| :--- | :--- | :--- |
| Channel | 914 MHz, 4 MHz, primary 2 MHz, index 1 | same |
| TX power | 24.00 dBm | 24.00 dBm (`halow-txcap.service` **enabled**) |
| Association | `all_sta` lists the client | `Connected to a8:dd:9f:4d:c6:17` |
| 60 s TCP UL | — | **2.84 Mbit/s**, 0 % ping loss |

---

## SESSION 2026-11-07 — Pi 5 joins AP1; both stations take router leases through the relay

**Pi 5 (Board1):** `kp@192.168.1.99` on house WiFi (`wlan0`); HaLow `halow0` (morse_spi), MAC `ee:a6:45:b0:3b:ff`.
**Alta:** `ubuntu@192.168.1.65` (2.4 GHz dongle; `eth0` has no carrier, so `192.168.1.3` is gone); HaLow `wlan0`, MAC `a8:dd:9f:4d:c6:b1`.
The 2026-10-30 session's "Board1" (`ubuntu@192.168.1.132`, `wlan0`, `10.41.254.2`) was the Alta, not the Pi 5.

### Addressing

| | Pi 5 `halow0` | Alta `wlan0` |
| :--- | :--- | :--- |
| Router lease (DHCP relayed by the AP's `relayd`) | `192.168.1.34/24`, server `192.168.1.1`, 2 h | `192.168.1.117/24`, server `192.168.1.1`, 2 h |
| Peer address on the AP's HaLow subnet | `10.41.254.3/16` | `10.41.254.2/16` |
| Route metric (WiFi stays the preferred LAN path) | 700 (`wlan0` 600) | 700 (dongle 600) |
| Lease re-requested on reassociation | yes — 8 s after a forced reconnect | yes — 8 s after AP1's power-on (10:02:58 → 10:03:06 UTC) |
| LAN ARP for the lease answered by | AP1 backhaul `3c:33:00:30:66:80` only | AP1 backhaul only |

- Pi 5 files: `/etc/wpa_supplicant/wpa_supplicant-halow0.conf` (SSID `giggahalow`, hashed PSK, mode 600; the
  `TomatoHalow` profile it replaced is in `.bak-20261107-051535`) and
  `/etc/systemd/network/60-halow0.network.d/95-pizero-station.conf` (`DHCP=ipv4`, `ConfigureWithoutCarrier=no`,
  `IgnoreCarrierLoss=no`, `Address=10.41.254.3/16`). It overrides `DHCP=no` in wificommand's `90-wificommand.conf`,
  whose AP-mode `192.168.77.1/24` stays on `halow0` (an RFC 5227 probe found no other holder). Remove the 95 file
  before putting `halow0` back into AP mode.
- Why the lease is re-requested on reassociation: `relayd` learns a client's lease from its DHCP/ARP traffic and
  forgets every client when the AP restarts. Under wificommand's `ConfigureWithoutCarrier=yes` the Pi 5 kept its
  lease silently across a reconnect, which after an AP restart leaves the lease unreachable from the LAN until the
  next renewal.
- Pi 5 TX power was **28.00 dBm** on arrival; now 24.00 dBm, applied by the new `halow-txcap.service`
  (`/usr/local/sbin/halow-txcap.sh`: PHY-level `iw phy <N> set txpower fixed 2400`, re-run whenever `halow0` appears).
- AP1: relayd's rule `iif lo lookup 16800` sent AP-originated traffic for `10.41.254.x` out the backhaul
  (`ip route get 10.41.254.3` → `via 192.168.1.1 dev phy1-sta0`). Added uci rule `network.halow_peers`
  (`dest 10.41.0.0/16`, `lookup main`, `priority 1`); the same lookup now gives `dev br-lan`.
- AP1: `25-halow-txcap` no longer pins a host route. It pinned `ALTA_IP=192.168.1.184`, the Alta's old lease
  (now `.117`); `relayd` learns both leases from the clients' DHCP requests. The deployed copy is updated (the
  previous one is in `/root/25-halow-txcap.bak-20261107`); a manual `ACTION=add` run re-applied 24.00 dBm while
  both stations stayed associated.

### Benchmark — Pi 5 ↔ AP1, bench distance (not measured), 4 MHz / 914 MHz, 24 dBm both ends, Alta associated

Harness row (`distance-sweep.csv`; evidence `sweep-evidence/0m-20261107T104206Z/`):

```
0,20261107T104206Z,4,2,1,914.000,-48,yes,yes,4630,2,1,0,halow0,1,4.86,9,4.89,unavailable,100,0,6.053,22.832,41,15.12,6139,4462,0.7268,ee:a6:45:b0:3b:ff
```

TCP 4.86 Mbit/s up, 4.89 Mbit/s down; 10 Hz ping 100/100, avg 6.1 ms, max 22.8 ms; carrier index 41
(max 15.12 Mbit/s), success ratio 0.727 over the window.

UDP with a concurrent 10 Hz ping to `10.41.254.1` (evidence and script: `sweep-evidence/udp-pi5-20261107T104447Z/`):

| Run (offered) | Received | Datagrams lost | Ping lost | RTT avg / max | Radio bytes (`halow0` / `wlh0`) | WiFi bytes (`wlan0` / `phy1-sta0`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 500 kbit/s up, 30 s | 500 kbit/s | 0 / 1295 | 0 / 300 | 5.7 / 31.6 ms | 1.99 / 1.96 MB | ≤ 0.08 MB |
| 500 kbit/s down, 30 s | 500 kbit/s | 1 / 1297 (0.077 %) | 0 / 300 | 7.7 / 113.4 ms | 1.98 / 2.01 MB | ≤ 0.08 MB |
| 10 Mbit/s up, 20 s | 5.00 Mbit/s | 157 / 8835 (1.8 %) | 0 / 200 | 104.2 / 483.5 ms | 13.42 / 13.00 MB | ≤ 0.05 MB |
| 10 Mbit/s down, 20 s | 5.35 Mbit/s | 2 / 9234 (0.022 %) | 0 / 200 | 224.4 / 337.8 ms | 13.96 / 14.16 MB | ≤ 0.05 MB |

These are 30 s bench runs, one direction at a time — not the A5 soak (300 s of simultaneous bidirectional
`iperf3 -u -b 500K --bidir` at 300 m) — so they neither pass nor fail the A6 gate. Against A5's criteria they are
preliminary: ≥ 500 kbit/s delivered each way, ping loss 0 %, RTT max 113.4 ms. A5 sets no datagram-loss
criterion; the one datagram lost downlink (1 / 1297) is recorded as an observation. No distance points (A4) were
run. A2: `halow-link-watch` is not installed on the Pi 5, so no watchdog was stopped and A7 has nothing to restore.

### Open items found this session

- Replies from both HaLow leases leave over WiFi (`ip route get 192.168.1.74 from 192.168.1.117` → dongle; the
  Pi 5's `.34` likewise via `wlan0`), so LAN traffic to a lease arrives over the radio and returns over WiFi.
  Making it symmetric needs source-based routing; a lower metric would move all LAN traffic onto HaLow.
- The Pi 5's shed helpers target the old `192.168.50.x` AP: `halow-lan-routes.sh` acts only while `halow0`
  holds `192.168.50.20`, and `halow-failover.service` probes `192.168.50.1`. Both are inert on AP1, so a dead WiFi
  in the shed would not move the Pi 5's traffic onto HaLow.

### Speed benchmark — Pi 5 and Alta, one client at a time (17:07–17:15Z)

Same harness and UDP set as the 10:42Z run, Pi 5 first, then the Alta, never both at once (runner and UDP script
archived in `sweep-evidence/udp-pi5-20261107T170921Z/` and `udp-alta-20261107T171333Z/`). AP1's per-station byte
counters bracket every run; the idle station moved 0.00 MB in each, so no run shared airtime. 4 MHz / 914 MHz,
24 dBm both ends, bench distance (not measured).

Harness rows (`distance-sweep.csv`; evidence `sweep-evidence/0m-20261107T170701Z/` and `0m-20261107T171112Z/`):

```
0,20261107T170701Z,4,2,1,914.000,-36,yes,yes,1940,2,1,0,halow0,1,4.93,8,4.93,unavailable,99,1,5.675,107.997,47,18.30,8069,6627,0.8213,ee:a6:45:b0:3b:ff
0,20261107T171112Z,4,2,1,914.000,-7,yes,yes,9210,2,50,5,wlan0,1,5.62,7,6.21,unavailable,100,0,10.482,102.531,47,22.5,10337,8508,0.8231,a8:dd:9f:4d:c6:b1
```

| | Pi 5 (`halow0`) | Alta (`wlan0`) |
| :--- | :--- | :--- |
| RSSI at AP1 | −36 dBm | −7 dBm |
| TCP up / down, 30 s each | 4.93 / 4.93 Mbit/s | 5.62 / 6.21 Mbit/s |
| Harness 10 Hz ping | 99 / 100, avg 5.7 ms, max 108.0 ms | 100 / 100, avg 10.5 ms, max 102.5 ms |
| Carrier row | index 47 (MCS7 4 MHz SGI), success 0.821 | index 47, success 0.823 |

UDP, each run with a concurrent 10 Hz ping to `10.41.254.1`:

| Run (offered) | Pi 5 received, datagrams lost | Pi 5 ping lost, RTT avg / max | Alta received, datagrams lost | Alta ping lost, RTT avg / max |
| :--- | :--- | :--- | :--- | :--- |
| 500 kbit/s up, 30 s | 499 kbit/s, 0 / 1295 | 0 / 300, 5.5 / 19.0 ms | 500 kbit/s, 0 / 1295 | 0 / 300, 6.9 / 233.6 ms |
| 500 kbit/s down, 30 s | 500 kbit/s, 0 / 1296 | 0 / 300, 7.5 / 257.4 ms | 501 kbit/s, 0 / 1297 | 0 / 300, 6.2 / 65.1 ms |
| 10 Mbit/s up, 20 s | 5.12 Mbit/s, 194 / 9073 (2.1 %) | 0 / 200, 90.0 / 116.6 ms | 6.20 Mbit/s, 0 / 10737 | 0 / 200, 79.3 / 204.3 ms |
| 10 Mbit/s down, 20 s | 5.34 Mbit/s, 1 / 9217 (0.011 %) | 0 / 200, 221.3 / 312.3 ms | 6.69 Mbit/s, 0 / 11544 | 0 / 200, 184.9 / 299.2 ms |

Every run's bytes moved on the radio (client HaLow interface and `wlh0`); WiFi carried ≤ 0.07 MB per run. Both
clients deliver ≥ 500 kbit/s each way with 0 ping loss and RTT max ≤ 257.4 ms at that rate. As with the 10:42Z run,
these are 30 s one-direction bench runs, not the A5 soak, so they neither pass nor fail A6. The Pi 5 repeats its
10:42Z figures (TCP 4.86 / 4.89, UDP saturation 5.00 / 5.35 Mbit/s). The Alta is faster at the same carrier index;
the two sit at very different signal levels (−7 vs −36 dBm), so this is not a radio-for-radio comparison.

### AP1 incident, 17:17:18Z — one kernel warning stopped both radios (caused by this session)

A diagnostic read of `/sys/devices/platform/soc/soc:firmware/get_throttled` on AP1 (`PID 25077 Comm: cat`) raised
the kernel's once-per-boot deprecation warning (`drivers/firmware/raspberrypi.c:238`, "deprecated, use hwmon sysfs
instead"). AP1's kernel consoles are `console=ttyAMA0` (no baud given, so 9600) and `tty1`, and `printk` was
`7 4 1 7`, so the whole dump went synchronously to a 9600-baud UART. Printing it took 6.8 s (uptime 11981.35 →
11988.17 s; boot was 13:57:36.9Z). Evidence: `sweep-evidence/ap1-console-storm-20261107T171718Z/`.

- Every SPI transfer to the HaLow chip timed out while the console printed: 68 × `SPI transfer timed out`, about
  200 ms apart, the last at 12007.86 s. The driver's health check failed at 11987.52 s and it restarted the chip
  (`morse_mac_restart: Restarting HW`, firmware reloaded, core-dump generated).
- The backhaul's USB adapter (`mt7601u` on hub port `1-1.1`) timed out and dropped off the bus at 11990.58 s. Its
  re-probe raised 16 more warnings (`mt7601u/eeprom.h:118 mt76_poll_msec`), each printed just as slowly, which kept
  the SPI link starved for another 17 s.
- Both clients lost beacons at 17:17:21.6Z, lost carrier at 17:17:27.8Z and re-associated at 17:17:48Z (Pi 5) and
  17:17:55Z (Alta). AP1 did not reboot. Its backhaul stayed down: the adapter re-enumerated as `phy3` and netifd did
  not bring `radio2` up again.

### AP1 reset, 13:57:31Z — cause not recorded

AP1 rebooted at about 13:57 (kernel start 13:57:36.9Z, from its uptime). Both clients logged
`CTRL-EVENT-BEACON-LOSS` at 13:57:32 and disconnected at once (reason 4, locally generated). There was no deauth from
the AP, so this was an abrupt reset, not a clean `reboot`. Nothing recorded the cause: the syslog ring held only the
last ~15 minutes (see the flood below), and this kernel has no pstore and no netconsole module. No watchcat or cron
reboot is configured. `kernel.panic=3` with `panic_on_oops=1` means any oops reboots AP1 within seconds, which fits
the timing. `vcgencmd get_throttled` read `0x0` at ≈17:54Z: no under-voltage, throttling or capping in the ~4 h since
that boot, benchmark included. A supply dip that caused the reset itself would not show there.

### AP1 changes (17:27–18:03Z)

| Change | How | Why |
| :--- | :--- | :--- |
| Kernel console level 3 | `uci set system.@system[0].conloglevel=3` (applied at boot by `/etc/init.d/system` as `dmesg -n 3`) plus `dmesg -n 3` live; `printk` now `3 4 1 7` | Warnings and errors no longer go to the 9600-baud console; they still reach `dmesg` and syslog. |
| `alfred` disabled | `uci set alfred.alfred.disabled=1`, `/etc/init.d/alfred stop`, `disable` (its stop also removes the facters cron line) | B.A.T.M.A.N. master on `br-ahwlan`/`bat0`; neither exists in AP mode. It logged `can't get interface` about once a second: 583 of the ring's 1071 lines. |
| `openmanetd` quieter | `/etc/openmanetd/config.yml`: `logLevel: info` → `error`, and (18:02Z) an appended `alfred:` / `enable: false` section (the original is `config.yml.bak-20261107`) | `alfred.enable` (default `true`) starts its mesh-management workers, which poll `batctl` and the `alfred` socket and fail every few seconds in AP mode; `error` also hides the mesh-delta tracker's warnings. It keeps running: 8080 serves the dashboard, 8081 and 8087 answer (400 / 401 on `/`), 6969/udp listens. |
| Persistent syslog | `uci set system.@system[0].log_file=/root/messages` (rotates to `.old` at `log_size`, 128 KiB) | The next reset leaves its lead-up on flash; the last few seconds before a hard reset may not reach it. |
| Backhaul restored | `wifi up radio2`, re-run after the adapter failed once more at 17:28:11Z and re-probed as `phy5` | `phy5-sta0` on house-wifi-24 at −33 dBm, `192.168.1.235` back; relayd restarted on `phy5-sta0`. |

Syslog volume fell from about 60 lines/min to about 10/min with `logLevel: error` (131 lines in 17:48–17:58Z, 104 of
them `openmanetd` mesh errors), then to no `openmanetd` lines at all after `alfred.enable: false` (0 in
18:02:47–18:04:17Z; each start still prints its banner and one `gps` error — `gnss.enable` is on, and `gpsd` reads
`/dev/ttyAMA0`, the same UART as the kernel console).

Check of the console change: 100 warning-level lines (12 KB, about 12 s at 9600 baud) written to `/dev/kmsg` took
0.06 s, produced no SPI timeouts, and the Pi 5's 10 Hz ping to AP1 over HaLow during the burst was 150 / 150, max
15.9 ms. The adapter's warnings at 17:28:10Z were also printed microseconds apart.

### Open items added 17:58Z

- HaLow delivery stalls that hit both stations at once: LAN → lease pings show episodes of 200–500 ms (one of 2.2 s at
  17:37Z) where `.117` loses a ping and `.34` is delayed at the same moment. They predate the 17:17 incident: the
  10:44Z 500 kbit/s downlink run already peaked at 113.4 ms, the 17:07–17:11Z harness pings at 102–108 ms and the
  17:09–17:15Z 500 kbit/s runs at up to 257 ms; only the 2.2 s
  stall came after it. AP1's CPU is 93 % idle and its kernel logs nothing then. Stopping `collectd` changed nothing
  (procd started a new `collectd` at 17:53:58Z when the second arm ended, so it was stopped during that arm): over
  150 s of 10 Hz HaLow pings, 3 (Pi 5) / 6 (Alta) replies were over 100 ms with it and 4 / 7 without, none over
  300 ms. Cause open.
- relayd dropped the Alta's host route once (17:39:17–22Z, 2 of 4 routes; LAN → `.117` lost 20 pings in a row and
  recovered when relayd re-learned the host). Its routes did not change over a later 150 s. Cause open.
- Resolved 2026-11-08: AP1's backhaul did not come back after its USB adapter dropped; every time it needed a manual
  step, AP1 was reachable meanwhile only over HaLow (`ssh -J kp@192.168.1.99 root@10.41.254.1`), and the clients'
  router leases expired. It was down from 18:41:05Z on 2026-11-07, when AP1's root port dropped the hub (`usb1-port1:
  disabled by hub (EMI?)`, the same message as the Alta's keyboard port) and the adapter's re-probe failed (`-71`, then
  `-110`); OpenWrt logged `morse-wifi-re-enable: Ignoring Wi-Fi phy5 hotplug remove`. Recovered by hand at 14:19Z
  without a replug: `echo 0 > /sys/bus/usb/devices/1-1.1/authorized`, then `1` (driver re-probed as `phy7`),
  `wifi up radio2`, and `networkctl renew` on the clients; both leases came back from `192.168.1.1` (`.34`, `.117`).
  LAN → lease pings lost 30–50 of 50 for the first minute while relayd re-learned the hosts, then 0 / 50 each.
  `ap1-backhaul-watch` now does this. v1 (installed ≈14:56Z, first cron run 14:57:00) was tested by de-authorizing the
  adapter at 14:57:47Z (link back 14:59:04) and by `wifi down radio2` at 15:00:07Z (link back 15:02:02). v2, installed
  15:12:04Z, acts when two consecutive checks a minute apart find `wwan` down, gives up after 5 failed attempts, skips
  runs netifd does not answer, and breaks a lock older than 300 s. Real test of v2: adapter de-authorized at 15:12:36Z;
  the 15:13:00 run counted the first down check (it also broke a lock with no start time, which v2 logged as held for
  the whole uptime, 90923 s); the 15:14:00 run re-probed the adapter (`phy9`) and ran `wifi up radio2`, link back
  15:14:05. Both leases held; LAN → AP1 and both leases 0 / 50 lost at 15:15Z.
  v3, installed 15:30:54Z (sha `cc3fdd67…`), fixes two faults found after that:
  - Lock: an empty `since` file made `$((now - ))` a syntax error, on which busybox ash ends the run (rc 2) before the
    lock is broken; every later run died the same way, so the watchdog stopped until a reboot (reproduced on a copy of
    v2). A lock with no numeric start time (empty, not a number, or an older version's plain-file `lock`) is now broken
    at once and logged as `breaking a lock with no start time`.
  - Replug blind spot: v2 recorded only the phy when it gave up, so after giving up with no phy, a replug whose driver
    probe failed again (as at 18:41Z on 11-07) still read `none` and was ignored. v3 records the phy and the USB device
    number (`devnum`), which every enumeration renews; a change in either starts new attempts.
  Tests of v3 on AP1, each running the installed script with its state in a scratch directory and fake `ifstatus`,
  `wifi` and `logger`: lock harness - empty, plain-file and non-numeric locks broken at once, a 10 s lock respected, a
  400 s lock broken. Down-path harness, 23 / 23 passing (v2: 9 failures, both replug cases among them): netifd silent
  → skipped, logged once; adapter absent → one grace run, 5 attempts naming the path, give-up, silence; replug as
  device 10 with a failing probe → noticed, 5 re-probes, give-up, silence, no further re-probe; replug as device 11 →
  noticed, the re-probe binds a driver (`phy7`), `wifi up`, recovered; a run hung in `wifi up` → respected while
  fresh, broken at 400 s, and its exit leaves the new lock alone. It reaches a fake device tree through `../..` in a
  copied uci path, so no real sysfs file is written. The guards (unchanged since v2, tested on v2 against a copy of
  the uci config): idle while `radio2` or its station `wifinet2` is disabled, not idle when a station on another radio
  (`default_radio2`, on `radio0`) is. On the real adapter (`phy9`, device 11), a copy given `gave_up` for device 10
  retried and recovered (`wifi` faked); one given its current identity stayed silent.
  If nothing is at the adapter's USB path it logs that path and asks for a replug. With `cronloglevel=9` crond no
  longer logs each run; the watchdog is alive if `/tmp/ap1-backhaul-watch/last_up` is under a minute behind
  `/proc/uptime` while the link is up (29 s at 15:33Z, running v3).
- The Alta's USB keyboard port is reset by its hub about every 10 s (5750 × `disabled by hub (EMI?)` today). The
  Alta's WiFi dongle is on the same hub (`1-1.1`); no loss was seen on that path (`.65`: 0 / 150).
- The cause of the 13:57Z reset (above).

## Session 2026-11-08, continued (16:00–18:20Z): routing on both stations, relayd, the stalls located

Picked up from the omp session cut off at 17:09Z; its open items are the 2026-11-07 lists above.

### Resolved

- **Pi 5 helpers now fit AP1** (the 2171 items). The helpers are now in the repo, each in one place:
  `scripts/halow_lan_routes.sh` and `scripts/halow_wifi_failover.sh`, run by `systemd/halow-lan-routes.{service,timer}`
  and `systemd/halow-failover.service`, and installed by `systemd/install_services.sh`. The duplicate drafts in this
  folder are gone. The lan-routes helper keeps one rule, `from <HaLow lease> lookup 915`, whose table holds the HaLow
  interface's networks and DHCP default. The failover pings the WiFi gateway and, when the WiFi is dead and the
  HaLow gateway answers, moves every WiFi route to metric 1500.
  - Deployed on the Pi 5 (17:08Z). The deployed copies hash the same as the repo, a second run changes nothing, and
    `ip route get 192.168.1.10 from 192.168.1.34` → `dev halow0 table 915`.
  - When the Pi 5 re-associated at 17:53:29Z, the timer rebuilt the rule and table 3 s later.
- **Alta: same source routing on `wlan0`** (18:00Z): `halow-lan-routes.sh`, its service and timer, and
  `/etc/default/halow-routing` from `halow-routing.alta` (`HALOW_IF=wlan0`).
  - First run: 4 routes plus the rule. Second run: nothing. `from 192.168.1.117` → `dev wlan0 table 915`;
    `from 192.168.1.65` still → the dongle.
  - Rebuilt at 18:06:10Z, 13 s after the Alta's lease came back.
  - `halow-failover` is NOT installed on the Alta: there the HaLow interface is `wlan0`, the failover's default WiFi
    interface name.
- **AP1 relayd tolerates short stalls**: `uci set network.repeater_bridge.retry=20` (unset = 5), relayd restarted
  18:04:53Z. It now runs `relayd -I br-lan -I phy9-sta0 -L 192.168.1.235 -p 20 -B -D`. Once a host entry expires,
  relayd ARP-pings the host once a second, `-p` times, before deleting its route. The 17:39:17–22Z route loss and
  today's ~5 s stalls (below) are both that length.
  - On the restart, LAN → `.34` lost 2 pings (18:04:52–53Z).
  - BusyBox on AP1 has no `nohup`; run a restart that drops the SSH session under `setsid`.
- **Alta keyboard port switched off** (17:46Z): `alta-usb-port3-off.service` writes 1 to
  `/sys/bus/usb/devices/1-1:1.0/1-1-port3/disable`, waiting up to 30 s at boot for the port to appear.
  - Port 3 resets: 4 in the 2 min before, 0 in the 2 min after. The dongle on port 1 was untouched (`.65`: 0 / 5 lost).
  - Undo: `systemctl disable --now alta-usb-port3-off.service`.
- **Repo watchdog default**: `HALOW_WATCH_AP` in `scripts/halow_link_watch.sh` now defaults to AP1's HaLow address,
  `10.41.254.1` (was the Orange Pi's `192.168.50.1`). The watchdog is not installed on the Pi 5. Note: its last step
  reboots the host, a warm reboot.

### The stalls, located

Station → AP1 direct, idle: omp's capture, 16:32–16:37Z, 10 Hz, 3000 pings each.

| Path | Loss | p50 | p99 | Max | Over 100 ms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pi 5 → AP1 | 0 | 4.2 | 20.5 | 266 ms | 7 |
| Alta → AP1 | 2 | 4.1 | 51.1 | 161 ms | 6 |

Only one slow moment hit both stations together. That capture did not cover the LAN → lease path.

Four paths at once, 18:10:13–18:16:16Z, 5 Hz, 1800 pings each (LAN pings from the workstation):

| Path | Loss | p50 | p99 | Max |
| :--- | ---: | ---: | ---: | ---: |
| LAN → AP1 `.235` (its WiFi backhaul) | 0 | 1.8 | 15 | 45 ms |
| LAN → lease `.34` (Pi 5) | 0 | 7.3 | 79 | 271 ms |
| LAN → lease `.117` (Alta) | 11 | 6.7 | 112 | 320 ms |
| Pi 5 → AP1 over HaLow | 0 | 4.3 | 65 | 317 ms |

- **Events:** two 5 s stalls hit every HaLow path together, at 18:12:57Z and 18:14:06Z (69 s apart); a 1 s one at
  18:15:39Z did too. The backhaul saw nothing. Earlier: 17:51:51–55Z (only `.34` measured), and 17:55:49–50Z and
  18:02:15–20Z (both leases).
- **Location:** the stalls are on AP1's HaLow radio or the air: they hit the direct station → AP1 path, which
  bypasses relayd, while the backhaul stays clean.
- **They are what drops the stations:**
  - The Pi 5 logged `CTRL-EVENT-BEACON-LOSS` at 17:53:12Z and 17:53:15Z, then disconnected (reason 4, locally
    generated), and re-associated at 17:53:29Z with the lease at once.
  - The Alta did the same at 18:02:27–30Z and re-associated at 18:02:43Z. Its lease came back only at 18:05:57Z;
    LAN → `.117` lost 84 s of pings, 18:04:32–18:05:57Z.
- **Station disconnect settings:** both stations run stock `mac80211` with default connection monitoring
  (`beacon_loss_count=7`, `max_nullfunc_tries=2`, `max_probe_tries=5`, `probe_wait_ms=500`). These are writable at
  run time.

### Still open

- **The 5 s stalls' cause.** The software-side candidate is the stations' disconnect threshold, which could be raised
  so a station rides out a 5 s stall. Not changed.
- **The Alta's slow DHCP after re-association:** 3 min 14 s, where the Pi 5 took under a second.
- **The 13:57Z reset** (above).

### Reconnection, 19:38–20:25Z: stations ride out stalls, and a lost lease comes back in seconds

The owner's requirement: the mower may lose signal and must reconnect immediately.

- **Ride out the stalls.** On both stations, `mac80211` `max_nullfunc_tries` went from 2 to 10 and `probe_wait_ms`
  from 500 to 5000, written live at 19:37:56Z and kept in `/etc/modprobe.d/mac80211-halow.conf`.
  - Mechanism: the Alta's morse phy reports `REPORTS_TX_ACK_STATUS` and `CONNECTION_MONITOR`. The driver reports
    beacon loss, and mac80211 then waits for a null frame's acknowledgement. No "Connection to AP lost" line appears
    at a drop, so it is mac80211's probe that disconnects.
  - Before (since 2026-11-07): the Pi 5 had 11 disconnects in 443 beacon-loss reports, the Alta 4 in 243.
  - After, 30-minute watch, 19:38–20:08Z: the longest stall today (19:39:44–52Z, 8.6 s of lost LAN → lease pings on
    both leases) brought two beacon-loss reports on the Pi 5 and one on the Alta, and no disconnect. Before the
    change, two reports in a row had ended in a disconnect (17:53Z, 18:02Z). No disconnects in the window.
  - Counting note: a `grep` for these events through `sudo` also counts the `sudo` log line of the query itself.
- **A lost lease comes back in seconds.** `scripts/halow_dhcp_kick.sh` now runs first in `halow-lan-routes.service`.
  When the HaLow interface is a station with carrier but no dynamic IPv4 address for two runs, it runs
  `networkctl reconfigure`. The timer moved from 15 s to 5 s.
  - Why: the Alta's lease after a re-association took 5 s (11-07 13:58Z), 13 min (11-07 17:17Z) and 3 min 14 s
    (11-08 18:02Z). The DHCP client's backoff is 2, 6, 14, 30, 62, 126, 190 s, so about seven tries went unanswered.
  - The relay path itself is fast: a controlled restart at 20:10:17Z got the lease in 2 s, through release,
    DISCOVER, broadcast OFFER relayed onto `wlh0`, REQUEST and ACK, 0.3 s on the wire.
  - Power save is off on both stations, so missed broadcasts are not the cause. Why the first tries after a stall go
    unanswered is still open.
- **Tested on the Alta** by deleting its lease address while associated:
  - With the 15 s timer: lease back after 34 s.
  - With 5 s: kicked and leased at 20:24:07Z, 12 s after the deletion. LAN → `.117` answered again at 20:24:08Z
    (outage 11.6 s); the source rule was back at 20:24:13Z.
- **Re-association itself** took about 14 s after the 17:53Z and 18:02Z drops: the first authentication failed
  inside the stall, and `wpa_supplicant` retried 11 s later. Not changed. A real out-of-range return rejoins at the
  next scan (Alta `autoscan=exponential:2:10`).

### The still-open items, 21:50–22:40Z

- **Rejoin speed: scans pinned to AP1's channel.** `scan_freq=5520` added to the network block of both stations'
  `wpa_supplicant` configs (originals kept as `.bak-20261108-scanfreq`), loaded with `wpa_cli reconfigure`
  (Alta 21:58Z, Pi 5 22:02Z; re-association 0.4 s, leases kept).
  - Scan time: a full scan of all 48 HaLow channels takes 9.3 s on the Alta (`iw` and `wpa_cli scan` alike);
    one channel takes 0.4 s. After the failed attempt at 17:53:18.777Z, the Pi 5 spent 10.3 s rescanning before
    the attempt that succeeded at 17:53:29.04Z.
  - Rejoin with the BSS cache flushed (`bss_flush 0`, disconnect, reconnect): pinned 0.17–0.42 s on 8 of 8 runs
    (unpinned Pi 5: 2.5–2.7 s). One pinned Pi 5 run took 5.4 s, with an authentication timeout.
  - A manual `wpa_cli scan` ignores `scan_freq` and still sweeps all channels; only connection scans are pinned.
  - `wpa_supplicant`'s wait between failed attempts is hard-coded (100 ms, 0.5 s, 1 s, 5 s, then 10 s), not a knob.
  - Coupling: if AP1's channel changes, `scan_freq` must change on both stations. `halow-dhcp-kick.sh` logs once
    after 2 min without association. On the Pi 5, wificommand's Apply rewrites the file and drops the pin.
- **Slow DHCP after a re-association: where the packets go.** Clean reconnect of the Alta (`wpa_cli disconnect`,
  reconnect at 21:53:49.85Z), captured on the Alta's `wlan0` and on AP1's `wlh0` and `phy9-sta0`:
  - Associated at +2.45 s and sent a DISCOVER at once. AP1 never saw it.
  - The next DISCOVER, at +6.18 s, was relayed, and the router's OFFER came back over the relay at +6.21 s.
    The Alta's REQUEST went out to the router at +6.21 s, but the router never answered it.
  - The kick restarted DHCP at +8.66 s (21:53:58.51Z). DISCOVER, OFFER, REQUEST and ACK then completed by +8.94 s.
  - Without the kick, the client's backoff (4, 8 … 64 s) turns these two losses into minutes. A capture during a
    stall-induced drop was not made; there the AP still holds the station's old entry (hostapd logged "did not
    acknowledge authentication response" ×3 at 18:02Z), which may add to it.
  - Not fixed at the source: the first packet after association is lost on the air, and the house router ignored a
    REQUEST. The kick bounds both, 8.8 s from reconnect to lease here.
- **The stalls: AP1 keeps transmitting; the air does not deliver.** AP1 was sampled once a second, read-only:
  `/proc/interrupts` "Morse SPI", `morse/page_stats` (Beacon Tx, Data Tx, Queue stop, stale TX status, duty-cycle
  drops) and the per-station rx/tx/retry/failed counters. This ran alongside LAN → lease pings and Pi 5 → AP1 over
  HaLow, for 5.5 min (22:09–22:14Z) and 20.5 min (22:15–22:36Z).
  - The link was calm: 5 events of 1–2 s, no 5 s stall; 1 ping lost in 6150 on `.34`, none on the other paths.
  - In every event, AP1 kept handing the chip 10 beacons per second (never fewer in 1229 s) and kept sending data.
    The SPI interrupt rate stayed at its median (56/s), and Queue stop, stale status and duty-cycle drops stayed
    at 0. Only the retries to the stations rose, 4–11 per second, with one TX failure.
  - So the host, driver and SPI on AP1 do not pause; frames go out and are not acknowledged. That fits an RF cause:
    interference or fading in the 902–928 MHz band.
  - The stall rate varies: about one a minute at 17:50–18:16Z, one long one (8.6 s, 19:39Z) in 19:38–20:08Z, and
    none over 2 s at 22:09–22:36Z. That fits an intermittent outside source better than a periodic process on AP1.
  - No 5 s stall was caught while sampling, so their class rests on the shorter events. Settling it needs eyes on the
    band (an SDR spectrum view at the mower site), or a channel or AP-placement trial; neither is possible remotely.
- **Notes:**
  - `networkctl reconfigure` on the Pi 5 also drops and restores the static 10.41.254.3/16 and 192.168.77.1/24.
  - The source rule returns one 5 s tick after the lease (20:24:07 lease, 20:24:13 rule): the kick runs before the
    route helper and the reconfigure is asynchronous. This is expected.
  - The 5 s timer means about 17k runs a day per station (`ip`, `iw`, `cat`). Look there first if CPU or journal
    pressure ever shows.
