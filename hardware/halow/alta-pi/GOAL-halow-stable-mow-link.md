<!-- BEGIN GOAL PROMPT -->
# GOAL — Stable HaLow uplink throughout a full mow job (3–4 football fields)

## How to use this file

Paste this entire file into a fresh agent session as the goal prompt. It is self-contained: topology, hardware prerequisites, test steps, acceptance criteria, and rules are all here. Do not edit during execution; record results in a separate `RESULTS-*.md` file.

## Objective

Achieve and verify a HaLow (S1G, 902–928 MHz) link between the mower's client radio and the AP that remains connected, does not wedge, and sustains **≥500 kbit/s UDP throughput + 10 Hz ping with 0% loss and RTT < 500 ms** at distances up to ~400 m (3–4 football fields). The immediate milestone is validating that newly purchased 12 dBi antennas on the **Pi Zero 2 W AP1 ↔ Board1 (Pi 5)** test pair deliver sufficient bandwidth and range at **8 MHz channel width**; if they do, two more will be purchased for the second HaLow link (Board2/Alta side).

This goal supersedes the prior narrow focus on the Alta wedge root-cause investigation. Wedge findings are preserved in `README.md` ("AP-side wedge anatomy") and remain relevant to reliability, but the critical path now runs through antenna + bandwidth validation first.

---

## Two parallel tracks

### Track A — Antenna & 8 MHz Bandwidth Validation (Pi Zero 2 W AP1 ↔ Board1 Pi 5 Client)

**Purpose:** Validate that 12 dBi omnidirectional antennas and 8 MHz channel width provide stable, compliant access at 300–400 m before deploying to the mower.

**Topology (corrected 2026-10-29):**

-   **AP1:** Raspberry Pi Zero 2 W with **Heltec HT-HC01P SDIO card** (`mm6108_sdio.ko`). Management IP `192.168.1.235` (via its USB WiFi backhaul `phyN-sta0`; N changes whenever the adapter re-enumerates, `phy5-sta0` since 2026-11-07). HaLow SSID `giggahalow`, **channel 24 / 914 MHz / S1G**. HaLow subnet gateway: `10.41.254.1` on `br-lan`. Both Board1 and Board2 connect to this AP.
-   **Board1 (Test Client → Future Mower Computer 1):** Raspberry Pi 5 with **Hailo 8L NPU, RTK GPS**, and **Seeed Studio WM6108 PCIe HaLow card**. Associates to AP1 for Track A testing. Currently configured with static IP `192.168.50.20` on `halow0`; must be re-addressed to `10.41.x.x` (DHCP or static) before Track A tests since AP1's HaLow bridge is `10.41.254.1/16`. Will eventually connect to AP2 (Orange Pi 4 Pro).
-   **Board2 (Mower Computer 2):** Libre Alta with Heltec HaLow Hat. Connects to AP1 (Pi Zero). Currently wedged; Track B recovery deferred.
-   **AP2 (Future):** Orange Pi 4 Pro (4 GB) with Heltec HaLow Hat. Not yet deployed; will serve as second AP for extended coverage. Board1 will eventually migrate from AP1 to AP2.

| Step | Action | Acceptance |
| :--- | :--- | :--- |
| A0 | **HARDWARE VALIDATION GATE (mandatory before any install).** Confirm ALL four: **(1) Band:** Antennas are rated for **902–928 MHz ISM / S1G** with gain specified at 915 MHz. A 2.4 GHz antenna is useless here. **(2) Connector:** Identify RF connector on AP1's Heltec HT-HC01P and Board1's Seeed WM6108; order correct pigtails/adapters per end. **(3) Pattern:** Antennas must be **omnidirectional**. The mower moves; a directional Yagi fails the stability criterion unless re-aimed continuously. **(4) TX authorization:** The operator states a regulatory license authorizes 27 dBm. Confirm its conditions cover this radio, antenna gain, and deployment; record hardware and antenna details privately. | Hardware and operator authorization confirmed. If any required fact is unconfirmed, stop RF transmission. |
| A0b | **Persist the authorized 27 dBm TX setting.** The driver applies power at the PHY level; the per-interface command and `tx_max_power_mbm` are not reliable controls on this build (README:196-225). Set `CAP_MBM=2700` in the enabled `halow-txcap` hook/service and run it after the Morse PHY appears and after every radio re-enumeration. Verify `iw dev wlh0 info` reads `27.00 dBm`; repeat after a cold power cycle. Historical README benchmark examples at 2400 mBm describe earlier measurements, not the current authorized setting. | 27.00 dBm read back after boot and radio re-enumeration; 2700 mBm helper is installed and enabled. |
| A1 | **Configure 8 MHz Channel Width (MANDATORY before distance sweep).** User requires 8 MHz validated first. At 4 MHz the PHY ceiling is ~13 Mbit/s (still above the ≥500 kbit/s gate), but 8 MHz is the target. **(a)** On AP1 run `morse_cli -i wlh0 channel -c 914000 -o 8 -p 4 -n 1`. **(b)** On Board1 run `which morse_cli`; if present, run the same override targeting its HaLow interface and record readback; if absent, record "client morse_cli not available — only AP overridden" and observe client operating BW from association behavior. **(c)** Verify AP with `morse_cli -i wlh0 channel` → must show `Operating BW: 8 MHz / Primary BW: 4 MHz`. Only primary index 1 (914 MHz) accepted at 8 MHz (README:1994-1997). **Do NOT add `s1g_bw` to hostapd config** — unknown config item, prevents hostapd_s1g start (README:1965-1976). **Do NOT use `iw dev wlh0 info`** — always reports `channel 104 / 80 MHz` for S1G regardless of actual BW. **(d)** Confirm live association (`iw dev wlh0 station dump` on AP1) and run one short iperf3 each way bound to HaLow subnet IPs. **(e)** Re-read `morse_cli -i wlh0 channel` AFTER traffic to confirm BW still 8 MHz. **WARNING:** Override is NON-PERSISTENT; reverts on hostapd restart or driver reload. Re-run and re-verify if either occurs. Treat "8 MHz persists across restart" as a vendor finding. Revert manually: `morse_cli -i wlh0 channel -c 914000 -o 4 -p 4 -n 1`. If association or beaconing fails at 8 MHz, revert to 4 MHz and record as finding. | Both ends show 8 MHz via `morse_cli` (or AP shows 8 MHz and client BW documented); station associated; bidirectional iperf3 completes at 8 MHz; post-traffic readback confirms 8 MHz. |
| A2 | **Disable Board1 Link Watchdog.** First run `systemctl list-timers 'halow-*'` on Board1 to confirm the timer exists (agent_journal.md:487 records it as "source in repo, not yet installed"). If listed, run `systemctl stop halow-link-watch.timer && systemctl stop halow-link-watch.service` (note: hyphens, NOT underscores). Log stop time or "not installed — no recovery ladder present". This prevents automatic wpa_supplicant restarts (3 min) and reboots (10 min) from masking dropouts. **Watchdog stays disabled through A6** so a dropout is not auto-masked during gate evaluation. Re-enable at A7. | Timer stopped and logged; OR confirmed not installed. |
| A2b | **Re-address Board1 to HaLow Subnet.** Board1 currently has static `192.168.50.20` on `halow0` (agent_journal.md:437); AP1's HaLow bridge is `10.41.254.1/16`. These cannot communicate. Re-address Board1's `halow0` to DHCP (preferred) or a static `10.41.x.x/16` address. **WARNING:** If `halow-lan-routes.timer` is active, pressing Apply in `wifi-halow-admin:1337` restarts `halow0` and briefly cuts the Pi's only link. Plan console access or schedule accordingly. Verify with `ip addr show halow0` showing a `10.41.x.x` address and `ping -c 3 10.41.254.1` succeeding. | Board1 has `10.41.x.x` on `halow0`; gateway reachable. |
| A3 | **Bench Baseline (<5 m, same room).** With iperf3 server running on receiver side (`iperf3 -s -D -p 5201`), record: **(1)** AP1 association count via `hostapd_cli_s1g -p /var/run/hostapd_s1g -i wlh0 all_sta` (the recorded working binary on this AP — README:1851-1852; NOT bare `hostapd_cli`). **(2)** RSSI (`iw dev wlh0 station dump` on AP1). **(3)** Noise floor. **(4)** Carrier MCS row: find `mmrc_table_csv` by running `ls /sys/kernel/debug/ieee80211/*/morse/mmrc_table_csv` first — the HaLow phy may be `phy0` or `phy2` depending on enumeration; if no path matches, record "`mmrc_table_csv` unavailable at [searched paths]" rather than fabricating data. Diff `total_attempts`/`total_success` before/after transfer. **(5)** iperf3 throughput (uplink + downlink, 30 s each, bound to `10.41.254.1` on AP1 and `10.41.x.x` on Board1). **(6)** Record `morse_cli -i wlh0 channel` output (Operating BW + primary index) alongside baseline numbers. | Numbers recorded in `RESULTS-track-a.md`. Association count > 0. Carrier row identified by counter diff. BW confirmed 8 MHz. Debugfs path recorded or unavailability noted. |
| A4 | **Distance Sweep.** Move Board1 to 50, 100, 200, 300, 400 m from AP1. At each point: allow 60 s settle, then record RSSI, carrier MCS row (from `mmrc_table_csv` diff), success ratio, iperf3 throughput (uplink + downlink, 30 s each, bound to HaLow subnet IPs), AND `morse_cli -i wlh0 channel` readback (Operating BW + primary index). If BW reads 4 MHz at any point, re-apply the A1 override before continuing. Monitor AP1 `station dump` for association state. | Full distance table completed with BW column. Zero disconnections or wedges. BW remained 8 MHz throughout (or re-applied count recorded). |
| A5 | **Soak Test (300 m).** Run continuous bidirectional UDP traffic (`iperf3 -u -b 500K -l 1200 -t 300 --bidir`) + concurrent `ping -i 0.1` for 5 minutes while monitoring AP1 `station dump` and `mmrc_table_csv`. Watchdog remains disabled. Note: `-u` is required for UDP mode; without it `iperf3 -b 500K` runs rate-limited TCP and does not test UDP throughput. | Zero wedges, zero reassociations, UDP throughput ≥500 kbit/s sustained in both directions, ping loss = 0%, RTT max < 500 ms. |
| A6 | **Decision Gate.** Compare A5 results against acceptance: **≥500 kbit/s UDP + 0% ping loss + RTT < 500 ms at 300–400 m**. | **PASS**: Buy two more identical 12 dBi 915 MHz omni antennas for the Board2/Alta mower link. **FAIL**: Document limiting factor (RSSI floor, MCS collapse, wedge, interference); evaluate alternatives (higher gain, repeater, different placement). |
| A7 | **Restore Watchdog.** Run `systemctl start halow-link-watch.timer` on Board1 (only if it was stopped at A2). Log restore time. | Timer active; logged. |

### Track B — Alta Wedge Recovery (deferred, requires serial console cable)

**Purpose:** Fix the spurious-interrupt storm and silent peer loss so the Alta can serve as the mower-side radio without wedging mid-job.

**Status:** BLOCKED on obtaining a USB-to-TTL serial adapter (CP2102 recommended, $6.99 on Amazon) or wiring a Pi 5 UART bridge. All steps require physical bench access with console attached.

| Step | Action | Acceptance |
| :--- | :--- | :--- |
| B1 | Obtain serial adapter and connect to Alta 7J1 header (verify UART_AO at 3.3V per `halow-hc01p.dts`; TXD↔RXD cross-wired, GND common, VCC NOT connected). Confirm console output at 115200 baud. | Boot messages visible in `screen /dev/ttyUSB0 115200` or equivalent. |
| B2 | Physical power cycle the Alta with console attached. Capture same-boot baseline BEFORE any traffic: IRQ rate (`/proc/interrupts` diff over 20 s), SPI bus occupancy (ftrace union method), full `mmrc_table_csv`, boot id, AP uptime. | Baseline numbers recorded in `README.md`. |
| B3 | Run 4×20 s uplink iperf3 transfers on the same boot. Record carrier row, `max`, achieved Mbit/s, retry gap, and storm metrics for each round. | Pre-pull-up baseline established. |
| B4 | Apply GPIOA_9 pull-up in `halow-hc01p.dts`, reboot, re-capture all baseline metrics, run 4×20 s uplink tests again. | Post-pull-up numbers recorded. |
| B5 | Compare throughput residual (carried row `max` minus achieved) before vs after pull-up. Acceptance = residual improves; a falling IRQ rate alone is NOT sufficient. | Residual delta documented; decision on pull-up permanence made. |
| B6 | Downlink regression diagnosis: measure AP→Alta throughput and read AP-side `mmrc_table_csv` under downlink load. Compare to historical 5.67 Mbit/s. | Regression explained or resolved. |
| B7 | Storm residual apportionment: using B3/B4 data, quantify what fraction of the ~40% unreached residual is attributable to the spurious-interrupt storm. | Apportionment recorded in `README.md`. |

**Reference files:**

-   `hardware/halow/alta-pi/README.md` — wedge anatomy, baselines, retractions, "Do not do these" list.
-   `hardware/halow/alta-pi/GOAL-halow-uplink.md` — prior investigation state, item (e) resolved.
-   `hardware/halow/alta-pi/halow-hc01p.dts` — GPIOA_9 pull-up target.
-   `hardware/halow/alta-pi/halow-busy-poll-apply.sh` — driver build and measure tool.

---

## Rules

1.  **One change per cycle.** Never bundle antenna swaps, DTS edits, bandwidth changes, and driver changes in the same test window. Attribution requires isolation.
2.  **Measure before and after.** Every experiment needs a same-boot baseline captured immediately before the change. Cold-boot vs warm-boot comparisons are invalid.
3.  **Record the carrier row with every throughput number.** Throughput without its MCS index and `max` is meaningless. Identify the carrier by `mmrc_table_csv` counter diff (`total_attempts`/`total_success`), never by the idle `A` marker.
4.  **Never fabricate commands, counters, or results.** If a counter cannot be read, record that it cannot be read and what was searched.
5.  **Label the tool, direction, and binding.** iperf3 vs iperf2 are not comparable. Uplink vs downlink must be stated. All iperf3 tests MUST bind to HaLow subnet IPs (`10.41.254.1` on AP1, `10.41.x.x` on client) — never to management/backhaul IPs. UDP tests MUST use `-u` flag. The AP has had iperf3 3.22 since 2026-10-28 06:10.
6.  **Wedge recovery = physical power cycle at the bench only.** No `rmmod`, no watchdog, no GPIO toggle. The GPIOA_9 unbind caused a kernel Oops on 2026-10-27.
7.  **Acceptance is measured, not predicted.** Do not claim a fix worked because a metric moved in the expected direction. State the measurement and let the numbers speak.
8.  **Verify AP-mode association correctly.** `iw dev wlh0 link` is a station-mode command and prints "Not connected" on an AP unconditionally. Use `iw dev wlh0 station dump`, `hostapd_cli_s1g -p /var/run/hostapd_s1g -i wlh0 all_sta`, and `ap_info` (`Num assoc STAs`, AID bitmap) to verify client association.
9.  **Disable automated recovery during tests.** Board1's `halow-link-watch.timer` will mask dropouts by restarting wpa_supplicant or rebooting. Stop it before A3, restore at A7 (after A5 soak and A6 gate).
10. **FCC compliance is non-negotiable.** AP1 EIRP must stay ≤36 dBm. With 12 dBi antennas, txpower ≤24 dBm. Verify via `tx_max_power_mbm` module parameter readback before every test day.
11. **Record bandwidth at every measurement point.** Any AP reboot or hostapd restart silently reverts the chip to 4 MHz. Every distance/soak row must include a `morse_cli channel` readback; re-apply the override if it reads 4 MHz.

---

## Current state (2026-12-07)

- **Access point:** the Orange Pi 4 Pro (`192.168.1.61`): `hostapd_s1g`, SSID `orangepi4pro-halow0`, S1G operating class 71, channel 28, SAE, bridged into `br-ap`; NetPanel's relay gives the stations house-LAN leases. The Pi Zero 2 W access point (AP1, `giggahalow`) is retired; nothing answers `10.41.254.1`.
- **Stations:** the Pi 5 (`halow0` `192.168.1.184/24`) and the Libre Alta (`halow0` `192.168.1.93/24`), both associated to BSSID `a8:dd:9f:4d:c6:b1`. From the Pi 5, `ping -I halow0 -c 3 192.168.1.61`: 3 of 3 answered, 4.0-4.9 ms.
- **Monitoring:** the backend's link check is a ping bound to `halow0`, because both stations also reach the LAN over Wi-Fi (`docs/halow-topology.md`).
- The 2026-10-29 state below describes the retired topology.

### State on 2026-10-29 (superseded)

-   **Track A:** Not started. 12 dBi antennas purchased; A0 hardware validation gate pending (confirm 915 MHz band, connector types, omni pattern, FCC cap).
-   **Track B:** Blocked. Serial adapter ordered/pending. AP-side wedge anatomy documented (item e resolved in `GOAL-halow-uplink.md`). Items (a)–(d) open.
-   **AP1 status:** Up at `192.168.1.235`, `wlh0` broadcasting SSID `giggahalow` on channel 24 (914 MHz, S1G). Association state must be checked via `iw dev wlh0 station dump` or `hostapd_cli_s1g -p /var/run/hostapd_s1g -i wlh0 all_sta` (not `iw dev wlh0 link`). Debugfs morse tables found under whichever phy index the HaLow device enumerated as — discover with `ls /sys/kernel/debug/ieee80211/*/morse/`.
-   **Board1 status:** Static IP `192.168.50.20` on `halow0`; must be re-addressed to `10.41.x.x` before Track A tests. Watchdog timer installation status unknown — verify with `systemctl list-timers 'halow-*'`.
-   **Alta status:** Wedged/unreachable. Requires bench power cycle with serial console.

---

## How to report

State the measurement, not the intention. If throughput moved, give the number, the tool, the window, the carrier row, the bound IPs, and the baseline. If it did not move, say that and what it rules out. A null result that removes a suspect is progress. Never report a number the harness cannot distinguish from an artifact.

<!-- END GOAL PROMPT -->